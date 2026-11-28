"""Hippius Compute API helper for provisioning and verifying Confidential VMs.

Uses the Hippius Management/Compute API (https://api.hippius.com/api) with
``Authorization: Token <HIPPIUS_API_TOKEN>`` (and optional ``X-Hippius-Account``).

Examples:
    python3 scripts/hippius_vm.py catalog
    python3 scripts/hippius_vm.py list
    python3 scripts/hippius_vm.py create --name radiant-r45 --flavor medium --region FR --ssh-key-id 123 --wait
    python3 scripts/hippius_vm.py status <vm_id>
    python3 scripts/hippius_vm.py attestation <vm_id> --require-attested
    python3 scripts/hippius_vm.py destroy <vm_id> --yes
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from typing import Any

DEFAULT_API_BASE = "https://api.hippius.com/api"
ATTESTED_VALUES = frozenset({"attested", "attested-live", "attested-at-boot", "verified", "valid"})
RUNNING_STATUSES = frozenset({"running", "active", "ready", "started"})
FAILED_STATUSES = frozenset({"failed", "error", "terminated", "deleted", "destroyed"})


class HippiusAPIError(RuntimeError):
    def __init__(self, status: int, path: str, body: str) -> None:
        super().__init__(f"Hippius API {status} on {path}: {body[:500]}")
        self.status = status
        self.path = path
        self.body = body


class HippiusClient:
    def __init__(self, token: str, base_url: str = DEFAULT_API_BASE, account: str = "", timeout_s: float = 30.0) -> None:
        if not token:
            raise ValueError("HIPPIUS_API_TOKEN is not set")
        self.token = token
        self.base_url = base_url.rstrip("/")
        self.account = account
        self.timeout_s = timeout_s

    def request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> Any:
        url = f"{self.base_url}/{path.lstrip('/')}"
        headers = {
            "Authorization": f"Token {self.token}",
            "Accept": "application/json",
            "User-Agent": "radiant-subnet-r45/1.0",
        }
        if self.account:
            headers["X-Hippius-Account"] = self.account
        data = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=headers, method=method.upper())
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return json.loads(raw) if raw.strip() else {}
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise HippiusAPIError(exc.code, path, body) from None
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Hippius API connection error on {url}: {exc}") from None

    def get_list(self, path: str) -> list[dict[str, Any]]:
        data = self.request("GET", path)
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            for key in ("results", "items", "data", "vms", "flavors", "images", "regions", "ssh_keys"):
                if isinstance(data.get(key), list):
                    return data[key]
        return [data] if isinstance(data, dict) and data else []

    def ssh_keys(self) -> list[dict[str, Any]]:
        for path in ("/ssh-keys/", "/compute/account-ssh-keys/"):
            try:
                return self.get_list(path)
            except HippiusAPIError as exc:
                if exc.status in (404, 405):
                    continue
                raise
        return []

    def add_ssh_key(self, name: str, public_key: str) -> dict[str, Any]:
        return self.request("POST", "/ssh-keys/", {"name": name, "public_key": public_key.strip()})

    def ensure_ssh_key(self, name: str, public_key: str) -> dict[str, Any]:
        pub = public_key.strip()
        pub_parts = pub.split()[:2]
        for existing in self.ssh_keys():
            ex_pub = str(existing.get("public_key", "")).strip()
            if ex_pub == pub or (pub_parts and ex_pub.split()[:2] == pub_parts):
                return existing
        return self.add_ssh_key(name, pub)

    def flavors(self) -> list[dict[str, Any]]:
        return self.get_list("/compute/flavors/")

    def images(self) -> list[dict[str, Any]]:
        return self.get_list("/compute/images/")

    def regions(self) -> list[dict[str, Any]]:
        return self.get_list("/compute/regions/")

    def public_ip_availability(self) -> dict[str, Any]:
        return self.request("GET", "/compute/public-ip/availability/")

    def list_vms(self) -> list[dict[str, Any]]:
        return self.get_list("/compute/vms/")

    def get_vm(self, vm_id: str) -> dict[str, Any]:
        return self.request("GET", f"/compute/vms/{vm_id}/")

    def create_vm(
        self,
        *,
        name: str,
        flavor: str,
        region: str,
        ssh_key_ids: list[int | str] | None = None,
        ssh_public_key: str = "",
        image: str = "",
        public_ip: bool = True,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "name": name,
            "flavor": flavor,
            "public_ip": public_ip,
        }
        if region:
            body["region"] = region
        if ssh_key_ids:
            body["ssh_key_ids"] = [int(k) if str(k).isdigit() else k for k in ssh_key_ids]
        if ssh_public_key:
            body["ssh_public_key"] = ssh_public_key.strip()
        if image:
            body["image"] = image
        return self.request("POST", "/compute/vms/", body)

    def get_firewall(self, vm_id: str) -> dict[str, Any]:
        return self.request("GET", f"/compute/vms/{vm_id}/firewall/")

    def ensure_firewall_tcp_ports(self, vm_id: str, ports: list[str]) -> dict[str, Any]:
        """Ensure TCP inbound rules exist for ``ports`` (e.g. ['22', '80', '443'])."""
        fw = self.get_firewall(vm_id)
        rules = list(fw.get("rules") or [])
        covered: set[str] = set()
        for r in rules:
            if r.get("enabled", True) and r.get("protocol") == "tcp":
                r_ports = r.get("ports") or []
                if not r_ports:  # [] = all TCP ports
                    return fw
                covered.update(str(p) for p in r_ports)
        missing = [str(p) for p in ports if str(p) not in covered]
        if not missing:
            return fw
        clean_rules = [
            {k: r[k] for k in ("protocol", "ports", "source_cidrs", "description", "enabled") if k in r}
            for r in rules
        ]
        clean_rules.append({
            "protocol": "tcp",
            "ports": missing,
            "source_cidrs": [],
            "description": "RADiant validator (SSH / Caddy)",
            "enabled": True,
        })
        payload: dict[str, Any] = {"rules": clean_rules}
        if fw.get("revision") is not None:
            payload["base_revision"] = fw["revision"]
        return self.request("PUT", f"/compute/vms/{vm_id}/firewall/", payload)

    def attestation(self, vm_id: str) -> dict[str, Any]:
        return self.request("GET", f"/compute/vms/{vm_id}/attestation/")

    def destroy_vm(self, vm_id: str) -> Any:
        return self.request("DELETE", f"/compute/vms/{vm_id}/")


def extract_vm_id(obj: dict[str, Any]) -> str:
    for key in ("vm_id", "id", "uuid"):
        val = obj.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    if isinstance(obj.get("vm"), dict):
        return extract_vm_id(obj["vm"])
    return ""


def extract_vm_ip(obj: dict[str, Any]) -> str:
    for key in ("public_ip", "ip_address", "ipv4", "ip", "floating_ip", "address"):
        val = obj.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    net = obj.get("network") or obj.get("networking")
    if isinstance(net, dict):
        return extract_vm_ip(net)
    if isinstance(obj.get("vm"), dict):
        return extract_vm_ip(obj["vm"])
    return ""


def extract_vm_status(obj: dict[str, Any]) -> str:
    for key in ("status", "state", "vm_status"):
        val = obj.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip().lower()
    if isinstance(obj.get("vm"), dict):
        return extract_vm_status(obj["vm"])
    return "unknown"


def is_attested(att: dict[str, Any]) -> tuple[bool, str]:
    """Return (passed, summary_reason) from a Hippius /attestation/ response."""
    if not isinstance(att, dict):
        return False, f"unexpected attestation payload: {type(att).__name__}"
    candidates = [
        att.get("verdict"),
        att.get("attestation_state"),
        att.get("status"),
        att.get("state"),
    ]
    found = [str(v).strip().lower() for v in candidates if v is not None and str(v).strip()]
    if att.get("attested") is True or any(v in ATTESTED_VALUES for v in found):
        return True, ", ".join(found) or "attested=true"
    return False, ", ".join(found) or "no attested verdict in response"


def wait_for_vm_ready(client: HippiusClient, vm_id: str, timeout_s: int = 300, poll_s: int = 5) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        last = client.get_vm(vm_id)
        status = extract_vm_status(last)
        ip = extract_vm_ip(last)
        net_ready = last.get("network_ready")
        boot_phase = last.get("boot_phase") or "-"
        print(
            f"[hippius_vm] vm={vm_id} status={status} boot={boot_phase} ip={ip or '(pending)'} network_ready={net_ready}",
            file=sys.stderr,
            flush=True,
        )
        if last.get("public_ip_error"):
            raise RuntimeError(f"VM {vm_id} public_ip_error: {last['public_ip_error']}")
        if status in FAILED_STATUSES:
            raise RuntimeError(f"VM {vm_id} entered terminal failure state {status!r}: {json.dumps(last)}")
        if status in RUNNING_STATUSES and ip and (net_ready is None or net_ready is True):
            return last
        time.sleep(poll_s)
    raise TimeoutError(f"Timed out after {timeout_s}s waiting for VM {vm_id} (last status={extract_vm_status(last)!r})")


def _client_from_env() -> HippiusClient:
    return HippiusClient(
        token=os.environ.get("HIPPIUS_API_TOKEN", "").strip(),
        base_url=os.environ.get("HIPPIUS_API_BASE", DEFAULT_API_BASE).strip() or DEFAULT_API_BASE,
        account=os.environ.get("HIPPIUS_ACCOUNT", "").strip(),
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python3 scripts/hippius_vm.py")
    p.add_argument("--json", action="store_true", help="emit raw JSON output")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("catalog", help="list available flavors, images, regions, and SSH keys")
    sub.add_parser("list", help="list existing VMs")

    pc = sub.add_parser("create", help="create a Hippius AMD SEV-SNP Confidential VM")
    pc.add_argument("--name", required=True)
    pc.add_argument("--flavor", required=True)
    pc.add_argument("--region", default="")
    pc.add_argument("--image", default="")
    pc.add_argument("--ssh-key-id", action="append", default=[], dest="ssh_key_ids")
    pc.add_argument("--ssh-public-key-file", default="", help="path to .pub file if not using --ssh-key-id")
    pc.add_argument("--no-public-ip", action="store_true", help="do not attach a dedicated public IPv4")
    pc.add_argument("--wait", action="store_true", help="wait until VM is running with an IP")
    pc.add_argument("--timeout", type=int, default=420)

    pk = sub.add_parser("add-ssh-key", help="register a local .pub SSH key on Hippius (idempotent)")
    pk.add_argument("--name", required=True)
    pk.add_argument("--pub-file", required=True)

    pfw = sub.add_parser("open-ports", help="ensure TCP inbound ports are allowed in the VM firewall")
    pfw.add_argument("vm_id")
    pfw.add_argument("ports", nargs="+", help="TCP ports, e.g. 22 80 443")

    ps = sub.add_parser("status", help="fetch status and IP of a VM")
    ps.add_argument("vm_id")
    ps.add_argument("--wait", action="store_true", help="wait until VM is running with an IP")
    ps.add_argument("--timeout", type=int, default=300)

    pa = sub.add_parser("attestation", help="inspect hardware attestation status of a VM")
    pa.add_argument("vm_id")
    pa.add_argument("--require-attested", action="store_true", help="exit non-zero unless VM is attested")
    pa.add_argument("--wait", type=int, default=0, help="retry for up to N seconds if attestation is still settling")

    pd = sub.add_parser("destroy", help="delete a VM")
    pd.add_argument("vm_id")
    pd.add_argument("--yes", action="store_true", required=True, help="confirm VM deletion")

    args = p.parse_args(argv)
    try:
        client = _client_from_env()
        if args.cmd == "catalog":
            out = {
                "flavors": client.flavors(),
                "images": client.images(),
                "regions": client.regions(),
                "public_ip_availability": client.public_ip_availability(),
                "ssh_keys": client.ssh_keys(),
            }
            print(json.dumps(out, indent=2))
            return 0

        if args.cmd == "add-ssh-key":
            pub_text = open(os.path.expanduser(args.pub_file), encoding="utf-8").read().strip()
            key = client.ensure_ssh_key(args.name, pub_text)
            if args.json:
                print(json.dumps(key, indent=2))
            else:
                print(f"ssh_key_id={key.get('id')} name={key.get('name')} fingerprint={key.get('fingerprint', '-')}")
            return 0

        if args.cmd == "open-ports":
            fw = client.ensure_firewall_tcp_ports(args.vm_id, args.ports)
            if args.json:
                print(json.dumps(fw, indent=2))
            else:
                print(f"vm_id={args.vm_id} firewall state={fw.get('state', 'ok')} rules={len(fw.get('rules') or [])}")
            return 0

        if args.cmd == "list":
            vms = client.list_vms()
            if args.json:
                print(json.dumps(vms, indent=2))
            else:
                if not vms:
                    print("No Hippius VMs found.")
                for vm in vms:
                    print(
                        f"vm_id={extract_vm_id(vm)}  name={vm.get('name', '?')}  "
                        f"status={extract_vm_status(vm)}  ip={extract_vm_ip(vm) or '-'}  "
                        f"flavor={vm.get('flavor', '?')}  region={vm.get('region', '?')}"
                    )
            return 0

        if args.cmd == "create":
            ssh_pub = ""
            if args.ssh_public_key_file:
                ssh_pub = open(os.path.expanduser(args.ssh_public_key_file), encoding="utf-8").read().strip()
            if not args.ssh_key_ids and not ssh_pub:
                raise ValueError("pass --ssh-key-id or --ssh-public-key-file")
            created = client.create_vm(
                name=args.name,
                flavor=args.flavor,
                region=args.region,
                ssh_key_ids=args.ssh_key_ids,
                ssh_public_key=ssh_pub,
                image=args.image,
                public_ip=not args.no_public_ip,
            )
            vm_id = extract_vm_id(created)
            if not vm_id:
                raise RuntimeError(f"Hippius create_vm did not return a vm_id: {json.dumps(created)}")
            print(f"[hippius_vm] created vm_id={vm_id}", file=sys.stderr, flush=True)
            vm = wait_for_vm_ready(client, vm_id, timeout_s=args.timeout) if args.wait else created
            if args.json:
                print(json.dumps(vm, indent=2))
            else:
                print(f"vm_id={extract_vm_id(vm)} status={extract_vm_status(vm)} ip={extract_vm_ip(vm) or '-'}")
            return 0

        if args.cmd == "status":
            vm = wait_for_vm_ready(client, args.vm_id, timeout_s=args.timeout) if args.wait else client.get_vm(args.vm_id)
            if args.json:
                print(json.dumps(vm, indent=2))
            else:
                print(f"vm_id={extract_vm_id(vm) or args.vm_id} status={extract_vm_status(vm)} ip={extract_vm_ip(vm) or '-'}")
            return 0

        if args.cmd == "attestation":
            deadline = time.monotonic() + max(args.wait, 0)
            while True:
                att = client.attestation(args.vm_id)
                ok, reason = is_attested(att)
                if ok or time.monotonic() >= deadline:
                    break
                print(f"[hippius_vm] attestation pending ({reason}); retrying...", file=sys.stderr, flush=True)
                time.sleep(5)
            if args.json:
                print(json.dumps(att, indent=2))
            else:
                print(f"vm_id={args.vm_id} attested={ok} detail={reason}")
                print(json.dumps(att, indent=2))
            if args.require_attested and not ok:
                print(f"error: VM {args.vm_id} is not attested ({reason})", file=sys.stderr)
                return 2
            return 0

        if args.cmd == "destroy":
            res = client.destroy_vm(args.vm_id)
            if args.json:
                print(json.dumps(res, indent=2))
            else:
                print(f"destroyed vm_id={args.vm_id}")
            return 0
    except Exception as exc:
        print(f"hippius_vm: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
