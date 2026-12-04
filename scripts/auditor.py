"""Auditor validator: copy the owner's weights unchanged every 360 blocks.

    python -m scripts.auditor --api-url https://api.radiant.example --once --dry-run
    python -m scripts.auditor --api-url https://api.radiant.example --wallet-name val --wallet-hotkey default

Other validators on the subnet do not need DataHive keys, Modal credentials, or
GPUs to set weights in R7: they fetch ``GET /v1/weights`` from the owner validator,
verify the weight vector sums to 1.0 with non-negative finite weights, and submit
the exact same vector on-chain via ``set_weights`` every 360 blocks.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import logging
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable

import config
from chain.weights import submit_weights_on_chain, validate_weight_vector

logger = logging.getLogger("radiant.auditor")


def _is_loopback_host(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _validate_api_url(api_url: str, *, allow_loopback_http: bool = False) -> str:
    base = api_url.rstrip("/")
    parsed = urllib.parse.urlsplit(base)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if scheme == "https" and host:
        return base
    if scheme == "http" and allow_loopback_http and host and _is_loopback_host(host):
        return base
    if scheme == "http":
        raise ValueError(
            f"api_url must use https:// for live submissions "
            f"(loopback http:// is permitted only for --dry-run): {api_url!r}"
        )
    raise ValueError(f"api_url must use https:// (or loopback http:// in --dry-run): {api_url!r}")


def fetch_owner_weights(
    api_url: str,
    *,
    timeout_s: float = 30.0,
    allow_loopback_http: bool = False,
) -> dict[str, Any]:
    """Fetch and validate the latest weight vector from the owner's ``GET /v1/weights``."""
    base = _validate_api_url(api_url, allow_loopback_http=allow_loopback_http)
    url = f"{base}/v1/weights"
    req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "radiant-auditor/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"GET {url} returned HTTP {exc.code}: {body}") from None
    payload = json.loads(raw)
    raw_weights = payload.get("weights")
    if not isinstance(raw_weights, dict) or not raw_weights:
        raise ValueError("owner /v1/weights returned an empty or malformed weights map")
    clean = validate_weight_vector(raw_weights)
    return {
        "weight_set_id": payload.get("weight_set_id", payload.get("id")),
        "block_number": payload.get("block_number"),
        "burn_uid": payload.get("burn_uid"),
        "weights": clean,
        "breakdown": payload.get("breakdown", []),
    }


def run_once(
    *,
    api_url: str,
    network: str,
    netuid: int,
    wallet_name: str,
    wallet_hotkey: str,
    dry_run: bool = False,
    fetch_fn: Callable[[str], dict[str, Any]] | None = None,
    submit_fn: Callable[..., tuple[bool, str]] | None = None,
) -> dict[str, Any]:
    """Fetch the owner's weight vector and set it unchanged on-chain (or dry-run)."""
    if fetch_fn is not None:
        fetched = fetch_fn(api_url)
    else:
        fetched = fetch_owner_weights(api_url, allow_loopback_http=dry_run)
    clean = validate_weight_vector(fetched["weights"])
    result: dict[str, Any] = {
        "weight_set_id": fetched.get("weight_set_id"),
        "owner_block_number": fetched.get("block_number"),
        "burn_uid": fetched.get("burn_uid"),
        "weights": {str(u): w for u, w in clean.items()},
        "dry_run": dry_run,
        "set_on_chain": False,
        "message": None,
    }
    if dry_run:
        return result
    if not wallet_name or not wallet_hotkey:
        raise RuntimeError(
            "RADIANT_VALIDATOR_WALLET / --wallet-name and RADIANT_VALIDATOR_HOTKEY / --wallet-hotkey "
            "must be set (or pass --dry-run)"
        )
    ok, msg = (submit_fn or submit_weights_on_chain)(
        network=network,
        netuid=netuid,
        wallet_name=wallet_name,
        wallet_hotkey=wallet_hotkey,
        weights=clean,
    )
    result["set_on_chain"] = bool(ok)
    result["message"] = msg
    return result


def main(argv: list[str] | None = None) -> int:
    s = config.settings()
    p = argparse.ArgumentParser(prog="python -m scripts.auditor")
    p.add_argument("--api-url", default=os.environ.get("RADIANT_API_URL", ""), help="owner validator API base URL")
    p.add_argument("--network", default=s.network)
    p.add_argument("--netuid", type=int, default=s.netuid)
    p.add_argument("--wallet-name", default=s.validator_wallet_name)
    p.add_argument("--wallet-hotkey", default=s.validator_wallet_hotkey)
    p.add_argument("--interval-blocks", type=int, default=s.weights_interval_blocks)
    p.add_argument("--poll-s", type=float, default=s.poll_interval_s)
    p.add_argument("--once", action="store_true", help="fetch and set weights once, then exit")
    p.add_argument("--dry-run", action="store_true", help="fetch and validate weights without submitting on-chain")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    if not args.api_url:
        print("auditor: --api-url or RADIANT_API_URL is required", file=sys.stderr)
        return 2
    try:
        _validate_api_url(args.api_url, allow_loopback_http=args.dry_run)
    except ValueError as exc:
        print(f"auditor: {exc}", file=sys.stderr)
        return 2

    last_block: int | None = None
    while True:
        try:
            current_block: int | None = None
            if not args.once:
                import bittensor as bt

                subtensor = bt.Subtensor(network=args.network)
                try:
                    current_block = int(subtensor.block)
                finally:
                    if hasattr(subtensor, "close"):
                        try:
                            subtensor.close()
                        except Exception:
                            pass
                if last_block is not None and (current_block - last_block) < args.interval_blocks:
                    time.sleep(args.poll_s)
                    continue

            res = run_once(
                api_url=args.api_url,
                network=args.network,
                netuid=args.netuid,
                wallet_name=args.wallet_name,
                wallet_hotkey=args.wallet_hotkey,
                dry_run=args.dry_run,
            )
            if not args.dry_run and not res["set_on_chain"]:
                raise RuntimeError(f"on-chain set_weights rejected: {res.get('message') or 'unknown error'}")
            if current_block is not None:
                last_block = current_block
            logger.info(
                "auditor weight_set=%s owner_block=%s set_on_chain=%s weights=%s",
                res["weight_set_id"],
                res["owner_block_number"],
                res["set_on_chain"],
                res["weights"],
            )
            if args.once:
                print(json.dumps(res, indent=2))
                return 0
        except Exception as exc:
            logger.exception("auditor cycle failed: %s", exc)
            if args.once:
                print(f"auditor: FAILED: {exc}", file=sys.stderr)
                return 1
        time.sleep(args.poll_s)


if __name__ == "__main__":
    sys.exit(main())
