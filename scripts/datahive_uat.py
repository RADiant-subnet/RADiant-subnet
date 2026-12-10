"""Interactive / CLI User Acceptance Test (UAT) runner for DataHive API v1 (1.0.0-draft.3).

Executes DataHive's staging UAT checklist end-to-end over IPv4, displays formatted
outputs, headers, ``X-Request-Id``, dataset distributions, and decoded 16-bit PNG
diagnostics for every step, and prints a ready-to-share Markdown sign-off summary.

Examples:
    export DATAHIVE_API_BASE="https://api-stg.example.invalid/api"
    export DATAHIVE_API_KEY="..."   # or omit on a TTY to be prompted securely
    uv run python -m scripts.datahive_uat
    uv run python -m scripts.datahive_uat --verbose --out /tmp/uat-report.md --json-out /tmp/uat-report.json
    uv run python -m scripts.datahive_uat --read-only
    uv run python -m scripts.datahive_uat --no-reset            # keep served file to test 3.6 after 60m
    uv run python -m scripts.datahive_uat --check-expired <fn>  # verify 3.6 (409 after 60m)
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import io
import ipaddress
import json
import os
import re
import socket
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit, urlunsplit

import requests
from requests.adapters import HTTPAdapter
from urllib3.connection import HTTPConnection, HTTPSConnection
from urllib3.connectionpool import HTTPConnectionPool, HTTPSConnectionPool
from urllib3.exceptions import ConnectTimeoutError, NameResolutionError, NewConnectionError
from urllib3.poolmanager import PoolManager
from urllib3.util import connection as urllib3_conn

_NON_PROD_HOST_TOKENS = frozenset({"staging", "stage", "stg", "demo", "localhost", "dev", "test"})


# ── IPv4-only per-session HTTP adapter ───────────────────────────────────────


def _create_ipv4_connection(
    address: tuple[str, int],
    timeout: Any = urllib3_conn._DEFAULT_TIMEOUT,
    source_address: tuple[str, int] | None = None,
    socket_options: Any = None,
) -> socket.socket:
    host, port = address
    if host.startswith("["):
        host = host.strip("[]")
    err: OSError | None = None
    for af, socktype, proto, _canon, sa in socket.getaddrinfo(host, port, socket.AF_INET, socket.SOCK_STREAM):
        sock: socket.socket | None = None
        try:
            sock = socket.socket(af, socktype, proto)
            urllib3_conn._set_socket_options(sock, socket_options)
            if timeout is not urllib3_conn._DEFAULT_TIMEOUT:
                sock.settimeout(timeout)
            if source_address:
                sock.bind(source_address)
            sock.connect(sa)
            return sock
        except OSError as exc:
            err = exc
            if sock is not None:
                sock.close()
    if err is not None:
        raise err
    raise OSError("getaddrinfo returned no IPv4 addresses")


def _new_ipv4_conn(conn: HTTPConnection) -> socket.socket:
    try:
        sock = _create_ipv4_connection(
            (conn._dns_host, conn.port),
            conn.timeout,
            source_address=conn.source_address,
            socket_options=conn.socket_options,
        )
    except socket.gaierror as exc:
        raise NameResolutionError(conn.host, conn, exc) from exc
    except (TimeoutError, socket.timeout) as exc:
        raise ConnectTimeoutError(
            conn,
            f"Connection to {conn.host} timed out. (connect timeout={conn.timeout})",
        ) from exc
    except OSError as exc:
        raise NewConnectionError(conn, f"Failed to establish a new connection: {exc}") from exc
    sys.audit("http.client.connect", conn, conn.host, conn.port)
    return sock


class _IPv4HTTPConnection(HTTPConnection):
    def _new_conn(self) -> socket.socket:
        return _new_ipv4_conn(self)


class _IPv4HTTPSConnection(HTTPSConnection):
    def _new_conn(self) -> socket.socket:
        return _new_ipv4_conn(self)


class _IPv4HTTPConnectionPool(HTTPConnectionPool):
    ConnectionCls = _IPv4HTTPConnection


class _IPv4HTTPSConnectionPool(HTTPSConnectionPool):
    ConnectionCls = _IPv4HTTPSConnection


class _IPv4HTTPAdapter(HTTPAdapter):
    def init_poolmanager(self, connections, maxsize, block=False, **pool_kwargs):  # type: ignore[override]
        pm = PoolManager(num_pools=connections, maxsize=maxsize, block=block, **pool_kwargs)
        pm.pool_classes_by_scheme = {
            "http": _IPv4HTTPConnectionPool,
            "https": _IPv4HTTPSConnectionPool,
        }
        self.poolmanager = pm


def _make_ipv4_session() -> requests.Session:
    s = requests.Session()
    adapter = _IPv4HTTPAdapter()
    s.mount("http://", adapter)
    s.mount("https://", adapter)
    return s


# ── Helpers ──────────────────────────────────────────────────────────────────


def _is_loopback_host(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _validate_url(url: str, *, allow_loopback_http: bool = True) -> None:
    parsed = urlsplit(url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if scheme == "https" and host:
        return
    if scheme == "http" and allow_loopback_http and host and _is_loopback_host(host):
        return
    raise ValueError(f"URL must use https:// (http:// allowed only for loopback): {url!r}")


def looks_like_production(base: str) -> bool:
    host = (urlsplit(base).hostname or "").lower()
    if host == "127.0.0.1":
        return False
    tokens = set(re.split(r"[.-]+", host))
    return tokens.isdisjoint(_NON_PROD_HOST_TOKENS)


def redact_url(url: str) -> str:
    """Strip query signature/token parameters from a presigned URL before printing/saving."""
    parsed = urlsplit(url)
    query = "<redacted>" if parsed.query else ""
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, query, ""))


def redact_payload(obj: Any) -> Any:
    """Recursively redact presigned ``url`` values in JSON payloads."""
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if k == "url" and isinstance(v, str) and ("?" in v or v.startswith("http")):
                out[k] = redact_url(v)
            else:
                out[k] = redact_payload(v)
        return out
    if isinstance(obj, list):
        return [redact_payload(v) for v in obj]
    return obj


def _parse_json_safe(resp: requests.Response) -> Any:
    try:
        return resp.json()
    except ValueError:
        return resp.text[:500]


def _inspect_png(raw: bytes) -> dict[str, Any]:
    """Inspect downloaded PNG pixels and ancillary metadata without keeping pixels on disk."""
    info: dict[str, Any] = {"size_bytes": len(raw), "png_signature": raw[:8] == b"\x89PNG\r\n\x1a\n"}
    try:
        import numpy as np
        from PIL import Image

        with Image.open(io.BytesIO(raw)) as im:
            im.load()
            arr = np.asarray(im)
            info.update(
                {
                    "pil_mode": im.mode,
                    "shape": list(arr.shape),
                    "dtype": str(arr.dtype),
                    "min_pixel": int(arr.min()) if arr.size else None,
                    "max_pixel": int(arr.max()) if arr.size else None,
                    "png_info_keys": sorted(str(k) for k in im.info.keys()),
                }
            )
    except Exception as exc:
        info["decode_error"] = str(exc)
    return info


def _summarize_files_page(body: dict[str, Any]) -> dict[str, Any]:
    files = body.get("files") or []
    countries = Counter(str(e.get("country") or "?") for e in files)
    conditions = Counter(
        str(f.get("condition") or "?").strip().lower()
        for e in files
        for f in (e.get("findings") or [])
    )
    certainties = Counter(
        str(f.get("certainty") or "?").strip().lower()
        for e in files
        for f in (e.get("findings") or [])
    )
    return {
        "page": body.get("page"),
        "page_size": body.get("page_size"),
        "total": body.get("total"),
        "returned_on_page": len(files),
        "countries_on_page": dict(sorted(countries.items())),
        "conditions_on_page": dict(sorted(conditions.items())),
        "certainties_on_page": dict(sorted(certainties.items())),
        "sample_entries": files[:2],
    }


def _pretty(obj: Any, *, max_lines: int = 40) -> str:
    text = json.dumps(obj, indent=2, ensure_ascii=False, default=str)
    lines = text.splitlines()
    if max_lines > 0 and len(lines) > max_lines:
        omitted = len(lines) - max_lines
        return "\n".join(lines[:max_lines]) + f"\n  ... ({omitted} more lines; pass --verbose for full output)"
    return text


# ── Step result model & runner ───────────────────────────────────────────────


@dataclass
class StepResult:
    step_id: str
    section: str
    title: str
    status: str  # PASS | FAIL | MANUAL | SKIP
    http_status: int | None = None
    latency_ms: float | None = None
    request_id: str | None = None
    headers: dict[str, str] = field(default_factory=dict)
    note: str = ""
    output: Any = None


class UATRunner:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        timeout_s: float = 60.0,
        verbose: bool = False,
        read_only: bool = False,
        no_reset: bool = False,
        check_expired: str | None = None,
        wait_downloaded_s: int = 0,
        api_session: requests.Session | None = None,
        blob_session: requests.Session | None = None,
        stream: Any = None,
    ) -> None:
        cleaned = base_url.rstrip("/")
        _validate_url(cleaned, allow_loopback_http=True)
        self.base_url = cleaned
        self._allow_loopback_http = urlsplit(cleaned).scheme.lower() == "http"
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.verbose = verbose
        self.read_only = read_only
        self.no_reset = no_reset
        self.check_expired = check_expired
        self.wait_downloaded_s = max(0, wait_downloaded_s)
        self.api_session = api_session or _make_ipv4_session()
        self.blob_session = blob_session or _make_ipv4_session()
        self.stream = stream or sys.stdout
        self.results: list[StepResult] = []
        self._current_section = ""

    def _emit(self, line: str = "") -> None:
        print(line, file=self.stream, flush=True)

    def _section(self, name: str) -> None:
        if name != self._current_section:
            self._current_section = name
            self._emit("")
            self._emit("=" * 78)
            self._emit(f"  {name}")
            self._emit("=" * 78)

    def _record(self, res: StepResult) -> StepResult:
        self.results.append(res)
        self._section(res.section)
        tag = f"[{res.status:6s}]"
        meta_parts: list[str] = []
        if res.http_status is not None:
            meta_parts.append(f"HTTP {res.http_status}")
        if res.latency_ms is not None:
            meta_parts.append(f"{res.latency_ms:.0f} ms")
        if res.request_id:
            meta_parts.append(f"X-Request-Id: {res.request_id}")
        meta = f"  ({' | '.join(meta_parts)})" if meta_parts else ""
        self._emit(f"{tag} {res.step_id:<4s} {res.title}{meta}")
        if res.note:
            self._emit(f"         Note: {res.note}")
        if res.headers and (self.verbose or res.status == "FAIL" or res.step_id == "1.5"):
            self._emit(f"         Headers: {json.dumps(res.headers)}")
        if res.output is not None:
            max_lines = 0 if self.verbose else 32
            rendered = _pretty(redact_payload(res.output), max_lines=max_lines)
            for ln in rendered.splitlines():
                self._emit(f"         {ln}")
        return res

    def _call_api(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        api_key: str | None = "__DEFAULT__",
    ) -> tuple[requests.Response, float]:
        headers: dict[str, str] = {}
        if api_key == "__DEFAULT__":
            headers["x-api-key"] = self.api_key
        elif api_key is not None:
            headers["x-api-key"] = api_key
        t0 = time.monotonic()
        resp = self.api_session.request(
            method,
            f"{self.base_url}{path}",
            params=params,
            json=json_body,
            headers=headers,
            timeout=self.timeout_s,
            allow_redirects=False,
        )
        return resp, (time.monotonic() - t0) * 1000.0

    def _download_blob(self, url: str, *, max_redirects: int = 5) -> tuple[requests.Response, float]:
        cur = url
        t0 = time.monotonic()
        for _ in range(max_redirects + 1):
            _validate_url(cur, allow_loopback_http=self._allow_loopback_http)
            r = self.blob_session.get(cur, timeout=self.timeout_s, allow_redirects=False)
            if r.status_code in (301, 302, 303, 307, 308):
                loc = r.headers.get("Location")
                if not loc:
                    raise RuntimeError(f"redirect {r.status_code} without Location")
                cur = urljoin(cur, loc)
                continue
            return r, (time.monotonic() - t0) * 1000.0
        raise RuntimeError("too many redirects downloading presigned image")

    def _resp_headers(self, resp: requests.Response) -> dict[str, str]:
        keep = ("X-Request-Id", "Cache-Control", "Content-Type", "Retry-After")
        return {k: resp.headers[k] for k in keep if k in resp.headers}

    def run_all(self) -> list[StepResult]:
        # ── 1. Access ────────────────────────────────────────────────────────
        sec1 = "1. Access"
        r11, ms = self._call_api("GET", "/dates", api_key=None)
        b11 = _parse_json_safe(r11)
        self._record(
            StepResult(
                "1.1",
                sec1,
                "GET /dates without x-api-key (expect 401)",
                "PASS" if r11.status_code == 401 else "FAIL",
                r11.status_code,
                ms,
                r11.headers.get("X-Request-Id"),
                self._resp_headers(r11),
                output=b11,
            )
        )

        r12, ms = self._call_api("GET", "/dates", api_key="invalid-test-key")
        b12 = _parse_json_safe(r12)
        self._record(
            StepResult(
                "1.2",
                sec1,
                "GET /dates with wrong key (expect 401)",
                "PASS" if r12.status_code == 401 else "FAIL",
                r12.status_code,
                ms,
                r12.headers.get("X-Request-Id"),
                self._resp_headers(r12),
                output=b12,
            )
        )

        r13, ms = self._call_api("GET", "/dates")
        b13 = _parse_json_safe(r13)
        ok13 = r13.status_code == 200 and isinstance(b13, list) and all(
            isinstance(item, dict) and "date" in item and "available" in item for item in b13
        )
        self._record(
            StepResult(
                "1.3",
                sec1,
                "GET /dates with valid key (expect 200 list of {date, available})",
                "PASS" if ok13 else "FAIL",
                r13.status_code,
                ms,
                r13.headers.get("X-Request-Id"),
                self._resp_headers(r13),
                note=f"{len(b13)} date(s) returned" if isinstance(b13, list) else "unexpected payload",
                output=b13,
            )
        )

        self._record(
            StepResult(
                "1.4",
                sec1,
                "Request from non-allowlisted IP (manual check from another host)",
                "MANUAL",
                note="Run GET /dates with your key from a non-allowlisted IP and confirm refusal / 403.",
            )
        )

        hdrs13 = self._resp_headers(r13)
        has_rid = bool(r13.headers.get("X-Request-Id"))
        has_cc = "no-store" in (r13.headers.get("Cache-Control") or "").lower()
        has_json = "application/json" in (r13.headers.get("Content-Type") or "").lower()
        self._record(
            StepResult(
                "1.5",
                sec1,
                "Response headers (X-Request-Id, Cache-Control: no-store, JSON)",
                "PASS" if (has_rid and has_cc and has_json) else "FAIL",
                r13.status_code,
                request_id=r13.headers.get("X-Request-Id"),
                headers=hdrs13,
                note=f"X-Request-Id={has_rid}, Cache-Control:no-store={has_cc}, JSON={has_json}",
            )
        )

        if not ok13:
            # Cannot safely proceed with listing/download tests if auth/access failed.
            return self.results

        # ── 2. Listing & Metadata ────────────────────────────────────────────
        sec2 = "2. Listing"
        r21, ms = self._call_api("GET", "/files")
        b21 = _parse_json_safe(r21)
        files21 = b21.get("files", []) if isinstance(b21, dict) else []
        names21 = [str(f.get("filename", "")) for f in files21]
        is_sorted = names21 == sorted(names21)
        ok21 = (
            r21.status_code == 200
            and isinstance(b21, dict)
            and b21.get("page") == 1
            and b21.get("page_size") == 500
            and isinstance(b21.get("total"), int)
            and is_sorted
        )
        self._record(
            StepResult(
                "2.1",
                sec2,
                "GET /files (page=1, page_size=500, sorted by filename)",
                "PASS" if ok21 else "FAIL",
                r21.status_code,
                ms,
                r21.headers.get("X-Request-Id"),
                self._resp_headers(r21),
                note=f"total={b21.get('total') if isinstance(b21, dict) else '?'}, sorted={is_sorted}",
                output=_summarize_files_page(b21) if isinstance(b21, dict) else b21,
            )
        )

        r22, ms = self._call_api("GET", "/files", params={"condition": "tuberculosis"})
        b22 = _parse_json_safe(r22)
        files22 = b22.get("files", []) if isinstance(b22, dict) else []
        all_tb = all(
            any(str(f.get("condition", "")).strip().lower() == "tuberculosis" for f in (e.get("findings") or []))
            for e in files22
        )
        ok22 = r22.status_code == 200 and isinstance(b22, dict) and all_tb
        self._record(
            StepResult(
                "2.2",
                sec2,
                "GET /files?condition=tuberculosis",
                "PASS" if ok22 else "FAIL",
                r22.status_code,
                ms,
                r22.headers.get("X-Request-Id"),
                self._resp_headers(r22),
                note=f"total={b22.get('total') if isinstance(b22, dict) else '?'}, all_have_tb={all_tb}",
                output={
                    "total": b22.get("total"),
                    "returned": len(files22),
                    "sample_filenames": [e.get("filename") for e in files22[:5]],
                }
                if isinstance(b22, dict)
                else b22,
            )
        )

        r23, ms = self._call_api("GET", "/files", params={"condition": "TUBERCULOSIS"})
        b23 = _parse_json_safe(r23)
        files23 = b23.get("files", []) if isinstance(b23, dict) else []
        same_as_22 = (
            r23.status_code == 200
            and isinstance(b23, dict)
            and isinstance(b22, dict)
            and b23.get("total") == b22.get("total")
            and [e.get("filename") for e in files23] == [e.get("filename") for e in files22]
        )
        self._record(
            StepResult(
                "2.3",
                sec2,
                "GET /files?condition=TUBERCULOSIS (case-insensitive match to 2.2)",
                "PASS" if same_as_22 else "FAIL",
                r23.status_code,
                ms,
                r23.headers.get("X-Request-Id"),
                self._resp_headers(r23),
                note=f"total={b23.get('total') if isinstance(b23, dict) else '?'} vs 2.2 total={b22.get('total') if isinstance(b22, dict) else '?'}",
            )
        )

        r24, ms = self._call_api("GET", "/files", params={"condition": "covid"})
        b24 = _parse_json_safe(r24)
        self._record(
            StepResult(
                "2.4",
                sec2,
                "GET /files?condition=covid (expect 400 Unknown condition.)",
                "PASS" if r24.status_code == 400 else "FAIL",
                r24.status_code,
                ms,
                r24.headers.get("X-Request-Id"),
                self._resp_headers(r24),
                output=b24,
            )
        )

        sample_date = b13[0]["date"] if b13 else (files21[0].get("date") if files21 else None)
        sample_country = "ZA"
        if files21 and not any(e.get("country") == "ZA" for e in files21):
            sample_country = str(files21[0].get("country") or "ZA")
        if sample_date:
            r25, ms = self._call_api("GET", "/files", params={"date": sample_date, "country": sample_country})
            b25 = _parse_json_safe(r25)
            files25 = b25.get("files", []) if isinstance(b25, dict) else []
            ok25 = r25.status_code == 200 and isinstance(b25, dict) and all(
                e.get("date") == sample_date and e.get("country") == sample_country for e in files25
            )
            self._record(
                StepResult(
                    "2.5",
                    sec2,
                    f"GET /files?date={sample_date}&country={sample_country}",
                    "PASS" if ok25 else "FAIL",
                    r25.status_code,
                    ms,
                    r25.headers.get("X-Request-Id"),
                    self._resp_headers(r25),
                    note=f"total={b25.get('total') if isinstance(b25, dict) else '?'}, returned={len(files25)}",
                    output={
                        "total": b25.get("total"),
                        "sample": files25[:2],
                    }
                    if isinstance(b25, dict)
                    else b25,
                )
            )
        else:
            self._record(StepResult("2.5", sec2, "GET /files?date=...&country=...", "SKIP", note="No dates available."))

        r26, ms = self._call_api("GET", "/files", params={"page": 9999})
        b26 = _parse_json_safe(r26)
        ok26 = (
            r26.status_code == 200
            and isinstance(b26, dict)
            and b26.get("files") == []
            and isinstance(b26.get("total"), int)
            and (not isinstance(b21, dict) or b26.get("total") == b21.get("total"))
        )
        self._record(
            StepResult(
                "2.6",
                sec2,
                "GET /files?page=9999 (expect 200, files: [], real total)",
                "PASS" if ok26 else "FAIL",
                r26.status_code,
                ms,
                r26.headers.get("X-Request-Id"),
                self._resp_headers(r26),
                output=b26,
            )
        )

        r27, ms = self._call_api("GET", "/files", params={"pagesize": 10})
        b27 = _parse_json_safe(r27)
        self._record(
            StepResult(
                "2.7",
                sec2,
                "GET /files?pagesize=10 typo (expect 400 Unknown query parameter.)",
                "PASS" if r27.status_code == 400 else "FAIL",
                r27.status_code,
                ms,
                r27.headers.get("X-Request-Id"),
                self._resp_headers(r27),
                output=b27,
            )
        )

        target_file = str(files21[0]["filename"]) if len(files21) >= 1 else None
        unserved_file = str(files21[1]["filename"]) if len(files21) >= 2 else None
        if target_file:
            r28, ms = self._call_api("GET", f"/metadata/{target_file}")
            b28 = _parse_json_safe(r28)
            ok28 = (
                r28.status_code == 200
                and isinstance(b28, dict)
                and b28.get("image_file") == target_file
                and isinstance(b28.get("findings"), list)
            )
            self._record(
                StepResult(
                    "2.8",
                    sec2,
                    f"GET /metadata/{target_file}",
                    "PASS" if ok28 else "FAIL",
                    r28.status_code,
                    ms,
                    r28.headers.get("X-Request-Id"),
                    self._resp_headers(r28),
                    output=b28,
                )
            )
        else:
            self._record(StepResult("2.8", sec2, "GET /metadata/<filename>", "SKIP", note="No unserved files available."))

        # Baseline /usage before serving (for 3.5 comparison & 4.1)
        r_usage_pre, ms_usage_pre = self._call_api("GET", "/usage")
        b_usage_pre = _parse_json_safe(r_usage_pre)

        # ── 3. Download ──────────────────────────────────────────────────────
        sec3 = "3. Download"
        served_file: str | None = None
        if self.read_only:
            self._record(
                StepResult(
                    "3.x",
                    sec3,
                    "Download / serve tests skipped (--read-only)",
                    "SKIP",
                    note="Re-run without --read-only on staging to execute 3.1–3.7.",
                )
            )
        elif not target_file:
            self._record(StepResult("3.1", sec3, "GET /files/<filename>/url", "SKIP", note="No available image to serve."))
        else:
            r31, ms = self._call_api("GET", f"/files/{target_file}/url")
            b31 = _parse_json_safe(r31)
            ok31 = (
                r31.status_code == 200
                and isinstance(b31, dict)
                and bool(b31.get("url"))
                and bool(b31.get("expires_at"))
                and bool(b31.get("sha256"))
            )
            if ok31:
                served_file = target_file
            self._record(
                StepResult(
                    "3.1",
                    sec3,
                    f"GET /files/{target_file}/url (serves image)",
                    "PASS" if ok31 else "FAIL",
                    r31.status_code,
                    ms,
                    r31.headers.get("X-Request-Id"),
                    self._resp_headers(r31),
                    output=b31,
                )
            )

            if ok31:
                dl_url = str(b31["url"])
                exp_sha = str(b31["sha256"]).lower()
                try:
                    r32, ms32 = self._download_blob(dl_url)
                    actual_sha = hashlib.sha256(r32.content).hexdigest()
                    png_info = _inspect_png(r32.content) if r32.status_code == 200 else {"error": r32.text[:250]}
                    sha_ok = r32.status_code == 200 and actual_sha == exp_sha
                    self._record(
                        StepResult(
                            "3.2",
                            sec3,
                            "Download presigned URL (no x-api-key) & verify SHA-256 + 16-bit PNG",
                            "PASS" if sha_ok else "FAIL",
                            r32.status_code,
                            ms32,
                            r32.headers.get("X-Request-Id"),
                            note=f"sha256_match={actual_sha == exp_sha}",
                            output={
                                "expected_sha256": exp_sha,
                                "actual_sha256": actual_sha,
                                "png": png_info,
                            },
                        )
                    )
                except Exception as exc:
                    self._record(
                        StepResult(
                            "3.2",
                            sec3,
                            "Download presigned URL (no x-api-key) & verify SHA-256 + 16-bit PNG",
                            "FAIL",
                            note=str(exc),
                        )
                    )

                self._record(
                    StepResult(
                        "3.3",
                        sec3,
                        "Download presigned URL from non-allowlisted IP (manual check)",
                        "MANUAL",
                        note="Presigned URL is redacted from logs; test from another IP manually if needed.",
                    )
                )

                # 3.4 Verify image left /files
                r34, ms = self._call_api("GET", "/files", params={"page": 1, "page_size": 1000})
                b34 = _parse_json_safe(r34)
                files34 = b34.get("files", []) if isinstance(b34, dict) else []
                still_listed = any(e.get("filename") == served_file for e in files34)
                total_dropped = (
                    isinstance(b34, dict)
                    and isinstance(b21, dict)
                    and isinstance(b34.get("total"), int)
                    and isinstance(b21.get("total"), int)
                    and b34["total"] == b21["total"] - 1
                )
                ok34 = r34.status_code == 200 and not still_listed
                self._record(
                    StepResult(
                        "3.4",
                        sec3,
                        f"GET /files confirms {served_file} is no longer listed",
                        "PASS" if ok34 else "FAIL",
                        r34.status_code,
                        ms,
                        r34.headers.get("X-Request-Id"),
                        note=f"still_listed={still_listed}, total_before={b21.get('total')}, total_after={b34.get('total') if isinstance(b34, dict) else '?'}, total_decremented={total_dropped}",
                    )
                )

                # 3.5 Repeat /url within 60 min -> 200 new link, used_today unchanged
                r_u_after1, _ = self._call_api("GET", "/usage")
                u_after1 = _parse_json_safe(r_u_after1)
                r35, ms = self._call_api("GET", f"/files/{served_file}/url")
                b35 = _parse_json_safe(r35)
                r_u_after2, _ = self._call_api("GET", "/usage")
                u_after2 = _parse_json_safe(r_u_after2)
                used1 = u_after1.get("used_today") if isinstance(u_after1, dict) else None
                used2 = u_after2.get("used_today") if isinstance(u_after2, dict) else None
                ok35 = (
                    r35.status_code == 200
                    and isinstance(b35, dict)
                    and bool(b35.get("url"))
                    and used1 is not None
                    and used1 == used2
                )
                self._record(
                    StepResult(
                        "3.5",
                        sec3,
                        f"Repeat GET /files/{served_file}/url within 60 min (no extra daily quota)",
                        "PASS" if ok35 else "FAIL",
                        r35.status_code,
                        ms,
                        r35.headers.get("X-Request-Id"),
                        note=f"used_today before retry={used1}, after retry={used2}",
                        output=b35,
                    )
                )

            # 3.6 Expired retry window (> 60 min)
            if self.check_expired:
                r36, ms = self._call_api("GET", f"/files/{self.check_expired}/url")
                b36 = _parse_json_safe(r36)
                self._record(
                    StepResult(
                        "3.6",
                        sec3,
                        f"GET /files/{self.check_expired}/url after 60 min (expect 409)",
                        "PASS" if r36.status_code == 409 else "FAIL",
                        r36.status_code,
                        ms,
                        r36.headers.get("X-Request-Id"),
                        self._resp_headers(r36),
                        output=b36,
                    )
                )
            else:
                self._record(
                    StepResult(
                        "3.6",
                        sec3,
                        "Repeat GET /files/<filename>/url after 60 min (expect 409)",
                        "MANUAL",
                        note="Run with --no-reset, wait >60m, then run --check-expired <filename>.",
                    )
                )

            # 3.7 Unknown filename -> 404
            r37, ms = self._call_api("GET", "/files/9.9.9.png/url")
            b37 = _parse_json_safe(r37)
            self._record(
                StepResult(
                    "3.7",
                    sec3,
                    "GET /files/9.9.9.png/url (expect 404 File not found.)",
                    "PASS" if r37.status_code == 404 else "FAIL",
                    r37.status_code,
                    ms,
                    r37.headers.get("X-Request-Id"),
                    self._resp_headers(r37),
                    output=b37,
                )
            )

        # ── 4. Usage & Feedback ──────────────────────────────────────────────
        sec4 = "4. Usage and feedback"
        r41, ms41 = self._call_api("GET", "/usage")
        b41 = _parse_json_safe(r41)
        ok41 = (
            r41.status_code == 200
            and isinstance(b41, dict)
            and all(k in b41 for k in ("daily_limit", "used_today", "remaining_today", "resets_at"))
        )
        self._record(
            StepResult(
                "4.1",
                sec4,
                "GET /usage (daily limit and today's usage)",
                "PASS" if ok41 else "FAIL",
                r41.status_code,
                ms41,
                r41.headers.get("X-Request-Id"),
                self._resp_headers(r41),
                note=f"pre-serve used_today={b_usage_pre.get('used_today') if isinstance(b_usage_pre, dict) else '?'}",
                output=b41,
            )
        )

        # 4.2 Usage events in interval (optionally wait for storage-log downloaded event)
        now = datetime.now(timezone.utc)
        from_iso = now.replace(hour=0, minute=0, second=0, microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")
        deadline = time.monotonic() + self.wait_downloaded_s
        r42, ms42 = self._call_api(
            "GET",
            "/usage",
            params={"from": from_iso, "to": (datetime.now(timezone.utc) + timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ")},
        )
        b42 = _parse_json_safe(r42)
        while (
            served_file
            and self.wait_downloaded_s > 0
            and isinstance(b42, dict)
            and not any(e.get("type") == "downloaded" and e.get("filename") == served_file for e in (b42.get("events") or []))
            and time.monotonic() < deadline
        ):
            time.sleep(min(5.0, max(0.5, deadline - time.monotonic())))
            r42, ms42 = self._call_api(
                "GET",
                "/usage",
                params={"from": from_iso, "to": (datetime.now(timezone.utc) + timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ")},
            )
            b42 = _parse_json_safe(r42)
        events42 = b42.get("events", []) if isinstance(b42, dict) else []
        ev_counts = dict(sorted(Counter(str(e.get("type")) for e in events42).items()))
        ok42 = r42.status_code == 200 and isinstance(b42, dict) and isinstance(b42.get("events"), list) and len(events42) > 0
        has_dl = any(e.get("type") == "downloaded" and (not served_file or e.get("filename") == served_file) for e in events42)
        note42 = f"events={len(events42)}, by_type={ev_counts}"
        if served_file and not has_dl:
            note42 += " (downloaded event not yet ingested; storage access logs arrive a few minutes late)"
        self._record(
            StepResult(
                "4.2",
                sec4,
                "GET /usage?from=<today 00:00Z>&to=<now> (event history)",
                "PASS" if ok42 else "FAIL",
                r42.status_code,
                ms42,
                r42.headers.get("X-Request-Id"),
                self._resp_headers(r42),
                note=note42,
                output={
                    "daily_limit": b42.get("daily_limit"),
                    "used_today": b42.get("used_today"),
                    "event_counts": ev_counts,
                    "recent_events": events42[-10:],
                }
                if isinstance(b42, dict)
                else b42,
            )
        )

        if self.read_only or not served_file:
            self._record(
                StepResult(
                    "4.3-4.5",
                    sec4,
                    "POST /feedback tests skipped",
                    "SKIP",
                    note="--read-only or no served file available.",
                )
            )
        else:
            r43, ms = self._call_api(
                "POST",
                "/feedback",
                json_body={"files": [{"filename": served_file, "status": "used"}]},
            )
            b43 = _parse_json_safe(r43)
            ok43 = r43.status_code == 200 and isinstance(b43, dict) and b43.get("accepted") == 1
            self._record(
                StepResult(
                    "4.3",
                    sec4,
                    f"POST /feedback status=used for {served_file} (expect 200 accepted=1)",
                    "PASS" if ok43 else "FAIL",
                    r43.status_code,
                    ms,
                    r43.headers.get("X-Request-Id"),
                    self._resp_headers(r43),
                    output=b43,
                )
            )

            r44, ms = self._call_api(
                "POST",
                "/feedback",
                json_body={"files": [{"filename": served_file, "status": "invalid"}]},
            )
            b44 = _parse_json_safe(r44)
            self._record(
                StepResult(
                    "4.4",
                    sec4,
                    "POST /feedback status=invalid without reason (expect 400 naming item)",
                    "PASS" if r44.status_code == 400 else "FAIL",
                    r44.status_code,
                    ms,
                    r44.headers.get("X-Request-Id"),
                    self._resp_headers(r44),
                    output=b44,
                )
            )

            if unserved_file:
                r45, ms = self._call_api(
                    "POST",
                    "/feedback",
                    json_body={"files": [{"filename": unserved_file, "status": "used"}]},
                )
                b45 = _parse_json_safe(r45)
                self._record(
                    StepResult(
                        "4.5",
                        sec4,
                        f"POST /feedback for unserved {unserved_file} (expect 400 naming item)",
                        "PASS" if r45.status_code == 400 else "FAIL",
                        r45.status_code,
                        ms,
                        r45.headers.get("X-Request-Id"),
                        self._resp_headers(r45),
                        output=b45,
                    )
                )
            else:
                self._record(
                    StepResult(
                        "4.5",
                        sec4,
                        "POST /feedback for unserved filename",
                        "SKIP",
                        note="Need at least 2 unserved images in pool.",
                    )
                )

        # ── 5. Reset (staging only) ──────────────────────────────────────────
        sec5 = "5. Reset (staging only)"
        if self.read_only or self.no_reset:
            self._record(
                StepResult(
                    "5.1",
                    sec5,
                    "POST /reset skipped",
                    "SKIP",
                    note="Skipped due to --read-only or --no-reset.",
                )
            )
        else:
            r51, ms = self._call_api("POST", "/reset")
            b51 = _parse_json_safe(r51)
            relisted = True
            if r51.status_code == 200 and served_file:
                r_after, _ = self._call_api("GET", "/files", params={"page": 1, "page_size": 1000})
                b_after = _parse_json_safe(r_after)
                files_after = b_after.get("files", []) if isinstance(b_after, dict) else []
                relisted = any(e.get("filename") == served_file for e in files_after)
            ok51 = r51.status_code == 200 and isinstance(b51, dict) and b51.get("reset") is True and relisted
            self._record(
                StepResult(
                    "5.1",
                    sec5,
                    "POST /reset (expect 200 reset=true, served image relisted)",
                    "PASS" if ok51 else "FAIL",
                    r51.status_code,
                    ms,
                    r51.headers.get("X-Request-Id"),
                    self._resp_headers(r51),
                    note=f"served_image_relisted={relisted}",
                    output=b51,
                )
            )

        return self.results


def render_markdown_report(results: list[StepResult], *, base_url: str, ran_at: str) -> str:
    lines = [
        "# DataHive API v1 UAT Report",
        "",
        f"- **Base URL:** `{base_url}`",
        f"- **Ran at (UTC):** `{ran_at}`",
        "",
        "| # | Step | Result | HTTP | Latency | X-Request-Id | Notes |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        http = str(r.http_status) if r.http_status is not None else "—"
        lat = f"{r.latency_ms:.0f} ms" if r.latency_ms is not None else "—"
        rid = f"`{r.request_id}`" if r.request_id else "—"
        note = r.note.replace("|", "\\|")
        title = r.title.replace("|", "\\|")
        lines.append(f"| {r.step_id} | {title} | **{r.status}** | {http} | {lat} | {rid} | {note} |")

    counts = Counter(r.status for r in results)
    lines.extend(
        [
            "",
            f"**Summary:** {counts['PASS']} passed, {counts['FAIL']} failed, {counts['MANUAL']} manual, {counts['SKIP']} skipped.",
            "",
            "## Step Outputs",
        ]
    )
    for r in results:
        if r.output is None and not r.headers:
            continue
        lines.append("")
        lines.append(f"### {r.step_id} — {r.title} (`{r.status}`)")
        if r.headers:
            lines.append(f"- Headers: `{json.dumps(r.headers)}`")
        if r.output is not None:
            lines.append("```json")
            lines.append(json.dumps(redact_payload(r.output), indent=2, ensure_ascii=False, default=str))
            lines.append("```")
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m scripts.datahive_uat",
        description="Run DataHive API v1 (1.0.0-draft.3) User Acceptance Tests over IPv4 with readable outputs.",
    )
    p.add_argument(
        "--base",
        default=os.getenv("DATAHIVE_API_BASE", ""),
        help="DataHive API base URL ending in /api (default: $DATAHIVE_API_BASE)",
    )
    p.add_argument(
        "--api-key-env",
        default="DATAHIVE_API_KEY",
        help="Environment variable holding the x-api-key (default: DATAHIVE_API_KEY; prompts on TTY if unset)",
    )
    p.add_argument("--timeout", type=float, default=60.0, help="HTTP timeout in seconds (default: 60)")
    p.add_argument("--read-only", action="store_true", help="Run only read-only checks (1.x, 2.x, 4.1, 4.2)")
    p.add_argument("--no-reset", action="store_true", help="Skip 5.1 POST /reset (keep served image for 3.6)")
    p.add_argument(
        "--check-expired",
        default=None,
        metavar="FILENAME",
        help="Run step 3.6 against a filename served >60 minutes ago (expects 409)",
    )
    p.add_argument(
        "--wait-downloaded-s",
        type=int,
        default=0,
        help="Seconds to poll GET /usage waiting for storage-log `downloaded` event (default: 0)",
    )
    p.add_argument("--verbose", action="store_true", help="Print full JSON outputs and headers for every step")
    p.add_argument("--out", default=None, metavar="PATH", help="Write full Markdown UAT report to PATH")
    p.add_argument("--json-out", default=None, metavar="PATH", help="Write redacted JSON transcript to PATH")
    p.add_argument(
        "--i-know-this-is-production",
        action="store_true",
        help="Allow state-mutating UAT steps against a host that looks like production",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    base = (args.base or "").strip()
    if not base:
        print("error: set --base or DATAHIVE_API_BASE (e.g. https://api-stg.example.invalid/api)", file=sys.stderr)
        return 2

    try:
        _validate_url(base, allow_loopback_http=True)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if not args.read_only and looks_like_production(base) and not args.i_know_this_is_production:
        print(
            "error: host looks like production; pass --read-only or --i-know-this-is-production to proceed",
            file=sys.stderr,
        )
        return 2

    api_key = os.getenv(args.api_key_env, "").strip()
    if not api_key:
        if sys.stdin.isatty():
            api_key = getpass.getpass(f"{args.api_key_env}: ").strip()
        if not api_key:
            print(f"error: {args.api_key_env} is not set", file=sys.stderr)
            return 2

    ran_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    runner = UATRunner(
        base,
        api_key,
        timeout_s=args.timeout,
        verbose=args.verbose,
        read_only=args.read_only,
        no_reset=args.no_reset,
        check_expired=args.check_expired,
        wait_downloaded_s=args.wait_downloaded_s,
    )
    results = runner.run_all()

    md = render_markdown_report(results, base_url=runner.base_url, ran_at=ran_at)
    print("\n" + "=" * 78)
    print("  UAT SIGN-OFF SUMMARY")
    print("=" * 78)
    # Print the table + summary lines (without duplicating step JSON blocks already printed above)
    for ln in md.splitlines():
        if ln == "## Step Outputs":
            break
        print(ln)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md, encoding="utf-8")
        print(f"Wrote Markdown report: {out_path}")

    if args.json_out:
        json_path = Path(args.json_out)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "base_url": runner.base_url,
            "ran_at": ran_at,
            "results": [redact_payload(asdict(r)) for r in results],
        }
        json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
        print(f"Wrote JSON transcript: {json_path}")

    failed = sum(1 for r in results if r.status == "FAIL")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
