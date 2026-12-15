"""DataHive API v1 client (docs/datahive-api-v1.openapi.yaml) with Demo API compatibility.

Supports two modes:
  - ``spec``: full DataHive API v1 (staging, production, or the local v1 stand-in).
  - ``demo``: older Demo API routes (GET /files, GET /metadata/{name}, GET /files/{name}),
              normalized into v1-shaped FileEntry dicts.

Never import or instantiate this module inside a Modal miner sandbox.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import socket
import ssl
import sys
import threading
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any
from urllib.parse import urljoin, urlsplit

import certifi
import requests
from requests.adapters import HTTPAdapter
from urllib3.connection import HTTPConnection, HTTPSConnection
from urllib3.connectionpool import HTTPConnectionPool, HTTPSConnectionPool
from urllib3.exceptions import ConnectTimeoutError, NameResolutionError, NewConnectionError
from urllib3.poolmanager import PoolManager
from urllib3.util import connection as urllib3_conn
from urllib3.util.url import parse_url as urllib3_parse_url


def _create_ipv4_connection(
    address: tuple[str, int],
    timeout: Any = urllib3_conn._DEFAULT_TIMEOUT,
    source_address: tuple[str, int] | None = None,
    socket_options: Any = None,
) -> socket.socket:
    """Connect using IPv4 (AF_INET) only; DataHive API & Blob SAS links reject IPv6."""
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


def _make_tls_context(min_version: ssl.TLSVersion = ssl.TLSVersion.TLSv1_2) -> ssl.SSLContext:
    """Create a hardened TLS context requiring >= TLS 1.2 with cert + hostname verification."""
    ctx = ssl.create_default_context(cafile=certifi.where())
    ctx.minimum_version = min_version
    ctx.verify_mode = ssl.CERT_REQUIRED
    ctx.check_hostname = True
    return ctx


class _HardenedHTTPAdapter(HTTPAdapter):
    """Per-session HTTPAdapter enforcing >= TLS 1.2, cert verification, and optional IPv4-only."""

    def __init__(
        self,
        *,
        ipv4_only: bool = True,
        min_tls_version: ssl.TLSVersion = ssl.TLSVersion.TLSv1_2,
        **kwargs: Any,
    ) -> None:
        self._ipv4_only = ipv4_only
        self._min_tls_version = min_tls_version
        super().__init__(**kwargs)

    def init_poolmanager(self, connections, maxsize, block=False, **pool_kwargs):  # type: ignore[override]
        pool_kwargs["ssl_context"] = _make_tls_context(self._min_tls_version)
        pm = PoolManager(num_pools=connections, maxsize=maxsize, block=block, **pool_kwargs)
        if self._ipv4_only:
            pm.pool_classes_by_scheme = {
                "http": _IPv4HTTPConnectionPool,
                "https": _IPv4HTTPSConnectionPool,
            }
        self.poolmanager = pm

    def cert_verify(self, conn, url, verify, cert):  # type: ignore[override]
        if url.lower().startswith("https") and verify is False:
            raise ValueError("refusing disabled TLS verification for DataHive HTTPS connection")
        super().cert_verify(conn, url, verify, cert)


class _IPv4HTTPAdapter(_HardenedHTTPAdapter):
    """Per-session HTTPAdapter forcing AF_INET and >= TLS 1.2 without mutating global urllib3 state."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(ipv4_only=True, **kwargs)


def _make_session(*, ipv4_only: bool) -> requests.Session:
    s = requests.Session()
    # Ignore HTTP_PROXY/HTTPS_PROXY/REQUESTS_CA_BUNDLE/.netrc env overrides so
    # DataHive requests always connect directly using bundled CA verification.
    s.trust_env = False
    adapter: HTTPAdapter = _IPv4HTTPAdapter() if ipv4_only else _HardenedHTTPAdapter(ipv4_only=False)
    s.mount("http://", adapter)
    s.mount("https://", adapter)
    return s


class _RequestPacer:
    """Thread-safe spacing pacer shared across cloned DataHiveClient worker instances."""

    def __init__(self, max_rpm: int) -> None:
        self.max_rpm = max_rpm
        self._interval_s = 60.0 / max_rpm
        self._lock = threading.Lock()
        self._next_slot = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            if now >= self._next_slot:
                self._next_slot = now + self._interval_s
                sleep_s = 0.0
            else:
                sleep_s = self._next_slot - now
                self._next_slot += self._interval_s
        if sleep_s > 0.0:
            time.sleep(sleep_s)


def _is_loopback_host(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _transport_host(url: str, *, label: str = "URL") -> str:
    """Resolve and cross-check the target host across stdlib, requests, and urllib3 parsers.

    Rejects backslashes, whitespace, control characters, and any parser disagreement
    (e.g. ``https://evil.example\\@good.example/``) so allowlist checks always match
    the exact host Requests/urllib3 will connect to. Never interpolates raw signed URLs
    into exception text so query credentials cannot leak into persisted failure logs.
    """
    if any(ch == "\\" or ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in url):
        raise ValueError(f"{label} contains forbidden characters")
    split_host = (urlsplit(url).hostname or "").lower().rstrip(".")
    prepared = requests.Request("GET", url).prepare().url or ""
    prep_split_host = (urlsplit(prepared).hostname or "").lower().rstrip(".")
    u3_host = (urllib3_parse_url(prepared).host or "").strip("[]").lower().rstrip(".")
    if not split_host or split_host != prep_split_host or split_host != u3_host:
        raise ValueError(f"{label} host is ambiguous")
    return u3_host


def _validate_url(url: str, *, label: str = "URL", allow_loopback_http: bool = True) -> None:
    parsed = urlsplit(url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if scheme == "https" and host:
        return
    if scheme == "http" and allow_loopback_http and host and _is_loopback_host(host):
        return
    redacted_url = url.split("?", 1)[0].split("#", 1)[0]
    raise ValueError(
        f"{label} must use https://"
        + (" (http:// is allowed only for loopback)" if allow_loopback_http else "")
        + f": {redacted_url!r}"
    )


def _normalize_allowed_hosts(hosts: Iterable[str] | str | None) -> tuple[str, ...]:
    if not hosts:
        return ()
    raw = hosts.split(",") if isinstance(hosts, str) else hosts
    out: list[str] = []
    for entry in raw:
        raw_item = entry.strip().lower()
        if not raw_item:
            continue
        item = raw_item.rstrip(".")
        if not item or item in ("*", ".") or "*" in item or "/" in item or ":" in item:
            raise ValueError(
                f"invalid allowed_blob_hosts entry {entry!r}; use exact host or leading-dot suffix "
                "(e.g. '.blob.core.windows.net')"
            )
        if item not in out:
            out.append(item)
    return tuple(out)


def _host_matches_allowlist(host: str, allowlist: tuple[str, ...]) -> bool:
    h = host.strip().lower().rstrip(".")
    if not h:
        return False
    for pattern in allowlist:
        if pattern.startswith("."):
            if h.endswith(pattern) and len(h) > len(pattern):
                return True
        elif h == pattern:
            return True
    return False


class DataHiveError(RuntimeError):
    def __init__(
        self,
        status: int,
        body: str,
        retry_after: str | None = None,
        request_id: str | None = None,
    ) -> None:
        self.status = status
        self.body = body
        self.retry_after = retry_after
        self.request_id = request_id
        rid = f" [X-Request-Id={request_id}]" if request_id else ""
        super().__init__(f"DataHive HTTP {status}{rid}: {body[:250]}")


class ChecksumMismatchError(RuntimeError):
    """Downloaded image bytes did not match the SHA-256 reported by DataHive."""


def _is_daily_limit_error(body: str) -> bool:
    """True when a 429 response indicates the UTC daily download quota is exhausted."""
    text = body or ""
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict) and isinstance(parsed.get("error"), str):
            text = parsed["error"]
    except ValueError:
        pass
    low = text.strip().lower()
    return "daily download limit" in low or "daily limit" in low


def _retry_delay(attempt: int, retry_after: str | None = None, *, max_delay: float = 65.0) -> float:
    if retry_after and retry_after.isascii() and retry_after.isdigit():
        delay = float(retry_after)
    else:
        delay = 0.5 * (2**attempt)
    return min(delay, max_delay)


@dataclass(frozen=True)
class DownloadedImage:
    filename: str
    data: bytes
    sha256: str
    expected_sha256: str | None
    link_s: float
    download_s: float
    attempts: int = 1


class DataHiveClient:
    """Thread-safe-capable HTTP client for DataHive API v1 (+ demo mode)."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        mode: str = "spec",
        timeout_s: float = 60.0,
        max_retries: int = 3,
        max_rpm: int = 0,
        ipv4_only: bool = True,
        allowed_blob_hosts: Iterable[str] | str | None = None,
        session: requests.Session | None = None,
        blob_session: requests.Session | None = None,
        _pacer: _RequestPacer | None = None,
    ) -> None:
        if not base_url:
            raise ValueError("DataHive base_url is required")
        if mode not in ("spec", "demo"):
            raise ValueError(f"mode must be 'spec' or 'demo', got {mode!r}")
        if max_rpm < 0:
            raise ValueError(f"max_rpm must be >= 0, got {max_rpm!r}")
        cleaned_base = base_url.rstrip("/")
        _validate_url(cleaned_base, label="DataHive base_url", allow_loopback_http=True)
        self.base_url = cleaned_base
        self._allow_loopback_http = urlsplit(cleaned_base).scheme.lower() == "http"
        self.api_key = api_key
        self.mode = mode
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.max_rpm = max_rpm
        self.ipv4_only = ipv4_only
        self.allowed_blob_hosts: tuple[str, ...] = _normalize_allowed_hosts(allowed_blob_hosts)
        self.last_list_pages = 0
        self.last_list_http_attempts = 0
        self.last_download_attempts = 0
        self.last_http_attempts = 0
        self.last_url_http_attempts = 0
        self.last_blob_http_attempts = 0
        self.last_url_served: bool | None = None
        self._pacer = _pacer if _pacer is not None else (_RequestPacer(max_rpm) if max_rpm > 0 else None)
        self._session = session or _make_session(ipv4_only=ipv4_only)
        self._session.headers["x-api-key"] = api_key
        self._blob_session = blob_session or _make_session(ipv4_only=ipv4_only)

    def clone(self) -> "DataHiveClient":
        """Independent requests.Session for worker threads (shares rate pacer across threads)."""
        return DataHiveClient(
            self.base_url,
            self.api_key,
            mode=self.mode,
            timeout_s=self.timeout_s,
            max_retries=self.max_retries,
            max_rpm=self.max_rpm,
            ipv4_only=self.ipv4_only,
            allowed_blob_hosts=self.allowed_blob_hosts,
            _pacer=self._pacer,
        )

    def _request(self, method: str, path: str, *, params: dict[str, Any] | None = None,
                 json_body: dict[str, Any] | None = None) -> requests.Response:
        url = f"{self.base_url}{path}"
        base_parts = urlsplit(self.base_url)
        base_origin = (base_parts.scheme.lower(), base_parts.netloc.lower())
        clean_params = {k: v for k, v in (params or {}).items() if v is not None}
        self.last_http_attempts = 0
        for attempt in range(self.max_retries + 1):
            if self._pacer is not None:
                self._pacer.wait()
            self.last_http_attempts += 1
            cur_url = url
            cur_params = clean_params or None
            for _hop in range(6):
                r = self._session.request(
                    method,
                    cur_url,
                    params=cur_params,
                    json=json_body,
                    timeout=self.timeout_s,
                    allow_redirects=False,
                )
                if r.status_code in (301, 302, 303, 307, 308) and r.headers.get("Location"):
                    next_url = urljoin(cur_url, r.headers["Location"])
                    next_parts = urlsplit(next_url)
                    next_origin = (next_parts.scheme.lower(), next_parts.netloc.lower())
                    if next_origin != base_origin:
                        raise DataHiveError(
                            r.status_code,
                            f"refusing cross-origin redirect from {base_origin[0]}://{base_origin[1]}",
                        )
                    cur_url = next_url
                    cur_params = None
                    continue
                break
            else:
                raise DataHiveError(310, "too many redirects from DataHive")
            if r.status_code == 429 and _is_daily_limit_error(r.text):
                raise DataHiveError(
                    r.status_code,
                    r.text,
                    r.headers.get("Retry-After"),
                    r.headers.get("X-Request-Id"),
                )
            if r.status_code == 429 or r.status_code >= 500:
                if attempt < self.max_retries:
                    time.sleep(_retry_delay(attempt, r.headers.get("Retry-After"), max_delay=65.0))
                    continue
            if r.status_code >= 400:
                raise DataHiveError(
                    r.status_code,
                    r.text,
                    r.headers.get("Retry-After"),
                    r.headers.get("X-Request-Id"),
                )
            return r
        raise AssertionError("unreachable")

    def list_files(
        self,
        *,
        date: str | None = None,
        condition: str | None = None,
        country: str | None = None,
        page: int = 1,
        page_size: int = 500,
    ) -> dict[str, Any]:
        if self.mode == "demo":
            body = self._request("GET", "/files").json()
            raw = body if isinstance(body, list) else body.get("files", [])
            names = sorted(f if isinstance(f, str) else f["filename"] for f in raw)

            def _fetch_meta(name: str) -> dict[str, Any]:
                c = self.clone()
                meta = c.get_metadata(name)
                return {
                    "filename": name,
                    "date": meta.get("date", "2026-01-01"),
                    "country": meta.get("country", "ZZ"),
                    "sex": meta.get("sex", "U"),
                    "size_bytes": meta.get("size_bytes", 0),
                    "sha256": meta.get("sha256", ""),
                    "findings": meta.get("findings", []),
                }

            with ThreadPoolExecutor(max_workers=min(8, max(1, len(names)))) as pool:
                entries = list(pool.map(_fetch_meta, names))
            if condition:
                cl = condition.strip().lower()
                entries = [
                    e for e in entries
                    if any(str(f.get("condition", "")).strip().lower() == cl for f in e.get("findings", []))
                ]
            if country:
                entries = [e for e in entries if e.get("country") == country]
            if date:
                entries = [e for e in entries if e.get("date") == date]
            return {"page": 1, "page_size": len(entries), "total": len(entries), "files": entries}

        return self._request(
            "GET",
            "/files",
            params={"date": date, "condition": condition, "country": country, "page": page, "page_size": page_size},
        ).json()

    def list_all_files(
        self,
        *,
        date: str | None = None,
        condition: str | None = None,
        country: str | None = None,
        page_size: int = 500,
    ) -> list[dict[str, Any]]:
        """Fetch all pages of unserved files, sorted deterministically by filename."""
        out: list[dict[str, Any]] = []
        page = 1
        pages = 0
        http_attempts = 0
        self.last_list_pages = 0
        self.last_list_http_attempts = 0
        try:
            while True:
                self.last_http_attempts = 0
                try:
                    body = self.list_files(date=date, condition=condition, country=country, page=page, page_size=page_size)
                except BaseException:
                    http_attempts += self.last_http_attempts
                    self.last_list_http_attempts = http_attempts
                    raise
                pages += 1
                http_attempts += max(1, self.last_http_attempts)
                self.last_list_pages = pages
                self.last_list_http_attempts = http_attempts
                files = body.get("files", [])
                out.extend(files)
                if self.mode == "demo" or not files or len(out) >= int(body.get("total", len(out))):
                    break
                page += 1
        finally:
            self.last_list_pages = pages
            self.last_list_http_attempts = http_attempts
        out.sort(key=lambda e: str(e["filename"]))
        return out

    def get_file_url(self, filename: str) -> dict[str, Any]:
        if self.mode == "demo":
            raise NotImplementedError("demo mode serves PNG bytes directly on GET /files/{filename}")
        return self._request("GET", f"/files/{filename}/url").json()

    def _fetch_presigned(self, url: str, *, max_redirects: int = 5) -> requests.Response:
        """Fetch a presigned image URL without x-api-key, enforcing HTTPS, host allowlist & IPv4 on every hop."""
        cur_url = url
        for _hop in range(max_redirects + 1):
            _validate_url(
                cur_url,
                label="presigned download URL",
                allow_loopback_http=self._allow_loopback_http,
            )
            host = _transport_host(cur_url, label="presigned download URL")
            if self.allowed_blob_hosts:
                if not (self._allow_loopback_http and _is_loopback_host(host)):
                    if not _host_matches_allowlist(host, self.allowed_blob_hosts):
                        raise ValueError(
                            f"presigned download host {host!r} is not in allowed_blob_hosts "
                            f"{list(self.allowed_blob_hosts)}"
                        )
            r = self._blob_session.get(cur_url, timeout=self.timeout_s, allow_redirects=False)
            if r.status_code in (301, 302, 303, 307, 308):
                loc = r.headers.get("Location")
                if not loc:
                    raise DataHiveError(r.status_code, "presigned download redirect without Location")
                cur_url = urljoin(cur_url, loc)
                continue
            return r
        raise DataHiveError(310, "too many redirects downloading presigned image")

    def download_image(self, filename: str, *, expected_sha256: str | None = None) -> DownloadedImage:
        """Download raw PNG bytes and verify SHA-256 when known."""
        self.last_download_attempts = 0
        self.last_url_http_attempts = 0
        self.last_blob_http_attempts = 0
        self.last_url_served = False
        if self.mode == "demo":
            self.last_download_attempts = 1
            t0 = time.monotonic()
            try:
                r = self._request("GET", f"/files/{filename}")
            finally:
                self.last_blob_http_attempts += max(1, self.last_http_attempts)
            self.last_url_served = True
            dl_s = time.monotonic() - t0
            data = r.content
            actual = hashlib.sha256(data).hexdigest()
            if expected_sha256 and actual != expected_sha256:
                raise ChecksumMismatchError(f"{filename}: sha256 {actual} != expected {expected_sha256}")
            return DownloadedImage(filename, data, actual, expected_sha256, 0.0, dl_s, attempts=1)

        # DataHive v1 spec allows re-requesting a fresh presigned URL within 1 hour
        # without counting against the daily limit.
        retry_window_s = 3600.0
        t_start = time.monotonic()
        link_s = 0.0
        dl_s = 0.0
        exp = expected_sha256
        data: bytes | None = None
        for attempt in range(self.max_retries + 1):
            self.last_download_attempts += 1
            t0 = time.monotonic()
            self.last_http_attempts = 0
            try:
                link = self.get_file_url(filename)
            except requests.RequestException:
                self.last_url_http_attempts += max(1, self.last_http_attempts)
                link_s += time.monotonic() - t0
                if attempt < self.max_retries and (time.monotonic() - t_start) < retry_window_s:
                    time.sleep(_retry_delay(attempt))
                    continue
                raise
            except Exception:
                self.last_url_http_attempts += max(1, self.last_http_attempts)
                raise
            self.last_url_http_attempts += max(1, self.last_http_attempts)
            self.last_url_served = True
            link_s += time.monotonic() - t0
            url_sha = link.get("sha256") or None
            if expected_sha256 and url_sha and url_sha != expected_sha256:
                raise ChecksumMismatchError(
                    f"{filename}: URL sha256 {url_sha} conflicts with listing sha256 {expected_sha256}"
                )
            exp = expected_sha256 or url_sha
            url = link["url"]
            t1 = time.monotonic()
            self.last_blob_http_attempts += 1
            try:
                # Presigned download links must be fetched without x-api-key (spec p. 3).
                r = self._fetch_presigned(url)
            except requests.RequestException:
                dl_s += time.monotonic() - t1
                if attempt < self.max_retries and (time.monotonic() - t_start) < retry_window_s:
                    time.sleep(_retry_delay(attempt))
                    continue
                raise
            dl_s += time.monotonic() - t1
            if r.status_code == 429 or r.status_code >= 500:
                if attempt < self.max_retries and (time.monotonic() - t_start) < retry_window_s:
                    time.sleep(_retry_delay(attempt, r.headers.get("Retry-After"), max_delay=65.0))
                    continue
            if r.status_code >= 400:
                raise DataHiveError(
                    r.status_code,
                    r.text,
                    r.headers.get("Retry-After"),
                    r.headers.get("X-Request-Id"),
                )
            data = r.content
            break
        assert data is not None
        actual = hashlib.sha256(data).hexdigest()
        if exp and actual != exp:
            raise ChecksumMismatchError(f"{filename}: sha256 {actual} != expected {exp}")
        return DownloadedImage(filename, data, actual, exp, link_s, dl_s, attempts=self.last_download_attempts)

    def get_metadata(self, filename: str) -> dict[str, Any]:
        return self._request("GET", f"/metadata/{filename}").json()

    def list_dates(self) -> list[dict[str, Any]]:
        return self._request("GET", "/dates").json()

    def get_usage(self, *, from_ts: str | None = None, to_ts: str | None = None) -> dict[str, Any]:
        if self.mode == "demo":
            raise NotImplementedError("demo API does not expose /usage")
        return self._request("GET", "/usage", params={"from": from_ts, "to": to_ts}).json()

    def post_feedback(self, files: list[dict[str, Any]]) -> dict[str, Any]:
        if not files:
            return {"accepted": 0}
        if self.mode == "demo":
            return {"accepted": 0}
        return self._request("POST", "/feedback", json_body={"files": files}).json()

    def reset(self) -> dict[str, Any]:
        if self.mode == "demo":
            return {"reset": True}
        return self._request("POST", "/reset").json()
