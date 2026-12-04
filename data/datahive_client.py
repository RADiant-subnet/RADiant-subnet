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
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any
from urllib.parse import urljoin, urlsplit

import requests


def _is_loopback_host(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _validate_url(url: str, *, label: str = "URL", allow_loopback_http: bool = True) -> None:
    parsed = urlsplit(url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if scheme == "https" and host:
        return
    if scheme == "http" and allow_loopback_http and host and _is_loopback_host(host):
        return
    raise ValueError(
        f"{label} must use https://"
        + (" (http:// is allowed only for loopback)" if allow_loopback_http else "")
        + f": {url!r}"
    )


class DataHiveError(RuntimeError):
    def __init__(self, status: int, body: str, retry_after: str | None = None) -> None:
        self.status = status
        self.body = body
        self.retry_after = retry_after
        super().__init__(f"DataHive HTTP {status}: {body[:250]}")


class ChecksumMismatchError(RuntimeError):
    """Downloaded image bytes did not match the SHA-256 reported by DataHive."""


def _retry_delay(attempt: int, retry_after: str | None = None) -> float:
    if retry_after and retry_after.isascii() and retry_after.isdigit():
        delay = float(retry_after)
    else:
        delay = 0.5 * (2**attempt)
    return min(delay, 30.0)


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
        session: requests.Session | None = None,
    ) -> None:
        if not base_url:
            raise ValueError("DataHive base_url is required")
        if mode not in ("spec", "demo"):
            raise ValueError(f"mode must be 'spec' or 'demo', got {mode!r}")
        cleaned_base = base_url.rstrip("/")
        _validate_url(cleaned_base, label="DataHive base_url", allow_loopback_http=True)
        self.base_url = cleaned_base
        self._allow_loopback_http = urlsplit(cleaned_base).scheme.lower() == "http"
        self.api_key = api_key
        self.mode = mode
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.last_list_pages = 0
        self.last_download_attempts = 0
        self._session = session or requests.Session()
        self._session.headers["x-api-key"] = api_key

    def clone(self) -> "DataHiveClient":
        """Independent requests.Session for worker threads (avoids sharing one Session across threads)."""
        return DataHiveClient(
            self.base_url,
            self.api_key,
            mode=self.mode,
            timeout_s=self.timeout_s,
            max_retries=self.max_retries,
        )

    def _request(self, method: str, path: str, *, params: dict[str, Any] | None = None,
                 json_body: dict[str, Any] | None = None) -> requests.Response:
        url = f"{self.base_url}{path}"
        base_parts = urlsplit(self.base_url)
        base_origin = (base_parts.scheme.lower(), base_parts.netloc.lower())
        clean_params = {k: v for k, v in (params or {}).items() if v is not None}
        for attempt in range(self.max_retries + 1):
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
            if r.status_code == 429 or r.status_code >= 500:
                if attempt < self.max_retries:
                    time.sleep(_retry_delay(attempt, r.headers.get("Retry-After")))
                    continue
            if r.status_code >= 400:
                raise DataHiveError(r.status_code, r.text, r.headers.get("Retry-After"))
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
        while True:
            body = self.list_files(date=date, condition=condition, country=country, page=page, page_size=page_size)
            pages += 1
            files = body.get("files", [])
            out.extend(files)
            if self.mode == "demo" or not files or len(out) >= int(body.get("total", len(out))):
                break
            page += 1
        self.last_list_pages = pages
        out.sort(key=lambda e: str(e["filename"]))
        return out

    def get_file_url(self, filename: str) -> dict[str, Any]:
        if self.mode == "demo":
            raise NotImplementedError("demo mode serves PNG bytes directly on GET /files/{filename}")
        return self._request("GET", f"/files/{filename}/url").json()

    def _fetch_presigned(self, url: str, *, max_redirects: int = 5) -> requests.Response:
        """Fetch a presigned image URL without x-api-key, enforcing HTTPS on every hop."""
        cur_url = url
        for _hop in range(max_redirects + 1):
            _validate_url(
                cur_url,
                label="presigned download URL",
                allow_loopback_http=self._allow_loopback_http,
            )
            r = requests.get(cur_url, timeout=self.timeout_s, allow_redirects=False)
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
        if self.mode == "demo":
            self.last_download_attempts = 1
            t0 = time.monotonic()
            r = self._request("GET", f"/files/{filename}")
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
            try:
                link = self.get_file_url(filename)
            except requests.RequestException:
                link_s += time.monotonic() - t0
                if attempt < self.max_retries and (time.monotonic() - t_start) < retry_window_s:
                    time.sleep(_retry_delay(attempt))
                    continue
                raise
            link_s += time.monotonic() - t0
            url_sha = link.get("sha256") or None
            if expected_sha256 and url_sha and url_sha != expected_sha256:
                raise ChecksumMismatchError(
                    f"{filename}: URL sha256 {url_sha} conflicts with listing sha256 {expected_sha256}"
                )
            exp = expected_sha256 or url_sha
            url = link["url"]
            t1 = time.monotonic()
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
                    time.sleep(_retry_delay(attempt, r.headers.get("Retry-After")))
                    continue
            if r.status_code >= 400:
                raise DataHiveError(r.status_code, r.text, r.headers.get("Retry-After"))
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
