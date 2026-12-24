"""Unit tests for DataHiveClient 1.0.0-draft.3 transport hardening."""

from __future__ import annotations

import hashlib
import socket
import ssl

import pytest
import requests

import config
from data import datahive_client as dhc
from data.datahive_client import DataHiveClient, DataHiveError


def test_datahive_client_captures_x_request_id_on_error():
    class _FakeResp:
        status_code = 403
        text = '{"error":"Access from this IP address is not allowed."}'
        headers = {"X-Request-Id": "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"}

    class _FakeSession:
        def __init__(self):
            self.headers = {}

        def request(self, *_a, **_kw):
            return _FakeResp()

    client = DataHiveClient("https://api-stg.example.invalid/api", "test-key", session=_FakeSession())
    with pytest.raises(DataHiveError) as exc_info:
        client.list_files()
    assert exc_info.value.status == 403
    assert exc_info.value.request_id == "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
    assert "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee" in str(exc_info.value)


def test_datahive_client_mounts_ipv4_adapter_and_resolves_af_inet(monkeypatch):
    client = DataHiveClient("https://api-stg.example.invalid/api", "test-key")
    assert isinstance(client._session.get_adapter("https://api-stg.example.invalid"), dhc._IPv4HTTPAdapter)
    assert isinstance(client._blob_session.get_adapter("https://storage.example.invalid"), dhc._IPv4HTTPAdapter)
    assert "x-api-key" not in client._blob_session.headers

    seen_families: list[int] = []

    def fake_getaddrinfo(_host, _port, family=0, *_a):
        seen_families.append(family)
        raise OSError("stop after capturing family")

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    with pytest.raises(OSError, match="stop after capturing family"):
        dhc._create_ipv4_connection(("api-stg.example.invalid", 443))
    assert seen_families == [socket.AF_INET]


def test_datahive_client_429_daily_fails_fast_and_per_minute_honors_retry_after(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr("data.datahive_client.time.sleep", lambda s: sleeps.append(s))

    class _DailyResp:
        status_code = 429
        text = '{"error":"Daily download limit reached."}'
        headers = {"Retry-After": "43200", "X-Request-Id": "daily-rid"}

    class _CountingSession:
        def __init__(self, responses):
            self.headers = {}
            self._responses = list(responses)
            self.calls = 0

        def request(self, *_a, **_kw):
            self.calls += 1
            return self._responses[min(self.calls - 1, len(self._responses) - 1)]

    s_daily = _CountingSession([_DailyResp()])
    c_daily = DataHiveClient("https://api-stg.example.invalid/api", "k", max_retries=3, session=s_daily)
    with pytest.raises(DataHiveError) as exc_info:
        c_daily.download_image("1.2.3.png")
    assert exc_info.value.status == 429
    assert exc_info.value.request_id == "daily-rid"
    assert s_daily.calls == 1
    assert sleeps == []
    assert c_daily.last_url_served is False
    assert c_daily.last_url_http_attempts == 1
    assert c_daily.last_blob_http_attempts == 0

    class _PerMinResp:
        status_code = 429
        text = '{"error":"Per-minute request limit reached."}'
        headers = {"Retry-After": "55"}

    class _OkListResp:
        status_code = 200
        text = '{"page":1,"page_size":500,"total":0,"files":[]}'
        headers: dict[str, str] = {}

        def json(self):
            return {"page": 1, "page_size": 500, "total": 0, "files": []}

    s_rpm = _CountingSession([_PerMinResp(), _OkListResp()])
    c_rpm = DataHiveClient("https://api-stg.example.invalid/api", "k", max_retries=3, session=s_rpm)
    assert c_rpm.list_all_files() == []
    assert s_rpm.calls == 2
    assert sleeps == [55.0]
    assert c_rpm.last_list_pages == 1
    assert c_rpm.last_list_http_attempts == 2


def test_datahive_client_max_rpm_pacer_shared_across_clones(monkeypatch):
    now = [100.0]
    sleeps: list[float] = []
    monkeypatch.setattr("data.datahive_client.time.monotonic", lambda: now[0])

    def fake_sleep(s: float) -> None:
        sleeps.append(round(s, 3))
        now[0] += s

    monkeypatch.setattr("data.datahive_client.time.sleep", fake_sleep)

    class _OkResp:
        status_code = 200
        text = "[]"
        headers: dict[str, str] = {}

        def json(self):
            return []

    class _FakeSession:
        def __init__(self):
            self.headers = {}

        def request(self, *_a, **_kw):
            return _OkResp()

    c1 = DataHiveClient("https://api-stg.example.invalid/api", "k", max_rpm=60, session=_FakeSession())
    c2 = c1.clone()
    c2._session = _FakeSession()
    c1.list_dates()
    c2.list_dates()
    c1.list_dates()
    assert sleeps == [1.0, 1.0]


def test_datahive_client_hardened_tls_context_and_trust_env_disabled():
    for ipv4_only in (True, False):
        client = DataHiveClient("https://api-stg.example.invalid/api", "test-key", ipv4_only=ipv4_only)
        for sess in (client._session, client._blob_session):
            assert sess.trust_env is False
            adapter = sess.get_adapter("https://api-stg.example.invalid")
            assert isinstance(adapter, dhc._HardenedHTTPAdapter)
            conn = adapter.get_connection_with_tls_context(
                requests.Request("GET", "https://api-stg.example.invalid/api/files").prepare(),
                verify=True,
            )
            ctx = conn.conn_kw["ssl_context"]
            assert isinstance(ctx, ssl.SSLContext)
            assert ctx.minimum_version == ssl.TLSVersion.TLSv1_2
            assert ctx.verify_mode == ssl.CERT_REQUIRED
            assert ctx.check_hostname is True
            with pytest.raises(ValueError, match="disabled TLS verification"):
                adapter.cert_verify(conn, "https://api-stg.example.invalid/api/files", verify=False, cert=None)


def test_datahive_client_allowed_blob_hosts_enforced_across_redirects_and_clones():
    png_bytes = b"\x89PNG\r\n\x1a\npayload"
    sha = hashlib.sha256(png_bytes).hexdigest()

    class _FakeResp:
        def __init__(self, status_code=200, *, content=b"", headers=None, payload=None):
            self.status_code = status_code
            self.content = content
            self.text = ""
            self.headers = headers or {}
            self._payload = payload

        def json(self):
            return self._payload

    class _ApiSession:
        def __init__(self, url: str):
            self.headers = {}
            self._url = url

        def request(self, *_a, **_kw):
            return _FakeResp(200, payload={"url": self._url, "sha256": sha})

    class _BlobSession:
        def __init__(self, responses):
            self._responses = list(responses)
            self.urls: list[str] = []

        def get(self, url, **_kw):
            self.urls.append(url)
            return self._responses.pop(0)

    # Allowed subdomain match via leading-dot suffix + exact host match.
    blob_ok = _BlobSession([_FakeResp(200, content=png_bytes)])
    c_ok = DataHiveClient(
        "https://api.example.invalid/api",
        "k",
        allowed_blob_hosts=".blob.core.windows.net,exact.storage.example",
        session=_ApiSession("https://radiantdata.blob.core.windows.net/scans/a.png?sig=1"),
        blob_session=blob_ok,
    )
    assert c_ok.clone().allowed_blob_hosts == (".blob.core.windows.net", "exact.storage.example")
    dl = c_ok.download_image("a.png")
    assert dl.data == png_bytes

    # Suffix spoofing (`evilblob.core.windows.net`) and bare suffix (`blob.core.windows.net`) are rejected.
    for bad_host in ("https://evilblob.core.windows.net/a.png", "https://blob.core.windows.net/a.png"):
        blob_bad = _BlobSession([_FakeResp(200, content=png_bytes)])
        c_bad = DataHiveClient(
            "https://api.example.invalid/api",
            "k",
            allowed_blob_hosts=(".blob.core.windows.net",),
            session=_ApiSession(bad_host),
            blob_session=blob_bad,
        )
        with pytest.raises(ValueError, match="allowed_blob_hosts"):
            c_bad.download_image("a.png")
        assert blob_bad.urls == []

    # Disallowed redirect hop is blocked before contacting the target host.
    blob_redir = _BlobSession([
        _FakeResp(302, headers={"Location": "https://attacker.example.net/steal.png"}),
    ])
    c_redir = DataHiveClient(
        "https://api.example.invalid/api",
        "k",
        allowed_blob_hosts=(".blob.core.windows.net",),
        session=_ApiSession("https://radiantdata.blob.core.windows.net/scans/a.png?sig=1"),
        blob_session=blob_redir,
    )
    with pytest.raises(ValueError, match="allowed_blob_hosts"):
        c_redir.download_image("a.png")
    assert blob_redir.urls == ["https://radiantdata.blob.core.windows.net/scans/a.png?sig=1"]

    # Parser-mismatch SSRF attempts (backslash / whitespace / control chars) are rejected before any request,
    # and signed query parameters are never echoed in the exception message.
    for tricky_url in (
        "https://evil.example\\@radiantdata.blob.core.windows.net/a.png?sig=secretSAS123",
        "https://radiantdata.blob.core.windows.net/a.png?sig=secretSAS123\r\nX-Injected: 1",
        "https://radiantdata.blob.core.windows.net/a b.png?sig=secretSAS123",
    ):
        blob_tricky = _BlobSession([_FakeResp(200, content=png_bytes)])
        c_tricky = DataHiveClient(
            "https://api.example.invalid/api",
            "k",
            allowed_blob_hosts=(".blob.core.windows.net",),
            session=_ApiSession(tricky_url),
            blob_session=blob_tricky,
        )
        with pytest.raises(ValueError, match="forbidden characters") as exc_info:
            c_tricky.download_image("a.png")
        assert "secretSAS123" not in str(exc_info.value)
        assert blob_tricky.urls == []

    # Same parser-mismatch payload via redirect Location is blocked before contacting the next hop.
    blob_tricky_redir = _BlobSession([
        _FakeResp(302, headers={"Location": "https://evil.example\\@radiantdata.blob.core.windows.net/a.png?sig=secretSAS123"}),
    ])
    c_tricky_redir = DataHiveClient(
        "https://api.example.invalid/api",
        "k",
        allowed_blob_hosts=(".blob.core.windows.net",),
        session=_ApiSession("https://radiantdata.blob.core.windows.net/scans/a.png?sig=1"),
        blob_session=blob_tricky_redir,
    )
    with pytest.raises(ValueError, match="forbidden characters") as exc_info:
        c_tricky_redir.download_image("a.png")
    assert "secretSAS123" not in str(exc_info.value)
    assert blob_tricky_redir.urls == ["https://radiantdata.blob.core.windows.net/scans/a.png?sig=1"]

    # Wildcard entries are rejected in both DataHiveClient and Settings.
    for invalid in ("*", "*.blob.core.windows.net", "."):
        with pytest.raises(ValueError, match="allowed_blob_hosts"):
            DataHiveClient("https://api.example.invalid/api", "k", allowed_blob_hosts=invalid)
        with pytest.raises(ValueError, match="DATAHIVE_ALLOWED_BLOB_HOSTS"):
            config.Settings.from_env({"DATAHIVE_ALLOWED_BLOB_HOSTS": invalid})

    s = config.Settings.from_env({"DATAHIVE_ALLOWED_BLOB_HOSTS": " .Blob.Core.Windows.Net. , storage.example "})
    assert s.datahive_allowed_blob_hosts == (".blob.core.windows.net", "storage.example")


def test_list_all_files_preserves_attempt_counts_on_mid_pagination_error(monkeypatch):
    monkeypatch.setattr("data.datahive_client.time.sleep", lambda _s: None)

    class _Page1Resp:
        status_code = 200
        text = '{"page":1,"page_size":1,"total":3,"files":[{"filename":"a.png"}]}'
        headers: dict[str, str] = {}

        def json(self):
            return {"page": 1, "page_size": 1, "total": 3, "files": [{"filename": "a.png"}]}

    class _ErrResp:
        status_code = 503
        text = '{"error":"upstream unavailable"}'
        headers: dict[str, str] = {}

    class _Session:
        def __init__(self):
            self.headers = {}
            self.calls = 0

        def request(self, *_a, **_kw):
            self.calls += 1
            return _Page1Resp() if self.calls == 1 else _ErrResp()

    sess = _Session()
    client = DataHiveClient("https://api-stg.example.invalid/api", "k", max_retries=1, session=sess)
    with pytest.raises(DataHiveError) as exc_info:
        client.list_all_files(page_size=1)
    assert exc_info.value.status == 503
    assert sess.calls == 3  # 1 successful page + 2 attempts on page 2
    assert client.last_list_pages == 1
    assert client.last_list_http_attempts == 3
