"""Unit tests for DataHiveClient 1.0.0-draft.3 transport hardening."""

from __future__ import annotations

import socket

import pytest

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
