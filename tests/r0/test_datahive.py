import argparse
import hashlib

import pytest

from scripts.r0 import datahive
from scripts.r0.datahive import DataHiveError, project_round_fetch_s
from scripts.r0.report import GateStatus

IMG = b"\x89PNG fake"
SHA = hashlib.sha256(IMG).hexdigest()


def make_args(**kw):
    p = argparse.ArgumentParser()
    datahive.add_arguments(p)
    args = p.parse_args([])
    for k, v in kw.items():
        setattr(args, k, v)
    return args


class FakeClient:
    def __init__(self, base, key, mode, *, n=30, daily=300, fail_status=None, throttle=0):
        self.n, self.daily, self.fail_status, self.throttle = n, daily, fail_status, throttle
        self.served, self.calls, self.was_reset = [], 0, False

    def list_page(self, page=1, page_size=500, date=None):
        self.calls += 1
        if self.fail_status:
            raise DataHiveError(self.fail_status, "nope")
        if self.throttle and self.calls > 2 and self.calls <= 2 + self.throttle:
            raise DataHiveError(429, "slow down", "30")
        files = [{"filename": f"{i}.png", "sha256": SHA} for i in range(self.n)]
        return {"page": page, "page_size": page_size, "total": self.n, "files": files[:page_size]}

    def list_all(self, date=None, page_size=1000):
        return self.list_page(page_size=page_size)["files"]

    def fetch_image(self, filename):
        self.served.append(filename)
        return IMG, SHA, 0.05, 0.2

    def usage(self):
        return {"daily_limit": self.daily, "used_today": len(self.served), "remaining_today": 0, "resets_at": "x"}

    def reset(self):
        self.was_reset = True
        return {"reset": True}


def factory(**kw):
    holder = {}

    def make(base, key, mode):
        holder["c"] = FakeClient(base, key, mode, **kw)
        return holder["c"]

    return make, holder


@pytest.fixture(autouse=True)
def key(monkeypatch):
    monkeypatch.setenv("DATAHIVE_API_KEY", "k")


def by_gate(results):
    return {r.gate: r for r in results}


def test_unset_base_reports_every_gate_pending():
    res = datahive.run(make_args(base=""))
    assert [r.gate for r in res] == list(datahive.GATES)
    assert all(r.status is GateStatus.PENDING for r in res)


def test_missing_key_blocks(monkeypatch):
    monkeypatch.delenv("DATAHIVE_API_KEY")
    res = datahive.run(make_args(base="https://staging.datahive.example/api"))
    assert all(r.status is GateStatus.BLOCKED for r in res)


def test_serving_on_production_needs_explicit_flag():
    make, holder = factory()
    res = datahive.run(make_args(base="https://api.datahive.example/api", serve=3), client_factory=make)
    assert all(r.status is GateStatus.BLOCKED for r in res)
    assert "c" not in holder  # never even connected


def test_staging_happy_path_serves_only_what_was_asked_and_resets():
    make, holder = factory()
    res = by_gate(datahive.run(make_args(base="https://staging.datahive.example/api", serve=5, reset_after=True),
                               client_factory=make))
    assert res["datahive_reachability"].status is GateStatus.PASSED
    assert res["datahive_fetch_time"].status is GateStatus.PASSED
    assert res["datahive_fetch_time"].details["served"] == 5
    assert res["datahive_rate_limits"].status is GateStatus.PASSED
    assert len(holder["c"].served) == 5 and holder["c"].was_reset


def test_no_serve_leaves_fetch_time_pending_and_serves_nothing():
    make, holder = factory()
    res = by_gate(datahive.run(make_args(base="https://staging.datahive.example/api"), client_factory=make))
    assert res["datahive_fetch_time"].status is GateStatus.PENDING
    assert holder["c"].served == []


def test_403_is_reported_as_allowlist_failure():
    make, _ = factory(fail_status=403)
    res = by_gate(datahive.run(make_args(base="https://staging.datahive.example/api"), client_factory=make))
    assert res["datahive_reachability"].status is GateStatus.FAILED
    assert "allowlist" in res["datahive_reachability"].summary
    assert res["datahive_fetch_time"].status is GateStatus.BLOCKED


def test_low_daily_limit_or_throttling_fails_rate_gate(monkeypatch):
    monkeypatch.delenv("MAX_ROUNDS_PER_24H", raising=False)
    make, _ = factory(daily=50)
    res = by_gate(datahive.run(make_args(base="https://staging.datahive.example/api"), client_factory=make))
    assert res["datahive_rate_limits"].details["required_daily"] == 100
    assert res["datahive_rate_limits"].status is GateStatus.FAILED
    make, _ = factory(throttle=3)
    res = by_gate(datahive.run(make_args(base="https://staging.datahive.example/api"), client_factory=make))
    assert res["datahive_rate_limits"].details["burst_throttled"] == 3
    assert res["datahive_rate_limits"].status is GateStatus.FAILED


def test_round_projection_uses_p90_and_waves():
    times = [0.1] * 9 + [1.0]
    # p90 of 10 values is the 9th smallest = 0.1; 100 images / 10 workers = 10 waves
    assert project_round_fetch_s(times, 2.0, 100, 10) == pytest.approx(2.0 + 10 * 0.1)
    assert project_round_fetch_s([0.5], 0.0, 101, 10) == pytest.approx(11 * 0.5)
    with pytest.raises(ValueError):
        project_round_fetch_s([], 0, 1, 1)


@pytest.mark.parametrize("base,prod", [
    ("https://api.datahive.ai/api", True),
    ("https://fastgateway.datahive.ai/api", True),
    ("https://staging.datahive.ai/api", False),
    ("https://api-stg.example.invalid/api", False),
    ("https://demo-radiology-api-12345.azurewebsites.net/api", False),
    ("http://localhost:8080/api", False),
    ("http://127.0.0.1:8080/api", False),
])
def test_production_detection(base, prod):
    assert datahive.looks_like_production(base) is prod


def test_r0_client_captures_x_request_id_on_error(monkeypatch):
    class FakeResp:
        status_code = 403
        text = '{"error":"Access from this IP address is not allowed."}'
        headers = {"X-Request-Id": "11111111-2222-3333-4444-555555555555"}

    class FakeSession:
        def __init__(self):
            self.headers = {}

        def get(self, *_a, **_kw):
            return FakeResp()

    client = datahive.DataHiveClient("https://api-stg.example.invalid/api", "test-key", session=FakeSession())
    with pytest.raises(datahive.DataHiveError) as exc_info:
        client.list_page()
    assert exc_info.value.status == 403
    assert exc_info.value.request_id == "11111111-2222-3333-4444-555555555555"
    assert "11111111-2222-3333-4444-555555555555" in str(exc_info.value)

    monkeypatch.setenv("DATAHIVE_API_KEY", "test-key")
    res = {
        r.gate: r
        for r in datahive.run(
            make_args(base="https://api-stg.example.invalid/api"),
            client_factory=lambda base, key, mode: datahive.DataHiveClient(base, key, mode, session=FakeSession()),
        )
    }
    assert res["datahive_reachability"].status is GateStatus.FAILED
    assert res["datahive_reachability"].details["request_id"] == "11111111-2222-3333-4444-555555555555"


def test_client_rejects_plain_http_before_attaching_key():
    class FakeSession:
        def __init__(self):
            self.headers = {}

    sess = FakeSession()
    with pytest.raises(ValueError, match="https://"):
        datahive.DataHiveClient("http://staging.datahive.example/api", "secret-key", session=sess)
    assert "x-api-key" not in sess.headers


def test_client_disables_redirects_for_authenticated_calls():
    calls = []

    class FakeResp:
        def __init__(self, status_code, headers=None):
            self.status_code = status_code
            self.text = ""
            self.headers = headers or {}

    class FakeSession:
        def __init__(self):
            self.headers = {}

        def get(self, url, **kw):
            calls.append(("GET", url, kw))
            return FakeResp(302, {"Location": "https://evil.example/steal"})

        def post(self, url, **kw):
            calls.append(("POST", url, kw))
            return FakeResp(302, {"Location": "https://evil.example/steal"})

    client = datahive.DataHiveClient("https://staging.datahive.example/api", "secret", session=FakeSession())
    with pytest.raises(DataHiveError) as exc_info:
        client.list_page()
    assert exc_info.value.status == 302
    assert calls[-1][2]["allow_redirects"] is False

    with pytest.raises(DataHiveError) as exc_info2:
        client.reset()
    assert exc_info2.value.status == 302
    assert calls[-1][2]["allow_redirects"] is False


def test_presigned_download_requires_https_and_rejects_http_downgrade():
    class FakeResp:
        def __init__(self, status_code, *, body=None, content=b"", headers=None):
            self.status_code = status_code
            self._body = body
            self.content = content
            self.text = ""
            self.headers = headers or {}

        def json(self):
            return self._body

    # 1. Plain HTTP presigned URL is rejected before sending
    sent = []

    class HttpUrlSession:
        headers = {}

        def get(self, url, **kw):
            sent.append(url)
            if url.endswith("/url"):
                return FakeResp(200, body={"url": "http://storage.example/signed?sig=abc", "sha256": SHA})
            raise AssertionError("should not request http presigned url")

    c1 = datahive.DataHiveClient("https://staging.datahive.example/api", "k", session=HttpUrlSession())
    with pytest.raises(ValueError, match="https://"):
        c1.fetch_image("a.png")
    assert len(sent) == 1

    # 2. HTTPS -> HTTP redirect downgrade is rejected
    class DowngradeSession:
        headers = {}

        def get(self, url, **kw):
            if url.endswith("/url"):
                return FakeResp(200, body={"url": "https://storage.example/signed?sig=abc", "sha256": SHA})
            assert kw["allow_redirects"] is False
            assert kw["headers"] == {"x-api-key": None}
            return FakeResp(302, headers={"Location": "http://storage.example/downgraded"})

    c2 = datahive.DataHiveClient("https://staging.datahive.example/api", "k", session=DowngradeSession())
    with pytest.raises(ValueError, match="https://"):
        c2.fetch_image("a.png")


def test_burst_must_be_positive():
    p = argparse.ArgumentParser()
    datahive.add_arguments(p)
    with pytest.raises(SystemExit):
        p.parse_args(["--burst", "0"])
    with pytest.raises(SystemExit):
        p.parse_args(["--burst", "-3"])

    make, holder = factory()
    with pytest.raises(ValueError, match="--burst"):
        datahive.run(make_args(base="https://staging.datahive.example/api", burst=0), client_factory=make)
    assert "c" not in holder


def test_rounds_per_day_defers_env_parsing_and_allows_cli_override(monkeypatch):
    monkeypatch.setenv("MAX_ROUNDS_PER_24H", "bad")
    p = argparse.ArgumentParser()
    datahive.add_arguments(p)  # must not raise during registration
    args = p.parse_args(["--base", "https://staging.datahive.example/api"])
    make, _ = factory()
    with pytest.raises(ValueError, match="MAX_ROUNDS_PER_24H"):
        datahive.run(args, client_factory=make)

    # Explicit --rounds-per-day overrides malformed env var
    args_override = p.parse_args(["--base", "https://staging.datahive.example/api", "--rounds-per-day", "2"])
    res = by_gate(datahive.run(args_override, client_factory=make))
    assert res["datahive_rate_limits"].details["required_daily"] == 200


def test_listing_failure_after_reachability_records_failed_gate():
    class FailListAllClient(FakeClient):
        def list_all(self, date=None, page_size=1000):
            raise DataHiveError(429, "rate limited", "10")

    res = by_gate(datahive.run(
        make_args(base="https://staging.datahive.example/api"),
        client_factory=lambda b, k, m: FailListAllClient(b, k, m),
    ))
    assert res["datahive_reachability"].status is GateStatus.PASSED
    assert res["datahive_fetch_time"].status is GateStatus.FAILED
    assert "429" in res["datahive_fetch_time"].summary
    assert res["datahive_rate_limits"].status is GateStatus.BLOCKED
    assert res["datahive_rate_limits"].details["ran"] is False


def test_reset_after_runs_on_partial_fetch_failure_and_reports_reset_error():
    class PartialFailClient(FakeClient):
        def __init__(self, *args, fail_reset=False, **kw):
            super().__init__(*args, **kw)
            self.fail_reset = fail_reset

        def fetch_image(self, filename):
            if len(self.served) == 1:
                raise DataHiveError(502, "upstream failed")
            return super().fetch_image(filename)

        def reset(self):
            self.was_reset = True
            if self.fail_reset:
                raise DataHiveError(500, "reset broken")
            return {"reset": True}

    c1 = PartialFailClient("https://staging.datahive.example/api", "k", "spec", fail_reset=False)
    res1 = by_gate(datahive.run(
        make_args(base="https://staging.datahive.example/api", serve=3, reset_after=True),
        client_factory=lambda b, k, m: c1,
    ))
    assert c1.was_reset is True
    assert res1["datahive_fetch_time"].status is GateStatus.FAILED
    assert "502" in res1["datahive_fetch_time"].summary
    assert res1["datahive_fetch_time"].details["reset_ok"] is True

    c2 = PartialFailClient("https://staging.datahive.example/api", "k", "spec", fail_reset=True)
    res2 = by_gate(datahive.run(
        make_args(base="https://staging.datahive.example/api", serve=3, reset_after=True),
        client_factory=lambda b, k, m: c2,
    ))
    assert c2.was_reset is True
    assert res2["datahive_fetch_time"].status is GateStatus.FAILED
    assert "502" in res2["datahive_fetch_time"].summary
    assert "500" in res2["datahive_fetch_time"].summary
    assert res2["datahive_fetch_time"].details["error"] == "HTTP 502"
    assert res2["datahive_fetch_time"].details["reset_error"] == "HTTP 500"
