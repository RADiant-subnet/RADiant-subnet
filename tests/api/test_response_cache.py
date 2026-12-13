"""Unit and concurrency tests for API response caching (`api/cache.py` + `api/server.py`)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import threading
import time
from typing import Any

from fastapi import HTTPException
from fastapi.testclient import TestClient
import pytest

from api import server
from api.cache import CacheResult, ResponseCache
import config
from storage.visibility import RevealEligibility
from tests.api.test_r75_evidence_and_audit import _EvidenceApiConn, _build_synthetic_round_fixture
from tests.api.test_round_monitoring import _Cursor, _FakeApiConn


# ── 1. ResponseCache unit tests ─────────────────────────────────────────────

def test_response_cache_ttl_age_and_expiration() -> None:
    now = [100.0]
    cache = ResponseCache(clock=lambda: now[0])
    calls = [0]

    def _loader() -> CacheResult:
        calls[0] += 1
        return CacheResult(payload={"v": calls[0]}, ttl_s=10, cache_control="public, max-age=10")

    e1, st1, age1 = cache.get_or_compute(("k",), _loader)
    assert st1 == "MISS" and age1 == 0 and e1.body == b'{"v":1}'

    now[0] = 104.2
    e2, st2, age2 = cache.get_or_compute(("k",), _loader)
    assert st2 == "HIT" and age2 == 4 and e2.body == b'{"v":1}'
    assert calls[0] == 1

    # Exactly at expiry -> refreshed.
    now[0] = 110.0
    e3, st3, age3 = cache.get_or_compute(("k",), _loader)
    assert st3 == "MISS" and age3 == 0 and e3.body == b'{"v":2}'
    assert calls[0] == 2


def test_response_cache_lru_count_and_byte_bounds() -> None:
    now = [0.0]
    cache = ResponseCache(max_entries=2, max_bytes=40, max_entry_bytes=25, clock=lambda: now[0])

    # Insert 2 small entries (each ~12 bytes).
    cache.get_or_compute(("a",), lambda: CacheResult({"k": "aaaa"}, 60, "public, max-age=60"))
    cache.get_or_compute(("b",), lambda: CacheResult({"k": "bbbb"}, 60, "public, max-age=60"))
    # Promote "a" via HIT so "b" is LRU.
    _, st_a, _ = cache.get_or_compute(("a",), lambda: pytest.fail("should hit"))
    assert st_a == "HIT"

    # Insert "c" -> evicts "b" (max_entries=2).
    cache.get_or_compute(("c",), lambda: CacheResult({"k": "cccc"}, 60, "public, max-age=60"))
    assert cache.stats()["entries"] == 2
    assert cache.stats()["evictions"] == 1

    # Oversized entry (> max_entry_bytes=25) is returned cleanly without evicting existing entries.
    huge_payload = {"data": "x" * 100}
    entry, st_huge, _ = cache.get_or_compute(("huge",), lambda: CacheResult(huge_payload, 60, "public, max-age=60"))
    assert st_huge == "MISS"
    assert len(entry.body) > 100
    assert cache.stats()["entries"] == 2
    assert cache.stats()["bytes"] <= 40

    # "a" and "c" are still cached.
    _, st_a2, _ = cache.get_or_compute(("a",), lambda: pytest.fail("a should still be cached"))
    _, st_c2, _ = cache.get_or_compute(("c",), lambda: pytest.fail("c should still be cached"))
    assert st_a2 == "HIT" and st_c2 == "HIT"


def test_response_cache_single_flight_coalesces_25_concurrent_callers() -> None:
    cache = ResponseCache()
    calls = [0]
    calls_lock = threading.Lock()
    entered = threading.Event()
    release = threading.Event()

    def _slow_loader() -> CacheResult:
        with calls_lock:
            calls[0] += 1
        entered.set()
        release.wait(timeout=5.0)
        return CacheResult(payload={"answer": 42}, ttl_s=30, cache_control="public, max-age=30")

    def _worker() -> tuple[bytes, str]:
        entry, status, _ = cache.get_or_compute(("hot",), _slow_loader)
        return entry.body, status

    with ThreadPoolExecutor(max_workers=25) as pool:
        futures = [pool.submit(_worker) for _ in range(25)]
        assert entered.wait(timeout=2.0)
        # Let sibling threads pile onto the in-flight barrier before releasing.
        time.sleep(0.05)
        release.set()
        results = [f.result(timeout=5.0) for f in futures]

    assert calls[0] == 1
    assert all(body == b'{"answer":42}' for body, _ in results)
    statuses = [st for _, st in results]
    assert statuses.count("MISS") == 1
    assert statuses.count("HIT") == 24
    st = cache.stats()
    assert st["misses"] == 1
    assert st["coalesced"] == 24


def test_response_cache_does_not_cache_errors_and_propagates_to_waiters() -> None:
    cache = ResponseCache()
    calls = [0]
    entered = threading.Event()
    release = threading.Event()

    def _failing_loader() -> CacheResult:
        calls[0] += 1
        entered.set()
        release.wait(timeout=5.0)
        raise HTTPException(404, "missing item")

    def _worker() -> int:
        try:
            cache.get_or_compute(("missing",), _failing_loader)
        except HTTPException as exc:
            return exc.status_code
        return 200

    with ThreadPoolExecutor(max_workers=10) as pool:
        futures = [pool.submit(_worker) for _ in range(10)]
        assert entered.wait(timeout=2.0)
        time.sleep(0.03)
        release.set()
        codes = [f.result(timeout=5.0) for f in futures]

    assert calls[0] == 1
    assert codes == [404] * 10
    assert cache.stats()["entries"] == 0

    # Subsequent call retries loader (404 was never cached).
    entry, status, _ = cache.get_or_compute(
        ("missing",),
        lambda: CacheResult(payload={"found": True}, ttl_s=10, cache_control="public, max-age=10"),
    )
    assert status == "MISS" and entry.body == b'{"found":true}'


def test_response_cache_reset_during_inflight_prevents_stale_store() -> None:
    cache = ResponseCache()
    entered = threading.Event()
    release = threading.Event()

    def _loader() -> CacheResult:
        entered.set()
        release.wait(timeout=5.0)
        return CacheResult(payload={"stale": True}, ttl_s=60, cache_control="public, max-age=60")

    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(cache.get_or_compute, ("race",), _loader)
        assert entered.wait(timeout=2.0)
        cache.reset()
        release.set()
        entry, status, _ = fut.result(timeout=5.0)

    assert status == "MISS" and entry.body == b'{"stale":true}'
    assert cache.stats()["entries"] == 0


# ── 2. End-to-end API route caching & 25-user concurrency tests ─────────────

def test_api_25_concurrent_users_coalesce_to_single_db_connect_per_route(monkeypatch) -> None:
    fx = _build_synthetic_round_fixture(round_id=12, round_ordinal=3)
    fake_conn = _FakeApiConn()
    ev_conn = _EvidenceApiConn({12: fx}, fx["campaign"], [], {})
    connect_calls = [0]
    connect_lock = threading.Lock()

    class _DispatchConn:
        def execute(self, query: str, params: tuple[Any, ...] = ()):
            q = " ".join(query.split())
            if "FROM round_evidence_items" in q or "re.predictions_json" in q:
                return ev_conn.execute(query, params)
            return fake_conn.execute(query, params)

    @contextmanager
    def _counted_connect(*_a, **_kw):
        with connect_lock:
            connect_calls[0] += 1
        # Simulate realistic Neon network latency so all 25 threads collide in-flight.
        time.sleep(0.03)
        yield _DispatchConn()

    monkeypatch.setattr(server, "connect", _counted_connect)
    client = TestClient(server.app)

    routes = [
        "/v1/campaigns/testnet-cxr-01/rounds?limit=20&offset=0",
        "/v1/campaigns/testnet-cxr-01/submissions?limit=200&offset=0",
        "/v1/campaigns/testnet-cxr-01/score-progress?limit=200",
        "/v1/rounds/12/evidence",
    ]

    for route in routes:
        before = connect_calls[0]
        with ThreadPoolExecutor(max_workers=25) as pool:
            resps = list(pool.map(lambda _: client.get(route), range(25)))
        assert all(r.status_code == 200 for r in resps), f"Failed on {route}"
        first_json = resps[0].json()
        assert all(r.json() == first_json for r in resps)
        assert connect_calls[0] - before == 1, (
            f"Expected 1 DB connect for 25 concurrent users on {route}, got {connect_calls[0] - before}"
        )
        x_caches = [r.headers["x-cache"] for r in resps]
        assert x_caches.count("MISS") == 1
        assert x_caches.count("HIT") == 24

    assert connect_calls[0] == len(routes)


def test_api_dynamic_ttls_for_running_vs_settled_and_query_normalization(monkeypatch) -> None:
    fake_conn = _FakeApiConn()
    connect_calls = [0]

    @contextmanager
    def _counted_connect(*_a, **_kw):
        connect_calls[0] += 1
        yield fake_conn

    monkeypatch.setattr(server, "connect", _counted_connect)
    client = TestClient(server.app)

    # Settled round -> 300s TTL; /rounds/latest -> always 10s live TTL.
    r_ord = client.get("/v1/campaigns/testnet-cxr-01/rounds/3")
    assert r_ord.status_code == 200
    assert r_ord.headers["cache-control"] == "public, max-age=300"
    assert r_ord.headers["x-cache"] == "MISS"

    r_ord_hit = client.get("/v1/campaigns/testnet-cxr-01/rounds/3")
    assert r_ord_hit.headers["x-cache"] == "HIT"
    assert connect_calls[0] == 1

    r_lat = client.get("/v1/campaigns/testnet-cxr-01/rounds/latest")
    assert r_lat.status_code == 200
    assert r_lat.headers["cache-control"] == "public, max-age=10"

    # Settled entry report -> 300s TTL.
    r_rep = client.get("/v1/rounds/12/entries/201/report")
    assert r_rep.status_code == 200
    assert r_rep.headers["cache-control"] == "public, max-age=300"

    # Idle score-progress (no running rounds) -> 30s TTL.
    r_sp_idle = client.get("/v1/campaigns/testnet-cxr-01/score-progress")
    assert r_sp_idle.status_code == 200
    assert r_sp_idle.headers["cache-control"] == "public, max-age=30"

    # Switch round to running -> 10s live TTL across scorecard, entry report, and score-progress.
    server.reset_response_cache()
    fake_conn.round_row["status"] = "running"
    fake_conn.entries[0]["round_status"] = "running"
    assert client.get("/v1/campaigns/testnet-cxr-01/rounds/3").headers["cache-control"] == "public, max-age=10"
    assert client.get("/v1/rounds/12").headers["cache-control"] == "public, max-age=10"
    assert client.get("/v1/rounds/12/entries/201/report").headers["cache-control"] == "public, max-age=10"
    assert client.get("/v1/campaigns/testnet-cxr-01/score-progress").headers["cache-control"] == "public, max-age=10"

    # Submission detail: terminal (scored) -> 10s; active (queued) -> 5s.
    sha_scored = f"sha256:{'a' * 64}"
    sha_queued = f"sha256:{'d' * 64}"
    assert client.get(f"/v1/campaigns/testnet-cxr-01/submissions/{sha_scored}").headers["cache-control"] == "public, max-age=10"
    assert client.get(f"/v1/campaigns/testnet-cxr-01/submissions/{sha_queued}").headers["cache-control"] == "public, max-age=5"

    # Query param clamping normalizes cache keys (?limit=999 shares entry with ?limit=200).
    server.reset_response_cache()
    before = connect_calls[0]
    r1 = client.get("/v1/campaigns/testnet-cxr-01/submissions?limit=200&offset=0")
    r2 = client.get("/v1/campaigns/testnet-cxr-01/submissions?limit=999&offset=0")
    assert r1.headers["x-cache"] == "MISS"
    assert r2.headers["x-cache"] == "HIT"
    assert connect_calls[0] - before == 1


def test_health_caches_200_only_and_never_caches_503(monkeypatch) -> None:
    calls = [0]
    fail = [True]

    class _HealthConn:
        def execute(self, _q: str, _p: tuple[Any, ...] = ()):
            if fail[0]:
                raise RuntimeError("neon down")
            return _Cursor([{"n": 3}])

    @contextmanager
    def _fake_connect(*_a, **_kw):
        calls[0] += 1
        yield _HealthConn()

    monkeypatch.setattr(server, "connect", _fake_connect)
    client = TestClient(server.app)

    # First call fails -> 503, never cached.
    r_err = client.get("/health")
    assert r_err.status_code == 503
    assert calls[0] == 1

    # DB recovers -> immediate 200 (not blocked by cached 503).
    fail[0] = False
    r_ok1 = client.get("/health")
    assert r_ok1.status_code == 200
    assert r_ok1.headers["cache-control"] == "no-store"
    assert r_ok1.headers["x-cache"] == "MISS"
    assert calls[0] == 2

    # Second 200 within 5s hits in-process cache without touching DB.
    r_ok2 = client.get("/health")
    assert r_ok2.status_code == 200
    assert r_ok2.headers["cache-control"] == "no-store"
    assert r_ok2.headers["x-cache"] == "HIT"
    assert calls[0] == 2


def test_solution_meta_respects_no_store_and_eligible_at_and_raw_bypasses_cache(monkeypatch) -> None:
    fx = _build_synthetic_round_fixture()
    sha = "sha256:" + "a" * 64
    csha = "sha256:" + "b" * 64
    connect_calls = [0]

    class _SolConn:
        def execute(self, query: str, params: tuple[Any, ...] = ()) -> _Cursor:
            q = " ".join(query.split())
            if "FROM campaigns WHERE id = %s" in q:
                return _Cursor([fx["campaign"]])
            if "SELECT id FROM submissions WHERE campaign_id = %s AND sha256 = %s" in q:
                return _Cursor([{"id": 102}])
            raise AssertionError(f"Unexpected SQL: {q}")

    @contextmanager
    def _fake_connect(*_a, **_kw):
        connect_calls[0] += 1
        yield _SolConn()

    monkeypatch.setattr(server, "connect", _fake_connect)

    # Case 1: far-future eligible_at -> cached in-process for detail TTL, HTTP Cache-Control stays no-store.
    future = datetime.now(timezone.utc) + timedelta(hours=12)
    monkeypatch.setattr(
        "storage.visibility.reveal_eligibility",
        lambda _c, _sid: RevealEligibility(
            submission_id=102, campaign_id="testnet-cxr-01", sha256=sha, code_sha256=csha,
            already_revealed=False, revealed_at=None, public_object_key=None,
            pin_repo="org/secret", pin_revision="1" * 40, pin_public=False,
            first_round_id=10, first_round_settled_at=future - timedelta(hours=48),
            leader_quality=0.8, delay_s=172800, fast_reveal=False,
            eligible_at=future, is_due=False,
        ),
    )
    client = TestClient(server.app)

    r1 = client.get(f"/v1/campaigns/testnet-cxr-01/submissions/{sha}/solution")
    r2 = client.get(f"/v1/campaigns/testnet-cxr-01/submissions/{sha}/solution")
    assert r1.status_code == 200 and r2.status_code == 200
    assert r1.headers["cache-control"] == "no-store"
    assert r2.headers["cache-control"] == "no-store"
    assert r1.headers["x-cache"] == "MISS" and r2.headers["x-cache"] == "HIT"
    assert connect_calls[0] == 1

    # ?raw=1 ALWAYS bypasses cache and still hits DB + returns 403 before reveal.
    r_raw = client.get(f"/v1/campaigns/testnet-cxr-01/submissions/{sha}/solution?raw=1")
    assert r_raw.status_code == 403
    assert connect_calls[0] == 2

    # Case 2: eligible_at already elapsed -> NOT cached (ttl_s=0) so reveal wake timer sees fresh state.
    server.reset_response_cache()
    past = datetime.now(timezone.utc) - timedelta(seconds=5)
    monkeypatch.setattr(
        "storage.visibility.reveal_eligibility",
        lambda _c, _sid: RevealEligibility(
            submission_id=102, campaign_id="testnet-cxr-01", sha256=sha, code_sha256=csha,
            already_revealed=False, revealed_at=None, public_object_key=None,
            pin_repo="org/secret", pin_revision="1" * 40, pin_public=False,
            first_round_id=10, first_round_settled_at=past - timedelta(hours=48),
            leader_quality=0.8, delay_s=172800, fast_reveal=False,
            eligible_at=past, is_due=True,
        ),
    )
    before = connect_calls[0]
    p1 = client.get(f"/v1/campaigns/testnet-cxr-01/submissions/{sha}/solution")
    p2 = client.get(f"/v1/campaigns/testnet-cxr-01/submissions/{sha}/solution")
    assert p1.headers["x-cache"] == "MISS" and p2.headers["x-cache"] == "MISS"
    assert connect_calls[0] - before == 2


def test_logs_dynamic_ttl_partial_vs_complete(monkeypatch) -> None:
    sha = "sha256:" + "e" * 64
    log_rows: list[dict[str, Any]] = [{"id": 7, "kind": "build", "body": "pip ok"}]

    class _LogConn:
        def execute(self, _q: str, _p: tuple[Any, ...] = ()):
            return _Cursor(log_rows)

    @contextmanager
    def _fake_connect(*_a, **_kw):
        yield _LogConn()

    monkeypatch.setattr(server, "connect", _fake_connect)
    client = TestClient(server.app)

    # Partial logs (build only) -> live TTL (10s).
    r_partial = client.get(f"/v1/submissions/{sha}/logs")
    assert r_partial.status_code == 200
    assert r_partial.headers["cache-control"] == "public, max-age=10"

    # Both build and qualification logs present -> settled TTL (300s).
    server.reset_response_cache()
    log_rows.append({"id": 7, "kind": "qualification", "body": "load 1.1s"})
    r_full = client.get(f"/v1/submissions/{sha}/logs")
    assert r_full.status_code == 200
    assert r_full.headers["cache-control"] == "public, max-age=300"


def test_cache_kill_switch_and_default_rate_limit(monkeypatch) -> None:
    assert config.settings().api_rate_limit_read_per_min == 600

    fx = _build_synthetic_round_fixture()
    ev_conn = _EvidenceApiConn({10: fx}, fx["campaign"], [], {})
    connect_calls = [0]

    @contextmanager
    def _counted_connect(*_a, **_kw):
        connect_calls[0] += 1
        yield ev_conn

    monkeypatch.setattr(server, "connect", _counted_connect)
    monkeypatch.setenv("RADIANT_API_CACHE_ENABLED", "0")
    client = TestClient(server.app)

    r1 = client.get("/v1/campaigns/testnet-cxr-001")
    r2 = client.get("/v1/campaigns/testnet-cxr-001")
    assert r1.status_code == 200 and r2.status_code == 200
    assert r1.headers["x-cache"] == "BYPASS" and r2.headers["x-cache"] == "BYPASS"
    assert connect_calls[0] == 2


def test_campaign_round_evidence_caches_settled_response(monkeypatch) -> None:
    fx = _build_synthetic_round_fixture(round_id=10, round_ordinal=1, challenger_better=True)
    cid = fx["manifest"]["campaign_id"]
    ev_conn = _EvidenceApiConn({10: fx}, fx["campaign"], [], {})
    connect_calls = [0]

    @contextmanager
    def _counted_connect(*_a, **_kw):
        connect_calls[0] += 1
        yield ev_conn

    monkeypatch.setattr(server, "connect", _counted_connect)
    server.reset_response_cache()
    client = TestClient(server.app)

    r1 = client.get(f"/v1/campaigns/{cid}/rounds/1/evidence")
    r2 = client.get(f"/v1/campaigns/{cid}/rounds/1/evidence")
    assert r1.status_code == 200 and r2.status_code == 200
    assert r1.headers["cache-control"] == "public, max-age=30"
    assert r2.headers["cache-control"] == "public, max-age=30"
    assert r1.headers["x-cache"] == "MISS" and r2.headers["x-cache"] == "HIT"
    assert connect_calls[0] == 1
