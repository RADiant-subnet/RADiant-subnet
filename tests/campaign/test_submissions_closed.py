"""End-to-end unit tests for the ``submissions_closed`` campaign lifecycle phase.

Covers:
  - SQL migration 0006 presence & definitions
  - API response ``accepting_submissions``, ``?fresh=1`` cache bypass, and upload 400 rejection
  - Watcher intake rejection of new commitments while ``submissions_closed``
  - Gate worker ``g0_identity`` draining already-ingested submissions (rejecting ``closed``/``archived``)
  - Round trigger draining queued challengers (and flushing partial queue once no pending/gating remain)
  - Weight vector continuing linear decay down to ``floor_weight`` until ``closed``
  - Recomputing auditor verifying ``submissions_closed`` campaigns and catching omissions
  - CLI support (``campaign.set_status``, ``campaign.set_emission_rule``)
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import pytest

from api import server
from campaign import set_emission_rule, set_status, store
from campaign.models import ACTIVE_CAMPAIGN_STATUSES, CAMPAIGN_STATUSES, SUBMISSION_ACCEPTING_STATUSES
import config
from chain.commitment import SolutionCommitment
from chain.watcher import ingest
from db import migrate
from radiant_sdk import reasons as R
from round.create import trigger_round
from scripts import auditor
from tests.api.test_r75_evidence_and_audit import _EvidenceApiConn, _build_synthetic_round_fixture
from tests.campaign.test_set_emission_rule import _sample_campaign_row
from tests.round.test_r6_hardening import _FakeCur, _FakeRoundDB
from tests.weights.test_r7_weights_reveal import _FakeWeightsConn
from tests.worker.test_pipeline_unit import _FakeConn
from weights.build import _allocate_weights, build_weight_vector, linear_decay_share
from worker.pipeline import Run, g0_identity


def test_status_constants_and_migration_0006_present():
    assert CAMPAIGN_STATUSES == ("draft", "open", "submissions_closed", "closed", "archived")
    assert SUBMISSION_ACCEPTING_STATUSES == frozenset({"open"})
    assert ACTIVE_CAMPAIGN_STATUSES == frozenset({"open", "submissions_closed"})

    files = {ver: sql for ver, _sha, sql in migrate.migration_files()}
    assert "0006_campaign_submissions_closed" in files
    sql = files["0006_campaign_submissions_closed"]
    assert "CHECK (status IN ('draft', 'open', 'submissions_closed', 'closed', 'archived'))" in sql
    assert "radiant_campaign_guard()" in sql
    assert "radiant_emission_sum_guard()" in sql
    assert "status IN ('open', 'submissions_closed')" in sql


def test_api_campaign_accepting_submissions_fresh_bypass_and_upload_rejection(monkeypatch):
    t0 = datetime(2026, 12, 15, 0, 0, tzinfo=timezone.utc)
    camp = {
        **_sample_campaign_row("testnet-cxr-02", status="open", decay_blocks=28_800),
        "created_at": t0,
        "updated_at": t0,
    }

    @contextmanager
    def _fake_connect(*_a, **_kw):
        yield object()

    monkeypatch.setattr(server, "connect", _fake_connect)
    monkeypatch.setattr(server.store, "get_campaign", lambda _conn, cid: camp if cid == camp["id"] else None)
    monkeypatch.setattr(server.store, "list_campaigns", lambda _conn: [camp])

    client = TestClient(server.app)

    # Initial cached read sees open + accepting_submissions=True.
    r1 = client.get(f"/v1/campaigns/{camp['id']}")
    assert r1.status_code == 200
    assert r1.headers["x-cache"] == "MISS"
    assert r1.json()["status"] == "open"
    assert r1.json()["accepting_submissions"] is True

    # Owner manually switches campaign to submissions_closed in SQL editor.
    camp["status"] = "submissions_closed"

    # Default cached route still serves the cached snapshot until TTL expires...
    r_cached = client.get(f"/v1/campaigns/{camp['id']}")
    assert r_cached.headers["x-cache"] == "HIT"
    assert r_cached.json()["status"] == "open"

    # ...while ?fresh=1 bypasses the cache immediately with Cache-Control: no-store.
    r_fresh = client.get(f"/v1/campaigns/{camp['id']}", params={"fresh": "1"})
    assert r_fresh.status_code == 200
    assert r_fresh.headers["x-cache"] == "BYPASS"
    assert r_fresh.headers["cache-control"] == "no-store"
    assert r_fresh.json()["status"] == "submissions_closed"
    assert r_fresh.json()["accepting_submissions"] is False

    # POST /v1/uploads/solution rejects submissions_closed with HTTP 400.
    monkeypatch.setattr("storage.upload_auth.verify_upload_request", lambda fields, sig, s: 120)
    up = client.post(
        "/v1/uploads/solution",
        json={
            "campaign_id": camp["id"],
            "hotkey": "5GZ9S5qgBrHCMr3kdvQ8hXdpZqz9D4eW7xvYxpRQHoVUuGKi",
            "sha256": "sha256:" + "a" * 64,
            "code_sha256": "sha256:" + "b" * 64,
            "size_bytes": 1024,
            "upload_id": "00000000-0000-0000-0000-000000000001",
            "expires_at": int(datetime(2099, 1, 1, tzinfo=timezone.utc).timestamp()),
            "network": "test",
            "netuid": 706,
            "signature": "0" * 128,
        },
    )
    assert up.status_code == 400
    assert "not accepting new submissions" in up.json()["detail"]
    assert "submissions_closed" in up.json()["detail"]


def test_watcher_ingest_rejects_new_commitments_when_submissions_closed(monkeypatch):
    recorded: list[str] = []
    monkeypatch.setattr(store, "rejection_reason", lambda _c, _com: None)
    monkeypatch.setattr(store, "get_campaign", lambda _c, cid: {
        "id": cid,
        "status": "submissions_closed",
        "opened_at_block": 100,
        "submission_fee_history": [{"amount_tao": "0", "recipient": "5Owner", "effective_from_block": 0}],
        "manifest": {"limits": {"max_solution_zip_mb": 10, "max_solution_unzipped_mb": 50}},
    })
    monkeypatch.setattr(store, "record_rejection", lambda _c, _com, reason: recorded.append(reason))
    monkeypatch.setattr(store, "insert_submission", lambda *a, **kw: pytest.fail("must not ingest"))

    com = SolutionCommitment(
        uid=1,
        hotkey="5GZ9S5qgBrHCMr3kdvQ8hXdpZqz9D4eW7xvYxpRQHoVUuGKi",
        coldkey="5Cold",
        commit_block=200,
        campaign_id="testnet-cxr-02",
        sha256="sha256:" + "a" * 64,
        code_sha256="sha256:" + "b" * 64,
        object_key="radiant/private/campaigns/testnet-cxr-02/solutions/5GZ9S5qgBrHCMr3kdvQ8hXdpZqz9D4eW7xvYxpRQHoVUuGKi/u.zip",
        raw="r1|...",
    )
    s = config.Settings.from_env({"RADIANT_S3_PREFIX": "radiant"})
    res = ingest(None, com, fetch_block=None, fetch_object=lambda k, cap: pytest.fail("must not fetch"), s=s)
    assert res.submission_id is None
    assert res.reason == "campaign_not_open"
    assert recorded == ["campaign_not_open"]


def test_g0_identity_drains_submissions_closed_and_rejects_closed_or_archived(tmp_path: Path, monkeypatch):
    lease = datetime(2026, 12, 15, 12, 0, tzinfo=timezone.utc)
    conn = _FakeConn(lease_owned=True, lease_val=lease)
    monkeypatch.setattr("worker.pipeline.store.registration", lambda _c, _hk: (True, True))

    sub = {"id": 11, "campaign_id": "c1", "hotkey": "5HK", "state": "gating"}

    # submissions_closed allows already-ingested submissions to pass g0.
    run_draining = Run(sub=sub, campaign={"id": "c1", "status": "submissions_closed"}, scratch=tmp_path, lease_until=lease)
    g0_identity(conn, run_draining)
    assert any("INSERT INTO submission_events" in sql and params[1] == "identity_ok" for sql, params in conn.queries)

    # closed and archived reject with CAMPAIGN_NOT_OPEN.
    for blocked in ("closed", "archived", "draft"):
        run_blocked = Run(sub=sub, campaign={"id": "c1", "status": blocked}, scratch=tmp_path, lease_until=lease)
        with pytest.raises(R.SolutionRejected) as exc:
            g0_identity(conn, run_blocked)
        assert exc.value.code == R.CAMPAIGN_NOT_OPEN


class _DrainableRoundDB(_FakeRoundDB):
    """Extends _FakeRoundDB to handle the submissions_closed in-flight check query."""

    def execute(self, query: str, params: tuple[Any, ...] = ()) -> _FakeCur:
        q = " ".join(query.split())
        if "state IN ('pending', 'gating')" in q and "FROM submissions" in q:
            cid, ts_now = params[0], params[1]
            hits = [
                {"1": 1}
                for s in self.submissions.values()
                if s["campaign_id"] == cid
                and (
                    s["state"] in ("pending", "gating")
                    or (s["state"] == "queued" and s.get("next_attempt_at") is not None and s["next_attempt_at"] > ts_now)
                )
            ]
            return _FakeCur(hits[:1])
        return super().execute(query, params)


def test_trigger_round_drains_submissions_closed_queue():
    db = _DrainableRoundDB()
    db.campaigns["cxr-01"]["status"] = "submissions_closed"
    db.campaigns["cxr-01"]["manifest"]["rounds"]["round_size"] = 5
    db.campaigns["cxr-01"]["manifest"]["rounds"]["round_max_wait_s"] = 3600

    t0 = db.t0
    # 1 queued challenger (< round_size=5) + 1 still gating -> wait for the gating one first.
    db.submissions[1] = {
        "id": 1, "campaign_id": "cxr-01", "hotkey": "5HK1", "gpu": "T4",
        "cpus": 4, "memory_mib": 16384, "qualification": {}, "state": "queued",
        "commit_block": 100, "next_attempt_at": None, "updated_at": t0, "created_at": t0, "infra_failures": 0,
    }
    db.submissions[2] = {
        "id": 2, "campaign_id": "cxr-01", "hotkey": "5HK2", "gpu": "T4",
        "cpus": 4, "memory_mib": 16384, "qualification": {}, "state": "gating",
        "commit_block": 101, "next_attempt_at": None, "updated_at": t0, "created_at": t0, "infra_failures": 0,
    }

    r_wait = trigger_round(
        db, "cxr-01", max_rounds_per_24h=2, seed_block=500, seed_block_hash="0x01",
        now=t0 + timedelta(seconds=60),
    )
    assert r_wait is None

    # Once submission 2 finishes gating into queued, zero pending/gating remain -> flushes immediately!
    db.submissions[2]["state"] = "queued"
    r_drain = trigger_round(
        db, "cxr-01", max_rounds_per_24h=2, seed_block=501, seed_block_hash="0x02",
        now=t0 + timedelta(seconds=120),
    )
    assert r_drain is not None
    assert r_drain.challenger_submission_ids == (1, 2)

    # Mark round completed and challengers scored -> empty queue never triggers another round.
    db.rounds[r_drain.round_id]["status"] = "completed"
    db.submissions[1]["state"] = "scored"
    db.submissions[2]["state"] = "scored"
    assert trigger_round(
        db, "cxr-01", max_rounds_per_24h=2, seed_block=502, seed_block_hash="0x03",
        now=t0 + timedelta(hours=48),
    ) is None


def test_weights_pay_decaying_emissions_down_to_floor_during_submissions_closed_until_closed():
    em = {
        "name": "linear_decay",
        "start_weight": 0.10,
        "floor_weight": 0.02,
        "decay_blocks": 28_800,
    }
    leader = {
        "id": 10, "campaign_id": "c-winddown", "round_id": 2, "submission_id": 101,
        "hotkey": "5HK_CROWN", "event": "overtaken", "won_at_block": 1000,
        "is_seed_leader": False, "score": 0.85, "quality": 0.88,
    }
    campaigns = [{"id": "c-winddown", "status": "submissions_closed", "manifest": {"emission_rule": em}}]
    conn = _FakeWeightsConn(
        campaigns=campaigns,
        leaders={"c-winddown": leader},
        registered={"5HK_CROWN": 7},
    )

    # Halfway through decay (14_400 blocks held) -> 0.06
    vec_mid = build_weight_vector(conn, current_block=15_400, burn_uid=0)
    assert vec_mid.weights == {0: pytest.approx(0.94), 7: pytest.approx(0.06)}

    # Past full decay window (worst case: unchallenged past 28_800 blocks) -> floor_weight (0.02)
    vec_floor = build_weight_vector(conn, current_block=100_000, burn_uid=0)
    assert vec_floor.weights == {0: pytest.approx(0.98), 7: pytest.approx(0.02)}
    assert vec_floor.breakdown[0]["status"] == "active"
    assert vec_floor.breakdown[0]["emission_share"] == pytest.approx(0.02)

    # Once moved to 'closed', emissions stop immediately and burn gets 1.0.
    campaigns[0]["status"] = "closed"
    vec_closed = build_weight_vector(conn, current_block=100_100, burn_uid=0)
    assert vec_closed.weights == {0: 1.0}
    assert vec_closed.breakdown == []


def test_auditor_verifies_submissions_closed_floor_emissions_and_catches_omission(monkeypatch):
    import copy

    t0 = datetime(2026, 12, 15, 0, 0, tzinfo=timezone.utc)
    fx = _build_synthetic_round_fixture(
        round_id=20,
        round_ordinal=1,
        seed_block=8_550_000,
        leader_sub=101,
        challenger_sub=102,
        challenger_better=True,
    )
    camp = copy.deepcopy(fx["campaign"])
    camp["status"] = "submissions_closed"
    camp["created_at"] = t0
    camp["updated_at"] = t0
    winner_hk = fx["entries"][0]["hotkey"]
    history = [{
        "id": 1,
        "campaign_id": camp["id"],
        "round_id": 20,
        "round_ordinal": 1,
        "submission_id": 102,
        "sha256": "sha256:" + "a" * 64,
        "hotkey": winner_hk,
        "event": "overtaken",
        "won_at_block": 8_550_000,
        "is_seed_leader": False,
        "score": fx["scored"][102].final_score,
        "quality": fx["decision"].leader_quality,
        "created_at": t0,
    }]
    decay_blocks = int(camp["manifest"]["emission_rule"]["decay_blocks"])
    # Hold strictly past decay_blocks -> decayed all the way to floor_weight (0.02)
    blocks_held = decay_blocks + 10_000
    owner_block = 8_550_000 + blocks_held
    floor_share = linear_decay_share(camp["manifest"]["emission_rule"], blocks_held)
    assert floor_share == pytest.approx(camp["manifest"]["emission_rule"]["floor_weight"])
    weights = _allocate_weights({7: floor_share}, burn_uid=0)
    weight_set = {
        "id": 201,
        "block_number": owner_block,
        "burn_uid": 0,
        "weights_json": {str(u): w for u, w in weights.items()},
        "breakdown_json": [{
            "campaign_id": camp["id"],
            "status": "active",
            "leader_history_id": 1,
            "submission_id": 102,
            "hotkey": winner_hk,
            "uid": 7,
            "won_at_block": 8_550_000,
            "blocks_held": blocks_held,
            "emission_share": round(floor_share, 6),
        }],
        "set_on_chain": True,
        "tx_hash": "0xfloor",
        "created_at": t0,
    }

    api_conn = _EvidenceApiConn({20: fx}, camp, history, weight_set)

    @contextmanager
    def _fake_connect(*_a, **_kw):
        yield api_conn

    monkeypatch.setattr(server, "connect", _fake_connect)
    client = TestClient(server.app)

    def _get_json(url: str) -> Any:
        path = url.split("https://api.radiant.test", 1)[1]
        resp = client.get(path)
        assert resp.status_code == 200, f"GET {path} -> {resp.status_code}: {resp.text}"
        return resp.json()

    verified = auditor.audit_owner_weights(
        "https://api.radiant.test",
        uid_by_hotkey={winner_hk: 7},
        expected_burn_uid=0,
        get_json=_get_json,
    )
    assert verified["verified"] is True
    assert verified["weights"][7] == pytest.approx(0.02)
    assert verified["weights"][0] == pytest.approx(0.98)

    # If the owner omits a submissions_closed campaign from breakdown, auditor must fail closed.
    api_conn.weight_set = {
        **weight_set,
        "weights_json": {"0": 1.0},
        "breakdown_json": [],
    }
    server.reset_response_cache()
    with pytest.raises(auditor.AuditMismatchError, match="active campaigns missing"):
        auditor.audit_owner_weights(
            "https://api.radiant.test",
            uid_by_hotkey={winner_hk: 7},
            expected_burn_uid=0,
            get_json=_get_json,
        )


def test_cli_set_status_and_set_emission_rule_support_submissions_closed(monkeypatch, capsys):
    @contextmanager
    def _fake_connect(*_a, **_kw):
        yield object()

    called: list[tuple[str, str]] = []
    monkeypatch.setattr(set_status, "connect", _fake_connect)
    monkeypatch.setattr(
        set_status.store,
        "set_status",
        lambda _conn, cid, status, opened_at_block=None: (called.append((cid, status)), {"id": cid, "status": status})[1],
    )
    assert set_status.main(["testnet-cxr-02", "submissions_closed"]) == 0
    assert called == [("testnet-cxr-02", "submissions_closed")]
    assert "testnet-cxr-02 is now submissions_closed" in capsys.readouterr().out

    row = _sample_campaign_row("testnet-cxr-02", status="submissions_closed", decay_blocks=28_800)
    monkeypatch.setattr(set_emission_rule, "connect", _fake_connect)
    monkeypatch.setattr(set_emission_rule.store, "update_emission_rule", lambda *a, **kw: row)
    assert set_emission_rule.main(["testnet-cxr-02", "--decay-blocks", "28800"]) == 0
    err = capsys.readouterr().err
    assert "immediately restart radiant-weights and radiant-api" in err


def test_trigger_round_refreshes_queued_rows_after_inflight_check_during_drain():
    """If submission B finishes gating between initial queued read and inflight check, B joins the final round."""

    class _RacingDrainDB(_DrainableRoundDB):
        def __init__(self) -> None:
            super().__init__()
            self._raced = False

        def execute(self, query: str, params: tuple[Any, ...] = ()) -> _FakeCur:
            q = " ".join(query.split())
            if not self._raced and "state IN ('pending', 'gating')" in q and "FROM submissions" in q:
                # Simulate gate worker committing submission 2 from gating -> queued right before inflight check.
                self._raced = True
                self.submissions[2]["state"] = "queued"
            return super().execute(query, params)

    db = _RacingDrainDB()
    db.campaigns["cxr-01"]["status"] = "submissions_closed"
    db.campaigns["cxr-01"]["manifest"]["rounds"]["round_size"] = 5
    db.campaigns["cxr-01"]["manifest"]["rounds"]["round_max_wait_s"] = 3600

    t0 = db.t0
    db.submissions[1] = {
        "id": 1, "campaign_id": "cxr-01", "hotkey": "5HK1", "gpu": "T4",
        "cpus": 4, "memory_mib": 16384, "qualification": {}, "state": "queued",
        "commit_block": 100, "next_attempt_at": None, "updated_at": t0, "created_at": t0, "infra_failures": 0,
    }
    db.submissions[2] = {
        "id": 2, "campaign_id": "cxr-01", "hotkey": "5HK2", "gpu": "T4",
        "cpus": 4, "memory_mib": 16384, "qualification": {}, "state": "gating",
        "commit_block": 101, "next_attempt_at": None, "updated_at": t0, "created_at": t0, "infra_failures": 0,
    }

    r_drain = trigger_round(
        db, "cxr-01", max_rounds_per_24h=1, seed_block=600, seed_block_hash="0x06",
        now=t0 + timedelta(seconds=30),
    )
    assert r_drain is not None
    assert r_drain.challenger_submission_ids == (1, 2)


def test_watcher_ingest_rechecks_campaign_status_after_fetch_before_insert(monkeypatch):
    import hashlib

    recorded: list[str] = []
    camp = {
        "id": "testnet-cxr-02",
        "status": "open",
        "opened_at_block": 100,
        "submission_fee_history": [{"amount_tao": "0", "recipient": "5Owner", "effective_from_block": 0}],
        "manifest": {"limits": {"max_solution_zip_mb": 10, "max_solution_unzipped_mb": 50}},
    }
    monkeypatch.setattr(store, "rejection_reason", lambda _c, _com: None)
    monkeypatch.setattr(store, "get_campaign", lambda _c, cid: dict(camp))
    monkeypatch.setattr(store, "get_submission", lambda _c, cid, sha: None)
    monkeypatch.setattr(store, "record_rejection", lambda _c, _com, reason: recorded.append(reason))
    monkeypatch.setattr(store, "insert_submission", lambda *a, **kw: pytest.fail("must not insert after close"))

    payload = b"zip-bytes"
    com = SolutionCommitment(
        uid=1,
        hotkey="5GZ9S5qgBrHCMr3kdvQ8hXdpZqz9D4eW7xvYxpRQHoVUuGKi",
        coldkey="5Cold",
        commit_block=200,
        campaign_id="testnet-cxr-02",
        sha256="sha256:" + hashlib.sha256(payload).hexdigest(),
        code_sha256="sha256:" + "b" * 64,
        object_key=(
            "radiant/private/campaigns/testnet-cxr-02/solutions/"
            "5GZ9S5qgBrHCMr3kdvQ8hXdpZqz9D4eW7xvYxpRQHoVUuGKi/"
            "00000000-0000-0000-0000-000000000001.zip"
        ),
        raw="r1|...",
    )

    fetched = []

    def fetch_during_close(_key, _cap):
        # Owner switches campaign to submissions_closed while S3 fetch is running.
        fetched.append(True)
        camp["status"] = "submissions_closed"
        return payload

    s = config.Settings.from_env({"RADIANT_S3_PREFIX": "radiant"})
    res = ingest(None, com, fetch_block=None, fetch_object=fetch_during_close, s=s)
    assert fetched == [True]
    assert res.submission_id is None
    assert res.reason == "campaign_not_open"
    assert recorded == ["campaign_not_open"]


def test_api_fresh_read_uses_tighter_rate_limit_bucket(monkeypatch):
    t0 = datetime(2026, 12, 15, 0, 0, tzinfo=timezone.utc)
    camp = {
        **_sample_campaign_row("testnet-cxr-02", status="open", decay_blocks=28_800),
        "created_at": t0,
        "updated_at": t0,
    }

    @contextmanager
    def _fake_connect(*_a, **_kw):
        yield object()

    monkeypatch.setattr(server, "connect", _fake_connect)
    monkeypatch.setattr(server.store, "get_campaign", lambda _conn, cid: camp if cid == camp["id"] else None)
    monkeypatch.setenv("RADIANT_API_RATE_LIMIT_WRITE_PER_MIN", "2")
    monkeypatch.setenv("RADIANT_API_RATE_LIMIT_READ_PER_MIN", "100")

    client = TestClient(server.app)
    assert client.get(f"/v1/campaigns/{camp['id']}", params={"fresh": "1"}).status_code == 200
    assert client.get(f"/v1/campaigns/{camp['id']}", params={"fresh": "1"}).status_code == 200
    r3 = client.get(f"/v1/campaigns/{camp['id']}", params={"fresh": "1"})
    assert r3.status_code == 429
    assert "fresh_read" in r3.json()["detail"]
    # Normal cached read remains unaffected in the separate read bucket.
    assert client.get(f"/v1/campaigns/{camp['id']}").status_code == 200
