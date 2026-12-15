"""Unit tests for R7: emissions/weights, auditor, reveal engine, HF visibility, and SDK fork."""

from __future__ import annotations

import hashlib
import json
import sys
import types
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from build.hf_pin import make_public
from chain.weights import validate_weight_vector
from radiant_sdk.checks import code_sha256
from radiant_sdk.cli import main as sdk_main
from radiant_sdk.packaging import deterministic_zip, fork_revealed
from scripts import auditor
from storage.visibility import (
    RevealIntegrityError,
    publish_reveal,
    reveal_eligibility,
    verify_stripped_zip,
)
from weights.build import build_weight_vector, linear_decay_share


# ── Fake DB helpers for pure unit tests (no Postgres container needed) ──────

class _FakeCursor:
    def __init__(self, rows: list[dict[str, Any]] | None = None) -> None:
        self._rows = list(rows or [])

    def fetchone(self) -> dict[str, Any] | None:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> list[dict[str, Any]]:
        return list(self._rows)


class _FakeWeightsConn:
    """Minimal in-memory SQL responder for weights.build.build_weight_vector."""

    def __init__(
        self,
        *,
        campaigns: list[dict[str, Any]],
        leaders: dict[str, dict[str, Any] | None],
        registered: dict[str, int],
        disqualified: set[tuple[str, str]] | None = None,
    ) -> None:
        self.campaigns = campaigns
        self.leaders = leaders
        self.registered = registered
        self.disqualified = disqualified or set()
        self.inserted_weight_sets: list[dict[str, Any]] = []

    def execute(self, query: str, params: tuple[Any, ...] = ()) -> _FakeCursor:
        q = " ".join(query.split())
        if "FROM campaigns" in q:
            if "WHERE id = %s" in q:
                return _FakeCursor([c for c in self.campaigns if c["id"] == params[0]])
            return _FakeCursor(self.campaigns)
        if "FROM leader_history" in q:
            cid = params[0]
            row = self.leaders.get(cid)
            return _FakeCursor([row] if row else [])
        if "FROM registered_hotkeys" in q:
            return _FakeCursor([{"hotkey": hk, "uid": uid} for hk, uid in self.registered.items()])
        if "FROM campaign_disqualifications" in q:
            cid, hk = params[0], params[1]
            return _FakeCursor([{"reason": "cheating"}] if (cid, hk) in self.disqualified else [])
        if q.startswith("INSERT INTO weight_sets"):
            rec = {
                "id": len(self.inserted_weight_sets) + 1,
                "block_number": params[0],
                "burn_uid": params[1],
                "weights_json": params[2],
                "breakdown_json": params[3],
            }
            self.inserted_weight_sets.append(rec)
            return _FakeCursor([{"id": rec["id"]}])
        raise AssertionError(f"Unexpected SQL in _FakeWeightsConn: {q}")


class _FakeRevealConn:
    """Minimal in-memory SQL responder for storage.visibility."""

    def __init__(
        self,
        *,
        sub: dict[str, Any],
        campaign: dict[str, Any],
        first_round: dict[str, Any] | None,
    ) -> None:
        self.sub = dict(sub)
        self.campaign = dict(campaign)
        self.first_round = dict(first_round) if first_round else None
        self.events: list[tuple[int, str, Any]] = []

    @contextmanager
    def transaction(self):
        yield

    def execute(self, query: str, params: tuple[Any, ...] = ()) -> _FakeCursor:
        q = " ".join(query.split())
        if "pg_advisory_xact_lock" in q:
            return _FakeCursor([])
        if "SELECT id, lease_until FROM submissions WHERE id = %s FOR UPDATE" in q:
            if params[0] != self.sub["id"]:
                return _FakeCursor([])
            return _FakeCursor([{"id": self.sub["id"], "lease_until": self.sub.get("lease_until")}])
        if "SELECT id FROM submissions WHERE id = %s FOR UPDATE" in q:
            return _FakeCursor([{"id": self.sub["id"]}] if params[0] == self.sub["id"] else [])
        if "SELECT s.id, s.campaign_id, s.sha256" in q:
            if params[0] != self.sub["id"]:
                return _FakeCursor([])
            return _FakeCursor([{**self.sub, "visibility": self.campaign["visibility"]}])
        if "SELECT r.id AS round_id, r.settled_at, r.leader_quality" in q:
            if self.first_round is None or self.first_round.get("status") != "completed":
                return _FakeCursor([])
            if self.first_round.get("entry_status") not in ("scored", "failed"):
                return _FakeCursor([])
            return _FakeCursor([self.first_round])
        if "SELECT s.stripped_object_key, c.manifest" in q:
            return _FakeCursor([{
                "stripped_object_key": self.sub.get("stripped_object_key"),
                "manifest": self.campaign["manifest"],
            }])
        if q.startswith("UPDATE submissions SET lease_until = NULL"):
            if self.sub.get("revealed_at") is None and self.sub.get("lease_until") == params[1]:
                self.sub["lease_until"] = None
            return _FakeCursor([])
        if q.startswith("UPDATE submissions SET lease_until = %s"):
            if self.sub.get("revealed_at") is None:
                self.sub["lease_until"] = params[0]
            return _FakeCursor([])
        if q.startswith("UPDATE submissions SET public_object_key = NULL"):
            cur = _FakeCursor([])
            cur.rowcount = 0
            if self.sub.get("revealed_at") is None:
                if "lease_until = %s" not in q or self.sub.get("lease_until") == params[1]:
                    self.sub["public_object_key"] = None
                    self.sub["lease_until"] = None
                    cur.rowcount = 1
            return cur
        if q.startswith("UPDATE submissions SET public_object_key = %s"):
            if self.sub.get("revealed_at") is None:
                self.sub["public_object_key"] = params[0]
                if "lease_until = %s" in q:
                    self.sub["lease_until"] = params[1]
            return _FakeCursor([])
        if q.startswith("UPDATE submissions SET revealed_at ="):
            if self.sub.get("revealed_at") is not None:
                return _FakeCursor([])
            if "lease_until = %s" in q and self.sub.get("lease_until") != params[4]:
                return _FakeCursor([])
            self.sub["revealed_at"] = params[0]
            self.sub["public_object_key"] = params[1]
            self.sub["pin_public"] = params[2]
            self.sub["lease_until"] = None
            return _FakeCursor([{"id": self.sub["id"]}])
        if q.startswith("INSERT INTO submission_events"):
            self.events.append((params[0], "revealed", params[1]))
            return _FakeCursor([])
        raise AssertionError(f"Unexpected SQL in _FakeRevealConn: {q}")


# ── 1. Linear decay & weight vector tests ───────────────────────────────────

def test_linear_decay_share_boundaries() -> None:
    cfg = {
        "name": "linear_decay",
        "start_weight": 0.10,
        "floor_weight": 0.02,
        "decay_blocks": 201600,
    }
    assert linear_decay_share(cfg, 0) == pytest.approx(0.10)
    assert linear_decay_share(cfg, -50) == pytest.approx(0.10)
    assert linear_decay_share(cfg, 100800) == pytest.approx(0.06)
    assert linear_decay_share(cfg, 201600) == pytest.approx(0.02)
    assert linear_decay_share(cfg, 999999) == pytest.approx(0.02)
    assert linear_decay_share({**cfg, "decay_blocks": 0}, 0) == pytest.approx(0.10)
    with pytest.raises(ValueError, match="unsupported emission rule"):
        linear_decay_share({"name": "exponential", "start_weight": 0.1, "floor_weight": 0.02, "decay_blocks": 100}, 100)


def test_build_weight_vector_rules_and_burn() -> None:
    em = {
        "name": "linear_decay",
        "start_weight": 0.10,
        "floor_weight": 0.02,
        "decay_blocks": 201600,
    }
    campaigns = [
        {"id": "c-active", "status": "open", "manifest": {"emission_rule": em}},
        {"id": "c-seed", "status": "open", "manifest": {"emission_rule": em}},
        {"id": "c-dereg", "status": "open", "manifest": {"emission_rule": em}},
        {"id": "c-dq", "status": "open", "manifest": {"emission_rule": em}},
        {"id": "c-vacant", "status": "open", "manifest": {"emission_rule": em}},
        {"id": "c-closed", "status": "closed", "manifest": {"emission_rule": em}},
    ]
    leaders = {
        # Active leader won at block 1000; current block = 101800 -> elapsed 100800 -> 0.06
        "c-active": {
            "id": 10, "campaign_id": "c-active", "round_id": 2, "submission_id": 101,
            "hotkey": "5HK_ACTIVE", "event": "defended", "won_at_block": 1000,
            "is_seed_leader": False, "score": 0.85, "quality": 0.88,
        },
        # Seed leader -> must burn until overtaken
        "c-seed": {
            "id": 11, "campaign_id": "c-seed", "round_id": None, "submission_id": 102,
            "hotkey": "5HK_SEED", "event": "seeded", "won_at_block": 1000,
            "is_seed_leader": True, "score": None, "quality": None,
        },
        # Deregistered hotkey -> must burn
        "c-dereg": {
            "id": 12, "campaign_id": "c-dereg", "round_id": 3, "submission_id": 103,
            "hotkey": "5HK_GONE", "event": "overtaken", "won_at_block": 1000,
            "is_seed_leader": False, "score": 0.80, "quality": 0.80,
        },
        # Disqualified hotkey -> must burn
        "c-dq": {
            "id": 13, "campaign_id": "c-dq", "round_id": 4, "submission_id": 104,
            "hotkey": "5HK_BAD", "event": "overtaken", "won_at_block": 1000,
            "is_seed_leader": False, "score": 0.80, "quality": 0.80,
        },
        "c-vacant": None,
        # Closed campaign should never appear at all
        "c-closed": {
            "id": 14, "campaign_id": "c-closed", "round_id": 5, "submission_id": 105,
            "hotkey": "5HK_CLOSED", "event": "overtaken", "won_at_block": 1000,
            "is_seed_leader": False, "score": 0.99, "quality": 0.99,
        },
    }
    conn = _FakeWeightsConn(
        campaigns=campaigns,
        leaders=leaders,
        registered={"5HK_ACTIVE": 7, "5HK_SEED": 8, "5HK_BAD": 9, "5HK_CLOSED": 10},
        disqualified={("c-dq", "5HK_BAD")},
    )

    vec = build_weight_vector(conn, current_block=101800, burn_uid=0, persist=True)
    assert vec.weight_set_id == 1
    assert vec.weights[7] == pytest.approx(0.06)
    assert vec.weights[0] == pytest.approx(0.94)
    assert sum(vec.weights.values()) == pytest.approx(1.0)
    assert set(vec.weights) == {0, 7}

    by_cid = {b["campaign_id"]: b for b in vec.breakdown}
    assert "c-closed" not in by_cid
    assert by_cid["c-active"]["status"] == "active"
    assert by_cid["c-seed"]["status"] == "burned_seed_leader"
    assert by_cid["c-dereg"]["status"] == "burned_deregistered"
    assert by_cid["c-dq"]["status"] == "burned_disqualified"
    assert by_cid["c-vacant"]["status"] == "vacant"

    # Defending preserves won_at_block: at block 202600 (elapsed 201600), decays to floor 0.02
    vec_floor = build_weight_vector(conn, current_block=202600, burn_uid=0, persist=False)
    assert vec_floor.weights[7] == pytest.approx(0.02)
    assert vec_floor.weights[0] == pytest.approx(0.98)


def test_build_weight_vector_normalizes_when_sum_exceeds_one() -> None:
    em = {"name": "linear_decay", "start_weight": 0.70, "floor_weight": 0.10, "decay_blocks": 1000}
    campaigns = [
        {"id": "c1", "status": "open", "manifest": {"emission_rule": em}},
        {"id": "c2", "status": "open", "manifest": {"emission_rule": em}},
    ]
    leaders = {
        "c1": {"id": 1, "campaign_id": "c1", "round_id": 1, "submission_id": 1, "hotkey": "5HK1",
               "event": "overtaken", "won_at_block": 100, "is_seed_leader": False, "score": 0.9, "quality": 0.9},
        "c2": {"id": 2, "campaign_id": "c2", "round_id": 2, "submission_id": 2, "hotkey": "5HK2",
               "event": "overtaken", "won_at_block": 100, "is_seed_leader": False, "score": 0.9, "quality": 0.9},
    }
    conn = _FakeWeightsConn(campaigns=campaigns, leaders=leaders, registered={"5HK1": 3, "5HK2": 4})
    vec = build_weight_vector(conn, current_block=100, burn_uid=0, persist=False)
    assert vec.weights[3] == pytest.approx(0.5)
    assert vec.weights[4] == pytest.approx(0.5)
    assert 0 not in vec.weights
    assert sum(vec.weights.values()) == pytest.approx(1.0)


def test_validate_weight_vector_and_auditor() -> None:
    clean = validate_weight_vector({0: 0.9, 7: 0.1})
    assert clean == {0: 0.9, 7: 0.1}

    with pytest.raises(ValueError):
        validate_weight_vector({})
    with pytest.raises(ValueError):
        validate_weight_vector({0: -0.1, 1: 1.1})
    with pytest.raises(ValueError):
        validate_weight_vector({0: 0.5, 1: 0.3})

    submitted: list[dict[int, float]] = []
    res = auditor.run_once(
        api_url="http://127.0.0.1:8000",
        network="test",
        netuid=706,
        wallet_name="aud",
        wallet_hotkey="hk",
        dry_run=False,
        fetch_fn=lambda _url: {
            "weight_set_id": 42,
            "block_number": 8549000,
            "burn_uid": 0,
            "weights": {0: 0.92, 7: 0.08},
        },
        submit_fn=lambda **kw: (submitted.append(kw["weights"]) or (True, "0xabc")),
    )
    assert res["set_on_chain"] is True
    assert res["message"] == "0xabc"
    assert submitted == [{0: 0.92, 7: 0.08}]


def test_submit_weights_on_chain_uses_bt_set_weights_intent() -> None:
    from chain.weights import submit_weights_on_chain

    executed: list[Any] = []

    class _FakeResult:
        success = True
        extrinsic_id = "8549001-2"

    class _FakeSubtensor:
        def execute(self, intent: Any, wallet: Any) -> _FakeResult:
            executed.append((intent, wallet))
            return _FakeResult()

    ok, msg = submit_weights_on_chain(
        network="test",
        netuid=706,
        wallet_name="w",
        wallet_hotkey="hk",
        weights={0: 0.9, 7: 0.1},
        subtensor=_FakeSubtensor(),
        wallet="fake-wallet",
    )
    assert ok is True
    assert msg == "8549001-2"
    assert len(executed) == 1
    intent, wallet = executed[0]
    assert type(intent).__name__ == "SetWeights"
    assert intent.netuid == 706
    assert intent.uids == [0, 7]
    assert intent.weights == pytest.approx([0.9, 0.1])
    assert wallet == "fake-wallet"


# ── 2. Reveal engine & HF visibility tests ──────────────────────────────────

def _make_clean_zip() -> tuple[bytes, str, str]:
    files = {
        "radiant_solution.json": b'{"schema_version":1,"gpu":"T4"}\n',
        "requirements.lock": b"# lock\n",
        "model.py": b"def predict(items): return {}\n",
    }
    raw = deterministic_zip(files)
    return raw, "sha256:" + hashlib.sha256(raw).hexdigest(), code_sha256(files)


def test_verify_stripped_zip_blocks_env_and_mismatch() -> None:
    raw, _, csha = _make_clean_zip()
    files = verify_stripped_zip(raw, csha)
    assert "model.py" in files

    # Adding .env must be refused even if someone tampered with the object
    dirty = deterministic_zip({**files, ".env": b"HF_TOKEN=hf_secret\n"})
    with pytest.raises(RevealIntegrityError, match=r"\.env"):
        verify_stripped_zip(dirty, csha)

    # Wrong code_sha256 must be refused
    with pytest.raises(RevealIntegrityError, match="code_sha256 mismatch"):
        verify_stripped_zip(raw, "sha256:" + "0" * 64)


def test_reveal_delays_fast_reveal_void_and_permanence() -> None:
    raw, zsha, csha = _make_clean_zip()
    t0 = datetime(2026, 11, 29, 12, 0, 0, tzinfo=timezone.utc)
    policy = {
        "mode": "public_after_reveal",
        "reveal_delay_s": 172800,  # 48h
        "fast_reveal_quality_threshold": 0.70,
        "fast_reveal_delay_s": 3600,  # 1h
    }
    base_sub = {
        "id": 55,
        "campaign_id": "cxr-01",
        "sha256": zsha,
        "code_sha256": csha,
        "stripped_object_key": "radiant/private/campaigns/cxr-01/solutions/hk/u.code.zip",
        "public_object_key": None,
        "revealed_at": None,
        "pin_repo": "radiant-bittensor/rad-cxr-01-hk-s55",
        "pin_revision": "a" * 40,
        "pin_public": False,
    }
    manifest = {"limits": {"max_solution_zip_mb": 64, "max_solution_unzipped_mb": 256}}

    # Void round never starts clock
    conn_void = _FakeRevealConn(
        sub=base_sub,
        campaign={"visibility": policy, "manifest": manifest},
        first_round={"round_id": 1, "settled_at": t0, "leader_quality": 0.50, "status": "void", "entry_status": "scored"},
    )
    elig = reveal_eligibility(conn_void, 55, now=t0 + timedelta(days=10))
    assert elig is not None and elig.eligible_at is None and elig.is_due is False

    # Private campaign never reveals
    conn_priv = _FakeRevealConn(
        sub=base_sub,
        campaign={"visibility": {"mode": "private"}, "manifest": manifest},
        first_round={"round_id": 1, "settled_at": t0, "leader_quality": 0.50, "status": "completed", "entry_status": "scored"},
    )
    elig = reveal_eligibility(conn_priv, 55, now=t0 + timedelta(days=10))
    assert elig is not None and elig.delay_s is None and elig.is_due is False

    # High quality leader (0.80 >= 0.70) -> standard 48h delay
    conn_std = _FakeRevealConn(
        sub=base_sub,
        campaign={"visibility": policy, "manifest": manifest},
        first_round={"round_id": 1, "settled_at": t0, "leader_quality": 0.80, "status": "completed", "entry_status": "scored"},
    )
    e_before = reveal_eligibility(conn_std, 55, now=t0 + timedelta(hours=47, minutes=59))
    assert e_before is not None and e_before.fast_reveal is False and e_before.is_due is False
    e_at = reveal_eligibility(conn_std, 55, now=t0 + timedelta(hours=48))
    assert e_at is not None and e_at.fast_reveal is False and e_at.is_due is True

    # Low quality leader (0.55 < 0.70) -> fast reveal 1h delay!
    conn_fast = _FakeRevealConn(
        sub=base_sub,
        campaign={"visibility": policy, "manifest": manifest},
        first_round={"round_id": 1, "settled_at": t0, "leader_quality": 0.55, "status": "completed", "entry_status": "scored"},
    )
    e_fast = reveal_eligibility(conn_fast, 55, now=t0 + timedelta(hours=1))
    assert e_fast is not None and e_fast.fast_reveal is True and e_fast.delay_s == 3600 and e_fast.is_due is True

    # Publish reveal: copies verified stripped zip + calls make_public + updates DB + permanence!
    uploaded: dict[str, bytes] = {}
    made_public: list[tuple[str, str | None]] = []
    res = publish_reveal(
        conn_fast,
        55,
        fetch_fn=lambda _k, _cap: raw,
        put_fn=lambda k, b: uploaded.__setitem__(k, b),
        make_public_fn=lambda repo, rev: made_public.append((repo, rev)),
        public_key_fn=lambda cid, sha: f"radiant/public/campaigns/{cid}/solutions/{sha.removeprefix('sha256:')}.code.zip",
        now=t0 + timedelta(hours=1),
    )
    assert res.published is True
    assert res.pin_public is True
    assert made_public == [("radiant-bittensor/rad-cxr-01-hk-s55", "a" * 40)]
    assert res.public_object_key in uploaded
    assert len(conn_fast.events) == 1

    # Permanence: switching campaign visibility to private later does NOT un-reveal it
    conn_fast.campaign["visibility"] = {"mode": "private"}
    e_perm = reveal_eligibility(conn_fast, 55, now=t0 + timedelta(hours=2))
    assert e_perm is not None and e_perm.already_revealed is True and e_perm.pin_public is True
    res_again = publish_reveal(
        conn_fast,
        55,
        fetch_fn=lambda _k, _cap: (_ for _ in ()).throw(AssertionError("should not refetch")),
        put_fn=lambda _k, _b: (_ for _ in ()).throw(AssertionError("should not reupload")),
        make_public_fn=lambda _r, _rev: (_ for _ in ()).throw(AssertionError("should not re-call HF")),
        public_key_fn=lambda cid, sha: "unused",
        now=t0 + timedelta(hours=2),
    )
    assert res_again.published is False and res_again.already_revealed is True


def test_hf_make_public_verifies_visibility_and_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, bool]] = []

    class _FakeInfo:
        def __init__(self, private: bool, sha: str) -> None:
            self.private = private
            self.sha = sha

    class _FakeHfApi:
        next_private = False
        next_sha = "b" * 40

        def __init__(self, token: str) -> None:
            self.token = token

        def update_repo_settings(self, repo_id: str, private: bool, repo_type: str) -> None:
            calls.append((repo_id, private))

        def model_info(self, repo_id: str, revision: str | None = None) -> _FakeInfo:
            return _FakeInfo(self.next_private, self.next_sha)

    fake_mod = types.ModuleType("huggingface_hub")
    fake_mod.HfApi = _FakeHfApi  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_mod)

    out = make_public("radiant-bittensor/rad-test", token="hf_tok", expected_revision="b" * 40)
    assert out == {"repo": "radiant-bittensor/rad-test", "private": False, "sha": "b" * 40}
    assert calls == [("radiant-bittensor/rad-test", False)]

    _FakeHfApi.next_sha = "c" * 40
    with pytest.raises(RuntimeError, match="revision mismatch"):
        make_public("radiant-bittensor/rad-test", token="hf_tok", expected_revision="b" * 40)

    _FakeHfApi.next_private = True
    with pytest.raises(RuntimeError, match="remained private"):
        make_public("radiant-bittensor/rad-test", token="hf_tok")


# ── 3. SDK fork (`radiant-sdk prepare --from <hash>`) tests ─────────────────

def test_sdk_fork_revealed_and_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    raw, zsha, csha = _make_clean_zip()
    meta = {
        "submission_id": 12,
        "campaign_id": "testnet-cxr-01",
        "sha256": zsha,
        "code_sha256": csha,
        "revealed": True,
        "pin_repo": "radiant-bittensor/rad-testnet-cxr-01-hk-s12",
        "pin_revision": "d" * 40,
        "pin_public": True,
    }
    out_dir = tmp_path / "forked"
    forked = fork_revealed(
        zsha,
        "testnet-cxr-01",
        out_dir,
        api_url="http://127.0.0.1:8000",
        fetch_json_fn=lambda _u: meta,
        fetch_bytes_fn=lambda _u: raw,
    )
    assert forked.code_sha256 == csha
    assert (out_dir / "model.py").is_file()
    assert not (out_dir / ".env").exists()
    env_tpl = (out_dir / ".env.template").read_text()
    assert "HF_REPO_ID=radiant-bittensor/rad-testnet-cxr-01-hk-s12" in env_tpl
    assert f"HF_REVISION={'d' * 40}" in env_tpl

    # Non-empty out_dir without --force must fail
    with pytest.raises(ValueError, match="not empty"):
        fork_revealed(
            zsha,
            "testnet-cxr-01",
            out_dir,
            api_url="http://127.0.0.1:8000",
            fetch_json_fn=lambda _u: meta,
            fetch_bytes_fn=lambda _u: raw,
        )

    # Unrevealed submission must fail
    with pytest.raises(ValueError, match="not revealed yet"):
        fork_revealed(
            zsha,
            "testnet-cxr-01",
            tmp_path / "unrev",
            api_url="http://127.0.0.1:8000",
            fetch_json_fn=lambda _u: {**meta, "revealed": False, "eligible_at": "2026-12-01T00:00:00+00:00"},
            fetch_bytes_fn=lambda _u: raw,
        )

    # CLI wiring: `radiant-sdk prepare --from <sha> --campaign <id> --api-url <url> --out <dir>`
    cli_out = tmp_path / "cli-fork"
    monkeypatch.setattr(
        "radiant_sdk.packaging.fork_revealed",
        lambda sha, cid, odir, **kw: fork_revealed(
            sha, cid, odir, api_url=kw["api_url"], force=kw.get("force", False),
            fetch_json_fn=lambda _u: meta, fetch_bytes_fn=lambda _u: raw,
        ),
    )
    rc = sdk_main(["prepare", "--from", zsha, "--campaign", "testnet-cxr-01",
                   "--api-url", "http://127.0.0.1:8000", "--out", str(cli_out)])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["code_sha256"] == csha
    assert (cli_out / ".env.template").is_file()


# ── 4. Regression tests for weight drift, mid-read closure, loop retry, reveal TOCTOU ──

def test_build_weight_vector_negative_rounding_drift_and_zero_uid() -> None:
    em_zero = {"name": "linear_decay", "start_weight": 0.0, "floor_weight": 0.0, "decay_blocks": 1000}
    em_sixth = {"name": "linear_decay", "start_weight": 0.1666666, "floor_weight": 0.1666666, "decay_blocks": 1000}
    campaigns = [{"id": "c0", "status": "open", "manifest": {"emission_rule": em_zero}}] + [
        {"id": f"c{i}", "status": "open", "manifest": {"emission_rule": em_sixth}} for i in range(1, 7)
    ]
    leaders = {
        f"c{i}": {
            "id": i + 1, "campaign_id": f"c{i}", "round_id": i + 1, "submission_id": i + 1,
            "hotkey": f"5HK{i}", "event": "overtaken", "won_at_block": 100,
            "is_seed_leader": False, "score": 0.9, "quality": 0.9,
        }
        for i in range(7)
    }
    registered = {f"5HK{i}": i for i in range(7)}
    conn = _FakeWeightsConn(campaigns=campaigns, leaders=leaders, registered=registered)
    vec = build_weight_vector(conn, current_block=100, burn_uid=0, persist=False)
    assert 0 not in vec.weights
    assert len(vec.weights) == 6
    assert round(sum(vec.weights.values()), 6) == 1.0
    assert all(w > 0 for w in vec.weights.values())

    # Empty / all-zero vector still falls back to all-burn.
    conn_empty = _FakeWeightsConn(
        campaigns=[{"id": "c0", "status": "open", "manifest": {"emission_rule": em_zero}}],
        leaders={"c0": leaders["c0"]},
        registered={"5HK0": 0},
    )
    vec_empty = build_weight_vector(conn_empty, current_block=100, burn_uid=0, persist=False)
    assert vec_empty.weights == {0: 1.0}


def test_build_weight_vector_skips_campaign_closed_mid_read() -> None:
    em = {"name": "linear_decay", "start_weight": 0.10, "floor_weight": 0.02, "decay_blocks": 201600}
    campaigns = [{"id": "c-race", "status": "open", "manifest": {"emission_rule": em}}]
    leaders = {
        "c-race": {
            "id": 1, "campaign_id": "c-race", "round_id": 1, "submission_id": 1,
            "hotkey": "5HK_RACE", "event": "overtaken", "won_at_block": 100,
            "is_seed_leader": False, "score": 0.9, "quality": 0.9,
        }
    }

    class _ClosingMidReadConn(_FakeWeightsConn):
        def execute(self, query: str, params: tuple[Any, ...] = ()) -> _FakeCursor:
            q = " ".join(query.split())
            if "FROM leader_history" in q:
                # Campaign closes right as its leader settles!
                self.campaigns[0]["status"] = "closed"
            return super().execute(query, params)

    conn = _ClosingMidReadConn(campaigns=campaigns, leaders=leaders, registered={"5HK_RACE": 7})
    vec = build_weight_vector(conn, current_block=100, burn_uid=0, persist=False)
    assert vec.weights == {0: 1.0}
    assert vec.breakdown == []


def test_weights_loop_does_not_advance_block_on_rejection(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    from weights import loop as wloop

    fake_settings = types.SimpleNamespace(weights_interval_blocks=360, poll_interval_s=1)
    monkeypatch.setattr(wloop.config, "settings", lambda: fake_settings)

    # 1. --once with rejected submission returns exit code 1.
    monkeypatch.setattr(
        wloop,
        "run_once",
        lambda _s, block_override=None, dry_run=False: {
            "weight_set_id": 1,
            "block_number": block_override,
            "weights": {"0": 1.0},
            "set_on_chain": False,
            "tx_hash": "rejected by chain",
        },
    )
    assert wloop.main(["--once", "--block", "500"]) == 1
    assert json.loads(capsys.readouterr().out)["set_on_chain"] is False

    # 2. --once --dry-run returns exit code 0 even with set_on_chain=False.
    assert wloop.main(["--once", "--dry-run", "--block", "500"]) == 0
    capsys.readouterr()

    # 3. Continuous loop retries immediately when set_on_chain=False, then waits after success.
    calls: list[int] = []
    outcomes = [False, True, True]

    def _fake_run(_s, block_override=None, dry_run=False):
        calls.append(int(block_override))
        ok = outcomes[len(calls) - 1]
        return {
            "weight_set_id": len(calls),
            "block_number": block_override,
            "weights": {"0": 1.0},
            "set_on_chain": ok,
            "tx_hash": "0xok" if ok else "err",
        }

    blocks = iter([1000, 1005, 1010])
    monkeypatch.setattr(wloop, "run_once", _fake_run)
    monkeypatch.setattr(wloop, "_current_block", lambda _s: next(blocks))

    class _StopLoop(BaseException):
        pass

    sleeps = {"n": 0}

    def _fake_sleep(_s: float) -> None:
        sleeps["n"] += 1
        if sleeps["n"] >= 3:
            raise _StopLoop()

    monkeypatch.setattr(wloop.time, "sleep", _fake_sleep)
    with pytest.raises(_StopLoop):
        wloop.main([])
    # Block 1000 rejected -> retried at 1005 (succeeded) -> 1010 skipped (< 360 blocks later).
    assert calls == [1000, 1005]


def test_publish_reveal_aborts_if_campaign_becomes_private_during_fetch() -> None:
    raw, zsha, csha = _make_clean_zip()
    t0 = datetime(2026, 11, 29, 12, 0, 0, tzinfo=timezone.utc)
    policy = {
        "mode": "public_after_reveal",
        "reveal_delay_s": 3600,
        "fast_reveal_quality_threshold": None,
        "fast_reveal_delay_s": None,
    }
    sub = {
        "id": 77,
        "campaign_id": "cxr-01",
        "sha256": zsha,
        "code_sha256": csha,
        "stripped_object_key": "radiant/private/u.code.zip",
        "public_object_key": None,
        "revealed_at": None,
        "pin_repo": "radiant-bittensor/rad-cxr-01-hk-s77",
        "pin_revision": "a" * 40,
        "pin_public": False,
    }
    conn = _FakeRevealConn(
        sub=sub,
        campaign={"visibility": policy, "manifest": {"limits": {"max_solution_zip_mb": 64, "max_solution_unzipped_mb": 256}}},
        first_round={"round_id": 1, "settled_at": t0, "leader_quality": 0.80, "status": "completed", "entry_status": "scored"},
    )

    def _fetch_then_flip(_k: str, _cap: int) -> bytes:
        # Operator switches campaign to private while worker is fetching/verifying the archive!
        conn.campaign["visibility"] = {"mode": "private"}
        return raw

    res = publish_reveal(
        conn,
        77,
        fetch_fn=_fetch_then_flip,
        put_fn=lambda _k, _b: (_ for _ in ()).throw(AssertionError("must not publish to S3")),
        make_public_fn=lambda _r, _rev: (_ for _ in ()).throw(AssertionError("must not make HF repo public")),
        public_key_fn=lambda cid, sha: f"radiant/public/{cid}/{sha}",
        now=t0 + timedelta(hours=2),
    )
    assert res.published is False and res.already_revealed is False
    assert conn.sub["public_object_key"] is None
    assert conn.sub["revealed_at"] is None


def test_publish_reveal_reconciles_after_db_failure_even_if_campaign_later_private() -> None:
    raw, zsha, csha = _make_clean_zip()
    t0 = datetime(2026, 11, 29, 12, 0, 0, tzinfo=timezone.utc)
    policy = {
        "mode": "public_after_reveal",
        "reveal_delay_s": 3600,
        "fast_reveal_quality_threshold": None,
        "fast_reveal_delay_s": None,
    }
    sub = {
        "id": 78,
        "campaign_id": "cxr-01",
        "sha256": zsha,
        "code_sha256": csha,
        "stripped_object_key": "radiant/private/u.code.zip",
        "public_object_key": None,
        "revealed_at": None,
        "pin_repo": "radiant-bittensor/rad-cxr-01-hk-s78",
        "pin_revision": "b" * 40,
        "pin_public": False,
    }

    class _FailFinalUpdateOnceConn(_FakeRevealConn):
        fail_next_final = True

        def execute(self, query: str, params: tuple[Any, ...] = ()) -> _FakeCursor:
            q = " ".join(query.split())
            if q.startswith("UPDATE submissions SET revealed_at =") and self.fail_next_final:
                self.fail_next_final = False
                raise RuntimeError("transient DB disconnect after HF make_public")
            return super().execute(query, params)

    conn = _FailFinalUpdateOnceConn(
        sub=sub,
        campaign={"visibility": policy, "manifest": {"limits": {"max_solution_zip_mb": 64, "max_solution_unzipped_mb": 256}}},
        first_round={"round_id": 1, "settled_at": t0, "leader_quality": 0.80, "status": "completed", "entry_status": "scored"},
    )
    pub_calls: list[str] = []
    hf_calls: list[tuple[str, str | None]] = []

    with pytest.raises(RuntimeError, match="transient DB disconnect"):
        publish_reveal(
            conn,
            78,
            fetch_fn=lambda _k, _cap: raw,
            put_fn=lambda k, _b: pub_calls.append(k),
            make_public_fn=lambda r, rev: hf_calls.append((r, rev)),
            public_key_fn=lambda cid, sha: f"radiant/public/{cid}/{sha}",
            now=t0 + timedelta(hours=2),
        )
    # Phase 1 committed public_object_key durably; Phase 2 ran; Phase 3 failed.
    assert conn.sub["public_object_key"] is not None
    assert conn.sub["revealed_at"] is None
    assert len(pub_calls) == 1 and len(hf_calls) == 1

    # Even if campaign switches to private before retry, reconciliation finishes recording the reveal.
    conn.campaign["visibility"] = {"mode": "private"}
    res = publish_reveal(
        conn,
        78,
        fetch_fn=lambda _k, _cap: raw,
        put_fn=lambda k, _b: pub_calls.append(k),
        make_public_fn=lambda r, rev: hf_calls.append((r, rev)),
        public_key_fn=lambda cid, sha: f"radiant/public/{cid}/{sha}",
        now=t0 + timedelta(hours=3),
    )
    assert res.published is True and res.pin_public is True
    assert conn.sub["revealed_at"] is not None
    assert len(conn.events) == 1


def test_sweep_reveals_verifies_hf_revision_before_making_public(monkeypatch: pytest.MonkeyPatch) -> None:
    from storage.visibility import sweep_reveals

    raw, zsha, csha = _make_clean_zip()
    t0 = datetime(2026, 11, 29, 12, 0, 0, tzinfo=timezone.utc)
    policy = {
        "mode": "public_after_reveal",
        "reveal_delay_s": 0,
        "fast_reveal_quality_threshold": None,
        "fast_reveal_delay_s": None,
    }
    sub = {
        "id": 79,
        "campaign_id": "cxr-01",
        "sha256": zsha,
        "code_sha256": csha,
        "stripped_object_key": "radiant/private/u.code.zip",
        "public_object_key": None,
        "revealed_at": None,
        "pin_repo": "radiant-bittensor/rad-cxr-01-hk-s79",
        "pin_revision": "a" * 40,
        "pin_public": False,
    }

    class _SweepConn(_FakeRevealConn):
        def execute(self, query: str, params: tuple[Any, ...] = ()) -> _FakeCursor:
            q = " ".join(query.split())
            if "SELECT DISTINCT s.id FROM submissions s" in q:
                return _FakeCursor([{"id": self.sub["id"]}])
            return super().execute(query, params)

    conn = _SweepConn(
        sub=sub,
        campaign={"visibility": policy, "manifest": {"limits": {"max_solution_zip_mb": 64, "max_solution_unzipped_mb": 256}}},
        first_round={"round_id": 1, "settled_at": t0, "leader_quality": 0.80, "status": "completed", "entry_status": "scored"},
    )

    flipped: list[tuple[str, bool]] = []

    class _FakeHfApi:
        def __init__(self, token: str) -> None:
            self.token = token

        def model_info(self, repo_id: str, revision: str | None = None):
            return types.SimpleNamespace(private=True, sha="f" * 40)

        def update_repo_settings(self, repo_id: str, private: bool, repo_type: str) -> None:
            flipped.append((repo_id, private))

    fake_mod = types.ModuleType("huggingface_hub")
    fake_mod.HfApi = _FakeHfApi  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_mod)

    fake_settings = types.SimpleNamespace(hf_pin_token="hf_tok")
    published = sweep_reveals(
        conn,
        fake_settings,  # type: ignore[arg-type]
        now=t0 + timedelta(seconds=10),
        fetch_fn=lambda _k, _cap: raw,
        put_fn=lambda _k, _b: None,
        public_key_fn=lambda cid, sha: f"radiant/public/{cid}/{sha}",
    )
    assert published == []
    assert flipped == []  # Revision mismatch caught BEFORE flipping repo to public!


def test_hf_make_public_rejects_extra_branches_or_tags_before_flip(monkeypatch: pytest.MonkeyPatch) -> None:
    flipped: list[tuple[str, bool]] = []
    rev = "a" * 40

    class _FakeHfApi:
        branches = [types.SimpleNamespace(name="main", target_commit=rev)]
        tags: list[Any] = []

        def __init__(self, token: str) -> None:
            self.token = token

        def model_info(self, repo_id: str, revision: str | None = None):
            assert revision is None, "must verify default branch HEAD, not revision=rev"
            return types.SimpleNamespace(private=False, sha=rev)

        def list_repo_refs(self, repo_id: str, repo_type: str = "model"):
            return types.SimpleNamespace(branches=self.branches, tags=self.tags, converts=[])

        def update_repo_settings(self, repo_id: str, private: bool, repo_type: str) -> None:
            flipped.append((repo_id, private))

    fake_mod = types.ModuleType("huggingface_hub")
    fake_mod.HfApi = _FakeHfApi  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_mod)

    # Extra branch -> refused BEFORE flipping visibility.
    _FakeHfApi.branches = [
        types.SimpleNamespace(name="main", target_commit=rev),
        types.SimpleNamespace(name="sneaky", target_commit="b" * 40),
    ]
    with pytest.raises(RuntimeError, match="only the 'main' branch"):
        make_public("radiant-bittensor/rad-test", token="hf_tok", expected_revision=rev)
    assert flipped == []

    # Unexpected tag -> refused BEFORE flipping visibility.
    _FakeHfApi.branches = [types.SimpleNamespace(name="main", target_commit=rev)]
    _FakeHfApi.tags = [types.SimpleNamespace(name="v1", target_commit="c" * 40)]
    with pytest.raises(RuntimeError, match="unexpected tags"):
        make_public("radiant-bittensor/rad-test", token="hf_tok", expected_revision=rev)
    assert flipped == []

    # Clean single main branch at rev -> allowed.
    _FakeHfApi.tags = []
    out = make_public("radiant-bittensor/rad-test", token="hf_tok", expected_revision=rev)
    assert out["private"] is False and out["sha"] == rev
    assert flipped == [("radiant-bittensor/rad-test", False)]


def test_weights_loop_does_not_resubmit_on_chain_after_db_status_write_error(monkeypatch: pytest.MonkeyPatch) -> None:
    from weights import loop as wloop

    chain_calls: list[int] = []
    db_sync_calls: list[tuple[int, str]] = []

    class _FakeSettings:
        poll_interval_s = 1
        weights_interval_blocks = 100
        burn_uid = 0

    monkeypatch.setattr(wloop.config, "settings", lambda: _FakeSettings())
    blocks = iter([1000, 1005])
    monkeypatch.setattr(wloop, "_current_block", lambda _s: next(blocks))

    def _fake_run_once(_s, *, block_override: int | None = None, dry_run: bool = False):
        chain_calls.append(int(block_override or 0))
        return {
            "weight_set_id": 77,
            "block_number": block_override,
            "weights": {"0": 1.0},
            "set_on_chain": True,
            "tx_hash": "0xaccepted",
            "db_sync_pending": True,
        }

    def _fake_mark(_s, ws_id: int, tx_hash: str) -> None:
        db_sync_calls.append((ws_id, tx_hash))

    monkeypatch.setattr(wloop, "run_once", _fake_run_once)
    monkeypatch.setattr(wloop, "_mark_weight_set_on_chain", _fake_mark)

    sleeps = {"n": 0}

    def _stop_after_second(_sec: float) -> None:
        sleeps["n"] += 1
        if sleeps["n"] >= 2:
            raise KeyboardInterrupt()

    monkeypatch.setattr(wloop.time, "sleep", _stop_after_second)

    with pytest.raises(KeyboardInterrupt):
        wloop.main([])

    # Chain was called ONCE at block 1000; tick 2 at block 1005 retried ONLY the DB status update!
    assert chain_calls == [1000]
    assert db_sync_calls == [(77, "0xaccepted")]


def test_verify_burn_uid_owner_enforces_subnet_owner_and_optional_hotkey() -> None:
    from chain.weights import verify_burn_uid_owner

    meta = types.SimpleNamespace(
        owner_hotkey="5OWNER_HK",
        owner_coldkey="5OWNER_CK",
        hotkeys=["5OWNER_HK", "5MINER_HK"],
        coldkeys=["5OWNER_CK", "5MINER_CK"],
    )
    assert verify_burn_uid_owner(network="finney", netuid=1, burn_uid=0, metagraph=meta) == ("5OWNER_HK", "5OWNER_CK")
    assert verify_burn_uid_owner(
        network="finney", netuid=1, burn_uid=0, expected_hotkey="5OWNER_HK", metagraph=meta
    ) == ("5OWNER_HK", "5OWNER_CK")

    with pytest.raises(RuntimeError, match="does not belong to subnet 1 owner"):
        verify_burn_uid_owner(network="finney", netuid=1, burn_uid=1, metagraph=meta)

    with pytest.raises(RuntimeError, match="RADIANT_BURN_HOTKEY"):
        verify_burn_uid_owner(network="finney", netuid=1, burn_uid=0, expected_hotkey="5OTHER", metagraph=meta)

    with pytest.raises(RuntimeError, match="out of range"):
        verify_burn_uid_owner(network="finney", netuid=1, burn_uid=99, metagraph=meta)


def test_run_once_bypasses_burn_uid_owner_check_on_test_network(monkeypatch: pytest.MonkeyPatch) -> None:
    from contextlib import nullcontext
    from weights import loop as wloop

    verify_calls: list[dict[str, Any]] = []
    submit_calls: list[dict[str, Any]] = []

    class _FakeConn:
        def execute(self, *_args: Any, **_kwargs: Any) -> None:
            return None

    class _FakeVec:
        weight_set_id = 1
        weights = {0: 1.0}

        def to_public_dict(self) -> dict[str, Any]:
            return {"weight_set_id": 1, "block_number": 100, "burn_uid": 0, "weights": {"0": 1.0}, "breakdown": []}

    monkeypatch.setattr(wloop, "connect", lambda *_a, **_kw: nullcontext(_FakeConn()))
    monkeypatch.setattr(wloop, "build_weight_vector", lambda *_a, **_kw: _FakeVec())
    monkeypatch.setattr(
        wloop,
        "verify_burn_uid_owner",
        lambda **kw: verify_calls.append(kw) or ("5OWNER_HK", "5OWNER_CK"),
    )
    monkeypatch.setattr(
        wloop,
        "submit_weights_on_chain",
        lambda **kw: submit_calls.append(kw) or (True, "0xtx"),
    )

    def _make_settings(network: str) -> Any:
        return types.SimpleNamespace(
            network=network,
            netuid=706 if network == "test" else 1,
            burn_uid=0,
            burn_hotkey="",
            validator_wallet_name="val",
            validator_wallet_hotkey="hk",
            require_database=lambda: "postgres://fake",
        )

    for net in ("local", "test"):
        res = wloop.run_once(_make_settings(net), block_override=100, dry_run=False)
        assert res["set_on_chain"] is True
    assert verify_calls == []
    assert len(submit_calls) == 2

    res = wloop.run_once(_make_settings("finney"), block_override=100, dry_run=False)
    assert res["set_on_chain"] is True
    assert len(verify_calls) == 1
    assert verify_calls[0]["network"] == "finney"


def test_publish_reveal_prechecks_hf_before_s3_and_clears_unpublished_private_intent() -> None:
    files = {"model.py": b"class M: pass\n", "radiant_solution.json": b"{}\n"}
    stripped_zip = deterministic_zip(files)
    c_sha = code_sha256(files)
    sha = "sha256:" + hashlib.sha256(stripped_zip).hexdigest()
    now = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)

    # 1. HF pin ref mismatch caught by verify_pin_fn BEFORE committing public_object_key or writing S3.
    conn1 = _FakeRevealConn(
        sub={
            "id": 50,
            "campaign_id": "cxr-01",
            "sha256": sha,
            "code_sha256": c_sha,
            "stripped_object_key": "private/stripped.zip",
            "public_object_key": None,
            "revealed_at": None,
            "pin_repo": "org/rad-50",
            "pin_revision": "a" * 40,
            "pin_public": False,
        },
        campaign={
            "visibility": {"mode": "public_after_reveal", "reveal_delay_s": 3600},
            "manifest": {"limits": {"max_solution_zip_mb": 10, "max_solution_unzipped_mb": 50}},
        },
        first_round={"round_id": 1, "settled_at": now - timedelta(hours=2), "leader_quality": 0.9,
                     "status": "completed", "entry_status": "scored"},
    )
    puts: list[str] = []

    def _bad_verify(_repo: str, _rev: str | None) -> None:
        raise RevealIntegrityError("extra branch detected")

    with pytest.raises(RevealIntegrityError, match="extra branch"):
        publish_reveal(
            conn1,
            50,
            fetch_fn=lambda _k, _c: stripped_zip,
            put_fn=lambda k, _d: puts.append(k),
            make_public_fn=lambda _r, _v: None,
            public_key_fn=lambda cid, d: f"public/{cid}/{d}.zip",
            now=now,
            verify_pin_fn=_bad_verify,
        )
    assert puts == []
    assert conn1.sub["public_object_key"] is None

    # 2. Campaign switched to private after Phase 1 intent but before any external write -> clears intent.
    conn2 = _FakeRevealConn(
        sub={
            "id": 51,
            "campaign_id": "cxr-01",
            "sha256": sha,
            "code_sha256": c_sha,
            "stripped_object_key": "private/stripped.zip",
            "public_object_key": "public/cxr-01/prev.zip",
            "revealed_at": None,
            "pin_repo": "org/rad-51",
            "pin_revision": "a" * 40,
            "pin_public": False,
        },
        campaign={
            "visibility": {"mode": "private"},
            "manifest": {"limits": {"max_solution_zip_mb": 10, "max_solution_unzipped_mb": 50}},
        },
        first_round={"round_id": 1, "settled_at": now - timedelta(hours=2), "leader_quality": 0.9,
                     "status": "completed", "entry_status": "scored"},
    )
    res2 = publish_reveal(
        conn2,
        51,
        fetch_fn=lambda _k, _c: stripped_zip,
        put_fn=lambda k, _d: puts.append(k),
        make_public_fn=lambda _r, _v: None,
        public_key_fn=lambda cid, d: f"public/{cid}/{d}.zip",
        now=now,
        is_published_fn=lambda _k, _r: False,
    )
    assert res2.published is False
    assert conn2.sub["public_object_key"] is None
    assert puts == []

    # 3. Concurrent sweeper B cannot cancel public_object_key while publisher A holds Phase 2 lease.
    conn3 = _FakeRevealConn(
        sub={
            "id": 52,
            "campaign_id": "cxr-01",
            "sha256": sha,
            "code_sha256": c_sha,
            "stripped_object_key": "private/stripped.zip",
            "public_object_key": None,
            "revealed_at": None,
            "pin_repo": "org/rad-52",
            "pin_revision": "a" * 40,
            "pin_public": False,
        },
        campaign={
            "visibility": {"mode": "public_after_reveal", "reveal_delay_s": 3600},
            "manifest": {"limits": {"max_solution_zip_mb": 10, "max_solution_unzipped_mb": 50}},
        },
        first_round={"round_id": 1, "settled_at": now - timedelta(hours=2), "leader_quality": 0.9,
                     "status": "completed", "entry_status": "scored"},
    )
    uploaded_s3: set[str] = set()
    b_checked_s3 = False

    def _put_while_b_sweeps(key: str, _data: bytes) -> None:
        nonlocal b_checked_s3
        # Campaign switches to private while A is in Phase 2 BEFORE S3 upload finishes.
        conn3.campaign["visibility"] = {"mode": "private"}

        def _b_is_published(k: str, _r: str | None) -> bool:
            nonlocal b_checked_s3
            b_checked_s3 = True
            return k in uploaded_s3

        res_b = publish_reveal(
            conn3,
            52,
            fetch_fn=lambda _k, _c: stripped_zip,
            put_fn=lambda _k, _d: (_ for _ in ()).throw(AssertionError("B must not publish")),
            make_public_fn=lambda _r, _v: (_ for _ in ()).throw(AssertionError("B must not touch HF")),
            public_key_fn=lambda cid, d: f"public/{cid}/{d}.zip",
            now=now + timedelta(seconds=5),
            is_published_fn=_b_is_published,
        )
        assert res_b.published is False
        assert conn3.sub["public_object_key"] == key  # B must NOT have cleared A's intent!
        assert not b_checked_s3  # B was fenced by A's lease before even probing S3
        uploaded_s3.add(key)

    hf_fail_once = True

    def _hf_fail_first(_repo: str, _rev: str | None) -> None:
        nonlocal hf_fail_once
        if hf_fail_once:
            hf_fail_once = False
            raise RuntimeError("transient HF 503")

    with pytest.raises(RuntimeError, match="transient HF 503"):
        publish_reveal(
            conn3,
            52,
            fetch_fn=lambda _k, _c: stripped_zip,
            put_fn=_put_while_b_sweeps,
            make_public_fn=_hf_fail_first,
            public_key_fn=lambda cid, d: f"public/{cid}/{d}.zip",
            now=now,
        )
    # A failed on HF after S3 upload: intent stays intact, lease released so next sweep reconciles.
    assert conn3.sub["public_object_key"] is not None
    assert conn3.sub["lease_until"] is None
    assert conn3.sub["revealed_at"] is None

    # Next sweep sees S3 object IS published and completes reconciliation despite campaign=private.
    res_reconcile = publish_reveal(
        conn3,
        52,
        fetch_fn=lambda _k, _c: stripped_zip,
        put_fn=lambda k, _d: uploaded_s3.add(k),
        make_public_fn=_hf_fail_first,
        public_key_fn=lambda cid, d: f"public/{cid}/{d}.zip",
        now=now + timedelta(seconds=10),
        is_published_fn=lambda k, _r: k in uploaded_s3,
    )
    assert res_reconcile.published is True
    assert conn3.sub["revealed_at"] is not None
    assert conn3.sub["lease_until"] is None

    # 4. Retry starts while still due with retained public_object_key; campaign switches to
    #    private DURING fetch -> Phase 1 probes remote before publishing and cancels cleanly.
    conn4 = _FakeRevealConn(
        sub={
            "id": 53,
            "campaign_id": "cxr-01",
            "sha256": sha,
            "code_sha256": c_sha,
            "stripped_object_key": "private/stripped.zip",
            "public_object_key": "public/cxr-01/prev.zip",
            "revealed_at": None,
            "pin_repo": "org/rad-53",
            "pin_revision": "a" * 40,
            "pin_public": False,
        },
        campaign={
            "visibility": {"mode": "public_after_reveal", "reveal_delay_s": 3600},
            "manifest": {"limits": {"max_solution_zip_mb": 10, "max_solution_unzipped_mb": 50}},
        },
        first_round={"round_id": 1, "settled_at": now - timedelta(hours=2), "leader_quality": 0.9,
                     "status": "completed", "entry_status": "scored"},
    )

    def _fetch_flip_private(_k: str, _c: int) -> bytes:
        conn4.campaign["visibility"] = {"mode": "private"}
        return stripped_zip

    res4 = publish_reveal(
        conn4,
        53,
        fetch_fn=_fetch_flip_private,
        put_fn=lambda _k, _d: (_ for _ in ()).throw(AssertionError("must not publish unpublished private intent")),
        make_public_fn=lambda _r, _v: (_ for _ in ()).throw(AssertionError("must not flip HF pin")),
        public_key_fn=lambda cid, d: f"public/{cid}/{d}.zip",
        now=now,
        is_published_fn=lambda _k, _r: False,
    )
    assert res4.published is False and res4.already_revealed is False
    assert conn4.sub["public_object_key"] is None
    assert conn4.sub["lease_until"] is None

    # 5. Stale publisher A loses its lease to replacement publisher B before Phase 3 ->
    #    Phase 3 does NOT clear B's lease, does NOT record completion, and returns already_revealed=False.
    conn5 = _FakeRevealConn(
        sub={
            "id": 54,
            "campaign_id": "cxr-01",
            "sha256": sha,
            "code_sha256": c_sha,
            "stripped_object_key": "private/stripped.zip",
            "public_object_key": None,
            "revealed_at": None,
            "pin_repo": "org/rad-54",
            "pin_revision": "a" * 40,
            "pin_public": False,
        },
        campaign={
            "visibility": {"mode": "public_after_reveal", "reveal_delay_s": 3600},
            "manifest": {"limits": {"max_solution_zip_mb": 10, "max_solution_unzipped_mb": 50}},
        },
        first_round={"round_id": 1, "settled_at": now - timedelta(hours=2), "leader_quality": 0.9,
                     "status": "completed", "entry_status": "scored"},
    )
    replacement_lease = now + timedelta(minutes=15)

    def _steal_lease_during_hf(_r: str, _v: str | None) -> None:
        # Simulate A pausing past lease expiry and B taking over with a newer lease.
        conn5.sub["lease_until"] = replacement_lease

    res5 = publish_reveal(
        conn5,
        54,
        fetch_fn=lambda _k, _c: stripped_zip,
        put_fn=lambda _k, _d: None,
        make_public_fn=_steal_lease_during_hf,
        public_key_fn=lambda cid, d: f"public/{cid}/{d}.zip",
        now=now,
    )
    assert res5.published is False and res5.already_revealed is False
    assert conn5.sub["revealed_at"] is None
    assert conn5.sub["lease_until"] == replacement_lease
    assert conn5.events == []


def test_vacant_completed_round_never_triggers_fast_reveal() -> None:
    """A completed round that stayed vacant (winner_submission_id=None) uses the standard reveal delay."""
    t0 = datetime(2026, 12, 15, 0, 0, 0, tzinfo=timezone.utc)
    policy = {
        "mode": "public_after_reveal",
        "reveal_delay_s": 48 * 3600,
        "fast_reveal_quality_threshold": 0.50,
        "fast_reveal_delay_s": 6 * 3600,
    }
    base_sub = {
        "id": 77,
        "campaign_id": "cxr-v2",
        "sha256": "sha256:" + "a" * 64,
        "code_sha256": "sha256:" + "b" * 64,
        "stripped_object_key": "private/77.zip",
        "public_object_key": None,
        "revealed_at": None,
        "pin_repo": "org/rad-77",
        "pin_revision": "c" * 40,
        "pin_public": False,
    }

    # Even if a vacant round stored placeholder leader_quality=0.0 (or None under v2),
    # winner_submission_id=None must keep the full 48 h delay rather than fast-revealing at 6 h.
    for placeholder_q in (0.0, None):
        conn = _FakeRevealConn(
            sub=dict(base_sub),
            campaign={"visibility": policy},
            first_round={
                "round_id": 1,
                "settled_at": t0,
                "leader_quality": placeholder_q,
                "winner_submission_id": None,
                "status": "completed",
                "entry_status": "scored",
            },
        )
        e_6h = reveal_eligibility(conn, 77, now=t0 + timedelta(hours=6))
        assert e_6h is not None
        assert e_6h.fast_reveal is False
        assert e_6h.leader_quality is None
        assert e_6h.delay_s == 48 * 3600
        assert e_6h.is_due is False

        e_48h = reveal_eligibility(conn, 77, now=t0 + timedelta(hours=48))
        assert e_48h is not None and e_48h.is_due is True

    # A crashed incumbent that retained the crown (winner_status='failed', crash-assigned
    # leader_quality=0.0) also has no measured leader quality and must NOT fast-reveal.
    conn_crashed_incumbent = _FakeRevealConn(
        sub=dict(base_sub),
        campaign={"visibility": policy},
        first_round={
            "round_id": 2,
            "settled_at": t0,
            "leader_quality": 0.0,
            "winner_submission_id": 10,
            "winner_status": "failed",
            "status": "completed",
            "entry_status": "scored",
        },
    )
    e_crashed_6h = reveal_eligibility(conn_crashed_incumbent, 77, now=t0 + timedelta(hours=6))
    assert e_crashed_6h is not None
    assert e_crashed_6h.fast_reveal is False
    assert e_crashed_6h.leader_quality is None
    assert e_crashed_6h.delay_s == 48 * 3600
    assert e_crashed_6h.is_due is False

    # Contrast: an actual scored low-quality winner (winner_submission_id != None,
    # winner_status == 'scored') still triggers fast reveal.
    conn_low_winner = _FakeRevealConn(
        sub=dict(base_sub),
        campaign={"visibility": policy},
        first_round={
            "round_id": 3,
            "settled_at": t0,
            "leader_quality": 0.30,
            "winner_submission_id": 77,
            "winner_status": "scored",
            "status": "completed",
            "entry_status": "scored",
        },
    )
    e_fast = reveal_eligibility(conn_low_winner, 77, now=t0 + timedelta(hours=6))
    assert e_fast is not None and e_fast.fast_reveal is True and e_fast.delay_s == 6 * 3600 and e_fast.is_due is True
