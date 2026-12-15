"""Unit tests for campaign.store.update_emission_rule, campaign.set_emission_rule CLI, and auditor parity."""

from __future__ import annotations

import copy
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any

import pytest

from campaign import set_emission_rule, store
from campaign.manifest import build_manifest, compute_manifest_hash
from campaign.models import ManifestError
from scripts import auditor
from tests.api.test_r75_evidence_and_audit import _EvidenceApiConn, _build_synthetic_round_fixture
from weights.build import _allocate_weights, linear_decay_share


class _FakeCursor:
    def __init__(self, row: dict[str, Any] | None = None) -> None:
        self._row = row

    def fetchone(self) -> dict[str, Any] | None:
        return copy.deepcopy(self._row) if self._row is not None else None


class _FakeCampaignConn:
    """In-memory connection that enforces campaigns_guard_trg semantics."""

    def __init__(self, rows: dict[str, dict[str, Any]]) -> None:
        self.rows = copy.deepcopy(rows)
        self.guard_enabled = True
        self.statements: list[str] = []

    @contextmanager
    def transaction(self):
        snap_rows = copy.deepcopy(self.rows)
        snap_guard = self.guard_enabled
        try:
            yield
        except Exception:
            self.rows = snap_rows
            self.guard_enabled = snap_guard
            raise

    def execute(self, query: str, params: tuple[Any, ...] = ()) -> _FakeCursor:
        q = " ".join(query.split())
        self.statements.append(q)
        if q == "ALTER TABLE campaigns DISABLE TRIGGER campaigns_guard_trg":
            self.guard_enabled = False
            return _FakeCursor()
        if q == "ALTER TABLE campaigns ENABLE TRIGGER campaigns_guard_trg":
            self.guard_enabled = True
            return _FakeCursor()
        if q.startswith("SELECT") and "FROM campaigns WHERE id = %s" in q:
            return _FakeCursor(self.rows.get(params[0]))
        if q.startswith("UPDATE campaigns SET manifest = %s, manifest_hash = %s"):
            manifest_val, new_hash, cid = params
            row = self.rows[cid]
            if self.guard_enabled and row["status"] != "draft":
                raise RuntimeError(f"campaign {cid} is {row['status']}: its manifest is frozen")
            row["manifest"] = copy.deepcopy(manifest_val.obj)
            row["manifest_hash"] = new_hash
            row["updated_at"] = datetime.now(timezone.utc)
            return _FakeCursor(row)
        raise AssertionError(f"Unexpected SQL: {q}")


def _sample_campaign_row(cid: str = "testnet-cxr-02", *, status: str = "open", decay_blocks: int = 201_600) -> dict[str, Any]:
    m = build_manifest({
        "campaign_id": cid,
        "title": "Testnet CXR",
        "labels": ["tuberculosis", "pneumonia"],
        "emission_rule": {"name": "linear_decay", "start_weight": 0.10, "floor_weight": 0.02, "decay_blocks": decay_blocks},
        "submission_fee": {"amount_tao": "0.01", "recipient": "5Dest"},
    })
    now = datetime(2026, 12, 15, 0, 0, 0, tzinfo=timezone.utc)
    return {
        "id": cid,
        "title": m.title,
        "status": status,
        "manifest_version": 1,
        "manifest": m.pinned,
        "manifest_hash": m.manifest_hash,
        "submission_fee_history": [{"amount_tao": "0.01", "recipient": "5Dest", "effective_from_block": 0}],
        "visibility": m.visibility,
        "opened_at_block": 8500000 if status != "draft" else None,
        "created_at": now,
        "updated_at": now,
    }


def test_update_emission_rule_open_campaign_toggles_guard_and_rehashes() -> None:
    row = _sample_campaign_row("testnet-cxr-02", status="open", decay_blocks=201_600)
    conn = _FakeCampaignConn({"testnet-cxr-02": row})

    updated = store.update_emission_rule(conn, "testnet-cxr-02", decay_blocks=28_800)

    assert updated["manifest"]["emission_rule"]["decay_blocks"] == 28_800
    assert updated["manifest_hash"] == compute_manifest_hash(updated["manifest"])
    assert updated["manifest_hash"] != row["manifest_hash"]
    assert conn.guard_enabled is True
    assert "ALTER TABLE campaigns DISABLE TRIGGER campaigns_guard_trg" in conn.statements
    assert "ALTER TABLE campaigns ENABLE TRIGGER campaigns_guard_trg" in conn.statements


def test_update_emission_rule_draft_campaign_skips_trigger_toggle() -> None:
    row = _sample_campaign_row("draft-cxr-01", status="draft", decay_blocks=201_600)
    conn = _FakeCampaignConn({"draft-cxr-01": row})

    updated = store.update_emission_rule(conn, "draft-cxr-01", decay_blocks=28_800, floor_weight=0.0)

    assert updated["manifest"]["emission_rule"] == {
        "name": "linear_decay",
        "start_weight": 0.1,
        "floor_weight": 0.0,
        "decay_blocks": 28_800,
    }
    assert updated["manifest_hash"] == compute_manifest_hash(updated["manifest"])
    assert not any("DISABLE TRIGGER" in s for s in conn.statements)


def test_update_emission_rule_refuses_archived_unless_explicit() -> None:
    row = _sample_campaign_row("testnet-cxr-01", status="archived", decay_blocks=201_600)
    conn = _FakeCampaignConn({"testnet-cxr-01": row})

    with pytest.raises(ValueError, match="archived"):
        store.update_emission_rule(conn, "testnet-cxr-01", decay_blocks=28_800)
    assert conn.rows["testnet-cxr-01"]["manifest"]["emission_rule"]["decay_blocks"] == 201_600

    updated = store.update_emission_rule(conn, "testnet-cxr-01", decay_blocks=28_800, allow_archived=True)
    assert updated["manifest"]["emission_rule"]["decay_blocks"] == 28_800
    assert conn.guard_enabled is True


def test_update_emission_rule_validates_bounds_and_noop() -> None:
    row = _sample_campaign_row("testnet-cxr-02", status="open", decay_blocks=28_800)
    conn = _FakeCampaignConn({"testnet-cxr-02": row})

    with pytest.raises(ManifestError, match="floor_weight"):
        store.update_emission_rule(conn, "testnet-cxr-02", floor_weight=0.5)
    assert not any("DISABLE TRIGGER" in s for s in conn.statements)

    same = store.update_emission_rule(conn, "testnet-cxr-02", decay_blocks=28_800)
    assert same["manifest_hash"] == row["manifest_hash"]
    assert not any("DISABLE TRIGGER" in s for s in conn.statements)


def test_set_emission_rule_cli(monkeypatch, capsys) -> None:
    row = _sample_campaign_row("testnet-cxr-02", status="open", decay_blocks=201_600)
    conn = _FakeCampaignConn({"testnet-cxr-02": row})

    @contextmanager
    def _fake_connect(*_a, **_kw):
        yield conn

    monkeypatch.setattr(set_emission_rule, "connect", _fake_connect)

    rc = set_emission_rule.main(["testnet-cxr-02", "--decay-blocks", "28800"])
    assert rc == 0
    captured = capsys.readouterr()
    assert "testnet-cxr-02 (open)" in captured.out
    assert '"decay_blocks": 28800' in captured.out
    assert "restart radiant-weights and radiant-api" in captured.err

    # Archived campaign refused by CLI with exit code 2
    conn.rows["testnet-cxr-01"] = _sample_campaign_row("testnet-cxr-01", status="archived", decay_blocks=201_600)
    rc_arch = set_emission_rule.main(["testnet-cxr-01", "--decay-blocks", "28800"])
    assert rc_arch == 2
    assert "archived" in capsys.readouterr().err


def test_auditor_matches_owner_weights_after_inplace_decay_blocks_update(monkeypatch) -> None:
    """Changing decay_blocks from 201600 -> 28800 on an open campaign keeps owner and auditor bit-for-bit identical."""
    from fastapi.testclient import TestClient

    from api import server

    server.reset_rate_limiter()
    server.reset_response_cache()
    fx = _build_synthetic_round_fixture(
        round_id=20,
        round_ordinal=1,
        seed_block=8550000,
        leader_sub=101,
        challenger_sub=102,
        challenger_better=True,
    )
    winner_hk = fx["entries"][0]["hotkey"]
    t0 = datetime(2026, 12, 15, 0, 0, 0, tzinfo=timezone.utc)
    history = [
        {
            "id": 1, "round_id": 20, "submission_id": 102, "sha256": "sha256:" + "a" * 64,
            "hotkey": winner_hk, "event": "overtaken", "won_at_block": 8550000,
            "is_seed_leader": False, "score": fx["scored"][102].final_score,
            "quality": fx["decision"].leader_quality, "created_at": t0,
        },
    ]

    # Simulate an in-place update of the live open campaign from 201600 -> 28800 blocks (4 days).
    camp = copy.deepcopy(fx["campaign"])
    camp_conn = _FakeCampaignConn({camp["id"]: camp})
    updated_camp = store.update_emission_rule(camp_conn, camp["id"], decay_blocks=28_800)
    assert updated_camp["manifest"]["emission_rule"]["decay_blocks"] == 28_800

    # At +14,400 blocks (2 days = 50% of 4-day decay), share must be 0.06 (vs 0.094286 under 28-day decay).
    owner_block = 8550000 + 14_400
    new_share = linear_decay_share(updated_camp["manifest"]["emission_rule"], 14_400)
    assert new_share == pytest.approx(0.06)
    new_weights = _allocate_weights({7: new_share}, burn_uid=0)

    fresh_weight_set = {
        "id": 101,
        "block_number": owner_block,
        "burn_uid": 0,
        "weights_json": {str(u): w for u, w in new_weights.items()},
        "breakdown_json": [{
            "campaign_id": updated_camp["id"],
            "status": "active",
            "leader_history_id": 1,
            "submission_id": 102,
            "hotkey": winner_hk,
            "uid": 7,
            "won_at_block": 8550000,
            "blocks_held": 14_400,
            "emission_share": round(new_share, 6),
        }],
        "set_on_chain": True,
        "tx_hash": "0xnew",
        "created_at": t0,
    }

    api_conn = _EvidenceApiConn({20: fx}, updated_camp, history, fresh_weight_set)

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
    assert verified["weights"] == new_weights
    assert verified["weights"][7] == pytest.approx(0.06)

    # Confirm a stale weight_set still computed under old 201600 blocks is caught immediately.
    stale_share = linear_decay_share({"name": "linear_decay", "start_weight": 0.10, "floor_weight": 0.02, "decay_blocks": 201_600}, 14_400)
    stale_weights = _allocate_weights({7: stale_share}, burn_uid=0)
    api_conn.weight_set = {
        **fresh_weight_set,
        "weights_json": {str(u): w for u, w in stale_weights.items()},
        "breakdown_json": [{**fresh_weight_set["breakdown_json"][0], "emission_share": round(stale_share, 6)}],
    }
    server.reset_response_cache()
    with pytest.raises(auditor.AuditMismatchError, match="emission_share mismatch"):
        auditor.audit_owner_weights(
            "https://api.radiant.test",
            uid_by_hotkey={winner_hk: 7},
            expected_burn_uid=0,
            get_json=_get_json,
        )
