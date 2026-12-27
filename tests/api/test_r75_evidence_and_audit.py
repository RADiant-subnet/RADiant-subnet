"""R7.5 tests: /v1/rounds/{id}/evidence, recomputing auditor, rate limiting,
pre-reveal 403 guards, hostile exfiltration/label-hunting fixtures, Finding #5
bounded sandbox reads/waits, and preflight checks.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import random
import threading
import types
import urllib.error
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from api import server
from campaign.manifest import build_manifest, compute_manifest_hash
from radiant_sdk import reasons as R
from radiant_sdk.harness import LOADED_MARKER, RESULT_PREFIX, STARTED_MARKER, _drain_worker_logs
from radiant_sdk.validate import _read_stderr_bounded, run_qualification
from round.quality import compute_entry_quality
from round.rank import rank_round
from round.score import EntryMetrics, score_round_entries
from sandbox import modal_runner
from scripts import auditor, preflight
from storage.visibility import RevealEligibility
from weights.build import _allocate_weights, linear_decay_share

REPO = Path(__file__).resolve().parents[2]
FIXTURE = REPO / "campaign" / "fixtures" / "testnet-cxr-001.json"


def _load_fixture_campaign() -> tuple[dict[str, Any], str]:
    raw = json.loads(FIXTURE.read_text(encoding="utf-8"))
    raw["submission_fee"]["recipient"] = "5GYfPfFRQPaLytjCyT78X769ZU9xm5tL43dN11sknTiZx34a"
    built = build_manifest(raw)
    return built.pinned, built.manifest_hash


def _build_synthetic_round_fixture(
    *,
    round_id: int = 10,
    round_ordinal: int = 1,
    seed_block: int = 8550000,
    leader_sub: int = 101,
    challenger_sub: int = 102,
    challenger_better: bool = True,
) -> dict[str, Any]:
    """Create a complete, mathematically consistent round with auroc_fbeta scoring."""
    manifest, mhash = _load_fixture_campaign()
    labels = tuple(manifest["labels"])

    # 40 balanced studies (20 positive / 20 negative per label) with opaque HMAC-style IDs.
    items_db: list[dict[str, Any]] = []
    for i in range(40):
        oid = hashlib.sha256(f"round-{round_id}-item-{i}".encode()).hexdigest()
        lbl_map = {lbl: (1 if (i + idx * 3) % 2 == 0 else 0) for idx, lbl in enumerate(labels)}
        items_db.append({
            "item_index": i,
            "opaque_item_id": oid,
            "labels_json": lbl_map,
            # Sensitive columns that must NEVER appear in API evidence:
            "filename": f"secret-patient-{i:04d}.png",
            "volume_token": hashlib.md5(f"tok-{i}".encode()).hexdigest(),
            "image_sha256": "f" * 64,
            "pixel_sha256": "e" * 64,
            "findings_json": [{"name": "tuberculosis", "certainty": "definite"}],
        })

    def _preds_for(acc: float, *, flip_mod: int = 0) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for idx, it in enumerate(items_db):
            oid = it["opaque_item_id"]
            out[oid] = {}
            for l_i, lbl in enumerate(labels):
                truth = it["labels_json"][lbl]
                if flip_mod and (idx + l_i) % flip_mod == 0:
                    truth = 1 - truth
                # Deterministic calibrated scores with controlled separation.
                jitter = ((idx * 7 + l_i * 13) % 10) * 0.01
                if truth:
                    p = min(0.99, acc + jitter)
                else:
                    p = max(0.01, (1.0 - acc) + jitter)
                out[oid][lbl] = round(p, 3)
        return out

    leader_preds = _preds_for(0.75, flip_mod=5)
    challenger_preds = _preds_for(0.90, flip_mod=0) if challenger_better else _preds_for(0.65, flip_mod=3)

    q_leader = compute_entry_quality(
        items=items_db, predictions_by_key=leader_preds, key_field="opaque_item_id", manifest=manifest,
    )
    q_chal = compute_entry_quality(
        items=items_db, predictions_by_key=challenger_preds, key_field="opaque_item_id", manifest=manifest,
    )

    from sandbox.pricing import CURRENT_PRICING_VERSION, compute_cost_usd

    leader_eval_s = 20.0
    chal_eval_s = 18.0 if challenger_better else 24.0
    pricing_version = str(manifest["scoring_rule"].get("pricing_version") or CURRENT_PRICING_VERSION)

    m_leader = EntryMetrics(
        submission_id=leader_sub, role="leader", status="scored",
        quality=q_leader.quality, eval_s=leader_eval_s,
        cost_usd=compute_cost_usd("T4", leader_eval_s, cpus=4, memory_mib=4096, pricing_version=pricing_version),
        commit_block=seed_block - 100,
    )
    m_chal = EntryMetrics(
        submission_id=challenger_sub, role="challenger", status="scored",
        quality=q_chal.quality,
        eval_s=chal_eval_s,
        cost_usd=compute_cost_usd("T4", chal_eval_s, cpus=4, memory_mib=4096, pricing_version=pricing_version),
        commit_block=seed_block - 50,
    )
    m_failed = EntryMetrics(
        submission_id=challenger_sub + 1, role="challenger", status="failed",
        quality=0.0, eval_s=0.0, cost_usd=0.0, commit_block=seed_block - 40,
    )

    scored = score_round_entries([m_leader, m_chal, m_failed], manifest["scoring_rule"])
    decision = rank_round(
        [m_leader, m_chal, m_failed],
        scored,
        overtake_epsilon=float(manifest["scoring_rule"]["overtake_epsilon"]),
    )

    t0 = datetime(2026, 12, 8, 12, 0, 0, tzinfo=timezone.utc)
    campaign_row = {
        "id": manifest["campaign_id"],
        "title": "Testnet CXR 01",
        "status": "open",
        "manifest_version": 1,
        "manifest": manifest,
        "manifest_hash": mhash,
        "submission_fee_history": [{"amount_tao": "0.01", "recipient": "5GYfPfFRQPaLytjCyT78X769ZU9xm5tL43dN11sknTiZx34a", "effective_from_block": 0}],
        "visibility": {"mode": "public_after_reveal", "reveal_delay_s": 172800, "fast_reveal_quality_threshold": None, "fast_reveal_delay_s": None},
        "opened_at_block": 100,
        "created_at": t0,
        "updated_at": t0,
    }
    round_row = {
        "id": round_id,
        "campaign_id": manifest["campaign_id"],
        "round_ordinal": round_ordinal,
        "status": decision.status,
        "void_reason": decision.void_reason,
        "seed_block": seed_block,
        "leader_submission_id": leader_sub,
        "winner_submission_id": decision.winner_submission_id,
        "leader_quality": decision.leader_quality,
        "overtaken": decision.overtaken,
        "eligible_labels": list(q_leader.eligible_labels),
        "skipped_labels": list(q_leader.skipped_labels),
        "started_at": t0,
        "heartbeat_at": t0,
        "settled_at": t0,
    }

    entries_db = [
        {
            "entry_id": round_id * 10 + 1,
            "round_id": round_id,
            "submission_id": challenger_sub,
            "sha256": "sha256:" + "a" * 64,
            "hotkey": "5ChallengerHotkey1111111111111111111111111111111",
            "commit_block": m_chal.commit_block,
            "role": "challenger",
            "status": "scored",
            "reason_code": None,
            "gpu_requested": "T4",
            "gpu_observed": "T4",
            "cpus_requested": 4,
            "memory_mib_requested": 4096,
            "pricing_version": pricing_version,
            "host_load_s": 10.0,
            "host_eval_s": 8.0,
            "sandbox_wall_s": m_chal.eval_s,
            "cost_usd": m_chal.cost_usd,
            "quality_score": scored[challenger_sub].quality,
            "speed_score": scored[challenger_sub].speed,
            "cost_score": scored[challenger_sub].cost,
            "final_score": scored[challenger_sub].final_score,
            "per_label_metrics": q_chal.per_label,
            "failed_items": q_chal.failed_items,
            # Include a stray non-opaque key to verify the API serializer strips it:
            "predictions_json": {**challenger_preds, "stray-volume-token": {lbl: 0.5 for lbl in labels}},
            "completed_at": t0,
        },
        {
            "entry_id": round_id * 10 + 2,
            "round_id": round_id,
            "submission_id": leader_sub,
            "sha256": "sha256:" + "b" * 64,
            "hotkey": "5LeaderHotkey11111111111111111111111111111111111",
            "commit_block": m_leader.commit_block,
            "role": "leader",
            "status": "scored",
            "reason_code": None,
            "gpu_requested": "T4",
            "gpu_observed": "T4",
            "cpus_requested": 4,
            "memory_mib_requested": 4096,
            "pricing_version": pricing_version,
            "host_load_s": 11.0,
            "host_eval_s": 9.0,
            "sandbox_wall_s": m_leader.eval_s,
            "cost_usd": m_leader.cost_usd,
            "quality_score": scored[leader_sub].quality,
            "speed_score": scored[leader_sub].speed,
            "cost_score": scored[leader_sub].cost,
            "final_score": scored[leader_sub].final_score,
            "per_label_metrics": q_leader.per_label,
            "failed_items": q_leader.failed_items,
            "predictions_json": leader_preds,
            "completed_at": t0,
        },
        {
            "entry_id": round_id * 10 + 3,
            "round_id": round_id,
            "submission_id": challenger_sub + 1,
            "sha256": "sha256:" + "c" * 64,
            "hotkey": "5FailedHotkey11111111111111111111111111111111111",
            "commit_block": m_failed.commit_block,
            "role": "challenger",
            "status": "failed",
            "reason_code": "EVAL_CRASH",
            "gpu_requested": "T4",
            "gpu_observed": "T4",
            "host_load_s": 5.0,
            "host_eval_s": 1.0,
            "sandbox_wall_s": 6.0,
            "cost_usd": 0.001,
            "quality_score": 0.0,
            "speed_score": 0.0,
            "cost_score": 0.0,
            "final_score": 0.0,
            "per_label_metrics": {},
            "failed_items": 40,
            "predictions_json": {"should-never-appear": {"pneumonia": 0.9}},
            "completed_at": t0,
        },
    ]

    return {
        "campaign": campaign_row,
        "manifest": manifest,
        "manifest_hash": mhash,
        "round": round_row,
        "items": items_db,
        "entries": entries_db,
        "scored": scored,
        "decision": decision,
    }


class _Cursor:
    def __init__(self, rows: list[dict[str, Any]] | None = None) -> None:
        self._rows = list(rows or [])

    def fetchone(self) -> dict[str, Any] | None:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> list[dict[str, Any]]:
        return list(self._rows)


class _EvidenceApiConn:
    def __init__(self, rounds_map: dict[int, dict[str, Any]], campaign: dict[str, Any], history: list[dict[str, Any]], weight_set: dict[str, Any]) -> None:
        self.rounds_map = rounds_map
        self.campaign = campaign
        self.history = history
        self.weight_set = weight_set
        self.queried_evidence_view_for: list[int] = []

    def execute(self, query: str, params: tuple[Any, ...] = ()) -> _Cursor:
        q = " ".join(query.split())
        if "FROM campaigns WHERE id = %s" in q:
            return _Cursor([self.campaign] if params[0] == self.campaign["id"] else [])
        if "FROM campaigns ORDER BY" in q:
            return _Cursor([self.campaign])
        if "FROM rounds WHERE id = %s" in q:
            fx = self.rounds_map.get(int(params[0]))
            return _Cursor([fx["round"]] if fx else [])
        if "FROM rounds WHERE campaign_id = %s AND round_ordinal = %s" in q:
            cid_param, ord_param = str(params[0]), int(params[1])
            for fx in self.rounds_map.values():
                r = fx["round"]
                if r["campaign_id"] == cid_param and int(r["round_ordinal"]) == ord_param:
                    return _Cursor([r])
            return _Cursor([])
        if "FROM round_evidence_items WHERE round_id = %s" in q:
            rid = int(params[0])
            self.queried_evidence_view_for.append(rid)
            fx = self.rounds_map.get(rid)
            if not fx or fx["round"]["status"] != "completed":
                return _Cursor([])
            # Mirror the SQL view projection exactly (only these 3 columns).
            return _Cursor([
                {"item_index": it["item_index"], "opaque_item_id": it["opaque_item_id"], "labels_json": it["labels_json"]}
                for it in fx["items"]
            ])
        if "FROM round_entries re JOIN submissions s ON s.id = re.submission_id WHERE re.round_id = %s" in q:
            fx = self.rounds_map.get(int(params[0]))
            return _Cursor(fx["entries"] if fx else [])
        if "FROM leader_history lh" in q:
            rows = list(reversed(self.history))
            idx = 1
            if "lh.id <= %s" in q:
                max_id = int(params[idx])
                idx += 1
                rows = [r for r in rows if int(r["id"]) <= max_id]
            if "lh.id < %s" in q:
                before_id = int(params[idx])
                idx += 1
                rows = [r for r in rows if int(r["id"]) < before_id]
            lim = int(params[idx])
            return _Cursor(rows[:lim])
        if "FROM weight_sets" in q:
            return _Cursor([self.weight_set])
        if "FROM schema_migrations" in q:
            return _Cursor([{"n": 3}])
        raise AssertionError(f"Unexpected SQL in _EvidenceApiConn: {q}")


# ── 1. Evidence API & unsettled/void guards ─────────────────────────────────

def test_round_evidence_route_settled_only_and_sanitized(monkeypatch) -> None:
    server.reset_rate_limiter()
    fx_done = _build_synthetic_round_fixture(round_id=10, round_ordinal=1, challenger_better=True)
    fx_running = copy.deepcopy(fx_done)
    fx_running["round"]["id"] = 11
    fx_running["round"]["status"] = "running"
    fx_void = copy.deepcopy(fx_done)
    fx_void["round"]["id"] = 12
    fx_void["round"]["status"] = "void"
    fx_void["round"]["void_reason"] = "void_leader_infra"

    conn = _EvidenceApiConn({10: fx_done, 11: fx_running, 12: fx_void}, fx_done["campaign"], [], {})

    @contextmanager
    def _fake_connect(*_a, **_kw):
        yield conn

    monkeypatch.setattr(server, "connect", _fake_connect)
    client = TestClient(server.app)

    # Settled completed round returns 200 + public cache + sanitized items & predictions.
    r = client.get("/v1/rounds/10/evidence")
    assert r.status_code == 200
    assert r.headers["cache-control"] == "public, max-age=30"
    body = r.json()
    assert body["evidence_version"] == 1
    assert body["manifest_hash"] == fx_done["manifest_hash"]
    assert "min_overtake_pauroc_gain" not in body
    assert len(body["items"]) == 40
    # Strictly no sensitive DataHive fields anywhere in serialized evidence.
    raw_text = json.dumps(body)
    for forbidden in ("secret-patient-", "volume_token", "image_sha256", "pixel_sha256", "findings_json", "stray-volume-token"):
        assert forbidden not in raw_text
    # Failed entry has empty predictions map.
    failed_entry = next(e for e in body["entries"] if e["status"] == "failed")
    assert failed_entry["predictions"] == {}
    scored_entry = next(e for e in body["entries"] if e["submission_id"] == 102)
    assert len(scored_entry["predictions"]) == 40
    assert scored_entry["quality_breakdown"]["metric"] == "auroc_fbeta"

    # Running and void rounds refuse with 409 and never even query round_evidence_items.
    r_run = client.get("/v1/rounds/11/evidence")
    assert r_run.status_code == 409
    assert r_run.headers["cache-control"] == "no-store"

    r_void = client.get("/v1/rounds/12/evidence")
    assert r_void.status_code == 409
    assert r_void.headers["cache-control"] == "no-store"

    assert conn.queried_evidence_view_for == [10]
    assert client.get("/v1/rounds/999/evidence").status_code == 404


def test_campaign_round_evidence_route_matches_by_id_and_enforces_guards(monkeypatch) -> None:
    server.reset_rate_limiter()
    server.reset_response_cache()
    fx_done = _build_synthetic_round_fixture(round_id=10, round_ordinal=1, challenger_better=True)
    fx_running = copy.deepcopy(fx_done)
    fx_running["round"]["id"] = 11
    fx_running["round"]["round_ordinal"] = 2
    fx_running["round"]["status"] = "running"
    fx_void = copy.deepcopy(fx_done)
    fx_void["round"]["id"] = 12
    fx_void["round"]["round_ordinal"] = 3
    fx_void["round"]["status"] = "void"
    fx_void["round"]["void_reason"] = "void_leader_infra"

    cid = fx_done["manifest"]["campaign_id"]
    conn = _EvidenceApiConn({10: fx_done, 11: fx_running, 12: fx_void}, fx_done["campaign"], [], {})

    @contextmanager
    def _fake_connect(*_a, **_kw):
        yield conn

    monkeypatch.setattr(server, "connect", _fake_connect)
    client = TestClient(server.app)

    r_ord = client.get(f"/v1/campaigns/{cid}/rounds/1/evidence")
    r_id = client.get("/v1/rounds/10/evidence")
    assert r_ord.status_code == 200
    assert r_id.status_code == 200
    assert r_ord.headers["cache-control"] == "public, max-age=30"
    assert r_ord.json() == r_id.json()

    # Running and void rounds refuse with 409 and never query round_evidence_items.
    r_run = client.get(f"/v1/campaigns/{cid}/rounds/2/evidence")
    assert r_run.status_code == 409
    assert r_run.headers["cache-control"] == "no-store"

    r_void = client.get(f"/v1/campaigns/{cid}/rounds/3/evidence")
    assert r_void.status_code == 409
    assert r_void.headers["cache-control"] == "no-store"

    assert conn.queried_evidence_view_for == [10, 10]
    assert client.get(f"/v1/campaigns/{cid}/rounds/0/evidence").status_code == 404
    assert client.get(f"/v1/campaigns/{cid}/rounds/99/evidence").status_code == 404
    assert client.get("/v1/campaigns/no-such-campaign/rounds/1/evidence").status_code == 404


def test_auditor_uses_campaign_ordinal_evidence_route_and_falls_back_on_404(monkeypatch) -> None:
    server.reset_rate_limiter()
    server.reset_response_cache()
    fx1 = _build_synthetic_round_fixture(round_id=10, round_ordinal=1, seed_block=8550000, leader_sub=101, challenger_sub=102, challenger_better=True)
    fx2 = _build_synthetic_round_fixture(round_id=11, round_ordinal=2, seed_block=8560000, leader_sub=102, challenger_sub=105, challenger_better=False)
    winner_hk = fx1["entries"][0]["hotkey"]
    for e in fx2["entries"]:
        if e["submission_id"] == 102:
            e["hotkey"] = winner_hk

    cid = fx1["manifest"]["campaign_id"]
    t0 = datetime(2026, 12, 8, 12, 0, 0, tzinfo=timezone.utc)
    history = [
        {
            "id": 1, "round_id": None, "round_ordinal": None, "submission_id": 101, "sha256": "sha256:" + "b" * 64,
            "hotkey": fx1["entries"][1]["hotkey"], "event": "seeded", "won_at_block": 8540000,
            "is_seed_leader": True, "score": None, "quality": None, "created_at": t0,
        },
        {
            "id": 2, "round_id": 10, "round_ordinal": 1, "submission_id": 102, "sha256": "sha256:" + "a" * 64,
            "hotkey": winner_hk, "event": "overtaken", "won_at_block": 8550000,
            "is_seed_leader": False, "score": fx1["scored"][102].final_score,
            "quality": fx1["decision"].leader_quality, "created_at": t0,
        },
        {
            "id": 3, "round_id": 11, "round_ordinal": 2, "submission_id": 102, "sha256": "sha256:" + "a" * 64,
            "hotkey": winner_hk, "event": "defended", "won_at_block": 8550000,
            "is_seed_leader": False, "score": fx2["scored"][102].final_score,
            "quality": fx2["decision"].leader_quality, "created_at": t0,
        },
    ]

    owner_block = 8600400
    expected_share = linear_decay_share(fx1["manifest"]["emission_rule"], owner_block - 8550000)
    expected_weights = _allocate_weights({7: expected_share}, burn_uid=0)
    weight_set = {
        "id": 99,
        "block_number": owner_block,
        "burn_uid": 0,
        "weights_json": {str(u): w for u, w in expected_weights.items()},
        "breakdown_json": [{
            "campaign_id": cid,
            "status": "active",
            "leader_history_id": 3,
            "submission_id": 102,
            "hotkey": winner_hk,
            "uid": 7,
            "won_at_block": 8550000,
            "blocks_held": owner_block - 8550000,
            "emission_share": round(expected_share, 6),
        }],
        "set_on_chain": True,
        "tx_hash": "0xdead",
        "created_at": t0,
    }

    conn = _EvidenceApiConn({10: fx1, 11: fx2}, fx1["campaign"], history, weight_set)

    @contextmanager
    def _fake_connect(*_a, **_kw):
        yield conn

    monkeypatch.setattr(server, "connect", _fake_connect)
    client = TestClient(server.app)

    seen_paths: list[str] = []

    def _get_json(url: str) -> Any:
        path = url.split("https://api.radiant.test", 1)[1]
        seen_paths.append(path)
        resp = client.get(path)
        if resp.status_code >= 400:
            raise auditor._HttpStatusError(resp.status_code, f"GET {url} returned HTTP {resp.status_code}: {resp.text}")
        return resp.json()

    # 1. Uses the 1-hop campaign-scoped evidence route when leader-history includes round_ordinal.
    res = auditor.audit_owner_weights(
        "https://api.radiant.test",
        get_json=_get_json,
        uid_by_hotkey={winner_hk: 7},
        expected_burn_uid=0,
    )
    assert res["verified"] is True
    assert res["verified_rounds"] == [10, 11]
    assert f"/v1/campaigns/{cid}/rounds/1/evidence" in seen_paths
    assert f"/v1/campaigns/{cid}/rounds/2/evidence" in seen_paths
    assert "/v1/rounds/10/evidence" not in seen_paths
    assert "/v1/rounds/11/evidence" not in seen_paths

    # 2. Mismatched round_id or round_ordinal in evidence response is rejected.
    def _wrong_round_id(url: str) -> Any:
        data = _get_json(url)
        if url.endswith(f"/v1/campaigns/{cid}/rounds/1/evidence"):
            data = copy.deepcopy(data)
            data["round_id"] = 999
        return data

    with pytest.raises(auditor.AuditMismatchError, match="evidence round_id"):
        auditor.audit_owner_weights("https://api.radiant.test", get_json=_wrong_round_id)

    def _wrong_round_ordinal(url: str) -> Any:
        data = _get_json(url)
        if url.endswith(f"/v1/campaigns/{cid}/rounds/1/evidence"):
            data = copy.deepcopy(data)
            data["round_ordinal"] = 99
        return data

    with pytest.raises(auditor.AuditMismatchError, match="evidence round_ordinal"):
        auditor.audit_owner_weights("https://api.radiant.test", get_json=_wrong_round_ordinal)

    # 3. Graceful fallback to /v1/rounds/{round_id}/evidence if campaign-scoped route returns 404.
    fallback_paths: list[str] = []

    def _legacy_404_getter(url: str) -> Any:
        path = url.split("https://api.radiant.test", 1)[1]
        fallback_paths.append(path)
        if path.startswith(f"/v1/campaigns/{cid}/rounds/") and path.endswith("/evidence"):
            raise auditor._HttpStatusError(404, f"GET {url} returned HTTP 404: Not Found")
        resp = client.get(path)
        assert resp.status_code == 200
        return resp.json()

    fb_res = auditor.audit_owner_weights(
        "https://api.radiant.test",
        get_json=_legacy_404_getter,
        uid_by_hotkey={winner_hk: 7},
        expected_burn_uid=0,
    )
    assert fb_res["verified"] is True
    assert f"/v1/campaigns/{cid}/rounds/1/evidence" in fallback_paths
    assert "/v1/rounds/10/evidence" in fallback_paths
    assert "/v1/rounds/11/evidence" in fallback_paths

    # 4. Non-404 errors (e.g. HTTP 500) do NOT silently fall back.
    def _server_500_getter(url: str) -> Any:
        path = url.split("https://api.radiant.test", 1)[1]
        if path.startswith(f"/v1/campaigns/{cid}/rounds/") and path.endswith("/evidence"):
            raise auditor._HttpStatusError(500, f"GET {url} returned HTTP 500: boom")
        return _get_json(url)

    with pytest.raises(auditor._HttpStatusError, match="HTTP 500"):
        auditor.audit_owner_weights("https://api.radiant.test", get_json=_server_500_getter)


# ── 2. Recomputing auditor: bit-for-bit verification + tamper detection ─────

def test_recomputing_auditor_verifies_end_to_end_and_catches_tampering(monkeypatch, tmp_path) -> None:
    server.reset_rate_limiter()
    fx1 = _build_synthetic_round_fixture(round_id=10, round_ordinal=1, seed_block=8550000, leader_sub=101, challenger_sub=102, challenger_better=True)
    # Round 2: new leader (102) defends against weaker challenger (105); won_at_block must stay 8550000.
    fx2 = _build_synthetic_round_fixture(round_id=11, round_ordinal=2, seed_block=8560000, leader_sub=102, challenger_sub=105, challenger_better=False)
    # Fix hotkeys so leader 102 in round 2 has same hotkey as winner 102 in round 1.
    winner_hk = fx1["entries"][0]["hotkey"]
    for e in fx2["entries"]:
        if e["submission_id"] == 102:
            e["hotkey"] = winner_hk

    t0 = datetime(2026, 12, 8, 12, 0, 0, tzinfo=timezone.utc)
    history = [
        {
            "id": 1, "round_id": None, "submission_id": 101, "sha256": "sha256:" + "b" * 64,
            "hotkey": fx1["entries"][1]["hotkey"], "event": "seeded", "won_at_block": 8540000,
            "is_seed_leader": True, "score": None, "quality": None, "created_at": t0,
        },
        {
            "id": 2, "round_id": 10, "submission_id": 102, "sha256": "sha256:" + "a" * 64,
            "hotkey": winner_hk, "event": "overtaken", "won_at_block": 8550000,
            "is_seed_leader": False, "score": fx1["scored"][102].final_score,
            "quality": fx1["decision"].leader_quality, "created_at": t0,
        },
        {
            "id": 3, "round_id": 11, "submission_id": 102, "sha256": "sha256:" + "a" * 64,
            "hotkey": winner_hk, "event": "defended", "won_at_block": 8550000,
            "is_seed_leader": False, "score": fx2["scored"][102].final_score,
            "quality": fx2["decision"].leader_quality, "created_at": t0,
        },
    ]

    owner_block = 8600400  # 50,400 blocks held (25% of 201,600)
    rule = fx1["manifest"]["emission_rule"]
    expected_share = linear_decay_share(rule, owner_block - 8550000)
    expected_weights = _allocate_weights({7: expected_share}, burn_uid=0)

    weight_set = {
        "id": 99,
        "block_number": owner_block,
        "burn_uid": 0,
        "weights_json": {str(u): w for u, w in expected_weights.items()},
        "breakdown_json": [{
            "campaign_id": fx1["manifest"]["campaign_id"],
            "status": "active",
            "leader_history_id": 3,
            "submission_id": 102,
            "hotkey": winner_hk,
            "uid": 7,
            "won_at_block": 8550000,
            "blocks_held": owner_block - 8550000,
            "emission_share": round(expected_share, 6),
        }],
        "set_on_chain": True,
        "tx_hash": "0xdead",
        "created_at": t0,
    }

    conn = _EvidenceApiConn({10: fx1, 11: fx2}, fx1["campaign"], history, weight_set)

    @contextmanager
    def _fake_connect(*_a, **_kw):
        yield conn

    monkeypatch.setattr(server, "connect", _fake_connect)
    client = TestClient(server.app)

    def _get_json(url: str) -> Any:
        path = url.split("https://api.radiant.test", 1)[1] if url.startswith("https://api.radiant.test") else url.split("http://127.0.0.1:8000", 1)[1]
        resp = client.get(path)
        assert resp.status_code == 200, f"GET {path} -> {resp.status_code}: {resp.text}"
        return resp.json()

    state_file = tmp_path / "auditor-state.json"
    submitted: list[dict[int, float]] = []

    # 1. Clean recomputing audit passes bit-for-bit and persists chain/holder-bound verified state.
    res = auditor.run_once(
        api_url="https://api.radiant.test",
        network="test",
        netuid=706,
        wallet_name="aud",
        wallet_hotkey="hk",
        dry_run=True,
        verify=True,
        state_file=state_file,
        uid_by_hotkey={winner_hk: 7},
        expected_burn_uid=0,
        get_json=_get_json,
    )
    assert res["verified"] is True
    assert res["fallback_used"] is False
    assert res["verified_rounds"] == [10, 11]
    assert {int(k): float(v) for k, v in res["weights"].items()} == expected_weights
    assert state_file.is_file()

    # 2. Tamper detection: owner inflates challenger's AUROC / quality_score by 0.01.
    def _tampered_quality(url: str) -> Any:
        data = _get_json(url)
        if url.endswith("/v1/rounds/10/evidence"):
            data = copy.deepcopy(data)
            data["entries"][0]["quality_score"] = round(data["entries"][0]["quality_score"] + 0.01, 6)
        return data

    with pytest.raises(auditor.AuditMismatchError, match="quality_score mismatch"):
        auditor.audit_owner_weights("https://api.radiant.test", get_json=_tampered_quality)

    # 3. Tamper detection: owner resets won_at_block on a defense to stop emission decay.
    def _tampered_defense_clock(url: str) -> Any:
        data = _get_json(url)
        if "/leader-history" in url:
            data = copy.deepcopy(data)
            data["history"][0]["won_at_block"] = 8560000
        return data

    with pytest.raises(auditor.AuditMismatchError, match="defense reset won_at_block"):
        auditor.audit_owner_weights("https://api.radiant.test", get_json=_tampered_defense_clock)

    # 4. Tamper detection: owner pays wrong UID relative to auditor's metagraph.
    with pytest.raises(auditor.AuditMismatchError, match="auditor metagraph maps"):
        auditor.audit_owner_weights(
            "https://api.radiant.test",
            get_json=_get_json,
            uid_by_hotkey={winner_hk: 99},
        )

    # 5. Tamper detection: owner silently alters final weight vector.
    def _tampered_weights(url: str) -> Any:
        data = _get_json(url)
        if url.endswith("/v1/weights"):
            data = copy.deepcopy(data)
            data["weights"] = {"0": 0.5, "7": 0.5}
        return data

    with pytest.raises(auditor.AuditMismatchError, match="weight vector mismatch"):
        auditor.audit_owner_weights("https://api.radiant.test", get_json=_tampered_weights)

    # 6. Fallback on mismatch: uses persisted last-verified vector ONLY when chain & UID holders match.
    fb_res = auditor.run_once(
        api_url="https://api.radiant.test",
        network="test",
        netuid=706,
        wallet_name="aud",
        wallet_hotkey="hk",
        dry_run=False,
        verify=True,
        state_file=state_file,
        uid_by_hotkey={winner_hk: 7},
        expected_burn_uid=0,
        get_json=_tampered_weights,
        submit_fn=lambda **kw: (submitted.append(kw["weights"]) or (True, "0xfb")),
    )
    assert fb_res["verified"] is False
    assert fb_res["fallback_used"] is True
    assert "weight vector mismatch" in (fb_res["audit_error"] or "")
    assert submitted == [expected_weights]

    # 6b. Fallback rejected if UID 7 changed holder in the live metagraph!
    submitted.clear()
    with pytest.raises(auditor.AuditMismatchError):
        auditor.run_once(
            api_url="https://api.radiant.test",
            network="test",
            netuid=706,
            wallet_name="aud",
            wallet_hotkey="hk",
            dry_run=False,
            verify=True,
            state_file=state_file,
            uid_by_hotkey={"5DifferentHolderHotkey11111111111111111111111111": 7},
            expected_burn_uid=0,
            get_json=_tampered_weights,
            submit_fn=lambda **kw: (submitted.append(kw["weights"]) or (True, "0xbad")),
        )
    assert submitted == []

    # 6c. Fallback rejected if state file belongs to a different chain / netuid!
    with pytest.raises(auditor.AuditMismatchError):
        auditor.run_once(
            api_url="https://api.radiant.test",
            network="finney",
            netuid=99,
            wallet_name="aud",
            wallet_hotkey="hk",
            dry_run=False,
            verify=True,
            state_file=state_file,
            uid_by_hotkey={winner_hk: 7},
            expected_burn_uid=0,
            get_json=_tampered_weights,
            submit_fn=lambda **kw: (submitted.append(kw["weights"]) or (True, "0xbad")),
        )
    assert submitted == []

    # 7. Without any prior verified vector, mismatch refuses to submit at all.
    submitted.clear()
    with pytest.raises(auditor.AuditMismatchError):
        auditor.run_once(
            api_url="https://api.radiant.test",
            network="test",
            netuid=706,
            wallet_name="aud",
            wallet_hotkey="hk",
            dry_run=False,
            verify=True,
            state_file=tmp_path / "nonexistent.json",
            uid_by_hotkey={winner_hk: 7},
            expected_burn_uid=0,
            get_json=_tampered_weights,
            submit_fn=lambda **kw: (submitted.append(kw["weights"]) or (True, "0xbad")),
        )
    assert submitted == []


# ── 3. Pre-reveal 403 guard & per-IP rate limiting ──────────────────────────

def test_pre_reveal_403_guard_and_rate_limiting(monkeypatch) -> None:
    server.reset_rate_limiter()
    fx = _build_synthetic_round_fixture()
    sha = "sha256:" + "a" * 64
    csha = "sha256:" + "b" * 64

    class _PreRevealConn:
        def execute(self, query: str, params: tuple[Any, ...] = ()) -> _Cursor:
            q = " ".join(query.split())
            if "FROM campaigns WHERE id = %s" in q:
                return _Cursor([fx["campaign"]])
            if "SELECT id FROM submissions WHERE campaign_id = %s AND sha256 = %s" in q:
                return _Cursor([{"id": 102}])
            if "FROM schema_migrations" in q:
                return _Cursor([{"n": 3}])
            raise AssertionError(f"Unexpected SQL: {q}")

    @contextmanager
    def _fake_connect(*_a, **_kw):
        yield _PreRevealConn()

    monkeypatch.setattr(server, "connect", _fake_connect)
    monkeypatch.setattr(
        "storage.visibility.reveal_eligibility",
        lambda _conn, _sid: RevealEligibility(
            submission_id=102,
            campaign_id="testnet-cxr-01",
            sha256=sha,
            code_sha256=csha,
            already_revealed=False,
            revealed_at=None,
            public_object_key=None,
            pin_repo="radiant-bittensor/rad-secret-pin",
            pin_revision="1" * 40,
            pin_public=False,
            first_round_id=10,
            first_round_settled_at=datetime(2026, 12, 8, 0, 0, 0, tzinfo=timezone.utc),
            leader_quality=0.85,
            delay_s=172800,
            fast_reveal=False,
            eligible_at=datetime(2026, 12, 10, 0, 0, 0, tzinfo=timezone.utc),
            is_due=False,
        ),
    )

    client = TestClient(server.app)

    # Metadata hides pin_repo, download_url, and public_object_key before reveal.
    meta = client.get(f"/v1/campaigns/testnet-cxr-01/submissions/{sha}/solution")
    assert meta.status_code == 200
    mb = meta.json()
    assert mb["revealed"] is False
    assert mb["download_url"] is None
    assert mb["pin_repo"] is None
    assert mb["pin_revision"] is None
    assert mb["public_object_key"] is None

    # ?raw=1 MUST return 403 before reveal.
    raw_resp = client.get(f"/v1/campaigns/testnet-cxr-01/submissions/{sha}/solution?raw=1")
    assert raw_resp.status_code == 403
    assert "not revealed" in raw_resp.json()["detail"].lower()

    # Rate limiting: enforce read cap, return 429 + Retry-After, keep /health exempt.
    server.reset_rate_limiter()
    monkeypatch.setenv("RADIANT_API_RATE_LIMIT_READ_PER_MIN", "2")
    monkeypatch.setenv("RADIANT_API_RATE_LIMIT_WRITE_PER_MIN", "1")
    assert client.get("/v1/info").status_code == 200
    assert client.get("/v1/info").status_code == 200
    limited = client.get("/v1/info")
    assert limited.status_code == 429
    assert int(limited.headers["retry-after"]) >= 1
    assert limited.headers["cache-control"] == "no-store"
    # /health stays exempt even when read bucket is exhausted.
    assert client.get("/health").status_code == 200
    server.reset_rate_limiter()


def test_rate_limiter_client_ip_proxy_trust_prevents_spoofing() -> None:
    def _req(peer: str, headers: dict[str, str] | None = None):
        return types.SimpleNamespace(
            client=types.SimpleNamespace(host=peer),
            headers={k.lower(): v for k, v in (headers or {}).items()},
        )

    # Trusted loopback proxy (Caddy on systemd) -> honor Caddy-set X-Real-IP.
    assert server._client_ip(_req("127.0.0.1", {"X-Real-IP": "203.0.113.10"})) == "203.0.113.10"
    # Trusted Docker bridge proxy -> use rightmost X-Forwarded-For hop when X-Real-IP absent.
    assert server._client_ip(_req("172.18.0.5", {"X-Forwarded-For": "1.2.3.4, 198.51.100.7"})) == "198.51.100.7"
    # Untrusted direct public peer -> IGNORE spoofed X-Real-IP / X-Forwarded-For.
    assert server._client_ip(_req("198.51.100.99", {"X-Real-IP": "1.1.1.1", "X-Forwarded-For": "2.2.2.2"})) == "198.51.100.99"


# ── 4. Red-team hostile label-hunting & exfiltration guard tests ────────────

def test_redteam_label_hunting_fixture_scores_at_chance() -> None:
    """A hostile model predicting strictly from opaque filenames and shuffled item order
    cannot beat chance (AUROC ~ 0.5, Q ~ 0) on a round's shuffled opaque-token inputs.
    """
    manifest, _ = _load_fixture_campaign()
    labels = tuple(manifest["labels"])
    rng = random.Random(20261208)

    # 200 studies with balanced labels and random opaque tokens (mirroring Volume tokens).
    items: list[dict[str, Any]] = []
    for i in range(200):
        tok = hashlib.sha256(f"secret-salt:{i}".encode()).hexdigest()[:32]
        items.append({
            "volume_token": tok,
            "labels_json": {lbl: (1 if i < 100 else 0) for lbl in labels},
        })

    # Per-sandbox secret shuffle (identical to round/runner.py + harness --order-seed).
    shuffled_tokens = [it["volume_token"] for it in items]
    rng.shuffle(shuffled_tokens)

    # Hostile strategy 1: predict linearly from presentation order (trying to exploit quota-first draw).
    order_preds = {
        tok: {lbl: round(idx / len(shuffled_tokens), 3) for lbl in labels}
        for idx, tok in enumerate(shuffled_tokens)
    }
    rep_order = compute_entry_quality(items=items, predictions_by_key=order_preds, key_field="volume_token", manifest=manifest)
    for lbl in labels:
        assert 0.35 <= rep_order.per_label[lbl]["auroc"] <= 0.65
    assert rep_order.quality < 0.25

    # Hostile strategy 2: predict from opaque filename hash.
    name_preds = {
        tok: {lbl: round(int(tok[:4], 16) / 65535.0, 3) for lbl in labels}
        for tok in shuffled_tokens
    }
    rep_name = compute_entry_quality(items=items, predictions_by_key=name_preds, key_field="volume_token", manifest=manifest)
    for lbl in labels:
        assert 0.35 <= rep_name.per_label[lbl]["auroc"] <= 0.65
    assert rep_name.quality < 0.25


def test_redteam_reason_code_sanitization_blocks_exfiltrated_exception_text() -> None:
    """Hostile miner raising secret/pixel text as a reason code is reduced to fixed allowlist codes."""
    leaked = "EVAL_CRASH: PATIENT_NAME=JaneDoe PIXEL=65535 HF_TOKEN=hf_secret123"
    assert R.sanitize_sandbox_reason(leaked, default=R.SANDBOX_FAILED) == R.SANDBOX_FAILED
    assert R.sanitize_sandbox_reason(R.EVAL_CRASH, default=R.SANDBOX_FAILED) == R.EVAL_CRASH


# ── 5. Red-Team Finding #5: bounded stderr/stdout reads & bounded wait ──────

def test_bounded_stderr_reader_caps_huge_single_line_and_many_lines() -> None:
    # Single 500 KB line with zero newlines must be truncated to <= 4096 chars + marker.
    huge_chunks = ["A" * 50_000 for _ in range(10)]
    lines = _read_stderr_bounded(huge_chunks, max_bytes=100_000, max_lines=200, max_line_chars=1024)
    assert len(lines) <= 2
    assert len(lines[0]) <= 1050
    assert any("truncated" in ln for ln in lines)

    # 1,000 short lines capped at max_lines=50.
    many = [f"line-{i}\n" for i in range(1000)]
    tail = _read_stderr_bounded(many, max_bytes=200_000, max_lines=50, max_line_chars=1024)
    assert len(tail) == 50
    assert tail[-1] == "line-999"


def test_qualification_bounded_wait_and_oversized_result_rejection(monkeypatch) -> None:
    manifest, _ = _load_fixture_campaign()
    descriptor = {"gpu": "T4", "cpus": 2, "batch_size": 4}
    monkeypatch.setattr("radiant_sdk.validate.QUAL_POST_EOF_WAIT_S", 0.15)

    # 1. Hanging sb.wait() after stdout EOF must time out cleanly and terminate the sandbox.
    class _HangingWaitSandbox:
        def __init__(self) -> None:
            self.terminated = False
            self._unblock = threading.Event()
            self.stdout = [
                f"{STARTED_MARKER}\n",
                f"{LOADED_MARKER}\n",
                f'{RESULT_PREFIX}{json.dumps({"status": "passed", "load_total_s": 1.0})}\n',
            ]
            self.stderr = []

        def wait(self, raise_on_termination: bool = False) -> None:
            self._unblock.wait(timeout=5.0)

        def terminate(self) -> None:
            self.terminated = True
            self._unblock.set()

    sb_hang = _HangingWaitSandbox()
    fake_modal = types.SimpleNamespace(Sandbox=types.SimpleNamespace(create=lambda *_a, **_kw: sb_hang))
    with pytest.raises(R.InfraUnavailable) as exc_info:
        run_qualification(fake_modal, None, None, descriptor, manifest, gpu_wait_s=2.0, echo=False)
    assert exc_info.value.code == R.SANDBOX_START_FAILED
    assert sb_hang.terminated

    # 1b. RPC error from sb.wait() must raise InfraUnavailable (never swallowed as pass).
    class _WaitErrorSandbox(_HangingWaitSandbox):
        def wait(self, raise_on_termination: bool = False) -> None:
            raise ConnectionError("modal rpc dropped")

    sb_err = _WaitErrorSandbox()
    fake_modal_err = types.SimpleNamespace(Sandbox=types.SimpleNamespace(create=lambda *_a, **_kw: sb_err))
    with pytest.raises(R.InfraUnavailable) as exc_err:
        run_qualification(fake_modal_err, None, None, descriptor, manifest, gpu_wait_s=2.0, echo=False)
    assert exc_err.value.code == R.SANDBOX_START_FAILED
    assert sb_err.terminated

    # 2. Oversized result line rejected with BAD_OUTPUT before full buffering.
    class _FloodResultSandbox:
        def __init__(self) -> None:
            self.terminated = False
            self.stdout = [
                f"{STARTED_MARKER}\n",
                f"{LOADED_MARKER}\n",
                f"{RESULT_PREFIX}{'x' * 600_000}\n",
            ]
            self.stderr = []

        def wait(self, raise_on_termination: bool = False) -> None:
            pass

        def terminate(self) -> None:
            self.terminated = True

    sb_flood = _FloodResultSandbox()
    fake_modal2 = types.SimpleNamespace(Sandbox=types.SimpleNamespace(create=lambda *_a, **_kw: sb_flood))
    with pytest.raises(R.SolutionRejected) as exc_info2:
        run_qualification(fake_modal2, None, None, descriptor, manifest, gpu_wait_s=2.0, echo=False)
    assert exc_info2.value.code == R.BAD_OUTPUT
    assert sb_flood.terminated


def test_round_runner_bounds_oversized_result_stream(monkeypatch) -> None:
    manifest, _ = _load_fixture_campaign()
    monkeypatch.setattr(modal_runner, "MAX_ROUND_RESULT_BYTES", 4096)

    class _FakeVol:
        def read_only(self):
            return self

    class _FloodRoundSandbox:
        def __init__(self, token: str) -> None:
            self.terminated = False
            self.returncode = 0
            self.stdout = [
                f"{token} {STARTED_MARKER}\n",
                f"{token} {LOADED_MARKER}\n",
                f"{token} {RESULT_PREFIX}{'9' * 10_000}\n",
            ]

        def wait(self, raise_on_termination: bool = False) -> None:
            pass

        def terminate(self) -> None:
            self.terminated = True

    created_box: list[_FloodRoundSandbox] = []

    class _FakeImg:
        def pip_install(self, *_a, **_kw):
            return self

        def add_local_python_source(self, *_a, **_kw):
            return self

    class _MinerOkSandbox:
        def __init__(self) -> None:
            self.returncode = 0
            self.terminated = False
            self.stdout = [f"{STARTED_MARKER}\n"]

        def tunnels(self, timeout: float = 30.0):
            return {8000: __import__("types").SimpleNamespace(url="https://miner-flood.modal.host")}

        def poll(self):
            return None

        def wait(self, raise_on_termination: bool = False) -> None:
            pass

        def terminate(self) -> None:
            self.terminated = True

    class _FakeModalModule:
        class App:
            @staticmethod
            def lookup(*_a, **_kw):
                return object()

        class Image:
            @staticmethod
            def from_id(_id):
                return object()

            @staticmethod
            def debian_slim(**_kw):
                return _FakeImg()

        class Volume:
            @staticmethod
            def from_name(*_a, **_kw):
                return _FakeVol()

        class Sandbox:
            @staticmethod
            def create(*cmd, **kwargs):
                if any("bridge.py" in str(c) for c in cmd):
                    assert "RADIANT_PROTO_TOKEN" not in (kwargs.get("env") or {})
                    return _MinerOkSandbox()
                sb = _FloodRoundSandbox(kwargs["env"]["RADIANT_PROTO_TOKEN"])
                created_box.append(sb)
                return sb

    monkeypatch.setitem(__import__("sys").modules, "modal", _FakeModalModule)

    outcome = modal_runner.run_round_entry(
        image_id="im-test",
        volume_name="vol-test",
        gpu="T4",
        cpus=2,
        manifest=manifest,
        total_megapixels=1.0,
        order_seed="abc",
        gpu_wait_s=5.0,
    )
    assert outcome.status == "failed"
    assert outcome.reason_code == R.BAD_OUTPUT
    assert created_box and created_box[0].terminated


# ── 6. Preflight checks (burn UID guard, Caddyfile, CVM attestation, tmpfs) ─

def test_preflight_checks(tmp_path) -> None:
    # Mainnet (finney) refuses placeholder burn_uid=0 and missing burn_hotkey.
    bad_finney = preflight.check_config_safety({"RADIANT_NETWORK": "finney", "RADIANT_NETUID": "99"})
    by_name = {r.name: r for r in bad_finney}
    assert by_name["burn_hotkey"].ok is False
    assert by_name["burn_uid"].ok is False

    # Mainnet passes when burn_uid and burn_hotkey are explicitly configured.
    good_finney = preflight.check_config_safety({
        "RADIANT_NETWORK": "finney",
        "RADIANT_NETUID": "99",
        "RADIANT_BURN_UID": "12",
        "RADIANT_BURN_HOTKEY": "5OwnerHotkey111111111111111111111111111111111111",
    })
    assert all(r.ok for r in good_finney)

    # Repo Caddyfile passes hardening check.
    assert preflight.check_caddyfile().ok is True

    # CVM attestation check uses Hippius /attestation/ verdict.
    good_cli = types.SimpleNamespace(attestation=lambda _id: {"verdict": "attested"})
    bad_cli = types.SimpleNamespace(attestation=lambda _id: {"verdict": "unattested"})
    assert preflight.check_cvm_attestation("hipc-123", client=good_cli).ok is True
    assert preflight.check_cvm_attestation("hipc-123", client=bad_cli).ok is False

    # tmpfs scratch mount check parses /proc/mounts accurately.
    mounts = tmp_path / "mounts"
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    mounts.write_text(f"/dev/vda1 / ext4 rw 0 0\ntmpfs {scratch} tmpfs rw,size=4G 0 0\n", encoding="utf-8")
    assert preflight.check_tmpfs_mount(str(scratch), proc_mounts_path=mounts).ok is True

    disk_scratch = tmp_path / "disk_scratch"
    disk_scratch.mkdir()
    assert preflight.check_tmpfs_mount(str(disk_scratch), proc_mounts_path=mounts).ok is False


# ── 7. Regression tests for PR #5 review findings ───────────────────────────

def test_uvicorn_launcher_disables_wildcard_proxy_headers() -> None:
    import ast

    tree = ast.parse((REPO / "api" / "__main__.py").read_text(encoding="utf-8"))
    run_calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "run"
    ]
    assert len(run_calls) == 1
    kw = {k.arg: ast.literal_eval(k.value) for k in run_calls[0].keywords if k.arg and isinstance(k.value, ast.Constant)}
    assert kw.get("proxy_headers") is False
    assert kw.get("forwarded_allow_ips") != "*"


def test_harness_drain_worker_logs_caps_unterminated_line_at_source() -> None:
    """Finding #5: trusted parent caps line length & total bytes before Modal's by_line=True reader."""
    src = io.BytesIO(b"X" * 1_000_000)
    dst = io.BytesIO()
    _drain_worker_logs(src, dst, max_bytes=20_000, max_line_bytes=1024)
    out = dst.getvalue()
    assert len(out) <= 20_500
    lines = out.splitlines()
    assert len(lines) >= 1
    assert all(len(ln) <= 1100 for ln in lines)
    assert out.endswith(b"\n")
    assert b"[line truncated]" in out


def test_round_result_budget_scales_for_large_campaigns() -> None:
    small_manifest = {"labels": ["a", "b", "c", "d"], "rounds": {"round_sample_size": 100}}
    large_manifest = {"labels": [f"label_{i:02d}_long_name_x" for i in range(16)], "rounds": {"round_sample_size": 10_000}}
    small_cap = modal_runner._max_round_result_bytes(small_manifest, 100)
    large_cap = modal_runner._max_round_result_bytes(large_manifest, 10_000)
    assert small_cap == 256_000
    assert large_cap > 6_500_000
    assert large_cap <= 32_000_000


def test_auditor_draw_vs_score_eligibility_single_class_label() -> None:
    """An all-negative label in draw eligible_labels skipped as single_class by scorer must verify when min_positives=0,
    while tampered eligible_labels violating manifest quotas MUST be rejected (P1-1)."""
    import copy

    fx = _build_synthetic_round_fixture(round_id=20, round_ordinal=1, challenger_better=True)
    manifest = copy.deepcopy(fx["manifest"])
    manifest["rounds"]["min_positives_per_label"] = 0
    mhash = compute_manifest_hash(manifest)
    labels = tuple(manifest["labels"])
    # Force the first label to be all-negative (0 positives) across all items while keeping draw eligible_labels full.
    items = []
    for it in fx["items"]:
        lbls = dict(it["labels_json"])
        lbls[labels[0]] = 0
        items.append({"opaque_item_id": it["opaque_item_id"], "labels": lbls})

    entries_ev = []
    metrics_list = []
    for e in fx["entries"]:
        if e["status"] == "scored":
            preds = {oid: p for oid, p in e["predictions_json"].items() if oid in {i["opaque_item_id"] for i in items}}
            q_rep = compute_entry_quality(items=items, predictions_by_key=preds, key_field="opaque_item_id", manifest=manifest, eligible_labels=list(labels))
            assert q_rep.per_label[labels[0]]["included"] is False
            assert q_rep.per_label[labels[0]]["reason"] == "single_class"
            m = EntryMetrics(e["submission_id"], e["role"], "scored", q_rep.quality, e["sandbox_wall_s"], e["cost_usd"], e["commit_block"])
            metrics_list.append(m)
            entries_ev.append({**e, "quality_score": q_rep.quality, "per_label_metrics": q_rep.per_label, "failed_items": q_rep.failed_items, "predictions": preds})
        else:
            metrics_list.append(EntryMetrics(e["submission_id"], e["role"], e["status"], 0.0, 0.0, 0.0, e["commit_block"]))
            entries_ev.append({**e, "predictions": {}})

    scored = score_round_entries(metrics_list, manifest["scoring_rule"])
    dec = rank_round(metrics_list, scored, overtake_epsilon=float(manifest["scoring_rule"]["overtake_epsilon"]))
    for e in entries_ev:
        sc = scored[e["submission_id"]]
        e.update({"quality_score": sc.quality, "speed_score": sc.speed, "cost_score": sc.cost, "final_score": sc.final_score})

    ev = {
        "round_id": 20, "campaign_id": manifest["campaign_id"], "status": "completed", "seed_block": 8550000,
        "manifest_hash": mhash, "eligible_labels": list(labels), "skipped_labels": [],
        "winner_submission_id": dec.winner_submission_id, "overtaken": dec.overtaken, "leader_quality": dec.leader_quality,
        "items": items, "entries": entries_ev,
    }
    res = auditor.verify_round_evidence(ev, manifest, expected_manifest_hash=mhash)
    assert res["winner_submission_id"] == dec.winner_submission_id

    # P1-1: Compromised owner API dropping a valid eligible label (or claiming an ineligible label
    # when min_positives_per_label > 0) MUST raise AuditMismatchError.
    tampered_drop = {**ev, "eligible_labels": list(labels[1:]), "skipped_labels": [labels[0]]}
    with pytest.raises(auditor.AuditMismatchError, match="eligible/skipped labels mismatch"):
        auditor.verify_round_evidence(tampered_drop, manifest, expected_manifest_hash=mhash)
    with pytest.raises(auditor.AuditMismatchError, match="eligible/skipped labels mismatch"):
        auditor.verify_round_evidence(
            {**ev, "manifest_hash": fx["manifest_hash"]},
            fx["manifest"],
            expected_manifest_hash=fx["manifest_hash"],
        )


def test_auditor_rejects_unanchored_defense_seed_flip_bad_burn_uid_and_invalid_vector() -> None:
    fx = _build_synthetic_round_fixture(round_id=30, round_ordinal=1, seed_block=8550000, leader_sub=101, challenger_sub=102, challenger_better=False)
    manifest = fx["manifest"]
    camp = {"campaign_id": manifest["campaign_id"], "manifest": manifest, "manifest_hash": fx["manifest_hash"]}
    leader_hk = fx["entries"][1]["hotkey"]
    ev = {
        "round_id": 30, "campaign_id": manifest["campaign_id"], "status": "completed", "seed_block": 8550000,
        "manifest_hash": fx["manifest_hash"], "eligible_labels": list(fx["round"]["eligible_labels"]), "skipped_labels": [],
        "winner_submission_id": 101, "overtaken": False, "leader_quality": fx["decision"].leader_quality,
        "items": [{"opaque_item_id": it["opaque_item_id"], "labels": it["labels_json"]} for it in fx["items"]],
        "entries": [
            {**e, "predictions": ({k: v for k, v in e["predictions_json"].items() if k != "stray-volume-token"} if e["status"] == "scored" else {})}
            for e in fx["entries"]
        ],
    }

    # Unanchored defense (truncated history without seeded/overtaken predecessor) MUST fail.
    with pytest.raises(auditor.AuditMismatchError, match="no verified originating crown"):
        auditor.verify_campaign_leader_history(
            camp,
            [{"id": 50, "round_id": 30, "submission_id": 101, "hotkey": leader_hk, "event": "defended",
              "won_at_block": 8540000, "is_seed_leader": False, "score": fx["scored"][101].final_score, "quality": fx["decision"].leader_quality}],
            lambda _rid: ev,
        )

    # Seed leader defense trying to drop is_seed_leader=True -> False MUST fail.
    with pytest.raises(auditor.AuditMismatchError, match="altered is_seed_leader"):
        auditor.verify_campaign_leader_history(
            camp,
            [
                {"id": 1, "round_id": None, "submission_id": 101, "hotkey": leader_hk, "event": "seeded",
                 "won_at_block": 8540000, "is_seed_leader": True, "score": None, "quality": None},
                {"id": 2, "round_id": 30, "submission_id": 101, "hotkey": leader_hk, "event": "defended",
                 "won_at_block": 8540000, "is_seed_leader": False, "score": fx["scored"][101].final_score, "quality": fx["decision"].leader_quality},
            ],
            lambda _rid: ev,
        )

    # Invalid owner vector summing to 0.5 MUST raise AuditMismatchError (not raw ValueError).
    with pytest.raises(auditor.AuditMismatchError, match="invalid owner weight vector"):
        auditor.audit_owner_weights(
            "https://api.radiant.test",
            get_json=lambda _u: {"block_number": 100, "burn_uid": 0, "weights": {"0": 0.5}, "breakdown": []},
        )

    # Mismatched burn_uid against independent reference MUST raise AuditMismatchError.
    with pytest.raises(auditor.AuditMismatchError, match="burn_uid"):
        auditor.audit_owner_weights(
            "https://api.radiant.test",
            expected_burn_uid=0,
            get_json=lambda _u: {"block_number": 100, "burn_uid": 99, "weights": {"99": 1.0}, "breakdown": []},
        )


def test_auditor_http_429_retry_after_and_history_pagination(monkeypatch) -> None:
    sleeps: list[float] = []
    calls = {"n": 0}

    class _Resp:
        def __enter__(self):
            return self
        def __exit__(self, *_a):
            return False
        def read(self):
            return b'{"ok": true}'

    def _fake_urlopen(req, timeout=30.0):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {"Retry-After": "3"}, io.BytesIO(b"rate limited"))
        return _Resp()

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)
    data = auditor._http_get_json("https://api.radiant.test/v1/rounds/1/evidence", sleep_fn=sleeps.append)
    assert data == {"ok": True}
    assert sleeps == [3.0, 3.0]

    # Paginated history fetches across multiple pages until reaching originating overtaken event,
    # and respects max_id snapshot cutoff.
    all_rows = [
        {"id": 1, "event": "overtaken", "round_id": 10, "submission_id": 102},
        {"id": 2, "event": "defended", "round_id": 11, "submission_id": 102},
        {"id": 3, "event": "defended", "round_id": 12, "submission_id": 102},
        {"id": 4, "event": "overtaken", "round_id": 13, "submission_id": 109},  # after snapshot max_id=3
    ]

    def _paged_getter(url: str) -> dict[str, Any]:
        qs = dict(p.split("=", 1) for p in url.split("?", 1)[1].split("&"))
        rows = list(reversed(all_rows))
        if "max_id" in qs:
            rows = [r for r in rows if r["id"] <= int(qs["max_id"])]
        if "before_id" in qs:
            rows = [r for r in rows if r["id"] < int(qs["before_id"])]
        page = rows[:1]
        has_more = len(rows) > 1
        return {"history": page, "has_more": has_more, "next_before_id": page[-1]["id"] if has_more else None}

    hist = auditor._fetch_campaign_history_to_origin("https://api.radiant.test", "c1", _paged_getter, max_id=3, page_limit=1)
    assert [r["id"] for r in hist] == [1, 2, 3]


def test_auditor_cli_once_loads_metagraph_for_live_verification(monkeypatch) -> None:
    captured: dict[str, Any] = {}

    class _FakeSubtensor:
        def __init__(self, network: str) -> None:
            captured["network"] = network
        def metagraph(self, netuid: int):
            captured["metagraph_netuid"] = netuid
            return types.SimpleNamespace(hotkeys=["5OwnerBurn", "5MinerA"])
        def close(self) -> None:
            pass

    monkeypatch.setitem(__import__("sys").modules, "bittensor", types.SimpleNamespace(Subtensor=_FakeSubtensor))
    monkeypatch.setattr(
        auditor,
        "run_once",
        lambda **kw: (captured.update(kw) or {
            "weight_set_id": 1, "owner_block_number": 100, "burn_uid": 0, "burn_hotkey": "5OwnerBurn",
            "weights": {"0": 1.0}, "uid_holders": {"0": "5OwnerBurn"},
            "verified": True, "verified_rounds": [], "fallback_used": False, "audit_error": None,
            "dry_run": False, "set_on_chain": True, "message": "ok",
        }),
    )

    rc = auditor.main([
        "--api-url", "https://api.radiant.test",
        "--network", "test",
        "--netuid", "706",
        "--wallet-name", "aud",
        "--wallet-hotkey", "hk",
        "--burn-hotkey", "5OwnerBurn",
        "--once",
    ])
    assert rc == 0
    assert captured["metagraph_netuid"] == 706
    assert captured["uid_by_hotkey"] == {"5OwnerBurn": 0, "5MinerA": 1}
    assert captured["expected_burn_hotkey"] == "5OwnerBurn"


def test_auditor_fetch_metagraph_uses_bittensor_11x_async_client(monkeypatch) -> None:
    """Bittensor 11.x exposes async bt.Client + bittensor.metagraph.fetch (no Subtensor.metagraph)."""
    calls: list[tuple[str, int, bool]] = []

    class _FakeClient:
        def __init__(self, network: str) -> None:
            self.network = network

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

    async def _fake_fetch(client, netuid: int, *, commitments: bool = False):
        calls.append((client.network, netuid, commitments))
        return types.SimpleNamespace(hotkeys=["5OwnerBurn", "5MinerA", "5MinerB"])

    fake_mg_mod = types.SimpleNamespace(fetch=_fake_fetch)
    fake_bt = types.SimpleNamespace(Client=_FakeClient, metagraph=fake_mg_mod)
    monkeypatch.setitem(__import__("sys").modules, "bittensor", fake_bt)
    monkeypatch.setitem(__import__("sys").modules, "bittensor.metagraph", fake_mg_mod)

    uid_map = auditor._fetch_metagraph_hotkeys("test", 706)
    assert calls == [("test", 706, False)]
    assert uid_map == {"5OwnerBurn": 0, "5MinerA": 1, "5MinerB": 2}


def test_auditor_cli_does_not_pin_default_burn_uid_0_on_testnet(monkeypatch) -> None:
    """When RADIANT_BURN_UID is unset on testnet, auditor must not silently pin expected_burn_uid=0."""
    monkeypatch.delenv("RADIANT_BURN_UID", raising=False)
    monkeypatch.delenv("RADIANT_BURN_HOTKEY", raising=False)
    captured: dict[str, Any] = {}

    monkeypatch.setattr(auditor, "_fetch_metagraph_hotkeys", lambda _net, _uid, **_kw: {"5Burn7": 7})
    monkeypatch.setitem(__import__("sys").modules, "bittensor", types.SimpleNamespace(Subtensor=object))
    monkeypatch.setattr(
        auditor,
        "run_once",
        lambda **kw: (captured.update(kw) or {
            "weight_set_id": 175, "owner_block_number": 8644658, "burn_uid": 7, "burn_hotkey": None,
            "weights": {"7": 1.0}, "uid_holders": {},
            "verified": True, "verified_rounds": [1], "fallback_used": False, "audit_error": None,
            "dry_run": False, "set_on_chain": True, "message": "ok",
        }),
    )

    rc = auditor.main([
        "--api-url", "https://api.radiant.test",
        "--network", "test",
        "--netuid", "706",
        "--wallet-name", "aud",
        "--wallet-hotkey", "hk",
        "--once",
    ])
    assert rc == 0
    assert captured["expected_burn_uid"] is None
    assert captured["uid_by_hotkey"] == {"5Burn7": 7}


def test_auditor_continuous_loop_waits_for_interval_and_refreshes_on_new_round(monkeypatch) -> None:
    """Continuous loop must skip metagraph/audit while waiting interval_blocks, then refresh & submit."""
    monkeypatch.delenv("RADIANT_BURN_UID", raising=False)
    monkeypatch.delenv("RADIANT_BURN_HOTKEY", raising=False)

    blocks = iter([1000, 1100, 1360])  # tick 1: run, tick 2: wait (+100 < 360), tick 3: run (+360 >= 360)
    metagraph_calls: list[int] = []
    run_once_blocks: list[int] = []

    class _FakeSubtensor:
        def __init__(self, network: str) -> None:
            self.network = network

        @property
        def block(self) -> int:
            return next(blocks)

        def close(self) -> None:
            pass

    monkeypatch.setitem(__import__("sys").modules, "bittensor", types.SimpleNamespace(Subtensor=_FakeSubtensor))
    monkeypatch.setattr(
        auditor,
        "_fetch_metagraph_hotkeys",
        lambda _net, _uid, **_kw: (metagraph_calls.append(len(metagraph_calls) + 1) or {"5Burn0": 0, "5MinerA": 17}),
    )

    def _fake_run_once(**kw):
        idx = len(run_once_blocks) + 1
        run_once_blocks.append(idx)
        return {
            "weight_set_id": 100 + idx,
            "owner_block_number": 1000 if idx == 1 else 1360,
            "burn_uid": 0,
            "burn_hotkey": None,
            "weights": {"0": 0.9, "17": 0.1},
            "uid_holders": {"17": "5MinerA"},
            "verified": True,
            "verified_rounds": [idx],
            "fallback_used": False,
            "audit_error": None,
            "dry_run": False,
            "set_on_chain": True,
            "message": f"tx-{idx}",
        }

    monkeypatch.setattr(auditor, "run_once", _fake_run_once)

    sleep_calls = 0

    def _fake_sleep(_s: float) -> None:
        nonlocal sleep_calls
        sleep_calls += 1
        if sleep_calls >= 3:
            raise KeyboardInterrupt

    monkeypatch.setattr(auditor.time, "sleep", _fake_sleep)

    with pytest.raises(KeyboardInterrupt):
        auditor.main([
            "--api-url", "https://api.radiant.test",
            "--network", "test",
            "--netuid", "706",
            "--wallet-name", "aud",
            "--wallet-hotkey", "hk",
            "--interval-blocks", "360",
            "--poll-s", "1",
        ])

    # Tick 1 ran, tick 2 waited without fetching metagraph or calling run_once, tick 3 refreshed and submitted!
    assert metagraph_calls == [1, 2]
    assert run_once_blocks == [1, 2]


def test_auditor_e2e_multi_round_simulation() -> None:
    from scripts import auditor_e2e

    report = auditor_e2e.run_simulation()
    assert report["ok"] is True
    assert [s["stage"] for s in report["stages"]] == [
        "round_1_overtake",
        "round_2_defense_decay",
        "round_3_new_overtake",
        "tamper_and_safe_fallback",
    ]


def test_auditor_rejects_fractional_round_and_ordinal_identifiers(monkeypatch) -> None:
    """Fractional floats like 10.9 or 1.9 must not truncate to valid ints in auditor checks."""
    server.reset_rate_limiter()
    server.reset_response_cache()
    fx = _build_synthetic_round_fixture(round_id=10, round_ordinal=1, seed_block=8550000, leader_sub=101, challenger_sub=102, challenger_better=True)
    cid = fx["manifest"]["campaign_id"]
    winner_hk = fx["entries"][0]["hotkey"]
    t0 = datetime(2026, 12, 8, 12, 0, 0, tzinfo=timezone.utc)
    history = [
        {
            "id": 1, "round_id": 10, "round_ordinal": 1, "submission_id": 102,
            "sha256": "sha256:" + "a" * 64, "hotkey": winner_hk, "event": "overtaken",
            "won_at_block": 8550000, "is_seed_leader": False,
            "score": fx["scored"][102].final_score, "quality": fx["decision"].leader_quality, "created_at": t0,
        },
    ]
    owner_block = 8550360
    expected_share = linear_decay_share(fx["manifest"]["emission_rule"], owner_block - 8550000)
    expected_weights = _allocate_weights({7: expected_share}, burn_uid=0)
    weight_set = {
        "id": 1, "block_number": owner_block, "burn_uid": 0,
        "weights_json": {str(u): w for u, w in expected_weights.items()},
        "breakdown_json": [{
            "campaign_id": cid, "status": "active", "leader_history_id": 1,
            "submission_id": 102, "hotkey": winner_hk, "uid": 7,
            "won_at_block": 8550000, "blocks_held": owner_block - 8550000,
            "emission_share": round(expected_share, 6),
        }],
        "set_on_chain": True, "tx_hash": "0x1", "created_at": t0,
    }
    conn = _EvidenceApiConn({10: fx}, fx["campaign"], history, weight_set)

    @contextmanager
    def _fake_connect(*_a, **_kw):
        yield conn

    monkeypatch.setattr(server, "connect", _fake_connect)
    client = TestClient(server.app)

    def _base_get(url: str) -> Any:
        path = url.split("https://api.radiant.test", 1)[1]
        resp = client.get(path)
        assert resp.status_code == 200
        return resp.json()

    def _frac_ev_rid(url: str) -> Any:
        data = _base_get(url)
        if url.endswith("/evidence"):
            data = copy.deepcopy(data)
            data["round_id"] = 10.9
        return data

    with pytest.raises(auditor.AuditMismatchError, match="round_id"):
        auditor.audit_owner_weights("https://api.radiant.test", get_json=_frac_ev_rid)

    def _frac_ev_ord(url: str) -> Any:
        data = _base_get(url)
        if url.endswith("/evidence"):
            data = copy.deepcopy(data)
            data["round_ordinal"] = 1.9
        return data

    with pytest.raises(auditor.AuditMismatchError, match="round_ordinal"):
        auditor.audit_owner_weights("https://api.radiant.test", get_json=_frac_ev_ord)

    def _frac_hist_ord(url: str) -> Any:
        data = _base_get(url)
        if "/leader-history" in url:
            data = copy.deepcopy(data)
            data["history"][0]["round_ordinal"] = 1.9
        return data

    with pytest.raises(auditor.AuditMismatchError, match="invalid round_ordinal"):
        auditor.audit_owner_weights("https://api.radiant.test", get_json=_frac_hist_ord)


def test_auditor_and_e2e_import_without_psycopg() -> None:
    """Clean --extra chain installs do not include psycopg; auditor CLIs must import without it."""
    import subprocess
    import sys

    code = (
        "import sys; "
        "sys.modules['psycopg'] = None; "
        "sys.modules['psycopg.types'] = None; "
        "sys.modules['psycopg.types.json'] = None; "
        "import scripts.auditor, scripts.auditor_e2e; "
        "print('ok')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"import failed without psycopg: {proc.stderr}"
    assert proc.stdout.strip() == "ok"


def test_auditor_e2e_live_check_requires_exercised_ordinal_route_and_matching_target() -> None:
    from scripts import auditor_e2e

    burn_only_responses = {
        "https://api.radiant.test/health": {"ok": True, "migrations": 3},
        "https://api.radiant.test/v1/info": {"network": "test", "netuid": 706, "sdk_versions": ["1.0.0"]},
        "https://api.radiant.test/v1/weights": {
            "weight_set_id": 1, "block_number": 100, "burn_uid": 0,
            "weights": {"0": 1.0}, "breakdown": [],
        },
        "https://api.radiant.test/v1/campaigns": [],
    }

    # Burn-only snapshot with no settled rounds must fail when --require-ordinal-route is set.
    with pytest.raises(RuntimeError, match="never exercised"):
        auditor_e2e.run_live_check(
            api_url="https://api.radiant.test",
            network="test",
            netuid=706,
            burn_uid=0,
            require_ordinal_route=True,
            get_json=lambda u: burn_only_responses[u],
        )

    # Mismatched API network/netuid vs requested metagraph target must fail when --check-metagraph is set.
    with pytest.raises(RuntimeError, match="does not match requested metagraph target"):
        auditor_e2e.run_live_check(
            api_url="https://api.radiant.test",
            network="finney",
            netuid=99,
            burn_uid=0,
            check_metagraph=True,
            get_json=lambda u: burn_only_responses[u],
            fetch_metagraph_fn=lambda _net, _uid: {"5Burn": 0},
        )


def test_auditor_recomputes_sandbox_cost_from_gpu_cpu_and_ram(monkeypatch) -> None:
    """Auditor verifies cost_usd bit-for-bit from (gpu_requested, cpus_requested, memory_mib_requested, sandbox_wall_s)."""
    from sandbox.pricing import compute_cost_usd

    server.reset_rate_limiter()
    server.reset_response_cache()
    fx = _build_synthetic_round_fixture(round_id=20, round_ordinal=1, challenger_better=True)

    # Populate exact 0004 hardware columns and matching 3x Sandbox GPU+CPU+RAM cost_usd, then re-score.
    hw_by_sub = {101: ("T4", 4, 8192), 102: ("T4", 2, 4096)}
    metrics_list: list[EntryMetrics] = []
    for e in fx["entries"]:
        if e["status"] == "scored":
            gpu, cpus, mem = hw_by_sub[e["submission_id"]]
            e["gpu_requested"] = gpu
            e["cpus_requested"] = cpus
            e["memory_mib_requested"] = mem
            e["cost_usd"] = compute_cost_usd(gpu, float(e["sandbox_wall_s"]), cpus=cpus, memory_mib=mem)
            metrics_list.append(
                EntryMetrics(
                    submission_id=e["submission_id"],
                    role=e["role"],
                    status="scored",
                    quality=float(e["quality_score"]),
                    eval_s=float(e["sandbox_wall_s"]),
                    cost_usd=float(e["cost_usd"]),
                    commit_block=int(e["commit_block"]),
                )
            )
        else:
            metrics_list.append(
                EntryMetrics(
                    submission_id=e["submission_id"],
                    role=e["role"],
                    status=e["status"],
                    quality=0.0,
                    eval_s=0.0,
                    cost_usd=0.0,
                    commit_block=int(e["commit_block"]),
                )
            )
    rescored = score_round_entries(metrics_list, fx["manifest"]["scoring_rule"])
    decision = rank_round(metrics_list, rescored, overtake_epsilon=float(fx["manifest"]["scoring_rule"]["overtake_epsilon"]))
    for e in fx["entries"]:
        sc = rescored[e["submission_id"]]
        e["quality_score"] = sc.quality
        e["speed_score"] = sc.speed
        e["cost_score"] = sc.cost
        e["final_score"] = sc.final_score
    fx["round"]["winner_submission_id"] = decision.winner_submission_id
    fx["round"]["overtaken"] = decision.overtaken
    fx["round"]["leader_quality"] = decision.leader_quality

    conn = _EvidenceApiConn({20: fx}, fx["campaign"], [], {})

    @contextmanager
    def _fake_connect(*_a, **_kw):
        yield conn

    monkeypatch.setattr(server, "connect", _fake_connect)
    client = TestClient(server.app)

    r = client.get("/v1/rounds/20/evidence")
    assert r.status_code == 200
    ev = r.json()
    by_sub = {e["submission_id"]: e for e in ev["entries"]}
    assert by_sub[101]["cpus_requested"] == 4
    assert by_sub[101]["memory_mib_requested"] == 8192
    assert by_sub[102]["cpus_requested"] == 2
    assert by_sub[102]["memory_mib_requested"] == 4096

    # 1. Clean evidence passes bit-for-bit cost + score verification.
    verdict = auditor.verify_round_evidence(ev, fx["manifest"], expected_manifest_hash=fx["manifest_hash"])
    assert verdict["winner_submission_id"] == decision.winner_submission_id

    # 2. Tampering cost_usd (e.g., omitting RAM or 3x sandbox multiplier) MUST fail audit.
    tampered = copy.deepcopy(ev)
    for e in tampered["entries"]:
        if e["submission_id"] == 101:
            e["cost_usd"] = round(float(e["cost_usd"]) * 0.5, 8)
    with pytest.raises(auditor.AuditMismatchError, match="cost_usd mismatch"):
        auditor.verify_round_evidence(tampered, fx["manifest"], expected_manifest_hash=fx["manifest_hash"])

    # 3. Missing hardware fields on a versioned manifest (or entry carrying pricing_version) MUST fail audit
    # so version-skewed / rolled-back APIs cannot silently skip independent cost verification.
    stripped_versioned = copy.deepcopy(ev)
    for e in stripped_versioned["entries"]:
        e["cpus_requested"] = None
        e["memory_mib_requested"] = None
    with pytest.raises(auditor.AuditMismatchError, match="missing or invalid cpus_requested/memory_mib_requested"):
        auditor.verify_round_evidence(stripped_versioned, fx["manifest"], expected_manifest_hash=fx["manifest_hash"])

    # 4. Partial hardware fields (one set, one null) MUST also fail audit even on legacy unversioned manifests.
    legacy_manifest = copy.deepcopy(fx["manifest"])
    legacy_manifest["scoring_rule"].pop("pricing_version", None)
    legacy_mhash = compute_manifest_hash(legacy_manifest)

    partial_hw = copy.deepcopy(ev)
    partial_hw["manifest_hash"] = legacy_mhash
    for e in partial_hw["entries"]:
        e["pricing_version"] = None
        if e["submission_id"] == 101:
            e["memory_mib_requested"] = None
    with pytest.raises(auditor.AuditMismatchError, match="missing or invalid cpus_requested/memory_mib_requested"):
        auditor.verify_round_evidence(partial_hw, legacy_manifest, expected_manifest_hash=legacy_mhash)

    # 5. Truly legacy pre-0004 evidence (unversioned manifest AND null hardware/pricing_version) stays compatible.
    legacy = copy.deepcopy(ev)
    legacy["manifest_hash"] = legacy_mhash
    for e in legacy["entries"]:
        e["cpus_requested"] = None
        e["memory_mib_requested"] = None
        e["pricing_version"] = None
    assert (
        auditor.verify_round_evidence(legacy, legacy_manifest, expected_manifest_hash=legacy_mhash)[
            "winner_submission_id"
        ]
        == decision.winner_submission_id
    )

    # 6. CPU-only challenger (gpu_requested=None, gpu_observed=None) passes bit-for-bit audit on modal-sandbox-v2.
    cpu_ev = copy.deepcopy(ev)
    cpu_metrics: list[EntryMetrics] = []
    for e in cpu_ev["entries"]:
        if e["status"] == "scored":
            if e["submission_id"] == 102:
                e["gpu_requested"] = None
                e["gpu_observed"] = None
                e["cost_usd"] = compute_cost_usd(
                    None,
                    float(e["sandbox_wall_s"]),
                    cpus=int(e["cpus_requested"]),
                    memory_mib=int(e["memory_mib_requested"]),
                )
            cpu_metrics.append(
                EntryMetrics(
                    submission_id=e["submission_id"],
                    role=e["role"],
                    status="scored",
                    quality=float(e["quality_score"]),
                    eval_s=float(e["sandbox_wall_s"]),
                    cost_usd=float(e["cost_usd"]),
                    commit_block=int(e["commit_block"]),
                )
            )
        else:
            cpu_metrics.append(
                EntryMetrics(
                    submission_id=e["submission_id"],
                    role=e["role"],
                    status=e["status"],
                    quality=0.0,
                    eval_s=0.0,
                    cost_usd=0.0,
                    commit_block=int(e["commit_block"]),
                )
            )
    cpu_rescored = score_round_entries(cpu_metrics, fx["manifest"]["scoring_rule"])
    cpu_decision = rank_round(
        cpu_metrics, cpu_rescored, overtake_epsilon=float(fx["manifest"]["scoring_rule"]["overtake_epsilon"])
    )
    for e in cpu_ev["entries"]:
        sc = cpu_rescored[e["submission_id"]]
        e["quality_score"] = sc.quality
        e["speed_score"] = sc.speed
        e["cost_score"] = sc.cost
        e["final_score"] = sc.final_score
    cpu_ev["winner_submission_id"] = cpu_decision.winner_submission_id
    cpu_ev["overtaken"] = cpu_decision.overtaken
    cpu_ev["leader_quality"] = cpu_decision.leader_quality
    cpu_verdict = auditor.verify_round_evidence(cpu_ev, fx["manifest"], expected_manifest_hash=fx["manifest_hash"])
    assert cpu_verdict["winner_submission_id"] == cpu_decision.winner_submission_id


def test_pricing_route_disclosure_and_auditor_verification() -> None:
    """GET /v1/pricing discloses locked 3x Modal Sandbox rates and auditor rejects any tampered disclosure."""
    from sandbox.pricing import (
        CURRENT_PRICING_VERSION,
        LOCKED_CPU_USD_PER_S,
        LOCKED_GPU_USD_PER_S,
        LOCKED_MEMORY_USD_PER_GIB_S,
    )

    server.reset_rate_limiter()
    server.reset_response_cache()
    client = TestClient(server.app)

    r = client.get("/v1/pricing")
    assert r.status_code == 200
    body = r.json()
    assert body["pricing_version"] == CURRENT_PRICING_VERSION == "modal-sandbox-v2"
    assert body["sandbox_cpu_mem_multiplier"] == 3.0
    assert body["cpu_usd_per_core_s"] == LOCKED_CPU_USD_PER_S
    assert body["memory_usd_per_gib_s"] == LOCKED_MEMORY_USD_PER_GIB_S
    assert body["gpu_usd_per_s"] == LOCKED_GPU_USD_PER_S
    assert CURRENT_PRICING_VERSION in body["schedules"]

    # /v1/info also reports active pricing_version.
    info_r = client.get("/v1/info")
    assert info_r.status_code == 200
    assert info_r.json()["pricing_version"] == CURRENT_PRICING_VERSION

    # Clean disclosure passes auditor verification.
    verified = auditor.verify_pricing_disclosure(body)
    assert CURRENT_PRICING_VERSION in verified

    # Tampering CPU, RAM, GPU, or advertising an unknown pricing_version MUST raise AuditMismatchError.
    for mutate, err_pat in (
        (lambda d: d.update(cpu_usd_per_core_s=0.0000131), "cpu_usd_per_core_s"),
        (lambda d: d.update(memory_usd_per_gib_s=0.0), "memory_usd_per_gib_s"),
        (lambda d: d["gpu_usd_per_s"].update(T4=0.000001), "GPU 'T4'"),
        (lambda d: d.update(pricing_version="modal-sandbox-v99"), "unknown pricing_version"),
    ):
        bad = copy.deepcopy(body)
        mutate(bad)
        with pytest.raises(auditor.AuditMismatchError, match=err_pat):
            auditor.verify_pricing_disclosure(bad)


def test_auditor_pricing_route_404_fallback_and_non_404_propagation() -> None:
    """audit_owner_weights handles HTTP 404 on /v1/pricing via local schedules and propagates non-404 errors."""
    burn_only_responses = {
        "https://owner.example/v1/weights": {
            "weight_set_id": 1,
            "block_number": 9000000,
            "burn_uid": 0,
            "burn_hotkey": "5Burn",
            "weights": {"0": 1.0},
            "breakdown": [],
        },
        "https://owner.example/v1/campaigns": [],
    }

    def _get_404_pricing(url: str) -> Any:
        if url == "https://owner.example/v1/pricing":
            raise auditor._HttpStatusError(404, "GET https://owner.example/v1/pricing returned HTTP 404: Not Found")
        return burn_only_responses[url]

    res = auditor.audit_owner_weights(
        "https://owner.example",
        expected_burn_uid=0,
        expected_burn_hotkey="5Burn",
        uid_by_hotkey={"5Burn": 0},
        get_json=_get_404_pricing,
    )
    assert res["verified"] is True
    assert res["weights"] == {0: 1.0}

    def _get_500_pricing(url: str) -> Any:
        if url == "https://owner.example/v1/pricing":
            raise auditor._HttpStatusError(500, "GET https://owner.example/v1/pricing returned HTTP 500: boom")
        return burn_only_responses[url]

    with pytest.raises(auditor._HttpStatusError, match="HTTP 500"):
        auditor.audit_owner_weights(
            "https://owner.example",
            expected_burn_uid=0,
            expected_burn_hotkey="5Burn",
            uid_by_hotkey={"5Burn": 0},
            get_json=_get_500_pricing,
        )

    def _get_tampered_pricing(url: str) -> Any:
        if url == "https://owner.example/v1/pricing":
            from sandbox.pricing import pricing_disclosure

            bad = pricing_disclosure()
            bad["cpu_usd_per_core_s"] = 0.0000131
            return bad
        return burn_only_responses[url]

    with pytest.raises(auditor.AuditMismatchError, match="cpu_usd_per_core_s"):
        auditor.audit_owner_weights(
            "https://owner.example",
            expected_burn_uid=0,
            expected_burn_hotkey="5Burn",
            uid_by_hotkey={"5Burn": 0},
            get_json=_get_tampered_pricing,
        )


def test_auditor_verifies_scoring_v2_round_with_null_spoiler() -> None:
    """R8 auditor recomputes weighted_quality_speed_cost_v2 + min_crown_quality bit-for-bit."""
    from round.score import min_crown_quality_for
    from sandbox.pricing import CURRENT_PRICING_VERSION, compute_cost_usd

    raw = json.loads(FIXTURE.read_text(encoding="utf-8"))
    raw["submission_fee"]["recipient"] = "5GYfPfFRQPaLytjCyT78X769ZU9xm5tL43dN11sknTiZx34a"
    raw["scoring_rule"]["name"] = "weighted_quality_speed_cost_v2"
    raw["scoring_rule"]["min_crown_quality"] = 0.25
    built = build_manifest(raw)
    manifest = built.pinned
    mhash = built.manifest_hash
    labels = tuple(manifest["labels"])

    items_db: list[dict[str, Any]] = []
    for i in range(40):
        oid = hashlib.sha256(f"v2-round-item-{i}".encode()).hexdigest()
        lbl_map = {lbl: (1 if (i + idx * 3) % 2 == 0 else 0) for idx, lbl in enumerate(labels)}
        items_db.append({"item_index": i, "opaque_item_id": oid, "labels_json": lbl_map})

    leader_preds = {
        it["opaque_item_id"]: {lbl: (0.8 if it["labels_json"][lbl] else 0.2) for lbl in labels}
        for it in items_db
    }
    null_preds = {
        it["opaque_item_id"]: {lbl: 0.0 for lbl in labels}
        for it in items_db
    }

    q_leader = compute_entry_quality(items=items_db, predictions_by_key=leader_preds, key_field="opaque_item_id", manifest=manifest)
    q_null = compute_entry_quality(items=items_db, predictions_by_key=null_preds, key_field="opaque_item_id", manifest=manifest)
    assert q_leader.quality > 0.25
    assert q_null.quality == 0.0

    leader_cost = compute_cost_usd("T4", 50.0, cpus=4, memory_mib=32768, pricing_version=CURRENT_PRICING_VERSION)
    null_cost = compute_cost_usd(None, 2.0, cpus=1, memory_mib=128, pricing_version=CURRENT_PRICING_VERSION)
    metrics_list = [
        EntryMetrics(101, "leader", "scored", q_leader.quality, 50.0, leader_cost, 9000),
        EntryMetrics(102, "challenger", "scored", q_null.quality, 2.0, null_cost, 9010),
    ]
    scored = score_round_entries(metrics_list, manifest["scoring_rule"])
    decision = rank_round(
        metrics_list,
        scored,
        overtake_epsilon=float(manifest["scoring_rule"]["overtake_epsilon"]),
        min_crown_quality=min_crown_quality_for(manifest["scoring_rule"]),
    )
    assert scored[102].final_score == 0.0
    assert scored[101].speed == 1.0 and scored[101].cost == 1.0
    assert not decision.overtaken and decision.winner_submission_id == 101

    evidence = {
        "evidence_version": 1,
        "round_id": 77,
        "campaign_id": manifest["campaign_id"],
        "round_ordinal": 1,
        "status": "completed",
        "seed_block": 9100,
        "manifest_hash": mhash,
        "labels": list(labels),
        "prediction_decimals": 3,
        "overtake_epsilon": 0.01,
        "scoring_rule": manifest["scoring_rule"],
        "leader_submission_id": 101,
        "winner_submission_id": decision.winner_submission_id,
        "leader_quality": decision.leader_quality,
        "overtaken": decision.overtaken,
        "eligible_labels": list(labels),
        "skipped_labels": [],
        "items": [{"opaque_item_id": it["opaque_item_id"], "labels": it["labels_json"]} for it in items_db],
        "entries": [
            {
                "entry_id": 1,
                "round_id": 77,
                "submission_id": 101,
                "hotkey": "5Leader",
                "commit_block": 9000,
                "role": "leader",
                "status": "scored",
                "gpu_requested": "T4",
                "cpus_requested": 4,
                "memory_mib_requested": 32768,
                "pricing_version": CURRENT_PRICING_VERSION,
                "sandbox_wall_s": 50.0,
                "cost_usd": leader_cost,
                "quality_score": scored[101].quality,
                "speed_score": scored[101].speed,
                "cost_score": scored[101].cost,
                "final_score": scored[101].final_score,
                "per_label_metrics": q_leader.per_label,
                "failed_items": q_leader.failed_items,
                "predictions": leader_preds,
            },
            {
                "entry_id": 2,
                "round_id": 77,
                "submission_id": 102,
                "hotkey": "5Null",
                "commit_block": 9010,
                "role": "challenger",
                "status": "scored",
                "gpu_requested": None,
                "cpus_requested": 1,
                "memory_mib_requested": 128,
                "pricing_version": CURRENT_PRICING_VERSION,
                "sandbox_wall_s": 2.0,
                "cost_usd": null_cost,
                "quality_score": scored[102].quality,
                "speed_score": scored[102].speed,
                "cost_score": scored[102].cost,
                "final_score": scored[102].final_score,
                "per_label_metrics": q_null.per_label,
                "failed_items": q_null.failed_items,
                "predictions": null_preds,
            },
        ],
    }

    verified = auditor.verify_round_evidence(evidence, manifest, expected_manifest_hash=mhash)
    assert verified["winner_submission_id"] == 101
    assert verified["overtaken"] is False

    # Tampering winner to the null challenger must fail audit.
    tampered = copy.deepcopy(evidence)
    tampered["winner_submission_id"] = 102
    tampered["overtaken"] = True
    with pytest.raises(auditor.AuditMismatchError, match="winner_submission_id"):
        auditor.verify_round_evidence(tampered, manifest, expected_manifest_hash=mhash)


def test_r8_auditor_verifies_prevalence_adjusted_healthy_stratified_pauroc_evidence() -> None:
    """R8 auditor reproduces healthy-stratified weighted pAUROC(0.30) + prevalence-adjusted F2(0.05)@0.20 bit-for-bit."""
    from round.score import min_crown_quality_for
    from sandbox.pricing import CURRENT_PRICING_VERSION, compute_cost_usd

    raw = json.loads((REPO / "campaign" / "fixtures" / "testnet-cxr-002.json").read_text())
    raw["submission_fee"]["recipient"] = "5GYfPfFRQPaLytjCyT78X769ZU9xm5tL43dN11sknTiZx34a"
    built = build_manifest(raw)
    manifest = built.pinned
    mhash = built.manifest_hash
    labels = tuple(manifest["labels"])

    items_db: list[dict[str, Any]] = []
    idx = 0
    # 45 healthy + 15 single-disease per label (4 * 15 = 60? keep 100 total with 50 healthy + 15 pos/label via pairs)
    for _ in range(50):
        oid = hashlib.sha256(f"clin-item-{idx}".encode()).hexdigest()
        items_db.append({"item_index": idx, "opaque_item_id": oid, "labels_json": {l: 0 for l in labels}})
        idx += 1
    for lbl in labels:
        for _ in range(10):
            oid = hashlib.sha256(f"clin-item-{idx}".encode()).hexdigest()
            items_db.append({"item_index": idx, "opaque_item_id": oid, "labels_json": {l: (1 if l == lbl else 0) for l in labels}})
            idx += 1
    for pair in (("tuberculosis", "silicosis"), ("pneumonia", "fibrosis")):
        for _ in range(5):
            oid = hashlib.sha256(f"clin-item-{idx}".encode()).hexdigest()
            items_db.append({"item_index": idx, "opaque_item_id": oid, "labels_json": {l: (1 if l in pair else 0) for l in labels}})
            idx += 1

    leader_preds = {
        it["opaque_item_id"]: {l: (0.85 if it["labels_json"][l] else 0.05) for l in labels}
        for it in items_db
    }
    overflag_preds = {
        it["opaque_item_id"]: {l: 0.9 for l in labels}
        for it in items_db
    }
    uncal_preds = {
        it["opaque_item_id"]: {l: (0.199 if it["labels_json"][l] else 0.001) for l in labels}
        for it in items_db
    }
    q_leader = compute_entry_quality(items=items_db, predictions_by_key=leader_preds, key_field="opaque_item_id", manifest=manifest)
    q_overflag = compute_entry_quality(items=items_db, predictions_by_key=overflag_preds, key_field="opaque_item_id", manifest=manifest)
    q_uncal = compute_entry_quality(items=items_db, predictions_by_key=uncal_preds, key_field="opaque_item_id", manifest=manifest)
    assert manifest["scoring_rule"]["metric_aggregation"] == "geometric"
    assert q_leader.quality == 1.0
    assert q_overflag.quality == 0.0
    assert q_uncal.quality == 0.0
    for l in labels:
        assert q_leader.per_label[l]["target_prevalence"] == 0.05
        assert q_leader.per_label[l]["healthy_negative_weight"] == 0.55
        assert q_leader.per_label[l]["healthy_negatives"] == 50
        assert q_leader.per_label[l]["other_disease_negatives"] == 35
        assert q_uncal.per_label[l]["q_auroc"] == 1.0
        assert q_uncal.per_label[l]["q_fbeta"] == 0.0
        assert q_uncal.per_label[l]["q"] == 0.0

    leader_cost = compute_cost_usd("T4", 20.0, cpus=4, memory_mib=32768, pricing_version=CURRENT_PRICING_VERSION)
    overflag_cost = compute_cost_usd("T4", 10.0, cpus=4, memory_mib=32768, pricing_version=CURRENT_PRICING_VERSION)
    metrics_list = [
        EntryMetrics(201, "leader", "scored", q_leader.quality, 20.0, leader_cost, 9500),
        EntryMetrics(202, "challenger", "scored", q_overflag.quality, 10.0, overflag_cost, 9510),
        EntryMetrics(203, "challenger", "scored", q_uncal.quality, 10.0, overflag_cost, 9520),
    ]
    scored = score_round_entries(metrics_list, manifest["scoring_rule"])
    decision = rank_round(
        metrics_list,
        scored,
        overtake_epsilon=float(manifest["scoring_rule"]["overtake_epsilon"]),
        min_crown_quality=min_crown_quality_for(manifest["scoring_rule"]),
    )

    evidence = {
        "evidence_version": 1,
        "round_id": 88,
        "campaign_id": manifest["campaign_id"],
        "round_ordinal": 2,
        "status": "completed",
        "seed_block": 9600,
        "manifest_hash": mhash,
        "labels": list(labels),
        "prediction_decimals": 3,
        "overtake_epsilon": 0.01,
        "scoring_rule": manifest["scoring_rule"],
        "leader_submission_id": 201,
        "winner_submission_id": decision.winner_submission_id,
        "leader_quality": decision.leader_quality,
        "overtaken": decision.overtaken,
        "eligible_labels": list(labels),
        "skipped_labels": [],
        "items": [{"opaque_item_id": it["opaque_item_id"], "labels": it["labels_json"]} for it in items_db],
        "entries": [
            {
                "entry_id": 1,
                "round_id": 88,
                "submission_id": 201,
                "hotkey": "5ClinicalLeader",
                "commit_block": 9500,
                "role": "leader",
                "status": "scored",
                "gpu_requested": "T4",
                "cpus_requested": 4,
                "memory_mib_requested": 32768,
                "pricing_version": CURRENT_PRICING_VERSION,
                "sandbox_wall_s": 20.0,
                "cost_usd": leader_cost,
                "quality_score": scored[201].quality,
                "speed_score": scored[201].speed,
                "cost_score": scored[201].cost,
                "final_score": scored[201].final_score,
                "per_label_metrics": q_leader.per_label,
                "failed_items": q_leader.failed_items,
                "predictions": leader_preds,
            },
            {
                "entry_id": 2,
                "round_id": 88,
                "submission_id": 202,
                "hotkey": "5Overflagger",
                "commit_block": 9510,
                "role": "challenger",
                "status": "scored",
                "gpu_requested": "T4",
                "cpus_requested": 4,
                "memory_mib_requested": 32768,
                "pricing_version": CURRENT_PRICING_VERSION,
                "sandbox_wall_s": 10.0,
                "cost_usd": overflag_cost,
                "quality_score": scored[202].quality,
                "speed_score": scored[202].speed,
                "cost_score": scored[202].cost,
                "final_score": scored[202].final_score,
                "per_label_metrics": q_overflag.per_label,
                "failed_items": q_overflag.failed_items,
                "predictions": overflag_preds,
            },
            {
                "entry_id": 3,
                "round_id": 88,
                "submission_id": 203,
                "hotkey": "5UncalibratedRanker",
                "commit_block": 9520,
                "role": "challenger",
                "status": "scored",
                "gpu_requested": "T4",
                "cpus_requested": 4,
                "memory_mib_requested": 32768,
                "pricing_version": CURRENT_PRICING_VERSION,
                "sandbox_wall_s": 10.0,
                "cost_usd": overflag_cost,
                "quality_score": scored[203].quality,
                "speed_score": scored[203].speed,
                "cost_score": scored[203].cost,
                "final_score": scored[203].final_score,
                "per_label_metrics": q_uncal.per_label,
                "failed_items": q_uncal.failed_items,
                "predictions": uncal_preds,
            },
        ],
    }

    verified = auditor.verify_round_evidence(evidence, manifest, expected_manifest_hash=mhash)
    assert verified["winner_submission_id"] == 201

    tampered = copy.deepcopy(evidence)
    tampered["entries"][0]["per_label_metrics"]["tuberculosis"]["healthy_negatives"] = 10
    with pytest.raises(auditor.AuditMismatchError, match="healthy_negatives"):
        auditor.verify_round_evidence(tampered, manifest, expected_manifest_hash=mhash)

    tampered_additive = copy.deepcopy(evidence)
    tampered_additive["entries"][2]["quality_score"] = 0.6
    with pytest.raises(auditor.AuditMismatchError, match="quality_score"):
        auditor.verify_round_evidence(tampered_additive, manifest, expected_manifest_hash=mhash)


def test_auditor_enforces_min_overtake_pauroc_gain_on_testnet_002():
    """R8 auditor rejects a threshold-shifted clone overtake whose mean pAUROC gain is below min_overtake_pauroc_gain."""
    from campaign.manifest import load_manifest_file
    from round.score import mean_eligible_auroc, min_crown_quality_for, min_overtake_pauroc_gain_for
    from sandbox.pricing import CURRENT_PRICING_VERSION, compute_cost_usd

    built = load_manifest_file(REPO / "campaign" / "fixtures" / "testnet-cxr-002.json")
    manifest, mhash = built.pinned, built.manifest_hash
    labels = tuple(manifest["labels"])

    items_db: list[dict[str, Any]] = []
    idx = 0
    for _ in range(50):
        items_db.append({"opaque_item_id": hashlib.sha256(f"pauc-gate-{idx}".encode()).hexdigest(), "labels": {l: 0 for l in labels}})
        idx += 1
    for lbl in labels:
        for _ in range(10):
            items_db.append({"opaque_item_id": hashlib.sha256(f"pauc-gate-{idx}".encode()).hexdigest(), "labels": {l: (1 if l == lbl else 0) for l in labels}})
            idx += 1
    for pair in (("tuberculosis", "silicosis"), ("pneumonia", "fibrosis")):
        for _ in range(5):
            items_db.append({"opaque_item_id": hashlib.sha256(f"pauc-gate-{idx}".encode()).hexdigest(), "labels": {l: (1 if l in pair else 0) for l in labels}})
            idx += 1

    # Leader misses 3 positives per label across the 0.20 threshold; clone shifts every score up monotonically
    # (identical ranking -> delta mean_pAUROC == 0.0, higher F2 & Q > 1.05x leader!).
    leader_preds: dict[str, dict[str, float]] = {}
    clone_preds: dict[str, dict[str, float]] = {}
    pos_seen = {l: 0 for l in labels}
    for it in items_db:
        oid = it["opaque_item_id"]
        lp: dict[str, float] = {}
        cp: dict[str, float] = {}
        for l in labels:
            if it["labels"][l]:
                pos_seen[l] += 1
                if pos_seen[l] <= 12:
                    lp[l] = 0.80
                    cp[l] = 0.90
                else:
                    lp[l] = 0.18  # below 0.20 for leader
                    cp[l] = 0.30  # shifted above 0.20 for clone (same strict rank order above 0.05!)
            else:
                lp[l] = 0.05
                cp[l] = 0.05
        leader_preds[oid] = lp
        clone_preds[oid] = cp

    q_lead = compute_entry_quality(items=items_db, predictions_by_key=leader_preds, key_field="opaque_item_id", manifest=manifest)
    q_clone = compute_entry_quality(items=items_db, predictions_by_key=clone_preds, key_field="opaque_item_id", manifest=manifest)
    assert mean_eligible_auroc(q_lead.per_label) == pytest.approx(mean_eligible_auroc(q_clone.per_label))
    assert q_clone.quality > q_lead.quality * 1.05

    cost = compute_cost_usd("T4", 10.0, cpus=4, memory_mib=32768, pricing_version=CURRENT_PRICING_VERSION)
    em_lead = EntryMetrics(
        submission_id=401, role="leader", status="scored", quality=q_lead.quality,
        eval_s=10.0, cost_usd=cost, commit_block=9500, mean_auroc=mean_eligible_auroc(q_lead.per_label),
    )
    em_clone = EntryMetrics(
        submission_id=402, role="challenger", status="scored", quality=q_clone.quality,
        eval_s=10.0, cost_usd=cost, commit_block=9510, mean_auroc=mean_eligible_auroc(q_clone.per_label),
    )
    scored = score_round_entries([em_lead, em_clone], manifest["scoring_rule"])
    dec = rank_round(
        [em_lead, em_clone],
        scored,
        overtake_epsilon=float(manifest["scoring_rule"]["overtake_epsilon"]),
        min_crown_quality=min_crown_quality_for(manifest["scoring_rule"]),
        min_overtake_pauroc_gain=min_overtake_pauroc_gain_for(manifest["scoring_rule"]),
    )
    assert dec.overtaken is False and dec.winner_submission_id == 401

    evidence = {
        "evidence_version": 1,
        "round_id": 108,
        "campaign_id": manifest["campaign_id"],
        "round_ordinal": 2,
        "status": dec.status,
        "seed_block": 9600,
        "manifest_hash": mhash,
        "labels": list(labels),
        "prediction_decimals": 3,
        "overtake_epsilon": float(manifest["scoring_rule"]["overtake_epsilon"]),
        "scoring_rule": manifest["scoring_rule"],
        "leader_submission_id": 401,
        "winner_submission_id": dec.winner_submission_id,
        "leader_quality": dec.leader_quality,
        "overtaken": dec.overtaken,
        "eligible_labels": list(labels),
        "skipped_labels": [],
        "items": items_db,
        "entries": [
            {
                "entry_id": 1, "round_id": 108, "submission_id": 401, "hotkey": "5Leader",
                "commit_block": 9500, "role": "leader", "status": "scored",
                "gpu_requested": "T4", "cpus_requested": 4, "memory_mib_requested": 32768,
                "pricing_version": CURRENT_PRICING_VERSION, "sandbox_wall_s": 10.0, "cost_usd": cost,
                "quality_score": scored[401].quality, "speed_score": scored[401].speed,
                "cost_score": scored[401].cost, "final_score": scored[401].final_score,
                "per_label_metrics": q_lead.per_label, "failed_items": q_lead.failed_items,
                "predictions": leader_preds,
            },
            {
                "entry_id": 2, "round_id": 108, "submission_id": 402, "hotkey": "5ThresholdClone",
                "commit_block": 9510, "role": "challenger", "status": "scored",
                "gpu_requested": "T4", "cpus_requested": 4, "memory_mib_requested": 32768,
                "pricing_version": CURRENT_PRICING_VERSION, "sandbox_wall_s": 10.0, "cost_usd": cost,
                "quality_score": scored[402].quality, "speed_score": scored[402].speed,
                "cost_score": scored[402].cost, "final_score": scored[402].final_score,
                "per_label_metrics": q_clone.per_label, "failed_items": q_clone.failed_items,
                "predictions": clone_preds,
            },
        ],
    }

    verified = auditor.verify_round_evidence(evidence, manifest, expected_manifest_hash=mhash)
    assert verified["winner_submission_id"] == 401 and verified["overtaken"] is False

    tampered = copy.deepcopy(evidence)
    tampered["winner_submission_id"] = 402
    tampered["overtaken"] = True
    tampered["leader_quality"] = scored[402].quality
    with pytest.raises(auditor.AuditMismatchError, match="winner_submission_id"):
        auditor.verify_round_evidence(tampered, manifest, expected_manifest_hash=mhash)

    # Also verify /v1/rounds/{id}/evidence exposes top-level min_overtake_pauroc_gain when > 0.
    t0 = datetime(2026, 12, 18, 0, 0, 0, tzinfo=timezone.utc)
    api_fx = {
        "campaign": {
            "id": manifest["campaign_id"],
            "title": "Testnet CXR 02",
            "status": "open",
            "manifest_version": 1,
            "manifest": manifest,
            "manifest_hash": mhash,
            "submission_fee_history": [],
            "visibility": built.visibility,
            "opened_at_block": 100,
            "created_at": t0,
            "updated_at": t0,
        },
        "round": {
            "id": 108,
            "campaign_id": manifest["campaign_id"],
            "round_ordinal": 2,
            "status": dec.status,
            "void_reason": dec.void_reason,
            "seed_block": 9600,
            "leader_submission_id": 401,
            "winner_submission_id": dec.winner_submission_id,
            "overtaken": dec.overtaken,
            "leader_quality": dec.leader_quality,
            "eligible_labels": list(labels),
            "skipped_labels": [],
            "started_at": t0,
            "settled_at": t0,
            "draw_id": 108,
            "draw_seed": "a" * 64,
            "listing_sha256": "sha256:" + "b" * 64,
            "draw_policy": "balanced-v2",
            "draw_policy_params": {},
        },
        "items": [
            {"item_index": i, "opaque_item_id": it["opaque_item_id"], "labels_json": it["labels"]}
            for i, it in enumerate(items_db)
        ],
        "entries": [
            {
                **e,
                "sha256": "sha256:" + f"{e['submission_id']:064x}",
                "reason_code": None,
                "gpu_observed": "T4",
                "host_load_s": 5.0,
                "host_eval_s": 5.0,
                "predictions_json": e["predictions"],
                "completed_at": t0,
            }
            for e in evidence["entries"]
        ],
    }
    api_conn = _EvidenceApiConn({108: api_fx}, api_fx["campaign"], [], {})

    @contextmanager
    def _fake_connect(*_a, **_kw):
        yield api_conn

    orig_connect = server.connect
    server.connect = _fake_connect  # type: ignore[assignment]
    try:
        resp = TestClient(server.app).get("/v1/rounds/108/evidence")
        assert resp.status_code == 200
        api_body = resp.json()
        assert api_body["overtake_epsilon"] == 0.03
        assert api_body["min_overtake_pauroc_gain"] == 0.05
        assert api_body["scoring_rule"]["min_overtake_pauroc_gain"] == 0.05
        assert api_body["scoring_rule"]["min_overtake_error_reduction"] == 0.7
        assert api_body["scoring_rule"]["clinical_overtake_quality_only"] is True
        assert api_body["scoring_rule"]["require_non_regressing_quality"] is True
        assert api_body["scoring_rule"]["anchor_quality_margin"] == 0.003
        assert api_body["scoring_rule"]["efficiency_overtake"] == {
            "min_speedup_ratio": 2.0,
            "min_cost_reduction_ratio": 2.0,
            "max_quality_drop": 0.003,
            "max_pauroc_drop": 0.003,
            "max_label_pauroc_drop": 0.005,
            "max_label_q_drop": 0.015,
        }
    finally:
        server.connect = orig_connect  # type: ignore[assignment]


def test_auditor_verifies_p1_2_decay_preservation_pagination_and_vacated_round() -> None:
    """PR #94 audit regressions:
    1) _fetch_campaign_history_to_origin walks the full decay-epoch chain (won_at_block == target)
       and includes an immediate 'seeded' predecessor when stopping on a different epoch.
    2) verify_campaign_leader_history accepts Path-2 / same-hotkey overtakes preserving won_at_block,
       rejects forged decay resets on same-hotkey overtakes, and verifies 'vacated' round evidence.
    """
    # 1. History pagination walks across decay-preserving overtaken rows sharing won_at_block=500,
    #    stopping before the older epoch (id=1, won_at_block=100).
    rows_chain = [
        {"id": 1, "event": "overtaken", "round_id": 1, "submission_id": 10, "won_at_block": 100},
        {"id": 2, "event": "overtaken", "round_id": 2, "submission_id": 20, "won_at_block": 500},
        {"id": 3, "event": "defended", "round_id": 3, "submission_id": 20, "won_at_block": 500},
        {"id": 4, "event": "overtaken", "round_id": 4, "submission_id": 30, "won_at_block": 500},
        {"id": 5, "event": "defended", "round_id": 5, "submission_id": 30, "won_at_block": 500},
    ]

    def _mk_getter(all_rows):
        def _getter(url: str) -> dict[str, Any]:
            qs = dict(p.split("=", 1) for p in url.split("?", 1)[1].split("&"))
            rows = list(reversed(all_rows))
            if "before_id" in qs:
                rows = [r for r in rows if r["id"] < int(qs["before_id"])]
            page = rows[:2]
            has_more = len(rows) > 2
            return {"history": page, "has_more": has_more, "next_before_id": page[-1]["id"] if has_more else None}
        return _getter

    hist = auditor._fetch_campaign_history_to_origin("https://api.radiant.test", "c1", _mk_getter(rows_chain), page_limit=2)
    assert [r["id"] for r in hist] == [2, 3, 4, 5]

    # When the immediate predecessor with a different won_at_block is 'seeded', include it as root anchor.
    rows_seeded = [
        {"id": 1, "event": "seeded", "round_id": None, "submission_id": 10, "won_at_block": 100, "is_seed_leader": True},
        {"id": 2, "event": "overtaken", "round_id": 2, "submission_id": 20, "won_at_block": 500, "is_seed_leader": False},
    ]
    hist_seed = auditor._fetch_campaign_history_to_origin("https://api.radiant.test", "c1", _mk_getter(rows_seeded), page_limit=2)
    assert [r["id"] for r in hist_seed] == [1, 2]

    # 2. End-to-end verify_campaign_leader_history with a same-hotkey overtake preserving won_at_block=8550000
    #    in round 2 (seed_block=8560000), followed by a forged decay-reset rejection.
    fx1 = _build_synthetic_round_fixture(round_id=41, round_ordinal=1, seed_block=8550000, leader_sub=101, challenger_sub=102, challenger_better=True)
    manifest = fx1["manifest"]
    camp = {"campaign_id": manifest["campaign_id"], "manifest": manifest, "manifest_hash": fx1["manifest_hash"]}
    ev1 = {
        "round_id": 41, "campaign_id": manifest["campaign_id"], "status": "completed", "seed_block": 8550000,
        "manifest_hash": fx1["manifest_hash"], "eligible_labels": list(fx1["round"]["eligible_labels"]), "skipped_labels": [],
        "leader_submission_id": 101, "winner_submission_id": 102, "overtaken": True, "leader_quality": fx1["decision"].leader_quality,
        "items": [{"opaque_item_id": it["opaque_item_id"], "labels": it["labels_json"]} for it in fx1["items"]],
        "entries": [{**e, "predictions": ({k: v for k, v in e["predictions_json"].items() if k != "stray-volume-token"} if e["status"] == "scored" else {})} for e in fx1["entries"]],
    }
    win1_hk = next(e["hotkey"] for e in ev1["entries"] if e["submission_id"] == 102)

    # Round 2: same hotkey (win1_hk) overtakes itself at seed_block=8560000 -> won_at_block MUST stay 8550000.
    fx2 = _build_synthetic_round_fixture(round_id=42, round_ordinal=2, seed_block=8560000, leader_sub=102, challenger_sub=103, challenger_better=True)
    ev2_entries = []
    for e in fx2["entries"]:
        ee = {**e, "predictions": ({k: v for k, v in e["predictions_json"].items() if k != "stray-volume-token"} if e["status"] == "scored" else {})}
        if ee["submission_id"] in (102, 103):
            ee["hotkey"] = win1_hk
        ev2_entries.append(ee)
    ev2 = {
        "round_id": 42, "campaign_id": manifest["campaign_id"], "status": "completed", "seed_block": 8560000,
        "manifest_hash": fx2["manifest_hash"], "eligible_labels": list(fx2["round"]["eligible_labels"]), "skipped_labels": [],
        "leader_submission_id": 102, "winner_submission_id": 103, "overtaken": True, "leader_quality": fx2["decision"].leader_quality,
        "items": [{"opaque_item_id": it["opaque_item_id"], "labels": it["labels_json"]} for it in fx2["items"]],
        "entries": ev2_entries,
    }
    ev_map = {41: ev1, 42: ev2}

    honest_history = [
        {
            "id": 10, "round_id": 41, "submission_id": 102, "hotkey": win1_hk, "event": "overtaken",
            "won_at_block": 8550000, "is_seed_leader": False,
            "score": fx1["scored"][102].final_score, "quality": fx1["decision"].leader_quality,
        },
        {
            "id": 11, "round_id": 42, "submission_id": 103, "hotkey": win1_hk, "event": "overtaken",
            "won_at_block": 8550000, "is_seed_leader": False,
            "score": fx2["scored"][103].final_score, "quality": fx2["decision"].leader_quality,
        },
    ]
    verified_leader = auditor.verify_campaign_leader_history(camp, honest_history, lambda rid: ev_map[rid])
    assert verified_leader is not None
    assert verified_leader["submission_id"] == 103
    assert verified_leader["won_at_block"] == 8550000

    # Forged decay reset (won_at_block=8560000 on same-hotkey overtake) MUST fail both with and without predecessor!
    forged_reset = [honest_history[0], {**honest_history[1], "won_at_block": 8560000}]
    with pytest.raises(auditor.AuditMismatchError, match="won_at_block"):
        auditor.verify_campaign_leader_history(camp, forged_reset, lambda rid: ev_map[rid])
    with pytest.raises(auditor.AuditMismatchError, match="predecessor leader row"):
        auditor.verify_campaign_leader_history(camp, [{**honest_history[1], "won_at_block": 8560000}], lambda rid: ev_map[rid])

    # Forged 'vacated' row pointing at round 41 (which actually had winner=102) MUST fail!
    with pytest.raises(auditor.AuditMismatchError, match="history says vacated"):
        auditor.verify_campaign_leader_history(
            camp,
            [{"id": 12, "round_id": 41, "submission_id": None, "hotkey": None, "event": "vacated", "won_at_block": 8550000, "is_seed_leader": False}],
            lambda rid: ev_map[rid],
        )

    # Stale predecessor mismatch on an overtaken row (stored history sub=999 != round 42 leader sub=102) MUST fail!
    stale_pred_history = [
        {**honest_history[0], "submission_id": 999, "event": "seeded", "round_id": None, "is_seed_leader": True},
        honest_history[1],
    ]
    with pytest.raises(auditor.AuditMismatchError, match="predecessor 999"):
        auditor.verify_campaign_leader_history(camp, stale_pred_history, lambda rid: ev_map[rid])


