"""End-to-end verification helper for the recomputing auditor and 1-hop evidence route.

Two modes:

1. Self-contained multi-round simulation (default, zero external network/DB):
       uv run --extra validator python -m scripts.auditor_e2e

   Starts the real FastAPI ``api.server:app`` on a loopback port and replays a
   3-round campaign lifecycle (Round 1 overtake -> Round 2 defense with linear
   decay -> Round 3 new overtake -> tamper + safe state-file fallback), verifying
   that ``scripts.auditor`` fetches fresh evidence from
   ``GET /v1/campaigns/{campaign_id}/rounds/{round_ordinal}/evidence`` as new
   rounds settle and submits the exact recomputed weights on every transition.

2. Live owner validator verification:
       uv run --extra chain python -m scripts.auditor_e2e \\
           --api-url https://api.joinradiant.app \\
           --network test --netuid 706 --check-metagraph

   Verifies live ``/health``, ``/v1/info``, ``/v1/weights``, ``/v1/campaigns``,
   ``/v1/campaigns/{id}/leader-history``, and 1-hop
   ``/v1/campaigns/{id}/rounds/{ordinal}/evidence`` parity with
   ``/v1/rounds/{round_id}/evidence`` (plus optional live Bittensor 11.x
   metagraph UID ownership verification).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import socket
import sys
import tempfile
import threading
import time
import urllib.parse
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from campaign.manifest import compute_manifest_hash, normalise_pins
from round.quality import compute_entry_quality
from round.rank import rank_round
from round.score import (
    EntryMetrics,
    clinical_overtake_quality_only_for,
    efficiency_overtake_for,
    eligible_label_aurocs,
    eligible_label_qualities,
    mean_eligible_auroc,
    min_crown_quality_for,
    min_overtake_error_reduction_for,
    min_overtake_pauroc_gain_for,
    require_non_regressing_quality_for,
    score_round_entries,
)
from sandbox.pricing import compute_cost_usd
from scripts import auditor
from weights.build import _allocate_weights, linear_decay_share

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FIXTURE_MANIFEST = REPO_ROOT / "campaign" / "fixtures" / "testnet-cxr-001.json"
_FORBIDDEN_EVIDENCE_FIELDS = (
    "volume_token",
    "image_sha256",
    "pixel_sha256",
    "findings_json",
)


def _load_manifest() -> tuple[dict[str, Any], dict[str, Any], str]:
    raw = json.loads(DEFAULT_FIXTURE_MANIFEST.read_text(encoding="utf-8"))
    pinned = normalise_pins(raw)
    return raw, pinned, compute_manifest_hash(pinned)


def _synthetic_round(
    *,
    manifest: dict[str, Any],
    manifest_hash: str,
    round_id: int,
    round_ordinal: int,
    seed_block: int,
    leader_sub: int,
    leader_hotkey: str,
    challenger_sub: int,
    challenger_hotkey: str,
    challenger_better: bool,
) -> dict[str, Any]:
    labels = tuple(manifest["labels"])
    n_items = 40
    items: list[dict[str, Any]] = []
    for idx in range(n_items):
        oid = hashlib.sha256(f"e2e-r{round_id}-o{round_ordinal}-item-{idx}".encode()).hexdigest()
        lbls = {lbl: (1 if ((idx + j * 3) % 2 == 0) else 0) for j, lbl in enumerate(labels)}
        items.append({
            "item_index": idx,
            "opaque_item_id": oid,
            "labels_json": lbls,
        })

    def _preds(good: bool) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for idx, it in enumerate(items):
            if good:
                out[it["opaque_item_id"]] = {
                    lbl: round(0.91 if it["labels_json"][lbl] else 0.09, 3)
                    for lbl in labels
                }
            else:
                out[it["opaque_item_id"]] = {
                    lbl: round(
                        (0.62 if idx % 3 != 0 else 0.32) if it["labels_json"][lbl] else (0.38 if idx % 3 != 0 else 0.68),
                        3,
                    )
                    for lbl in labels
                }
        return out

    leader_preds = _preds(good=not challenger_better)
    challenger_preds = _preds(good=challenger_better)
    q_leader = compute_entry_quality(
        items=items,
        predictions_by_key=leader_preds,
        key_field="opaque_item_id",
        manifest=manifest,
        eligible_labels=list(labels),
    )
    q_challenger = compute_entry_quality(
        items=items,
        predictions_by_key=challenger_preds,
        key_field="opaque_item_id",
        manifest=manifest,
        eligible_labels=list(labels),
    )

    leader_cost = compute_cost_usd("T4", 14.0, cpus=4, memory_mib=4096)
    challenger_cost = compute_cost_usd("T4", 11.0, cpus=2, memory_mib=4096)
    metrics = [
        EntryMetrics(
            leader_sub,
            "leader",
            "scored",
            q_leader.quality,
            14.0,
            leader_cost,
            seed_block - 200,
            mean_auroc=mean_eligible_auroc(q_leader.per_label),
            label_aurocs=eligible_label_aurocs(q_leader.per_label),
            label_qualities=eligible_label_qualities(q_leader.per_label),
        ),
        EntryMetrics(
            challenger_sub,
            "challenger",
            "scored",
            q_challenger.quality,
            11.0,
            challenger_cost,
            seed_block - 100,
            mean_auroc=mean_eligible_auroc(q_challenger.per_label),
            label_aurocs=eligible_label_aurocs(q_challenger.per_label),
            label_qualities=eligible_label_qualities(q_challenger.per_label),
        ),
    ]
    scored = score_round_entries(metrics, manifest["scoring_rule"])
    decision = rank_round(
        metrics,
        scored,
        overtake_epsilon=float(manifest["scoring_rule"]["overtake_epsilon"]),
        min_crown_quality=min_crown_quality_for(manifest["scoring_rule"]),
        min_overtake_pauroc_gain=min_overtake_pauroc_gain_for(manifest["scoring_rule"]),
        min_overtake_error_reduction=min_overtake_error_reduction_for(manifest["scoring_rule"]),
        clinical_overtake_quality_only=clinical_overtake_quality_only_for(manifest["scoring_rule"]),
        require_non_regressing_quality=require_non_regressing_quality_for(manifest["scoring_rule"]),
        efficiency_overtake=efficiency_overtake_for(manifest["scoring_rule"]),
    )
    t0 = datetime(2026, 12, 12, 12, round_ordinal, 0, tzinfo=timezone.utc)
    entries = [
        {
            "entry_id": round_id * 10 + 1,
            "round_id": round_id,
            "submission_id": leader_sub,
            "sha256": f"sha256:{hashlib.sha256(f'sub-{leader_sub}'.encode()).hexdigest()}",
            "hotkey": leader_hotkey,
            "commit_block": seed_block - 200,
            "role": "leader",
            "status": "scored",
            "reason_code": None,
            "gpu_requested": "T4",
            "gpu_observed": "T4",
            "cpus_requested": 4,
            "memory_mib_requested": 4096,
            "pricing_version": "modal-sandbox-v2",
            "host_load_s": 2.0,
            "host_eval_s": 12.0,
            "sandbox_wall_s": 14.0,
            "cost_usd": leader_cost,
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
            "entry_id": round_id * 10 + 2,
            "round_id": round_id,
            "submission_id": challenger_sub,
            "sha256": f"sha256:{hashlib.sha256(f'sub-{challenger_sub}'.encode()).hexdigest()}",
            "hotkey": challenger_hotkey,
            "commit_block": seed_block - 100,
            "role": "challenger",
            "status": "scored",
            "reason_code": None,
            "gpu_requested": "T4",
            "gpu_observed": "T4",
            "cpus_requested": 2,
            "memory_mib_requested": 4096,
            "pricing_version": "modal-sandbox-v2",
            "host_load_s": 1.8,
            "host_eval_s": 9.2,
            "sandbox_wall_s": 11.0,
            "cost_usd": challenger_cost,
            "quality_score": scored[challenger_sub].quality,
            "speed_score": scored[challenger_sub].speed,
            "cost_score": scored[challenger_sub].cost,
            "final_score": scored[challenger_sub].final_score,
            "per_label_metrics": q_challenger.per_label,
            "failed_items": q_challenger.failed_items,
            "predictions_json": challenger_preds,
            "completed_at": t0,
        },
    ]
    entries.sort(key=lambda e: (-(e["final_score"] or 0.0), e["role"], e["entry_id"]))
    round_row = {
        "id": round_id,
        "campaign_id": manifest["campaign_id"],
        "round_ordinal": round_ordinal,
        "status": "completed",
        "void_reason": None,
        "seed_block": seed_block,
        "leader_submission_id": leader_sub,
        "winner_submission_id": decision.winner_submission_id,
        "leader_quality": decision.leader_quality,
        "overtaken": decision.overtaken,
        "eligible_labels": list(labels),
        "skipped_labels": [],
        "started_at": t0,
        "heartbeat_at": t0,
        "settled_at": t0,
    }
    return {
        "round": round_row,
        "items": items,
        "entries": entries,
        "scored": scored,
        "decision": decision,
        "manifest_hash": manifest_hash,
    }


class _Cursor:
    def __init__(self, rows: list[dict[str, Any]] | None = None) -> None:
        self._rows = list(rows or [])

    def fetchone(self) -> dict[str, Any] | None:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> list[dict[str, Any]]:
        return list(self._rows)


class _SimApiState:
    def __init__(self, campaign: dict[str, Any]) -> None:
        self.campaign = campaign
        self.rounds_by_id: dict[int, dict[str, Any]] = {}
        self.history: list[dict[str, Any]] = []
        self.weight_set: dict[str, Any] = {}

    def execute(self, query: str, params: tuple[Any, ...] = ()) -> _Cursor:
        q = " ".join(query.split())
        if "FROM campaigns WHERE id = %s" in q:
            return _Cursor([self.campaign] if params[0] == self.campaign["id"] else [])
        if "FROM campaigns ORDER BY" in q:
            return _Cursor([self.campaign])
        if "FROM rounds WHERE id = %s" in q:
            fx = self.rounds_by_id.get(int(params[0]))
            return _Cursor([fx["round"]] if fx else [])
        if "FROM rounds WHERE campaign_id = %s AND round_ordinal = %s" in q:
            cid_p, ord_p = str(params[0]), int(params[1])
            for fx in self.rounds_by_id.values():
                r = fx["round"]
                if r["campaign_id"] == cid_p and int(r["round_ordinal"]) == ord_p:
                    return _Cursor([r])
            return _Cursor([])
        if "FROM round_evidence_items WHERE round_id = %s" in q:
            fx = self.rounds_by_id.get(int(params[0]))
            if not fx or fx["round"]["status"] != "completed":
                return _Cursor([])
            return _Cursor([
                {"item_index": it["item_index"], "opaque_item_id": it["opaque_item_id"], "labels_json": it["labels_json"]}
                for it in fx["items"]
            ])
        if "FROM round_entries re JOIN submissions s ON s.id = re.submission_id WHERE re.round_id = %s" in q:
            fx = self.rounds_by_id.get(int(params[0]))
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
            return _Cursor([self.weight_set] if self.weight_set else [])
        if "FROM schema_migrations" in q:
            return _Cursor([{"n": 3}])
        raise AssertionError(f"Unexpected SQL in _SimApiState: {q}")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@contextmanager
def _run_local_api_server(state: _SimApiState, recorded_paths: list[str]):
    import uvicorn
    from api import server

    orig_connect = server.connect

    @contextmanager
    def _fake_connect(*_a: Any, **_kw: Any):
        yield state

    class _PathRecorderMiddleware:
        def __init__(self, app: Any) -> None:
            self.app = app

        async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
            if scope.get("type") == "http":
                recorded_paths.append(str(scope.get("path", "")))
            await self.app(scope, receive, send)

    server.connect = _fake_connect  # type: ignore[assignment]
    server.reset_rate_limiter()
    server.reset_response_cache()

    port = _free_port()
    cfg = uvicorn.Config(
        _PathRecorderMiddleware(server.app),
        host="127.0.0.1",
        port=port,
        log_level="error",
        access_log=False,
    )
    uv_server = uvicorn.Server(cfg)
    thread = threading.Thread(target=uv_server.run, daemon=True)
    thread.start()

    base_url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        try:
            health = auditor._http_get_json(f"{base_url}/health", timeout_s=1.0)
            if health.get("ok"):
                break
        except Exception:
            time.sleep(0.05)
    else:
        uv_server.should_exit = True
        thread.join(timeout=3.0)
        server.connect = orig_connect
        raise RuntimeError("local test API server failed to start")

    try:
        yield base_url, server
    finally:
        uv_server.should_exit = True
        thread.join(timeout=5.0)
        server.connect = orig_connect
        server.reset_response_cache()
        server.reset_rate_limiter()


def run_simulation() -> dict[str, Any]:
    """Run a 3-round live-HTTP simulation proving multi-round audit relay & weight submission."""
    raw_manifest, manifest, manifest_hash = _load_manifest()
    cid = str(manifest["campaign_id"])
    t0 = datetime(2026, 12, 12, 12, 0, 0, tzinfo=timezone.utc)
    campaign = {
        "id": cid,
        "title": raw_manifest["title"],
        "status": "open",
        "manifest_version": 1,
        "manifest": manifest,
        "manifest_hash": manifest_hash,
        "submission_fee_history": [
            {"amount_tao": "0.01", "recipient": "5OwnerFeeRecipient1111111111111111111111111111111", "effective_from_block": 0}
        ],
        "visibility": raw_manifest["visibility"],
        "opened_at_block": 8500000,
        "created_at": t0,
        "updated_at": t0,
    }

    burn_uid = 0
    burn_hk = "5OwnerBurnHotkey11111111111111111111111111111111"
    seed_hk = "5SeedBaselineHotkey11111111111111111111111111111"
    miner_a_uid, miner_a_hk = 17, "5MinerAHotkey11111111111111111111111111111111111"
    miner_b_uid, miner_b_hk = 22, "5MinerBHotkey11111111111111111111111111111111111"
    miner_c_hk = "5MinerCHotkey11111111111111111111111111111111111"
    uid_by_hotkey = {burn_hk: burn_uid, miner_a_hk: miner_a_uid, miner_b_hk: miner_b_uid}

    state = _SimApiState(campaign)
    state.history = [{
        "id": 1,
        "round_id": None,
        "round_ordinal": None,
        "submission_id": 101,
        "sha256": f"sha256:{'1' * 64}",
        "hotkey": seed_hk,
        "event": "seeded",
        "won_at_block": 8540000,
        "is_seed_leader": True,
        "score": None,
        "quality": None,
        "created_at": t0,
    }]

    def _publish_weights(ws_id: int, block: int, lh_id: int, sub_id: int, hk: str, uid: int, won_at: int) -> dict[int, float]:
        share = linear_decay_share(manifest["emission_rule"], block - won_at)
        weights = _allocate_weights({uid: share}, burn_uid=burn_uid)
        state.weight_set = {
            "id": ws_id,
            "block_number": block,
            "burn_uid": burn_uid,
            "weights_json": {str(u): w for u, w in weights.items()},
            "breakdown_json": [{
                "campaign_id": cid,
                "status": "active",
                "leader_history_id": lh_id,
                "submission_id": sub_id,
                "hotkey": hk,
                "uid": uid,
                "won_at_block": won_at,
                "blocks_held": block - won_at,
                "emission_share": round(share, 6),
            }],
            "set_on_chain": True,
            "tx_hash": f"{block}-0001",
            "created_at": t0,
        }
        return weights

    recorded_paths: list[str] = []
    stages: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="radiant-auditor-e2e-") as tmpdir, _run_local_api_server(
        state, recorded_paths
    ) as (base_url, server):
        state_file = Path(tmpdir) / "auditor-state.json"

        def _http_proxy(url: str) -> Any:
            parsed = urllib.parse.urlsplit(url)
            target = f"{base_url}{parsed.path}" + (f"?{parsed.query}" if parsed.query else "")
            return auditor._http_get_json(target, timeout_s=10.0)

        # Stage 1: Round 1 settles -> Miner A overtakes seed leader.
        fx1 = _synthetic_round(
            manifest=manifest, manifest_hash=manifest_hash,
            round_id=10, round_ordinal=1, seed_block=8550000,
            leader_sub=101, leader_hotkey=seed_hk,
            challenger_sub=102, challenger_hotkey=miner_a_hk,
            challenger_better=True,
        )
        state.rounds_by_id[10] = fx1
        state.history.append({
            "id": 2, "round_id": 10, "round_ordinal": 1, "submission_id": 102,
            "sha256": fx1["entries"][0]["sha256"], "hotkey": miner_a_hk,
            "event": "overtaken", "won_at_block": 8550000, "is_seed_leader": False,
            "score": fx1["scored"][102].final_score, "quality": fx1["decision"].leader_quality, "created_at": t0,
        })
        w1 = _publish_weights(1, 8550360, 2, 102, miner_a_hk, miner_a_uid, 8550000)

        recorded_paths.clear()
        # Real TCP dry-run directly against loopback URL (no get_json wrapper)
        dry_r1 = auditor.run_once(
            api_url=base_url, network="test", netuid=706,
            wallet_name="", wallet_hotkey="", dry_run=True, verify=True,
            uid_by_hotkey=uid_by_hotkey, expected_burn_hotkey=burn_hk,
        )
        assert dry_r1["verified"] is True
        assert f"/v1/campaigns/{cid}/rounds/1/evidence" in recorded_paths
        assert "/v1/rounds/10/evidence" not in recorded_paths

        submitted_r1: list[dict[int, float]] = []
        live_r1 = auditor.run_once(
            api_url="https://api.radiant.e2e", network="test", netuid=706,
            wallet_name="aud", wallet_hotkey="hk", dry_run=False, verify=True,
            state_file=state_file, uid_by_hotkey=uid_by_hotkey, expected_burn_hotkey=burn_hk,
            get_json=_http_proxy,
            submit_fn=lambda **kw: (submitted_r1.append(dict(kw["weights"])) or (True, "8550361-0001")),
        )
        assert live_r1["set_on_chain"] is True and submitted_r1 == [w1]
        stages.append({"stage": "round_1_overtake", "ok": True, "verified_rounds": live_r1["verified_rounds"], "weights": live_r1["weights"]})

        # Stage 2: Round 2 settles -> Miner A defends; linear decay continues without resetting won_at_block.
        server.reset_response_cache()
        fx2 = _synthetic_round(
            manifest=manifest, manifest_hash=manifest_hash,
            round_id=11, round_ordinal=2, seed_block=8600000,
            leader_sub=102, leader_hotkey=miner_a_hk,
            challenger_sub=103, challenger_hotkey=miner_c_hk,
            challenger_better=False,
        )
        state.rounds_by_id[11] = fx2
        state.history.append({
            "id": 3, "round_id": 11, "round_ordinal": 2, "submission_id": 102,
            "sha256": fx1["entries"][0]["sha256"], "hotkey": miner_a_hk,
            "event": "defended", "won_at_block": 8550000, "is_seed_leader": False,
            "score": fx2["scored"][102].final_score, "quality": fx2["decision"].leader_quality, "created_at": t0,
        })
        w2 = _publish_weights(2, 8600400, 3, 102, miner_a_hk, miner_a_uid, 8550000)
        assert w2[miner_a_uid] < w1[miner_a_uid]

        recorded_paths.clear()
        submitted_r2: list[dict[int, float]] = []
        live_r2 = auditor.run_once(
            api_url="https://api.radiant.e2e", network="test", netuid=706,
            wallet_name="aud", wallet_hotkey="hk", dry_run=False, verify=True,
            state_file=state_file, uid_by_hotkey=uid_by_hotkey, expected_burn_hotkey=burn_hk,
            get_json=_http_proxy,
            submit_fn=lambda **kw: (submitted_r2.append(dict(kw["weights"])) or (True, "8600401-0001")),
        )
        assert live_r2["verified"] is True and live_r2["set_on_chain"] is True and submitted_r2 == [w2]
        assert f"/v1/campaigns/{cid}/rounds/1/evidence" in recorded_paths
        assert f"/v1/campaigns/{cid}/rounds/2/evidence" in recorded_paths
        stages.append({"stage": "round_2_defense_decay", "ok": True, "verified_rounds": live_r2["verified_rounds"], "weights": live_r2["weights"]})

        # Stage 3: Round 3 settles -> Miner B (UID 22) overtakes Miner A; clock resets to Round 3 seed_block.
        server.reset_response_cache()
        fx3 = _synthetic_round(
            manifest=manifest, manifest_hash=manifest_hash,
            round_id=12, round_ordinal=3, seed_block=8650000,
            leader_sub=102, leader_hotkey=miner_a_hk,
            challenger_sub=104, challenger_hotkey=miner_b_hk,
            challenger_better=True,
        )
        state.rounds_by_id[12] = fx3
        state.history.append({
            "id": 4, "round_id": 12, "round_ordinal": 3, "submission_id": 104,
            "sha256": fx3["entries"][0]["sha256"], "hotkey": miner_b_hk,
            "event": "overtaken", "won_at_block": 8650000, "is_seed_leader": False,
            "score": fx3["scored"][104].final_score, "quality": fx3["decision"].leader_quality, "created_at": t0,
        })
        w3 = _publish_weights(3, 8650100, 4, 104, miner_b_hk, miner_b_uid, 8650000)

        recorded_paths.clear()
        submitted_r3: list[dict[int, float]] = []
        live_r3 = auditor.run_once(
            api_url="https://api.radiant.e2e", network="test", netuid=706,
            wallet_name="aud", wallet_hotkey="hk", dry_run=False, verify=True,
            state_file=state_file, uid_by_hotkey=uid_by_hotkey, expected_burn_hotkey=burn_hk,
            get_json=_http_proxy,
            submit_fn=lambda **kw: (submitted_r3.append(dict(kw["weights"])) or (True, "8650101-0001")),
        )
        assert live_r3["verified"] is True and live_r3["set_on_chain"] is True and submitted_r3 == [w3]
        assert live_r3["verified_rounds"] == [12]
        assert f"/v1/campaigns/{cid}/rounds/3/evidence" in recorded_paths
        assert f"/v1/campaigns/{cid}/rounds/1/evidence" not in recorded_paths
        stages.append({"stage": "round_3_new_overtake", "ok": True, "verified_rounds": live_r3["verified_rounds"], "weights": live_r3["weights"]})

        # Stage 4: Tampered Round 3 evidence falls back safely to persisted verified w3 (and blocks if UID holder changes).
        def _tampered_proxy(url: str) -> Any:
            data = _http_proxy(url)
            if url.endswith(f"/v1/campaigns/{cid}/rounds/3/evidence"):
                data = copy.deepcopy(data)
                data["entries"][0]["quality_score"] = round(float(data["entries"][0]["quality_score"]) + 0.05, 6)
            return data

        submitted_fb: list[dict[int, float]] = []
        fb = auditor.run_once(
            api_url="https://api.radiant.e2e", network="test", netuid=706,
            wallet_name="aud", wallet_hotkey="hk", dry_run=False, verify=True,
            state_file=state_file, uid_by_hotkey=uid_by_hotkey, expected_burn_hotkey=burn_hk,
            get_json=_tampered_proxy,
            submit_fn=lambda **kw: (submitted_fb.append(dict(kw["weights"])) or (True, "8650200-0001")),
        )
        assert fb["verified"] is False and fb["fallback_used"] is True and submitted_fb == [w3]

        blocked = False
        try:
            auditor.run_once(
                api_url="https://api.radiant.e2e", network="test", netuid=706,
                wallet_name="aud", wallet_hotkey="hk", dry_run=False, verify=True,
                state_file=state_file,
                uid_by_hotkey={burn_hk: burn_uid, "5DifferentMinerB11111111111111111111111111111111": miner_b_uid},
                expected_burn_hotkey=burn_hk,
                get_json=_tampered_proxy,
                submit_fn=lambda **_kw: (True, "unexpected"),
            )
        except auditor.AuditMismatchError:
            blocked = True
        assert blocked, "fallback must refuse to submit when a paid UID changed holder"
        stages.append({"stage": "tamper_and_safe_fallback", "ok": True, "fallback_weights": fb["weights"]})

    return {"mode": "simulate", "ok": True, "stages": stages}


def run_live_check(
    *,
    api_url: str,
    network: str,
    netuid: int,
    burn_uid: int | None = None,
    burn_hotkey: str = "",
    check_metagraph: bool = False,
    require_ordinal_route: bool = False,
    get_json: Any = None,
    fetch_metagraph_fn: Any = None,
) -> dict[str, Any]:
    """Verify a live owner validator API end-to-end (non-destructive dry-run)."""
    base = auditor._validate_api_url(api_url, allow_loopback_http=True)
    raw_getter = get_json or auditor._http_get_json
    health = raw_getter(f"{base}/health")
    if not health.get("ok"):
        raise RuntimeError(f"/health returned non-ok: {health}")
    info = raw_getter(f"{base}/v1/info")

    uid_by_hotkey: dict[str, int] | None = None
    if check_metagraph or burn_hotkey:
        api_network = str(info.get("network") or "")
        api_netuid = auditor._parse_exact_int(info.get("netuid"))
        if api_network != network or api_netuid != int(netuid):
            raise RuntimeError(
                f"API /v1/info target ({api_network!r}, netuid={api_netuid}) does not match "
                f"requested metagraph target ({network!r}, netuid={netuid})"
            )
        mg_fn = fetch_metagraph_fn or auditor._fetch_metagraph_hotkeys
        uid_by_hotkey = mg_fn(network, netuid)

    routes_called: list[str] = []
    ordinal_route_404s: list[str] = []

    def _recording_getter(url: str) -> Any:
        parsed = urllib.parse.urlsplit(url)
        rel = parsed.path + (f"?{parsed.query}" if parsed.query else "")
        routes_called.append(rel)
        try:
            return raw_getter(url)
        except auditor._HttpStatusError as exc:
            if exc.status_code == 404 and parsed.path.endswith("/evidence") and "/campaigns/" in parsed.path:
                ordinal_route_404s.append(parsed.path)
            raise

    res = auditor.run_once(
        api_url=base,
        network=network,
        netuid=netuid,
        wallet_name="",
        wallet_hotkey="",
        dry_run=True,
        verify=True,
        uid_by_hotkey=uid_by_hotkey,
        expected_burn_uid=burn_uid,
        expected_burn_hotkey=burn_hotkey,
        get_json=_recording_getter,
    )

    # Cross-check parity and privacy on every verified campaign evidence route that succeeded.
    parity_checks: list[dict[str, Any]] = []
    for path in routes_called:
        clean_path = path.split("?", 1)[0]
        if clean_path.startswith("/v1/campaigns/") and clean_path.endswith("/evidence") and clean_path not in ordinal_route_404s:
            ev_ord = raw_getter(f"{base}{clean_path}")
            rid = int(ev_ord["round_id"])
            ev_id = raw_getter(f"{base}/v1/rounds/{rid}/evidence")
            if ev_ord != ev_id:
                raise RuntimeError(f"evidence parity mismatch between {clean_path} and /v1/rounds/{rid}/evidence")
            raw = json.dumps(ev_ord)
            leaked = [f for f in _FORBIDDEN_EVIDENCE_FIELDS if f in raw]
            if leaked:
                raise RuntimeError(f"sensitive fields leaked in {clean_path}: {leaked}")
            parity_checks.append({"path": clean_path, "round_id": rid, "items": len(ev_ord.get("items", []))})

    if require_ordinal_route:
        if ordinal_route_404s:
            raise RuntimeError(f"1-hop campaign evidence route returned 404 (not deployed yet?): {ordinal_route_404s}")
        if not parity_checks:
            raise RuntimeError(
                "1-hop campaign evidence route was never exercised (no settled rounds in active crown history; "
                "requires at least one settled round to verify)"
            )

    return {
        "mode": "live",
        "ok": True,
        "api_url": base,
        "info": info,
        "metagraph_checked": uid_by_hotkey is not None,
        "metagraph_neurons": len(uid_by_hotkey) if uid_by_hotkey is not None else None,
        "weight_set_id": res["weight_set_id"],
        "owner_block_number": res["owner_block_number"],
        "burn_uid": res["burn_uid"],
        "weights": res["weights"],
        "verified": res["verified"],
        "verified_rounds": res["verified_rounds"],
        "routes_called": routes_called,
        "ordinal_route_404s": ordinal_route_404s,
        "parity_checks": parity_checks,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m scripts.auditor_e2e")
    p.add_argument("--api-url", default="", help="live owner validator API URL (omit to run local multi-round simulation)")
    p.add_argument("--network", default="test", help="Bittensor network for live --check-metagraph (default: test)")
    p.add_argument("--netuid", type=int, default=706, help="Bittensor netuid for live --check-metagraph (default: 706)")
    p.add_argument("--burn-uid", type=int, default=None, help="expected burn UID for live verification")
    p.add_argument("--burn-hotkey", default="", help="expected burn hotkey for live verification")
    p.add_argument("--check-metagraph", action="store_true", help="also fetch live Bittensor metagraph and verify UID ownership")
    p.add_argument(
        "--require-ordinal-route",
        action="store_true",
        help="fail if GET /v1/campaigns/{id}/rounds/{ordinal}/evidence returns 404 (no legacy fallback)",
    )
    p.add_argument("--json", action="store_true", help="emit machine-readable JSON only")
    args = p.parse_args(argv)

    try:
        if args.api_url:
            report = run_live_check(
                api_url=args.api_url,
                network=args.network,
                netuid=args.netuid,
                burn_uid=args.burn_uid,
                burn_hotkey=args.burn_hotkey.strip(),
                check_metagraph=args.check_metagraph,
                require_ordinal_route=args.require_ordinal_route,
            )
        else:
            report = run_simulation()
    except Exception as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        else:
            print(f"auditor_e2e: FAILED: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(report, indent=2))
    elif report["mode"] == "simulate":
        print("auditor_e2e (simulate): PASSED")
        for st in report["stages"]:
            print(f"  - {st['stage']}: ok (weights={st.get('weights') or st.get('fallback_weights')})")
    else:
        print(f"auditor_e2e (live {report['api_url']}): PASSED")
        print(f"  weight_set_id={report['weight_set_id']} owner_block={report['owner_block_number']} burn_uid={report['burn_uid']}")
        print(f"  verified_rounds={report['verified_rounds']} weights={report['weights']}")
        print(f"  metagraph_checked={report['metagraph_checked']} (neurons={report['metagraph_neurons']})")
        print(f"  parity_checks={report['parity_checks']}")
        if report["ordinal_route_404s"]:
            print(f"  WARNING: 1-hop route returned 404 (fell back to /v1/rounds/{{id}}/evidence): {report['ordinal_route_404s']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
