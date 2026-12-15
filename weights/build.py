"""Compute per-campaign decaying leader emissions and burn residual.

Rules:
  - ``open`` and ``submissions_closed`` campaigns pay emissions; ``draft``,
    ``closed``, and ``archived`` pay nobody.
  - Each active campaign's leader receives ``linear_decay(blocks_held)`` where
    ``blocks_held = max(0, current_block - won_at_block)`` and ``won_at_block``
    is the seed block of the round where the crown was won (defending does not
    reset the clock). While ``submissions_closed``, no new submissions can
    arrive, so once any already-ingested queue drains the crown holder's share
    decays down to ``floor_weight`` until the campaign moves to ``closed``.
  - Defaults: ``start_weight = 0.10``, ``floor_weight = 0.02``, ``decay_blocks = 28800`` (4 days at 12 s/block).
  - A vacant crown, an owner seed leader (``is_seed_leader = true``), a
    deregistered hotkey (not in ``registered_hotkeys``), or a disqualified
    hotkey pays nobody — its share goes to ``burn_uid``.
  - The residual ``1.0 - sum(leader_weights)`` goes to ``burn_uid`` (default 0).
"""

from __future__ import annotations

import math
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Mapping

WEIGHT_SCALE = 1_000_000


def linear_decay_share(emission_rule: Mapping[str, Any], blocks_held: int) -> float:
    """Linear decay from start_weight down to floor_weight over decay_blocks."""
    name = emission_rule.get("name", "linear_decay")
    if name != "linear_decay":
        raise ValueError(f"unsupported emission rule: {name!r}")
    start = float(emission_rule["start_weight"])
    floor = float(emission_rule["floor_weight"])
    decay_blocks = int(emission_rule["decay_blocks"])
    if blocks_held <= 0 or decay_blocks <= 0:
        return start
    if blocks_held >= decay_blocks:
        return floor
    frac = blocks_held / decay_blocks
    return start - (start - floor) * frac


@dataclass(frozen=True)
class WeightVector:
    block_number: int
    burn_uid: int
    weights: dict[int, float]  # uid -> weight (sums to 1.0)
    breakdown: list[dict[str, Any]]
    weight_set_id: int | None = None

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "weight_set_id": self.weight_set_id,
            "block_number": self.block_number,
            "burn_uid": self.burn_uid,
            "weights": {str(uid): w for uid, w in sorted(self.weights.items())},
            "breakdown": self.breakdown,
        }


def _allocate_weights(raw_weights: Mapping[int, float], *, burn_uid: int) -> dict[int, float]:
    """Allocate final weights in integer millionths so positive entries sum to 1.0 exactly."""
    positive = {uid: float(w) for uid, w in sorted(raw_weights.items()) if w > 0}
    if not positive:
        return {burn_uid: 1.0}

    total = sum(positive.values())
    if total >= 1.0:
        exact = {uid: (w / total) * WEIGHT_SCALE for uid, w in positive.items()}
        units = {uid: int(math.floor(v)) for uid, v in exact.items()}
        rem = WEIGHT_SCALE - sum(units.values())
        if rem > 0:
            order = sorted(positive, key=lambda u: (-(exact[u] - units[u]), u))
            for u in order[:rem]:
                units[u] += 1
    else:
        exact = {uid: w * WEIGHT_SCALE for uid, w in positive.items()}
        units = {uid: int(round(v)) for uid, v in exact.items()}
        total_units = sum(units.values())
        if total_units > WEIGHT_SCALE:
            excess = total_units - WEIGHT_SCALE
            while excess > 0:
                candidates = [u for u in sorted(units) if units[u] > 0]
                if not candidates:
                    break
                candidates.sort(key=lambda u: (-(units[u] - exact[u]), u))
                for u in candidates:
                    if excess <= 0:
                        break
                    if units[u] > 0:
                        units[u] -= 1
                        excess -= 1
        residual_units = WEIGHT_SCALE - sum(units.values())
        if residual_units > 0:
            units[burn_uid] = units.get(burn_uid, 0) + residual_units

    final_weights = {uid: round(u / WEIGHT_SCALE, 6) for uid, u in sorted(units.items()) if u > 0}
    if not final_weights:
        return {burn_uid: 1.0}
    return final_weights


def build_weight_vector(
    conn,
    *,
    current_block: int,
    burn_uid: int = 0,
    persist: bool = False,
) -> WeightVector:
    """Compute the subnet weight vector at ``current_block`` across all active campaigns."""
    from psycopg.types.json import Jsonb

    from campaign import store as campaign_store
    from campaign.models import ACTIVE_CAMPAIGN_STATUSES
    from round.create import current_leader

    if current_block < 0:
        raise ValueError("current_block must be >= 0")
    if burn_uid < 0:
        raise ValueError("burn_uid must be >= 0")

    is_idle_pg = getattr(getattr(conn, "info", None), "transaction_status", None) == 0
    tx_ctx = conn.transaction() if hasattr(conn, "transaction") else nullcontext()

    with tx_ctx:
        if is_idle_pg:
            conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")

        active_campaigns = [
            c for c in campaign_store.list_campaigns(conn) if c["status"] in ACTIVE_CAMPAIGN_STATUSES
        ]
        reg_rows = conn.execute("SELECT hotkey, uid FROM registered_hotkeys").fetchall()
        uid_by_hotkey = {str(r["hotkey"]): int(r["uid"]) for r in reg_rows}

        raw_weights: dict[int, float] = {}
        breakdown: list[dict[str, Any]] = []

        for camp in active_campaigns:
            cid = str(camp["id"])
            rule = camp["manifest"]["emission_rule"]
            leader = current_leader(conn, cid)
            # Re-verify campaign is still active at payment time (defends non-snapshot connections too).
            live_camp = campaign_store.get_campaign(conn, cid)
            if live_camp is None or live_camp["status"] not in ACTIVE_CAMPAIGN_STATUSES:
                continue

            if leader is None:
                vac_row = conn.execute(
                    "SELECT id FROM leader_history WHERE campaign_id = %s ORDER BY id DESC LIMIT 1",
                    (cid,),
                ).fetchone()
                vac_lh_id = int(vac_row["id"]) if (vac_row and vac_row.get("id") is not None) else 0
                breakdown.append({
                    "campaign_id": cid,
                    "status": "vacant",
                    "leader_history_id": vac_lh_id,
                    "emission_share": 0.0,
                })
                continue

            lh_id = int(leader["id"]) if leader.get("id") is not None else None
            hotkey = str(leader["hotkey"])
            won_at = int(leader["won_at_block"])
            blocks_held = max(0, current_block - won_at)
            theoretical = linear_decay_share(rule, blocks_held)

            if leader.get("is_seed_leader"):
                breakdown.append({
                    "campaign_id": cid,
                    "status": "burned_seed_leader",
                    "leader_history_id": lh_id,
                    "submission_id": int(leader["submission_id"]),
                    "hotkey": hotkey,
                    "won_at_block": won_at,
                    "blocks_held": blocks_held,
                    "emission_share": 0.0,
                })
                continue

            dq = campaign_store.disqualification_reason(conn, cid, hotkey)
            if dq is not None:
                breakdown.append({
                    "campaign_id": cid,
                    "status": "burned_disqualified",
                    "leader_history_id": lh_id,
                    "submission_id": int(leader["submission_id"]),
                    "hotkey": hotkey,
                    "reason": dq,
                    "emission_share": 0.0,
                })
                continue

            uid = uid_by_hotkey.get(hotkey)
            if uid is None:
                breakdown.append({
                    "campaign_id": cid,
                    "status": "burned_deregistered",
                    "leader_history_id": lh_id,
                    "submission_id": int(leader["submission_id"]),
                    "hotkey": hotkey,
                    "won_at_block": won_at,
                    "blocks_held": blocks_held,
                    "emission_share": 0.0,
                })
                continue

            share = round(theoretical, 6)
            if theoretical > 0:
                raw_weights[uid] = raw_weights.get(uid, 0.0) + theoretical
            breakdown.append({
                "campaign_id": cid,
                "status": "active",
                "leader_history_id": lh_id,
                "submission_id": int(leader["submission_id"]),
                "hotkey": hotkey,
                "uid": uid,
                "won_at_block": won_at,
                "blocks_held": blocks_held,
                "emission_share": share,
            })

        final_weights = _allocate_weights(raw_weights, burn_uid=burn_uid)

        ws_id: int | None = None
        if persist:
            row = conn.execute(
                """
                INSERT INTO weight_sets (block_number, burn_uid, weights_json, breakdown_json)
                VALUES (%s, %s, %s, %s)
                RETURNING id
                """,
                (
                    current_block,
                    burn_uid,
                    Jsonb({str(uid): w for uid, w in final_weights.items()}),
                    Jsonb(breakdown),
                ),
            ).fetchone()
            ws_id = int(row["id"])

    return WeightVector(
        block_number=current_block,
        burn_uid=burn_uid,
        weights=final_weights,
        breakdown=breakdown,
        weight_set_id=ws_id,
    )


def latest_weight_set(conn) -> dict[str, Any] | None:
    row = conn.execute(
        """
        SELECT id, block_number, burn_uid, weights_json, breakdown_json, set_on_chain, tx_hash, created_at
        FROM weight_sets
        ORDER BY id DESC
        LIMIT 1
        """
    ).fetchone()
    if not row:
        return None
    return {
        "weight_set_id": int(row["id"]),
        "block_number": int(row["block_number"]),
        "burn_uid": int(row["burn_uid"]),
        "weights": dict(row["weights_json"]),
        "breakdown": list(row["breakdown_json"]),
        "set_on_chain": bool(row["set_on_chain"]),
        "tx_hash": row["tx_hash"],
        "created_at": row["created_at"].isoformat(),
    }
