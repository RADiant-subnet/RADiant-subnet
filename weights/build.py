"""Compute per-campaign decaying leader emissions and burn residual (Pareton SN10 style).

Rules:
  - Only ``open`` campaigns pay emissions; draft, closed, and archived pay nobody.
  - Each open campaign's leader receives ``linear_decay(blocks_held)`` where
    ``blocks_held = max(0, current_block - won_at_block)`` and ``won_at_block``
    is the seed block of the round where the crown was won (defending does not
    reset the clock).
  - Defaults: ``start_weight = 0.10``, ``floor_weight = 0.02``, ``decay_blocks = 201600``.
  - A vacant crown, an owner seed leader (``is_seed_leader = true``), a
    deregistered hotkey (not in ``registered_hotkeys``), or a disqualified
    hotkey pays nobody — its share goes to ``burn_uid``.
  - The residual ``1.0 - sum(leader_weights)`` goes to ``burn_uid`` (default 0).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from psycopg.types.json import Jsonb

from campaign import store as campaign_store
from round.create import current_leader


def linear_decay_share(emission_rule: Mapping[str, Any], blocks_held: int) -> float:
    """Pareton linear_decay: linearly from start_weight down to floor_weight over decay_blocks."""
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


def build_weight_vector(
    conn,
    *,
    current_block: int,
    burn_uid: int = 0,
    persist: bool = False,
) -> WeightVector:
    """Compute the subnet weight vector at ``current_block`` across all open campaigns."""
    if current_block < 0:
        raise ValueError("current_block must be >= 0")
    if burn_uid < 0:
        raise ValueError("burn_uid must be >= 0")

    open_campaigns = [c for c in campaign_store.list_campaigns(conn) if c["status"] == "open"]
    reg_rows = conn.execute("SELECT hotkey, uid FROM registered_hotkeys").fetchall()
    uid_by_hotkey = {str(r["hotkey"]): int(r["uid"]) for r in reg_rows}

    raw_weights: dict[int, float] = {}
    breakdown: list[dict[str, Any]] = []

    for camp in open_campaigns:
        cid = str(camp["id"])
        rule = camp["manifest"]["emission_rule"]
        leader = current_leader(conn, cid)
        if leader is None:
            breakdown.append({"campaign_id": cid, "status": "vacant", "emission_share": 0.0})
            continue

        hotkey = str(leader["hotkey"])
        won_at = int(leader["won_at_block"])
        blocks_held = max(0, current_block - won_at)
        theoretical = linear_decay_share(rule, blocks_held)

        if leader.get("is_seed_leader"):
            breakdown.append({
                "campaign_id": cid,
                "status": "burned_seed_leader",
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
                "submission_id": int(leader["submission_id"]),
                "hotkey": hotkey,
                "won_at_block": won_at,
                "blocks_held": blocks_held,
                "emission_share": 0.0,
            })
            continue

        share = round(theoretical, 6)
        raw_weights[uid] = round(raw_weights.get(uid, 0.0) + share, 6)
        breakdown.append({
            "campaign_id": cid,
            "status": "active",
            "submission_id": int(leader["submission_id"]),
            "hotkey": hotkey,
            "uid": uid,
            "won_at_block": won_at,
            "blocks_held": blocks_held,
            "emission_share": share,
        })

    # Cap total non-burn weights at 1.0 (DB trigger enforces sum(start_weight) <= 1.0).
    total_leaders = sum(raw_weights.values())
    if total_leaders > 1.0:
        scale = 1.0 / total_leaders
        raw_weights = {uid: round(w * scale, 6) for uid, w in raw_weights.items()}
        total_leaders = sum(raw_weights.values())

    residual = round(max(0.0, 1.0 - total_leaders), 6)
    final_weights = dict(raw_weights)
    if residual > 0 or not final_weights:
        final_weights[burn_uid] = round(final_weights.get(burn_uid, 0.0) + residual, 6)

    # Absorb any 1e-6 rounding drift into burn_uid so sum == 1.0 exactly.
    drift = round(1.0 - sum(final_weights.values()), 6)
    if drift != 0.0:
        target = burn_uid if burn_uid in final_weights else next(iter(final_weights))
        final_weights[target] = round(max(0.0, final_weights[target] + drift), 6)

    # Remove zero-weight entries except burn_uid if it is the sole entry.
    final_weights = {uid: w for uid, w in sorted(final_weights.items()) if w > 0}
    if not final_weights:
        final_weights = {burn_uid: 1.0}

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
