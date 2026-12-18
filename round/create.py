"""Round trigger, stale-round reaper, and leader lookup."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

from psycopg.types.json import Jsonb

from campaign import store as campaign_store

from .budget import can_start_round
from .score import ensure_supported_scoring_rule

logger = logging.getLogger("radiant.round")

ROUND_LOCK_KEY = 0x5241_4452  # "RADR"
STALE_HEARTBEAT_S = 1800  # 30 min default


@dataclass(frozen=True)
class CreatedRound:
    round_id: int
    campaign_id: str
    round_ordinal: int
    seed_block: int
    seed_block_hash: str
    leader_submission_id: int | None
    challenger_submission_ids: tuple[int, ...]


def current_leader(conn, campaign_id: str) -> dict[str, Any] | None:
    """Return the latest active crown holder for ``campaign_id``, or ``None`` if vacant."""
    row = conn.execute(
        """
        SELECT lh.id, lh.campaign_id, lh.round_id, lh.submission_id, lh.hotkey,
               lh.event, lh.won_at_block, lh.is_seed_leader, lh.score, lh.quality
        FROM leader_history lh
        WHERE lh.campaign_id = %s
        ORDER BY lh.id DESC
        LIMIT 1
        """,
        (campaign_id,),
    ).fetchone()
    if not row or row["event"] == "vacated" or row["submission_id"] is None:
        return None
    return dict(row)


def seed_campaign_leader(
    conn,
    *,
    campaign_id: str,
    submission_id: int,
    hotkey: str,
    won_at_block: int,
) -> dict[str, Any]:
    """Seat an optional initial seed leader on a campaign (emission share burns until overtaken)."""
    conn.execute("SELECT pg_advisory_xact_lock(%s)", (ROUND_LOCK_KEY,))
    running = conn.execute(
        "SELECT id FROM rounds WHERE campaign_id = %s AND status = 'running' LIMIT 1",
        (campaign_id,),
    ).fetchone()
    if running is not None:
        raise ValueError(f"cannot seed leader for {campaign_id!r} while round {running['id']} is running")
    sub = conn.execute(
        "SELECT id, campaign_id, state FROM submissions WHERE id = %s FOR UPDATE",
        (submission_id,),
    ).fetchone()
    if sub is None or sub["campaign_id"] != campaign_id:
        raise ValueError(f"submission {submission_id} not found in campaign {campaign_id!r}")
    if sub["state"] != "queued":
        raise ValueError(f"submission {submission_id} must be in 'queued' state, got {sub['state']!r}")
    existing = current_leader(conn, campaign_id)
    if existing is not None:
        raise ValueError(f"campaign {campaign_id!r} already has a leader (submission {existing['submission_id']})")
    updated = conn.execute(
        "UPDATE submissions SET state = 'scored', updated_at = now() WHERE id = %s AND state = 'queued'",
        (submission_id,),
    ).rowcount
    if updated != 1:
        raise ValueError(f"submission {submission_id} could not be claimed from 'queued' state for seeding")
    row = conn.execute(
        """
        INSERT INTO leader_history
          (campaign_id, round_id, submission_id, hotkey, event, won_at_block, is_seed_leader)
        VALUES (%s, NULL, %s, %s, 'seeded', %s, true)
        RETURNING *
        """,
        (campaign_id, submission_id, hotkey, won_at_block),
    ).fetchone()
    conn.execute(
        "INSERT INTO submission_events (submission_id, state, detail) VALUES (%s, 'seeded_leader', %s)",
        (submission_id, Jsonb({"campaign_id": campaign_id, "won_at_block": won_at_block})),
    )
    return dict(row)


def reap_stale_rounds(
    conn,
    *,
    stale_after_s: int = STALE_HEARTBEAT_S,
    now: datetime | None = None,
    teardown_draw_fn: Callable[[Any, int], Any] | None = None,
) -> list[int]:
    """Void live rounds whose heartbeat went stale and requeue their challengers without penalty."""
    cutoff = (now or datetime.now(timezone.utc)) - timedelta(seconds=stale_after_s)
    stale = conn.execute(
        """
        SELECT id, campaign_id, round_ordinal, draw_id
        FROM rounds
        WHERE status = 'running' AND heartbeat_at < %s
        ORDER BY id
        """,
        (cutoff,),
    ).fetchall()
    voided: list[int] = []
    torn_down_draws: set[int] = set()
    for r in stale:
        rid = int(r["id"])
        draw_id: int | None = None
        with conn.transaction():
            claimed = conn.execute(
                """
                UPDATE rounds
                SET status = 'void', void_reason = 'void_stale_heartbeat', settled_at = now()
                WHERE id = %s AND status = 'running' AND heartbeat_at < %s
                RETURNING draw_id
                """,
                (rid, cutoff),
            ).fetchone()
            if claimed is None:
                continue  # Another reaper voided this round first or its heartbeat refreshed.
            # Requeue challengers back to queued without spending their infra retry.
            conn.execute(
                """
                UPDATE submissions s
                SET state = 'queued', updated_at = now()
                FROM round_entries re
                WHERE re.round_id = %s AND re.role = 'challenger'
                  AND s.id = re.submission_id AND s.state = 'in_round'
                """,
                (rid,),
            )
            draw_id = int(claimed["draw_id"]) if claimed["draw_id"] is not None else None
            if draw_id is None:
                # Discover a prepared draw even if connection was lost before rounds.draw_id was attached.
                d_row = conn.execute(
                    """
                    SELECT id FROM round_data_draws
                    WHERE campaign_id = %s AND round_ordinal = %s
                    """,
                    (r["campaign_id"], r["round_ordinal"]),
                ).fetchone()
                if d_row is not None:
                    draw_id = int(d_row["id"])
            if draw_id is not None:
                conn.execute(
                    """
                    UPDATE round_data_draws
                    SET feedback_status = 'unused'
                    WHERE id = %s
                      AND feedback_status IS NULL
                      AND feedback_sent_at IS NULL
                      AND (
                        volume_state IN ('pending', 'uploaded')
                        OR EXISTS (SELECT 1 FROM round_data_items i WHERE i.draw_id = round_data_draws.id)
                        OR jsonb_array_length(feedback_invalid_json) > 0
                      )
                    """,
                    (draw_id,),
                )
        if draw_id is not None and teardown_draw_fn is not None:
            try:
                teardown_draw_fn(conn, draw_id)
                torn_down_draws.add(draw_id)
            except Exception:
                logger.exception("failed to tear down Modal Volume for stale round %d draw_id=%d", rid, draw_id)
        voided.append(rid)

    # Also clean up any non-deleted draw volumes (pending, uploaded, or failed) whose round is no
    # longer running (e.g., crash mid-upload, lost connection before draw_id attach, or prior delete error).
    if teardown_draw_fn is not None:
        orphans = conn.execute(
            """
            SELECT d.id
            FROM round_data_draws d
            WHERE d.volume_state IN ('pending', 'uploaded', 'failed')
              AND NOT EXISTS (
                  SELECT 1 FROM rounds r
                  WHERE r.campaign_id = d.campaign_id
                    AND r.round_ordinal = d.round_ordinal
                    AND r.status = 'running'
              )
            ORDER BY d.id
            """
        ).fetchall()
        for o in orphans:
            did = int(o["id"])
            if did in torn_down_draws:
                continue
            try:
                teardown_draw_fn(conn, did)
            except Exception:
                logger.exception("failed to tear down orphaned round volume draw_id=%d", did)
    return voided


def trigger_round(
    conn,
    campaign_id: str,
    *,
    max_rounds_per_24h: int,
    seed_block: int,
    seed_block_hash: str,
    now: datetime | None = None,
) -> CreatedRound | None:
    """Create a round for ``campaign_id`` if ready and inside the global 24h budget; else None."""
    ts_now = now or datetime.now(timezone.utc)
    conn.execute("SELECT pg_advisory_xact_lock(%s)", (ROUND_LOCK_KEY,))

    camp = campaign_store.get_campaign(conn, campaign_id)
    if camp is None or camp["status"] not in campaign_store.ACTIVE_CAMPAIGN_STATUSES:
        return None

    # Fail closed before claiming challengers or starting a round if this worker build
    # does not understand the campaign's pinned scoring_rule.
    ensure_supported_scoring_rule((camp["manifest"] or {}).get("scoring_rule") or {})

    live = conn.execute(
        "SELECT id FROM rounds WHERE campaign_id = %s AND status = 'running'",
        (campaign_id,),
    ).fetchone()
    if live is not None:
        return None

    allowed, _used = can_start_round(conn, max_rounds_per_24h=max_rounds_per_24h, now=ts_now)
    if not allowed:
        return None

    rounds_cfg = (camp["manifest"] or {}).get("rounds") or {}
    trigger_size = int(rounds_cfg.get("round_size", 10))
    max_size = max(trigger_size, int(rounds_cfg.get("round_max_size", trigger_size)))
    max_wait_s = int(rounds_cfg.get("round_max_wait_s", 129_600))

    leader = current_leader(conn, campaign_id)
    leader_sub_id = int(leader["submission_id"]) if leader is not None else None

    def _fetch_queued():
        return conn.execute(
            """
            SELECT id, hotkey, gpu, cpus, memory_mib, qualification, commit_block, updated_at, created_at
            FROM submissions
            WHERE campaign_id = %s
              AND state = 'queued'
              AND (next_attempt_at IS NULL OR next_attempt_at <= %s)
              AND (%s::bigint IS NULL OR id <> %s::bigint)
            ORDER BY commit_block ASC, id ASC
            LIMIT %s
            FOR UPDATE
            """,
            (campaign_id, ts_now, leader_sub_id, leader_sub_id, max_size),
        ).fetchall()

    queued = _fetch_queued()

    if not queued:
        return None

    if len(queued) < trigger_size:
        drain_ready = False
        if camp["status"] == "submissions_closed":
            inflight = conn.execute(
                """
                SELECT 1
                FROM submissions
                WHERE campaign_id = %s
                  AND (
                      state IN ('pending', 'gating')
                      OR (state = 'queued' AND next_attempt_at IS NOT NULL AND next_attempt_at > %s)
                  )
                LIMIT 1
                """,
                (campaign_id, ts_now),
            ).fetchone()
            drain_ready = inflight is None
        if drain_ready:
            # Re-read queued rows after the inflight check so any submission that
            # transitioned gating -> queued between READ COMMITTED snapshots joins this round.
            queued = _fetch_queued()
            if not queued:
                return None
        else:
            oldest = min(r["updated_at"] or r["created_at"] for r in queued)
            if oldest.tzinfo is None:
                oldest = oldest.replace(tzinfo=timezone.utc)
            waited_s = (ts_now - oldest).total_seconds()
            if waited_s < max_wait_s:
                return None

    ord_row = conn.execute(
        "SELECT COALESCE(MAX(round_ordinal), 0) + 1 AS next_ord FROM rounds WHERE campaign_id = %s",
        (campaign_id,),
    ).fetchone()
    round_ordinal = int(ord_row["next_ord"])

    r_row = conn.execute(
        """
        INSERT INTO rounds
          (campaign_id, round_ordinal, seed_block, seed_block_hash, status, leader_submission_id, started_at, heartbeat_at)
        VALUES (%s, %s, %s, %s, 'running', %s, %s, %s)
        RETURNING id
        """,
        (campaign_id, round_ordinal, seed_block, seed_block_hash, leader_sub_id, ts_now, ts_now),
    ).fetchone()
    round_id = int(r_row["id"])

    hw = (camp["manifest"] or {}).get("hardware") or {}
    max_cpus = int(hw.get("max_cpus") or 8)
    max_mem = int(hw.get("max_memory_mib") or 32768)

    def _hw_tuple(row: dict[str, Any] | None) -> tuple[str | None, int, int]:
        if not row:
            return None, min(4, max_cpus), max_mem
        qual = row.get("qualification") or {}
        raw_gpu = row.get("gpu")
        gpu_val = str(raw_gpu) if raw_gpu is not None else None
        raw_cpus = row.get("cpus") if row.get("cpus") is not None else qual.get("cpus")
        cpus_val = min(int(raw_cpus), max_cpus) if isinstance(raw_cpus, int) and not isinstance(raw_cpus, bool) and raw_cpus >= 1 else min(4, max_cpus)
        raw_mem = row.get("memory_mib") if row.get("memory_mib") is not None else qual.get("memory_mib")
        mem_val = min(int(raw_mem), max_mem) if isinstance(raw_mem, int) and not isinstance(raw_mem, bool) and raw_mem >= 128 else max_mem
        return gpu_val, cpus_val, mem_val

    if leader_sub_id is not None:
        l_sub = conn.execute(
            "SELECT id, gpu, cpus, memory_mib, qualification FROM submissions WHERE id = %s",
            (leader_sub_id,),
        ).fetchone()
        l_gpu, l_cpus, l_mem = _hw_tuple(l_sub)
        conn.execute(
            """
            INSERT INTO round_entries (round_id, submission_id, role, status, gpu_requested, cpus_requested, memory_mib_requested)
            VALUES (%s, %s, 'leader', 'pending', %s, %s, %s)
            """,
            (round_id, leader_sub_id, l_gpu, l_cpus, l_mem),
        )

    challenger_ids: list[int] = []
    for sub in queued:
        sid = int(sub["id"])
        challenger_ids.append(sid)
        c_gpu, c_cpus, c_mem = _hw_tuple(sub)
        conn.execute(
            """
            INSERT INTO round_entries (round_id, submission_id, role, status, gpu_requested, cpus_requested, memory_mib_requested)
            VALUES (%s, %s, 'challenger', 'pending', %s, %s, %s)
            """,
            (round_id, sid, c_gpu, c_cpus, c_mem),
        )
        claimed_sub = conn.execute(
            "UPDATE submissions SET state = 'in_round', updated_at = now() WHERE id = %s AND state = 'queued'",
            (sid,),
        ).rowcount
        if claimed_sub != 1:
            raise RuntimeError(f"submission {sid} is no longer in 'queued' state while creating round {round_id}")
        conn.execute(
            "INSERT INTO submission_events (submission_id, state, detail) VALUES (%s, 'in_round', %s)",
            (sid, Jsonb({"round_id": round_id, "round_ordinal": round_ordinal})),
        )

    return CreatedRound(
        round_id=round_id,
        campaign_id=campaign_id,
        round_ordinal=round_ordinal,
        seed_block=seed_block,
        seed_block_hash=seed_block_hash,
        leader_submission_id=leader_sub_id,
        challenger_submission_ids=tuple(challenger_ids),
    )
