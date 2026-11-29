"""Round trigger, stale-round reaper, and leader lookup (SN10 round/create.py style)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

from psycopg.types.json import Jsonb

from campaign import store as campaign_store

from .budget import can_start_round

ROUND_LOCK_KEY = 0x5241_4452  # "RADR"
STALE_HEARTBEAT_S = 1800  # 30 min (Pareton default)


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
    existing = current_leader(conn, campaign_id)
    if existing is not None:
        raise ValueError(f"campaign {campaign_id!r} already has a leader (submission {existing['submission_id']})")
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
        "UPDATE submissions SET state = 'scored', updated_at = now() WHERE id = %s AND state = 'queued'",
        (submission_id,),
    )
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
        "SELECT id, draw_id FROM rounds WHERE status = 'running' AND heartbeat_at < %s ORDER BY id",
        (cutoff,),
    ).fetchall()
    voided: list[int] = []
    for r in stale:
        rid = int(r["id"])
        conn.execute(
            """
            UPDATE rounds
            SET status = 'void', void_reason = 'void_stale_heartbeat', settled_at = now()
            WHERE id = %s AND status = 'running'
            """,
            (rid,),
        )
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
        if r["draw_id"] is not None and teardown_draw_fn is not None:
            try:
                teardown_draw_fn(conn, int(r["draw_id"]))
            except Exception:
                pass
        voided.append(rid)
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
    if camp is None or camp["status"] != "open":
        return None

    live = conn.execute(
        "SELECT id FROM rounds WHERE campaign_id = %s AND status = 'running'",
        (campaign_id,),
    ).fetchone()
    if live is not None:
        return None

    allowed, _used = can_start_round(conn, max_rounds_per_24h=max_rounds_per_24h, now=ts_now)
    if not allowed:
        return None

    rounds_cfg = camp["manifest"]["rounds"]
    round_size = int(rounds_cfg["round_size"])
    max_wait_s = int(rounds_cfg["round_max_wait_s"])

    leader = current_leader(conn, campaign_id)
    leader_sub_id = int(leader["submission_id"]) if leader is not None else None

    queued = conn.execute(
        """
        SELECT id, hotkey, gpu, commit_block, updated_at, created_at
        FROM submissions
        WHERE campaign_id = %s
          AND state = 'queued'
          AND (next_attempt_at IS NULL OR next_attempt_at <= %s)
          AND (%s::bigint IS NULL OR id <> %s::bigint)
        ORDER BY commit_block ASC, id ASC
        LIMIT %s
        """,
        (campaign_id, ts_now, leader_sub_id, leader_sub_id, round_size),
    ).fetchall()

    if not queued:
        return None

    if len(queued) < round_size:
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

    if leader_sub_id is not None:
        l_sub = conn.execute("SELECT id, gpu FROM submissions WHERE id = %s", (leader_sub_id,)).fetchone()
        conn.execute(
            """
            INSERT INTO round_entries (round_id, submission_id, role, status, gpu_requested)
            VALUES (%s, %s, 'leader', 'pending', %s)
            """,
            (round_id, leader_sub_id, (l_sub["gpu"] if l_sub and l_sub["gpu"] else "T4")),
        )

    challenger_ids: list[int] = []
    for sub in queued:
        sid = int(sub["id"])
        challenger_ids.append(sid)
        conn.execute(
            """
            INSERT INTO round_entries (round_id, submission_id, role, status, gpu_requested)
            VALUES (%s, %s, 'challenger', 'pending', %s)
            """,
            (round_id, sid, sub["gpu"] or "T4"),
        )
        conn.execute(
            "UPDATE submissions SET state = 'in_round', updated_at = now() WHERE id = %s",
            (sid,),
        )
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
