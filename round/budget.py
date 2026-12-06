"""Global 24-hour round budget across all campaigns (protects DataHive daily quota)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone


def rounds_started_in_window(conn, *, now: datetime | None = None, window_hours: int = 24) -> int:
    """Count all rounds started across ALL campaigns within the last ``window_hours``."""
    cutoff = (now or datetime.now(timezone.utc)) - timedelta(hours=window_hours)
    row = conn.execute(
        "SELECT count(*) AS n FROM rounds WHERE started_at >= %s",
        (cutoff,),
    ).fetchone()
    return int(row["n"]) if row else 0


def can_start_round(conn, *, max_rounds_per_24h: int, now: datetime | None = None) -> tuple[bool, int]:
    """Return ``(allowed, used_in_last_24h)`` against the global ``MAX_ROUNDS_PER_24H`` cap."""
    used = rounds_started_in_window(conn, now=now)
    return used < max_rounds_per_24h, used
