"""Delete solution zips that will never be gated.

Hippius accepts S3 lifecycle rules but doesn't apply them, so the worker
cleans up itself:

* an upload authorized more than ORPHAN_AFTER ago whose key no submission
  references was never committed (or its commitment was refused);
* a commitment refused for a permanent reason (bad proof, wrong hashes)
  leaves its upload behind, holding the miner's HF token.

Only the uploader's own objects are deleted: a refused commitment that
points at someone else's key (locator_hotkey_mismatch) never deletes it.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Callable

from psycopg.types.json import Jsonb

from chain.commitment import parse, parse_object_key
from chain.watcher import TRANSIENT

logger = logging.getLogger("radiant.reaper")

ORPHAN_AFTER = "48 hours"
DEFAULT_INFRA_FAILED_RETENTION_S = 7 * 86400


def reap(conn, delete: Callable[[str], None]) -> list[str]:
    referenced = {r["object_key"] for r in conn.execute("SELECT object_key FROM submissions").fetchall()}
    referenced |= {r["k"] for r in conn.execute(
        "SELECT stripped_object_key AS k FROM submissions WHERE stripped_object_key IS NOT NULL").fetchall()}
    doomed: set[str] = set()
    for r in conn.execute(f"""SELECT DISTINCT object_key FROM upload_authorizations
                             WHERE created_at < now() - interval '{ORPHAN_AFTER}'""").fetchall():
        doomed.add(r["object_key"])
    rej_by_key: dict[str, list[tuple[str, int, str]]] = {}
    rej_skip: list[tuple[str, int, str]] = []
    for r in conn.execute(
            "SELECT hotkey, commit_block, raw, reason FROM intake_rejections WHERE reaped_at IS NULL").fetchall():
        if r["reason"] in TRANSIENT:
            continue
        ident = (r["hotkey"], r["commit_block"], r["raw"])
        p = parse(r["raw"])
        loc = parse_object_key(p["object_key"]) if p else None
        if loc and loc["hotkey"] == r["hotkey"]:  # the miner's own upload only
            doomed.add(p["object_key"])
            rej_by_key.setdefault(p["object_key"], []).append(ident)
        else:
            # Foreign locator or unparseable raw: nothing to delete, mark done so we don't rescan forever.
            rej_skip.append(ident)
    deleted = []
    reaped_rejections = list(rej_skip)
    for key in sorted(doomed - referenced):
        try:
            with conn.transaction():
                conn.execute("SELECT pg_advisory_xact_lock(hashtext('radiant_object:' || %s))", (key,))
                still_ref = conn.execute(
                    "SELECT 1 FROM submissions WHERE object_key = %s OR stripped_object_key = %s LIMIT 1",
                    (key, key),
                ).fetchone()
                if still_ref is not None:
                    reaped_rejections.extend(rej_by_key.get(key, ()))
                    continue
                delete(key)
            deleted.append(key)
            reaped_rejections.extend(rej_by_key.get(key, ()))
        except Exception:
            logger.exception("could not delete %s", key)
    # Rejections pointing to an already-referenced key won't be deleted; mark them done.
    for key in doomed & referenced:
        reaped_rejections.extend(rej_by_key.get(key, ()))
    with conn.transaction():
        for key in deleted:
            # Keep authorizations under 1 hour old so hourly rate limiting isn't reset.
            conn.execute(
                "DELETE FROM upload_authorizations WHERE object_key = %s "
                "AND created_at < now() - interval '1 hour'", (key,))
        for hotkey, commit_block, raw in reaped_rejections:
            conn.execute(
                "UPDATE intake_rejections SET reaped_at = now() "
                "WHERE hotkey = %s AND commit_block = %s AND raw = %s",
                (hotkey, commit_block, raw))
    if deleted:
        logger.info("reaped %d unreferenced uploads", len(deleted))
    return deleted


def reap_infra_failed_archives(
    conn,
    delete: Callable[[str], None],
    *,
    scratch_root: Path | None = None,
    retention_s: int = DEFAULT_INFRA_FAILED_RETENTION_S,
) -> list[int]:
    """Delete credential-bearing original archives for ``infra_failed`` rows older than ``retention_s``.

    Preserves the ``worker.admin requeue`` recovery window for ``retention_s`` seconds
    (default 7 days), then removes both the original S3 ``object_key`` (holding the
    miner's ``.env`` / ``HF_TOKEN`` — including rows where ``stripped_object_key`` was
    already saved before a failed post-g7 delete) and the local scratch directory so
    credentials are never retained indefinitely. Never deletes ``stripped_object_key``.
    """
    candidates = conn.execute(
        """
        SELECT s.id, s.object_key
        FROM submissions s
        WHERE s.state = 'infra_failed'
          AND (s.stripped_object_key IS NULL OR s.stripped_object_key <> s.object_key)
          AND s.updated_at < now() - make_interval(secs => %s)
          AND NOT EXISTS (
              SELECT 1 FROM submission_events e
              WHERE e.submission_id = s.id AND e.state = 'infra_archive_expired'
          )
        ORDER BY s.id
        """,
        (retention_s,),
    ).fetchall()

    expired_ids: list[int] = []
    for row in candidates:
        sid = int(row["id"])
        key = str(row["object_key"])
        try:
            with conn.transaction():
                locked = conn.execute(
                    """
                    SELECT id, object_key
                    FROM submissions
                    WHERE id = %s
                      AND state = 'infra_failed'
                      AND (stripped_object_key IS NULL OR stripped_object_key <> object_key)
                      AND updated_at < now() - make_interval(secs => %s)
                    FOR UPDATE SKIP LOCKED
                    """,
                    (sid, retention_s),
                ).fetchone()
                if locked is None:
                    continue
                conn.execute("SELECT pg_advisory_xact_lock(hashtext('radiant_object:' || %s))", (key,))
                other_ref = conn.execute(
                    """
                    SELECT 1 FROM submissions
                    WHERE id <> %s AND (object_key = %s OR stripped_object_key = %s)
                    LIMIT 1
                    """,
                    (sid, key, key),
                ).fetchone()
                if other_ref is None:
                    delete(key)
                conn.execute(
                    """
                    INSERT INTO submission_events (submission_id, state, detail)
                    VALUES (%s, 'infra_archive_expired', %s)
                    """,
                    (sid, Jsonb({"retention_s": retention_s, "object_key": key})),
                )
            if scratch_root is not None:
                shutil.rmtree(scratch_root / f"sub-{sid}", ignore_errors=True)
            expired_ids.append(sid)
        except Exception:
            logger.exception("could not expire infra_failed archive for submission %d (%s)", sid, key)
    if expired_ids:
        logger.info("expired %d stale infra_failed archives (retention_s=%d)", len(expired_ids), retention_s)
    return expired_ids
