"""Round worker daemon (R6): reap stale rounds, trigger eligible campaigns, and execute rounds.

    python -m worker.round_job           # loop
    python -m worker.round_job --once    # run one scan/execution cycle and exit
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import signal
import sys
import threading
import time
from pathlib import Path

import config
from data import round_volume
from data.datahive_client import DataHiveClient
from db.connection import connect
from round.budget import can_start_round
from round.create import reap_stale_rounds, trigger_round
from round.runner import RoundFencedError, execute_round, retry_pending_feedback

logger = logging.getLogger("radiant.round_worker")


def _seed_block_and_hash(s: config.Settings) -> tuple[int, str]:
    """Fetch latest finalized block number + hash from Bittensor chain (with local fallback)."""
    if s.network == "local":
        blk = int(time.time())
        return blk, "0x" + hashlib.sha256(f"local-block-{blk}".encode()).hexdigest()
    import bittensor as bt
    from chain.rpc import fetch_finalized_block_hash

    sub = bt.Subtensor(network=s.network)
    try:
        current = int(sub.block)
        seed_block = max(1, current - 2)
        block_hash = fetch_finalized_block_hash(sub, seed_block, finality_depth=1, attempts=3, delay_s=5.0)
        return seed_block, block_hash
    finally:
        if hasattr(sub, "close"):
            try:
                sub.close()
            except Exception:
                pass


def run_once(s: config.Settings, *, stop_event: threading.Event | None = None) -> list[dict]:
    if not s.datahive_api_base or not s.datahive_api_key:
        raise RuntimeError("DATAHIVE_API_BASE and DATAHIVE_API_KEY must be set for round-worker")
    if not s.audit_hmac_secret or not s.shuffle_secret:
        raise RuntimeError("RADIANT_AUDIT_HMAC_SECRET and RADIANT_SHUFFLE_SECRET must be set for round-worker")

    client = DataHiveClient(
        s.datahive_api_base,
        s.datahive_api_key,
        mode=s.datahive_api_mode,
        max_rpm=s.datahive_max_rpm,
    )
    settled: list[dict] = []

    with connect(s.require_database(), autocommit=True) as conn:
        voided = reap_stale_rounds(
            conn,
            teardown_draw_fn=lambda c, draw_id: round_volume.teardown_round_volume(
                c, draw_id, modal_environment=s.modal_environment
            ),
        )
        if voided:
            logger.warning("reaped stale rounds: %s", voided)

        retried_fb = retry_pending_feedback(conn, client)
        if retried_fb:
            logger.info("retried pending DataHive feedback for %d draw(s)", retried_fb)

        # Skip chain RPC polling when the global 24h cap is already exhausted
        # (trigger_round still enforces the authoritative check under ROUND_LOCK_KEY).
        allowed, _used = can_start_round(conn, max_rounds_per_24h=s.max_rounds_per_24h)
        if not allowed:
            return settled

        # Order least-recently-started campaigns first so a tight MAX_ROUNDS_PER_24H
        # cap (default 1) cannot starve campaigns alphabetically behind another.
        open_campaigns = [
            r["id"]
            for r in conn.execute(
                """
                SELECT c.id
                FROM campaigns c
                LEFT JOIN (
                    SELECT campaign_id, MAX(started_at) AS last_started_at
                    FROM rounds
                    GROUP BY campaign_id
                ) lr ON lr.campaign_id = c.id
                WHERE c.status = 'open'
                ORDER BY lr.last_started_at ASC NULLS FIRST, c.id ASC
                """
            ).fetchall()
        ]
        for cid in open_campaigns:
            if stop_event is not None and stop_event.is_set():
                logger.info("shutdown requested; skipping remaining campaigns")
                break
            allowed, _used = can_start_round(conn, max_rounds_per_24h=s.max_rounds_per_24h)
            if not allowed:
                break
            seed_block, seed_hash = _seed_block_and_hash(s)
            if stop_event is not None and stop_event.is_set():
                logger.info("shutdown requested before triggering round for %s; exiting cleanly", cid)
                break
            with conn.transaction():
                created = trigger_round(
                    conn,
                    cid,
                    max_rounds_per_24h=s.max_rounds_per_24h,
                    seed_block=seed_block,
                    seed_block_hash=seed_hash,
                )
            if created is None:
                continue
            logger.info(
                "triggered round %d (campaign=%s ordinal=%d leader=%s challengers=%s)",
                created.round_id,
                created.campaign_id,
                created.round_ordinal,
                created.leader_submission_id,
                created.challenger_submission_ids,
            )
            try:
                res = execute_round(
                    conn,
                    created,
                    client,
                    scratch_root=Path(s.worker_scratch),
                    hmac_secret=s.audit_hmac_secret,
                    shuffle_secret=s.shuffle_secret,
                    gpu_wait_s=s.sandbox_gpu_wait_s,
                    infra_retry_after_s=s.infra_retry_after_s,
                    fetch_concurrency=s.datahive_fetch_concurrency,
                    modal_environment=s.modal_environment,
                )
            except RoundFencedError as exc:
                logger.warning("round %d fenced before settlement: %s", created.round_id, exc)
                continue
            logger.info(
                "settled round %d -> status=%s winner=%s overtaken=%s void=%s",
                res.round_id,
                res.status,
                res.winner_submission_id,
                res.overtaken,
                res.void_reason,
            )
            settled.append({
                "round_id": res.round_id,
                "campaign_id": res.campaign_id,
                "status": res.status,
                "void_reason": res.void_reason,
                "winner_submission_id": res.winner_submission_id,
                "overtaken": res.overtaken,
            })
    return settled


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m worker.round_job")
    p.add_argument("--once", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    s = config.settings()
    stop_event = threading.Event()

    def _request_stop(signum: int, _frame: object) -> None:
        logger.info("received signal %d; draining any in-flight round before exiting", signum)
        stop_event.set()

    signal.signal(signal.SIGTERM, _request_stop)
    signal.signal(signal.SIGINT, _request_stop)

    while not stop_event.is_set():
        try:
            done = run_once(s, stop_event=stop_event)
            if args.once:
                print(json.dumps(done, indent=2))
                return 0
        except Exception:
            logger.exception("round_worker cycle failed; retrying")
            if args.once:
                return 1
        if stop_event.wait(s.poll_interval_s):
            break
    logger.info("round_worker exited cleanly")
    return 0


if __name__ == "__main__":
    sys.exit(main())
