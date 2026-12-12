"""Owner validator weights loop (R7): build decaying weight vector, persist, and set on-chain.

    python -m weights.loop --once --dry-run   # compute & store vector without sending tx
    python -m weights.loop                    # continuous loop every RADIANT_WEIGHTS_INTERVAL_BLOCKS
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time

import config
from chain.weights import submit_weights_on_chain, verify_burn_uid_owner
from db.connection import connect

from .build import build_weight_vector

logger = logging.getLogger("radiant.weights")


def _current_block(s: config.Settings) -> int:
    if s.network == "local":
        return int(time.time())
    import bittensor as bt

    sub = bt.Subtensor(network=s.network)
    try:
        return int(sub.block)
    finally:
        if hasattr(sub, "close"):
            try:
                sub.close()
            except Exception:
                pass


def _mark_weight_set_on_chain(s: config.Settings, weight_set_id: int, tx_hash: str) -> None:
    """Persist on-chain confirmation on an existing weight_sets row (idempotent)."""
    with connect(s.require_database(), autocommit=True) as conn:
        conn.execute(
            "UPDATE weight_sets SET set_on_chain = true, tx_hash = %s WHERE id = %s",
            (tx_hash[:200], weight_set_id),
        )


def run_once(s: config.Settings, *, block_override: int | None = None, dry_run: bool = False) -> dict:
    block = block_override if block_override is not None else _current_block(s)
    with connect(s.require_database(), autocommit=True) as conn:
        vec = build_weight_vector(conn, current_block=block, burn_uid=s.burn_uid, persist=True)
        set_ok = False
        tx_msg = ""
        db_sync_pending = False
        if not dry_run:
            if not s.validator_wallet_name or not s.validator_wallet_hotkey:
                raise RuntimeError("RADIANT_VALIDATOR_WALLET and RADIANT_VALIDATOR_HOTKEY must be set")
            if s.network not in ("local", "test"):
                verify_burn_uid_owner(
                    network=s.network,
                    netuid=s.netuid,
                    burn_uid=s.burn_uid,
                    expected_hotkey=s.burn_hotkey,
                )
            set_ok, tx_msg = submit_weights_on_chain(
                network=s.network,
                netuid=s.netuid,
                wallet_name=s.validator_wallet_name,
                wallet_hotkey=s.validator_wallet_hotkey,
                weights=vec.weights,
            )
            if set_ok and vec.weight_set_id is not None:
                try:
                    conn.execute(
                        "UPDATE weight_sets SET set_on_chain = true, tx_hash = %s WHERE id = %s",
                        (tx_msg[:200], vec.weight_set_id),
                    )
                except Exception:
                    db_sync_pending = True
                    logger.warning(
                        "weight_set id=%s accepted on-chain (tx_hash=%s) but DB status update failed; "
                        "will retry status write without resubmitting on-chain",
                        vec.weight_set_id,
                        tx_msg[:200],
                        exc_info=True,
                    )
    out = vec.to_public_dict()
    out["set_on_chain"] = set_ok
    out["tx_hash"] = tx_msg or None
    out["db_sync_pending"] = db_sync_pending
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m weights.loop")
    p.add_argument("--once", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="compute & persist weight_sets without submitting on-chain")
    p.add_argument("--block", type=int, default=None, help="override chain block (for testing)")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    s = config.settings()
    last_submitted_block: int | None = None
    pending_db_sync: tuple[int, str] | None = None

    while True:
        try:
            if pending_db_sync is not None:
                ws_id, tx_hash = pending_db_sync
                _mark_weight_set_on_chain(s, ws_id, tx_hash)
                logger.info("persisted delayed on-chain confirmation for weight_set id=%s", ws_id)
                pending_db_sync = None

            blk = args.block if args.block is not None else _current_block(s)
            if args.once or last_submitted_block is None or (blk - last_submitted_block) >= s.weights_interval_blocks:
                res = run_once(s, block_override=blk, dry_run=args.dry_run)
                succeeded = bool(args.dry_run or res.get("set_on_chain"))
                if succeeded:
                    last_submitted_block = blk
                    if res.get("db_sync_pending") and res.get("weight_set_id") is not None:
                        pending_db_sync = (int(res["weight_set_id"]), str(res.get("tx_hash") or ""))
                        if args.once:
                            try:
                                _mark_weight_set_on_chain(s, *pending_db_sync)
                                pending_db_sync = None
                                res["db_sync_pending"] = False
                            except Exception:
                                logger.warning("delayed weight_sets status update still failing", exc_info=True)
                    logger.info(
                        "weight_set id=%s block=%d weights=%s set_on_chain=%s",
                        res["weight_set_id"],
                        res["block_number"],
                        res["weights"],
                        res["set_on_chain"],
                    )
                else:
                    logger.warning(
                        "weight_set id=%s block=%d rejected on-chain (tx_hash=%s); will retry",
                        res["weight_set_id"],
                        res["block_number"],
                        res.get("tx_hash"),
                    )
                if args.once:
                    print(json.dumps(res, indent=2))
                    return 0 if (succeeded and pending_db_sync is None) else 1
        except Exception:
            logger.exception("weights loop failed; retrying")
            if args.once:
                return 1
        time.sleep(max(12, s.poll_interval_s))


if __name__ == "__main__":
    sys.exit(main())
