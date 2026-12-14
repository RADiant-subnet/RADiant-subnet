"""Gate worker: claim pending submissions and run g0 to g9; reap unreferenced uploads.

    python -m worker              # loop
    python -m worker --once       # drain the queue once and print the results
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import signal
import sys
import time
from pathlib import Path

import config
from db.connection import connect
from worker.coordination import ClaimAborted, claim_guard, should_defer_new_work

logger = logging.getLogger("radiant.worker")
DRAIN_BATCH_LIMIT = 10


class _StopFlag:
    def __init__(self) -> None:
        self._stopped = False

    def is_set(self) -> bool:
        return self._stopped

    def request_stop(self, _signum: int = 0, _frame: object = None) -> None:
        self._stopped = True

    def wait(self, timeout_s: float) -> bool:
        deadline = time.monotonic() + max(0.0, timeout_s)
        while not self._stopped:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            time.sleep(min(0.5, remaining))
        return True


def main(argv: list[str] | None = None) -> int:
    from storage import s3
    from storage.visibility import sweep_reveals
    from worker.pipeline import drain, real_deps
    from worker.reaper import reap, reap_infra_failed_archives

    p = argparse.ArgumentParser(prog="python -m worker")
    p.add_argument("--once", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    s = config.settings()
    deps = real_deps(s)
    stopper = _StopFlag()
    prev_term = signal.signal(signal.SIGTERM, stopper.request_stop)
    prev_int = signal.signal(signal.SIGINT, stopper.request_stop)
    last_reap: float | None = None
    try:
        while not stopper.is_set():
            try:
                batch_limit = None if args.once else max(DRAIN_BATCH_LIMIT, s.max_modal_builds_parallel)
                with claim_guard(should_abort=stopper.is_set, once=args.once):
                    db_url = s.require_database()
                    with connect(db_url, autocommit=True) as conn:
                        drain_kwargs: dict[str, object] = {"limit": batch_limit}
                        drain_params = inspect.signature(drain).parameters
                        if "should_stop" in drain_params:
                            drain_kwargs["should_stop"] = lambda: stopper.is_set() or should_defer_new_work()
                        if "connect_fn" in drain_params:
                            drain_kwargs["connect_fn"] = lambda: connect(db_url, autocommit=True)
                        done = drain(conn, deps, s, **drain_kwargs)
                        revealed = sweep_reveals(conn, s)
                        if last_reap is None or time.monotonic() - last_reap > 3600 or args.once:
                            reap(conn, lambda key: s3.delete_object(s, key))
                            reap_infra_failed_archives(
                                conn,
                                lambda key: s3.delete_object(s, key),
                                scratch_root=Path(s.worker_scratch),
                                retention_s=s.infra_failed_retention_s,
                            )
                            last_reap = time.monotonic()
                for sid, state in done:
                    logger.info("submission %d -> %s", sid, state)
                for rev in revealed:
                    logger.info("submission %d -> revealed (%s)", rev.submission_id, rev.public_object_key)
                if args.once:
                    print(json.dumps({
                        "submissions": [{"submission_id": i, "state": st} for i, st in done],
                        "revealed": [{"submission_id": r.submission_id, "public_object_key": r.public_object_key,
                                      "pin_public": r.pin_public} for r in revealed],
                    }, indent=2))
                    return 0
                if (
                    batch_limit is not None
                    and len(done) >= batch_limit
                    and not should_defer_new_work()
                    and any(st not in ("pending", "worker_error") for _, st in done)
                ):
                    continue
            except ClaimAborted as exc:
                if args.once:
                    logger.info("worker --once skipped claim: %s", exc.reason)
                    print(json.dumps({"submissions": [], "revealed": [], "deferred": exc.reason}, indent=2))
                    return 0
                break
            except Exception:
                logger.exception("worker cycle failed; retrying")
                if args.once:
                    return 1
            if stopper.wait(s.poll_interval_s):
                break
    finally:
        signal.signal(signal.SIGTERM, prev_term)
        signal.signal(signal.SIGINT, prev_int)
    logger.info("worker exited cleanly after shutdown signal")
    return 0


if __name__ == "__main__":
    sys.exit(main())
