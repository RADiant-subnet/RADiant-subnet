"""Gate worker: claim pending submissions and run g0 to g9; reap unreferenced uploads.

    python -m worker              # loop
    python -m worker --once       # drain the queue once and print the results
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import config
from db.connection import connect

logger = logging.getLogger("radiant.worker")
DRAIN_BATCH_LIMIT = 10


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
    last_reap: float | None = None
    while True:
        try:
            batch_limit = None if args.once else DRAIN_BATCH_LIMIT
            with connect(s.require_database(), autocommit=True) as conn:
                done = drain(conn, deps, s, limit=batch_limit)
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
            if batch_limit is not None and len(done) >= batch_limit:
                continue
        except Exception:
            logger.exception("worker cycle failed; retrying")
            if args.once:
                return 1
        time.sleep(s.poll_interval_s)


if __name__ == "__main__":
    sys.exit(main())
