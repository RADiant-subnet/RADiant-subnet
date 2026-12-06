"""Operator CLI for disqualifying hotkeys, requeuing infra-failed submissions, and seating seed leaders.

    python -m worker.admin disqualify <campaign_id> <hotkey> --reason "..."
    python -m worker.admin undisqualify <campaign_id> <hotkey>
    python -m worker.admin requeue <submission_id>
    python -m worker.admin seed-leader <campaign_id> <submission_id> --block <block>
"""

from __future__ import annotations

import argparse
import sys

from psycopg.types.json import Jsonb

from db.connection import connect


def disqualify(conn, campaign_id: str, hotkey: str, reason: str) -> None:
    conn.execute(
        """INSERT INTO campaign_disqualifications (campaign_id, hotkey, reason) VALUES (%s, %s, %s)
           ON CONFLICT (campaign_id, hotkey) DO UPDATE SET reason = EXCLUDED.reason, created_at = now()""",
        (campaign_id, hotkey, reason.strip()),
    )


def undisqualify(conn, campaign_id: str, hotkey: str) -> bool:
    cur = conn.execute("DELETE FROM campaign_disqualifications WHERE campaign_id = %s AND hotkey = %s",
                       (campaign_id, hotkey))
    return cur.rowcount > 0


def requeue_submission(conn, submission_id: int) -> dict:
    """Requeue a terminal infra_failed submission and reset its infra_failures counter.

    Submissions that already completed all gates (``image_id``, ``qualification``,
    and ``pin_repo`` all populated — i.e., round-level infra failures) return to
    ``queued`` so the round worker picks them up without re-running gating (their
    local scratch has already been cleaned up). Incomplete-gate failures (including
    g8 qualification or g9 pinning failures after g7 build) return to ``pending``
    so the gate pipeline resumes and finishes gating without re-fetching HF weights.
    """
    row = conn.execute(
        """UPDATE submissions
           SET state = CASE
                   WHEN image_id IS NOT NULL
                    AND qualification IS NOT NULL
                    AND pin_repo IS NOT NULL
                   THEN 'queued'
                   ELSE 'pending'
               END,
               infra_failures = 0, lease_until = NULL, next_attempt_at = NULL,
               reason_code = NULL, reason_detail = NULL, updated_at = now()
           WHERE id = %s AND state = 'infra_failed'
           RETURNING id, campaign_id, state""",
        (submission_id,),
    ).fetchone()
    if row is None:
        raise ValueError(f"submission {submission_id} not found or not in infra_failed state")
    conn.execute("INSERT INTO submission_events (submission_id, state, detail) VALUES (%s, %s, %s)",
                 (submission_id, row["state"], Jsonb({"operator_requeue": True})))
    return row


def main(argv: list[str] | None = None) -> int:
    from round.create import seed_campaign_leader

    p = argparse.ArgumentParser(prog="python -m worker.admin")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("disqualify", help="disqualify a hotkey from a campaign (blocks uploads and g0)")
    sp.add_argument("campaign_id")
    sp.add_argument("hotkey")
    sp.add_argument("--reason", required=True)

    sp = sub.add_parser("undisqualify", help="remove a hotkey's disqualification")
    sp.add_argument("campaign_id")
    sp.add_argument("hotkey")

    sp = sub.add_parser("requeue", help="requeue a terminal infra_failed submission")
    sp.add_argument("submission_id", type=int)

    sp = sub.add_parser("seed-leader", help="seat a queued submission as optional campaign seed leader (burns until overtaken)")
    sp.add_argument("campaign_id")
    sp.add_argument("submission_id", type=int)
    sp.add_argument("--block", type=int, required=True, help="chain block at which the seed leader is seated")

    args = p.parse_args(argv)
    try:
        with connect() as conn:
            if args.cmd == "disqualify":
                disqualify(conn, args.campaign_id, args.hotkey, args.reason)
                print(f"disqualified {args.hotkey} from {args.campaign_id}")
            elif args.cmd == "undisqualify":
                removed = undisqualify(conn, args.campaign_id, args.hotkey)
                print(f"{'removed' if removed else 'not present'}: {args.hotkey} in {args.campaign_id}")
            elif args.cmd == "requeue":
                row = requeue_submission(conn, args.submission_id)
                print(f"requeued submission {row['id']} ({row['campaign_id']}) -> {row['state']}")
            elif args.cmd == "seed-leader":
                with conn.transaction():
                    sub_row = conn.execute(
                        "SELECT id, campaign_id, hotkey, state FROM submissions WHERE id = %s FOR UPDATE",
                        (args.submission_id,),
                    ).fetchone()
                    if sub_row is None or sub_row["campaign_id"] != args.campaign_id:
                        raise ValueError(f"submission {args.submission_id} not found in campaign {args.campaign_id!r}")
                    if sub_row["state"] != "queued":
                        raise ValueError(f"submission {args.submission_id} must be in 'queued' state, got {sub_row['state']!r}")
                    seed_campaign_leader(
                        conn,
                        campaign_id=args.campaign_id,
                        submission_id=args.submission_id,
                        hotkey=sub_row["hotkey"],
                        won_at_block=args.block,
                    )
                print(f"seeded submission {args.submission_id} ({sub_row['hotkey']}) as seed leader for {args.campaign_id}")
    except Exception as exc:
        print(f"admin: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
