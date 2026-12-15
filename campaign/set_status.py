"""Move a campaign along draft -> open <-> submissions_closed -> closed -> archived.

    python -m campaign.set_status testnet-cxr-001 open
    python -m campaign.set_status testnet-cxr-001 submissions_closed
    python -m campaign.set_status testnet-cxr-001 closed

The database trigger refuses any other move, and refuses activating a campaign
(``open`` or ``submissions_closed``) when active campaigns' emission start
weights would sum past 1.
"""

from __future__ import annotations

import argparse
import sys

import psycopg

from db.connection import connect

from . import store
from .models import CAMPAIGN_STATUSES


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m campaign.set_status")
    p.add_argument("campaign_id")
    p.add_argument("status", choices=CAMPAIGN_STATUSES)
    p.add_argument("--at-block", type=int, default=None,
                   help="chain block when opening (rejects payment proofs from earlier blocks)")
    args = p.parse_args(argv)
    try:
        with connect() as conn:
            row = store.set_status(conn, args.campaign_id, args.status, opened_at_block=args.at_block)
    except (ValueError, psycopg.errors.RaiseException) as exc:
        print(f"set_status: {str(exc).splitlines()[0]}", file=sys.stderr)
        return 2
    print(f"{row['id']} is now {row['status']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
