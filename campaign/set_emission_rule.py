"""Update a campaign's linear_decay emission_rule and canonical manifest_hash atomically.

    python -m campaign.set_emission_rule testnet-cxr-001 --decay-blocks 28800
    python -m campaign.set_emission_rule testnet-cxr-001 --decay-blocks 28800 --floor-weight 0.0

Run with ``/etc/radiant/admin.env`` (direct ``neondb_owner`` connection). On an
open campaign, immediately restart ``radiant-weights`` and ``radiant-api`` so
``GET /v1/weights`` and ``GET /v1/campaigns`` stay in lockstep for recomputing
auditor validators.
"""

from __future__ import annotations

import argparse
import json
import sys

import psycopg

from db.connection import connect

from . import store
from .models import ACTIVE_CAMPAIGN_STATUSES, ManifestError


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m campaign.set_emission_rule")
    p.add_argument("campaign_id")
    p.add_argument("--decay-blocks", type=int, default=None, help="linear decay window in blocks (e.g. 28800 = 4 days)")
    p.add_argument("--start-weight", type=float, default=None, help="initial leader emission share in [0, 1]")
    p.add_argument("--floor-weight", type=float, default=None, help="minimum leader emission share in [0, start_weight]")
    p.add_argument(
        "--allow-archived",
        action="store_true",
        help="allow updating an archived campaign (refused by default to prevent editing stale campaigns)",
    )
    args = p.parse_args(argv)
    if args.decay_blocks is None and args.start_weight is None and args.floor_weight is None:
        p.error("specify at least one of --decay-blocks, --start-weight, or --floor-weight")

    try:
        with connect() as conn:
            row = store.update_emission_rule(
                conn,
                args.campaign_id,
                decay_blocks=args.decay_blocks,
                start_weight=args.start_weight,
                floor_weight=args.floor_weight,
                allow_archived=args.allow_archived,
            )
    except (ValueError, ManifestError, psycopg.errors.RaiseException, psycopg.errors.UniqueViolation) as exc:
        print(f"set_emission_rule: {str(exc).splitlines()[0]}", file=sys.stderr)
        return 2

    print(
        f"{row['id']} ({row['status']}) manifest_hash={row['manifest_hash']} "
        f"emission_rule={json.dumps(row['manifest']['emission_rule'], sort_keys=True)}"
    )
    if row["status"] in ACTIVE_CAMPAIGN_STATUSES:
        print(
            "NOTE: immediately restart radiant-weights and radiant-api so /v1/weights and /v1/campaigns "
            "stay in sync for auditor validators.",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
