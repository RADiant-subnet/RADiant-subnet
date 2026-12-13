"""Daily DataHive /usage breach audit (reconciles remote /usage events vs local fetch log).

    python -m data.usage_audit [--hours 24]

Exits 0 when every DataHive event matches the validator's own ``datahive_fetch_log``
and allowlisted egress IP; exits 2 and persists a ``datahive_breach_alerts`` row
whenever an unauthorized access, foreign IP, or auth failure is detected.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Sequence

from psycopg.types.json import Jsonb

import config
from db.connection import connect
from ops import alerts as ops_alerts

from .datahive_client import DataHiveClient


@dataclass(frozen=True)
class BreachFinding:
    code: str
    detail: str
    event: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "detail": self.detail, "event": self.event}


def reconcile_usage_events(
    remote_events: Sequence[dict[str, Any]],
    local_log: Sequence[dict[str, Any]],
    *,
    expected_ip: str = "",
) -> list[BreachFinding]:
    """Compare DataHive `/usage` events against the validator's own `datahive_fetch_log`."""
    findings: list[BreachFinding] = []
    expected_ip = expected_ip.strip()

    local_counts: Counter[tuple[str, str | None]] = Counter()
    for row in local_log:
        ev_type = str(row.get("event_type") or row.get("type") or "")
        fname = row.get("filename")
        local_counts[(ev_type, fname)] += 1

    remote_seen: Counter[tuple[str, str | None]] = Counter()

    for ev in remote_events:
        ev_type = str(ev.get("type", ""))
        fname = ev.get("filename")
        ip = str(ev.get("ip", "")).strip()
        status = ev.get("status")

        if ev_type == "auth_failed":
            findings.append(BreachFinding("AUTH_FAILED", f"failed API authentication from {ip or 'unknown'}", dict(ev)))
            continue

        foreign_ip = bool(expected_ip and ip and ip != expected_ip)
        if foreign_ip:
            findings.append(
                BreachFinding("FOREIGN_IP", f"{ev_type} from unexpected IP {ip} (expected {expected_ip})", dict(ev))
            )

        if status == 403 and not foreign_ip:
            findings.append(
                BreachFinding(
                    "FORBIDDEN_ACCESS",
                    f"{ev_type} rejected with HTTP 403 from {ip or 'unknown'}",
                    dict(ev),
                )
            )

        if ev_type in ("url_issued", "downloaded", "metadata_read"):
            key = (ev_type, fname)
            remote_seen[key] += 1
            if remote_seen[key] > local_counts[key]:
                code = "UNEXPECTED_DOWNLOAD" if ev_type == "downloaded" else "UNEXPECTED_ACCESS"
                status_note = f" (status {status})" if status is not None else ""
                findings.append(
                    BreachFinding(
                        code,
                        f"{ev_type}{status_note} for {fname!r} from {ip or 'unknown'} exceeds validator fetch log "
                        f"({remote_seen[key]} remote vs {local_counts[key]} local)",
                        dict(ev),
                    )
                )
        elif ev_type == "listed":
            key = ("listed", None)
            remote_seen[key] += 1
            if remote_seen[key] > local_counts[key]:
                status_note = f" (status {status})" if status is not None else ""
                findings.append(
                    BreachFinding(
                        "UNEXPECTED_LISTING",
                        f"listed{status_note} call from {ip or 'unknown'} exceeds validator fetch log "
                        f"({remote_seen[key]} remote vs {local_counts[key]} local)",
                        dict(ev),
                    )
                )

    return findings


def run_usage_audit(
    conn,
    client: DataHiveClient,
    *,
    window_from: datetime,
    window_to: datetime,
    expected_ip: str = "",
    grace_s: int = 300,
) -> list[BreachFinding]:
    """Query DataHive `/usage`, reconcile against `datahive_fetch_log`, and persist alert row if needed."""
    from_iso = window_from.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    to_iso = window_to.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    usage = client.get_usage(from_ts=from_iso, to_ts=to_iso)
    remote_events = usage.get("events") or []

    local_rows = conn.execute(
        """
        SELECT event_type, filename, at
        FROM datahive_fetch_log
        WHERE at BETWEEN %s AND %s
        ORDER BY at
        """,
        (window_from - timedelta(seconds=grace_s), window_to + timedelta(seconds=grace_s)),
    ).fetchall()

    findings = reconcile_usage_events(remote_events, local_rows, expected_ip=expected_ip)
    if findings:
        conn.execute(
            """
            INSERT INTO datahive_breach_alerts (window_from, window_to, findings_count, findings_json)
            VALUES (%s, %s, %s, %s)
            """,
            (window_from, window_to, len(findings), Jsonb([f.to_dict() for f in findings])),
        )
    return findings


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m data.usage_audit")
    p.add_argument("--hours", type=float, default=24.0, help="lookback window in hours (default 24)")
    args = p.parse_args(argv)
    s = config.settings()
    if not s.datahive_api_base or not s.datahive_api_key:
        print("usage_audit: DATAHIVE_API_BASE / DATAHIVE_API_KEY not set", file=sys.stderr)
        return 1
    if s.datahive_api_mode == "demo":
        print("usage_audit: demo API has no /usage route; skipping (use stand-in or spec mode)")
        return 0

    now = datetime.now(timezone.utc)
    window_from = now - timedelta(hours=args.hours)
    client = DataHiveClient(s.datahive_api_base, s.datahive_api_key, mode="spec")
    with connect() as conn:
        findings = run_usage_audit(conn, client, window_from=window_from, window_to=now, expected_ip=s.validator_egress_ip)
    if findings:
        print(f"BREACH ALERT: {len(findings)} unauthorized DataHive usage finding(s):", file=sys.stderr)
        print(json.dumps([f.to_dict() for f in findings], indent=2), file=sys.stderr)
        code_counts = Counter(f.code for f in findings)
        codes_summary = ", ".join(f"{k}={v}" for k, v in sorted(code_counts.items()))
        alert_res = ops_alerts.send_alert(
            severity="critical",
            source="data.usage_audit",
            title=f"DataHive /usage breach audit detected {len(findings)} finding(s)",
            detail=f"window={window_from.isoformat()}..{now.isoformat()} codes=({codes_summary})",
            extra={"findings_count": len(findings), "codes": dict(code_counts)},
        )
        if not alert_res.sent and "not configured" not in alert_res.detail:
            print(f"usage_audit: warning: alert webhook {alert_res.detail}", file=sys.stderr)
        return 2
    print(f"usage_audit: OK (0 findings for {window_from.isoformat()} .. {now.isoformat()})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
