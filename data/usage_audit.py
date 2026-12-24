"""Daily DataHive /usage breach audit (reconciles remote /usage events vs local fetch log).

    python -m data.usage_audit [--hours 24]

Exits 0 when every DataHive event matches the validator's own ``datahive_fetch_log``
and allowlisted egress IP; exits 2 and persists a ``datahive_breach_alerts`` row
whenever an unauthorized access, foreign IP, or auth failure is detected.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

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


def _parse_iso_utc(raw: Any) -> datetime:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("operator report missing UTC 'ran_at' timestamp")
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def extract_operator_read_only_events(report: Mapping[str, Any]) -> tuple[list[tuple[str, str | None]], datetime]:
    """Extract ONLY verified read-only ``listed`` and ``metadata_read`` events from UAT/UAC JSON reports.

    Never emits ``url_issued``, ``downloaded``, ``auth_failed``, or foreign-IP overrides so
    unrelated or image-serving access remains 100% detectable by ``reconcile_usage_events``.
    """
    ran_at = _parse_iso_utc(report.get("ran_at"))
    events: list[tuple[str, str | None]] = []

    if isinstance(report.get("results"), list):
        # scripts/datahive_uat.py --json-out transcript
        for step in report["results"]:
            if not isinstance(step, Mapping):
                continue
            if step.get("section") != "2. Listing" or step.get("http_status") is None:
                continue
            title = str(step.get("title") or "").strip()
            if title.startswith("GET /files"):
                events.append(("listed", None))
            elif title.startswith("GET /metadata/"):
                out = step.get("output")
                fname = str(out.get("image_file") or "").strip() if isinstance(out, Mapping) else ""
                if not fname:
                    fname = title.removeprefix("GET /metadata/").strip()
                if fname and not (fname.startswith("<") and fname.endswith(">")):
                    events.append(("metadata_read", fname))
        return events, ran_at

    if "list_http_attempts" in report:
        # scripts/campaign_draw_uac.py --json-out report
        attempts = int(report.get("list_http_attempts") or 0)
        if attempts < 0:
            raise ValueError(f"invalid negative list_http_attempts={attempts}")
        events.extend(("listed", None) for _ in range(attempts))
        return events, ran_at

    raise ValueError("unrecognized operator report JSON (expected datahive_uat 'results' or campaign_draw_uac 'list_http_attempts')")


def record_operator_reports(
    conn,
    report_paths: Sequence[Path],
    *,
    source: str = "r8_3_operator_reconciliation",
) -> int:
    """Idempotently record verified read-only UAT/UAC events into ``datahive_fetch_log``."""
    inserted = 0
    for path in report_paths:
        raw_bytes = path.read_bytes()
        digest = hashlib.sha256(raw_bytes).hexdigest()
        payload = json.loads(raw_bytes.decode("utf-8"))
        if not isinstance(payload, Mapping):
            raise ValueError(f"operator report must be a JSON object: {path}")
        events, ran_at = extract_operator_read_only_events(payload)
        if not events:
            continue
        with conn.transaction():
            conn.execute("SELECT pg_advisory_xact_lock(hashtext('radiant_operator_report:' || %s))", (digest,))
            already = conn.execute(
                "SELECT 1 FROM datahive_fetch_log WHERE detail->>'report_sha256' = %s LIMIT 1",
                (digest,),
            ).fetchone()
            if already is not None:
                continue
            for idx, (ev_type, fname) in enumerate(events, start=1):
                conn.execute(
                    """
                    INSERT INTO datahive_fetch_log (at, event_type, filename, draw_id, detail)
                    VALUES (%s, %s, %s, NULL, %s)
                    """,
                    (
                        ran_at,
                        ev_type,
                        fname,
                        Jsonb(
                            {
                                "source": source,
                                "report_file": path.name,
                                "report_sha256": digest,
                                "attempt": idx,
                            }
                        ),
                    ),
                )
                inserted += 1
    return inserted


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m data.usage_audit")
    p.add_argument("--hours", type=float, default=24.0, help="lookback window in hours (default 24)")
    p.add_argument(
        "--reconcile-operator-report",
        action="append",
        dest="operator_reports",
        default=None,
        metavar="PATH",
        help="idempotently record verified read-only listed/metadata_read events from a UAT/UAC JSON report before auditing",
    )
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
        if args.operator_reports:
            report_paths = [Path(p_str) for p_str in args.operator_reports]
            recorded = record_operator_reports(conn, report_paths)
            print(f"usage_audit: reconciled {recorded} verified read-only operator event(s) from {len(report_paths)} report(s)")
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
