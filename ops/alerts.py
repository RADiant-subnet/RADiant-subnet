"""Lightweight operator webhook alerting for RADiant validator services (R8.2).

Sends best-effort JSON alerts to ``RADIANT_ALERT_WEBHOOK_URL`` (auto-detecting
Discord, Slack, or generic JSON payloads, or using ``RADIANT_ALERT_WEBHOOK_FORMAT``).
Zero third-party dependencies — safe to invoke from any daemon, cron/systemd timer,
or ``OnFailure=radiant-alert@%n.service``.

Never includes secrets in alert payloads; no-ops cleanly when
``RADIANT_ALERT_WEBHOOK_URL`` is unset.

Examples:
    python -m ops.alerts --test
    python -m ops.alerts --severity critical --source usage_audit --title "DataHive breach" --detail "2 findings"
    python -m ops.alerts --systemd-unit radiant-round-worker.service
"""

from __future__ import annotations

import argparse
import json
import os
import re
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

VALID_SEVERITIES = ("info", "warning", "critical")
VALID_FORMATS = ("auto", "discord", "slack", "json")
_ALERT_ENV_KEYS = frozenset({
    "RADIANT_ALERT_WEBHOOK_URL",
    "RADIANT_ALERT_WEBHOOK_FORMAT",
    "RADIANT_NETWORK",
    "RADIANT_NETUID",
})


def load_alert_env_file(path: Path) -> dict[str, str]:
    """Read only alert-related keys from a systemd EnvironmentFile (e.g. /etc/radiant/alerts.env)."""
    if not path.is_file():
        return {}
    out: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        if k not in _ALERT_ENV_KEYS:
            continue
        v = v.strip()
        if len(v) >= 2 and v[0] == "'" and v[-1] == "'":
            v = v[1:-1]
        elif len(v) >= 2 and v[0] == '"' and v[-1] == '"':
            v = re.sub(r'\\([\\"$`])', r"\1", v[1:-1])
        out[k] = v
    return out


@dataclass(frozen=True)
class AlertResult:
    sent: bool
    status_code: int | None
    detail: str


def detect_webhook_format(url: str, requested: str = "auto") -> str:
    fmt = (requested or "auto").strip().lower()
    if fmt not in VALID_FORMATS:
        raise ValueError(f"unsupported RADIANT_ALERT_WEBHOOK_FORMAT: {requested!r} (expected one of {VALID_FORMATS})")
    if fmt != "auto":
        return fmt
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    if host in ("discord.com", "discordapp.com") or host.endswith(".discord.com") or host.endswith(".discordapp.com"):
        return "discord"
    if host == "hooks.slack.com" or host.endswith(".slack.com"):
        return "slack"
    return "json"


def build_payload(
    *,
    severity: str,
    source: str,
    title: str,
    detail: str,
    webhook_format: str = "json",
    host: str = "",
    network: str = "",
    netuid: str = "",
    timestamp: str = "",
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    sev = severity.strip().lower()
    if sev not in VALID_SEVERITIES:
        raise ValueError(f"invalid severity {severity!r}; expected one of {VALID_SEVERITIES}")
    ts = timestamp or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    hostname = host or socket.gethostname()
    net_tag = f"{network}:{netuid}" if network and netuid else (network or "unknown")
    clean_title = " ".join(title.strip().split())[:200]
    clean_detail = detail.strip()[:1400]

    summary_line = f"[RADiant {sev.upper()}] ({net_tag} @ {hostname}) {source}: {clean_title}"
    body_text = f"{summary_line}\n{clean_detail}" if clean_detail else summary_line

    if webhook_format == "discord":
        # Discord enforces a 2000-char limit on `content`.
        return {"content": body_text[:1950]}
    if webhook_format == "slack":
        return {"text": body_text[:3000]}

    payload: dict[str, Any] = {
        "severity": sev,
        "source": source,
        "title": clean_title,
        "detail": clean_detail,
        "host": hostname,
        "network": network,
        "netuid": netuid,
        "timestamp": ts,
    }
    if extra:
        payload["extra"] = dict(extra)
    return payload


def _validate_webhook_url(url: str) -> str:
    cleaned = url.strip()
    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("RADIANT_ALERT_WEBHOOK_URL must be a valid http(s) URL")
    return cleaned


def send_alert(
    *,
    severity: str,
    source: str,
    title: str,
    detail: str = "",
    webhook_url: str | None = None,
    webhook_format: str | None = None,
    extra: Mapping[str, Any] | None = None,
    timeout_s: float = 10.0,
    retries: int = 1,
    opener: Callable[[urllib.request.Request, float], tuple[int, str]] | None = None,
    env: Mapping[str, str] | None = None,
) -> AlertResult:
    """Send a best-effort operator alert. Returns ``AlertResult`` and never raises on delivery failure."""
    e = os.environ if env is None else env
    raw_url = webhook_url if webhook_url is not None else e.get("RADIANT_ALERT_WEBHOOK_URL", "")
    if not raw_url or not raw_url.strip():
        return AlertResult(sent=False, status_code=None, detail="RADIANT_ALERT_WEBHOOK_URL not configured (skipped)")

    try:
        url = _validate_webhook_url(raw_url)
        req_fmt = webhook_format if webhook_format is not None else e.get("RADIANT_ALERT_WEBHOOK_FORMAT", "auto")
        fmt = detect_webhook_format(url, req_fmt)
        payload = build_payload(
            severity=severity,
            source=source,
            title=title,
            detail=detail,
            webhook_format=fmt,
            network=e.get("RADIANT_NETWORK", ""),
            netuid=e.get("RADIANT_NETUID", ""),
            extra=extra,
        )
    except Exception as exc:
        return AlertResult(sent=False, status_code=None, detail=f"invalid alert config: {exc}")

    data = json.dumps(payload, ensure_ascii=True).encode("utf-8")

    def _default_open(req: urllib.request.Request, timeout: float) -> tuple[int, str]:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), resp.read(256).decode("utf-8", errors="replace")

    do_open = opener or _default_open
    last_err = ""
    attempts = max(1, retries + 1)
    for attempt in range(attempts):
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json", "User-Agent": "radiant-validator-alerts/1.0"},
            method="POST",
        )
        try:
            status, _ = do_open(req, timeout_s)
            if 200 <= status < 300:
                return AlertResult(sent=True, status_code=status, detail=f"delivered ({fmt}, HTTP {status})")
            last_err = f"HTTP {status}"
        except urllib.error.HTTPError as exc:
            last_err = f"HTTP {exc.code}"
        except Exception as exc:
            last_err = str(exc)
        if attempt + 1 < attempts:
            time.sleep(1.0)
    return AlertResult(sent=False, status_code=None, detail=f"delivery failed after {attempts} attempt(s): {last_err}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m ops.alerts", description="Send a RADiant operator webhook alert.")
    p.add_argument("--severity", choices=VALID_SEVERITIES, default="warning")
    p.add_argument("--source", default="operator", help="Component or service name")
    p.add_argument("--title", default="", help="Short alert headline")
    p.add_argument("--detail", default="", help="Sanitized alert details (no secrets)")
    p.add_argument("--systemd-unit", default="", help="Shortcut for systemd OnFailure / ExecStopPost notifications")
    p.add_argument(
        "--on-failure-only",
        action="store_true",
        help="For ExecStopPost=: skip notification when SERVICE_RESULT=success (clean stop)",
    )
    p.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="Optional EnvironmentFile (e.g. /etc/radiant/alerts.env) providing webhook URL/format",
    )
    p.add_argument("--test", action="store_true", help="Send an info test alert and fail nonzero if delivery fails")
    args = p.parse_args(argv)

    merged_env: dict[str, str] = dict(os.environ)
    if args.env_file is not None:
        merged_env.update(load_alert_env_file(args.env_file))

    if args.test:
        res = send_alert(
            severity="info",
            source="ops.alerts",
            title="RADiant webhook alert test",
            detail="Test notification from validator host.",
            env=merged_env,
        )
        print(f"ops.alerts: {res.detail}", file=sys.stdout if res.sent else sys.stderr)
        return 0 if res.sent else 1

    if args.systemd_unit:
        service_result = merged_env.get("SERVICE_RESULT", "").strip().lower()
        if args.on_failure_only and service_result == "success":
            return 0
        unit = args.systemd_unit.strip()
        exit_code = merged_env.get("EXIT_CODE", "").strip()
        exit_status = merged_env.get("EXIT_STATUS", "").strip()
        meta_parts = [f"result={service_result}" if service_result else ""]
        if exit_code or exit_status:
            meta_parts.append(f"exit={exit_code}:{exit_status}")
        meta_note = f" ({', '.join(p for p in meta_parts if p)})" if any(meta_parts) else ""
        res = send_alert(
            severity="critical",
            source="systemd",
            title=f"Unit failed: {unit}{meta_note}",
            detail=f"systemd failure hook triggered for {unit}{meta_note}. Inspect with: sudo journalctl -u {unit} -n 100 --no-pager",
            env=merged_env,
        )
        print(f"ops.alerts: {res.detail}", file=sys.stdout if res.sent else sys.stderr)
        return 0

    if not args.title.strip():
        print("error: --title is required (or pass --test / --systemd-unit)", file=sys.stderr)
        return 2

    res = send_alert(severity=args.severity, source=args.source, title=args.title, detail=args.detail, env=merged_env)
    print(f"ops.alerts: {res.detail}", file=sys.stdout if res.sent else sys.stderr)
    return 0 if res.sent or "not configured" in res.detail else 1


if __name__ == "__main__":
    sys.exit(main())
