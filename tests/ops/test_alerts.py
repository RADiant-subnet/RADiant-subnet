"""Unit tests for ops/alerts.py and data/usage_audit.py webhook integration."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from unittest import mock

import pytest

from data import usage_audit
from ops import alerts


def test_detect_webhook_format_and_payload_shapes():
    assert alerts.detect_webhook_format("https://discord.com/api/webhooks/123/abc") == "discord"
    assert alerts.detect_webhook_format("https://hooks.slack.com/services/T/B/X") == "slack"
    assert alerts.detect_webhook_format("https://alerts.example.invalid/hook") == "json"
    assert alerts.detect_webhook_format("https://alerts.example.invalid/hook", "slack") == "slack"

    with pytest.raises(ValueError):
        alerts.detect_webhook_format("https://alerts.example.invalid/hook", "xml")

    d_payload = alerts.build_payload(
        severity="critical",
        source="usage_audit",
        title="Breach detected",
        detail="2 findings",
        webhook_format="discord",
        host="val-1",
        network="test",
        netuid="292",
    )
    assert "content" in d_payload
    assert "[RADiant CRITICAL]" in d_payload["content"]
    assert "Breach detected" in d_payload["content"]

    s_payload = alerts.build_payload(
        severity="warning",
        source="backup_db",
        title="Backup failed",
        detail="timeout",
        webhook_format="slack",
        host="val-1",
        network="finney",
        netuid="42",
    )
    assert "text" in s_payload
    assert "[RADiant WARNING]" in s_payload["text"]

    j_payload = alerts.build_payload(
        severity="info",
        source="ops.alerts",
        title="Test",
        detail="ok",
        webhook_format="json",
        host="val-1",
        network="test",
        netuid="292",
        extra={"count": 1},
    )
    assert j_payload["severity"] == "info"
    assert j_payload["extra"] == {"count": 1}


def test_send_alert_noop_scheme_guard_and_retry():
    res_skip = alerts.send_alert(severity="info", source="t", title="t", webhook_url="")
    assert res_skip.sent is False
    assert "not configured" in res_skip.detail

    res_bad = alerts.send_alert(severity="info", source="t", title="t", webhook_url="file:///etc/passwd")
    assert res_bad.sent is False
    assert "http(s)" in res_bad.detail

    seen: list[dict] = []
    calls = {"n": 0}

    def flaky_opener(req, _timeout):
        calls["n"] += 1
        seen.append(json.loads(req.data.decode("utf-8")))
        if calls["n"] == 1:
            return 503, "busy"
        return 204, ""

    with mock.patch.object(alerts.time, "sleep"):
        res_ok = alerts.send_alert(
            severity="critical",
            source="systemd",
            title="Unit failed",
            detail="radiant-api.service",
            webhook_url="https://discord.com/api/webhooks/1/tok",
            retries=1,
            opener=flaky_opener,
            env={"RADIANT_NETWORK": "test", "RADIANT_NETUID": "292"},
        )
    assert res_ok.sent is True
    assert res_ok.status_code == 204
    assert calls["n"] == 2
    assert "content" in seen[0]


def test_alerts_cli_paths(monkeypatch, tmp_path):
    monkeypatch.delenv("RADIANT_ALERT_WEBHOOK_URL", raising=False)
    assert alerts.main(["--test"]) == 1
    assert alerts.main(["--systemd-unit", "radiant-api.service"]) == 0
    assert alerts.main([]) == 2

    # ExecStopPost= --on-failure-only skips clean stops (SERVICE_RESULT=success)
    # and fires via --env-file on crashes (SERVICE_RESULT=exit-code).
    env_file = tmp_path / "alerts.env"
    env_file.write_text(
        "RADIANT_NETWORK=test\nRADIANT_NETUID=292\n"
        "RADIANT_ALERT_WEBHOOK_URL='https://hooks.slack.com/services/T/B/X'\n",
        encoding="utf-8",
    )
    sent: list[dict] = []

    def fake_send(**kw):
        sent.append(kw)
        return alerts.AlertResult(sent=True, status_code=200, detail="ok")

    monkeypatch.setattr(alerts, "send_alert", fake_send)
    monkeypatch.setenv("SERVICE_RESULT", "success")
    assert alerts.main(["--env-file", str(env_file), "--systemd-unit", "radiant-api.service", "--on-failure-only"]) == 0
    assert sent == []

    monkeypatch.setenv("SERVICE_RESULT", "exit-code")
    monkeypatch.setenv("EXIT_CODE", "exited")
    monkeypatch.setenv("EXIT_STATUS", "1")
    assert alerts.main(["--env-file", str(env_file), "--systemd-unit", "radiant-api.service", "--on-failure-only"]) == 0
    assert len(sent) == 1
    assert "exit-code" in sent[0]["title"]
    assert sent[0]["env"]["RADIANT_ALERT_WEBHOOK_URL"] == "https://hooks.slack.com/services/T/B/X"


def test_usage_audit_main_fires_critical_alert_on_breach(monkeypatch):
    monkeypatch.setenv("DATAHIVE_API_BASE", "https://api-stg.example.invalid/api")
    monkeypatch.setenv("DATAHIVE_API_KEY", "test-key")
    monkeypatch.setenv("DATAHIVE_API_MODE", "spec")
    monkeypatch.setenv("RADIANT_DATABASE_URL", "postgresql://u:p@127.0.0.1/db")

    sent_calls: list[dict] = []

    def fake_send_alert(**kw):
        sent_calls.append(kw)
        return alerts.AlertResult(sent=True, status_code=200, detail="ok")

    fake_finding = usage_audit.BreachFinding(
        code="FOREIGN_IP",
        detail="unexpected ip",
        event={"type": "downloaded", "ip": "198.51.100.99", "at": datetime.now(timezone.utc).isoformat()},
    )

    class _DummyConn:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(usage_audit, "connect", lambda *a, **k: _DummyConn())
    monkeypatch.setattr(usage_audit, "run_usage_audit", lambda *a, **k: [fake_finding])
    monkeypatch.setattr(usage_audit.ops_alerts, "send_alert", fake_send_alert)

    rc = usage_audit.main(["--hours", "1"])
    assert rc == 2
    assert len(sent_calls) == 1
    assert sent_calls[0]["severity"] == "critical"
    assert "FOREIGN_IP=1" in sent_calls[0]["detail"]
