"""Unit tests for DataHive 1.0.0-draft.3 stand-in parity and usage_audit reconciliation."""

from __future__ import annotations

import requests as req_lib

from data import standin, usage_audit
from data.datahive_client import DataHiveClient
from tests.data.test_datahive_r5 import _sample_records


def test_standin_draft3_contract_parity_and_usage_audit():
    recs = _sample_records(2)
    recs[0].acquisition_date = "2026-11-20"
    store = standin.StandInStore(recs, api_key="k", allowed_conditions=standin.AGREED_CONDITIONS)

    with standin.running_standin(store) as base_url:
        req_id = "12345678-ABCD-5678-ABCD-567812345678"
        r = req_lib.get(f"{base_url}/files", headers={"x-api-key": "k", "X-Request-Id": req_id})
        assert r.status_code == 200
        # Preserves exact supplied UUID representation (including uppercase hex)
        assert r.headers["X-Request-Id"] == req_id
        assert r.headers["Cache-Control"] == "no-store"
        assert r.json()["files"][0]["acquisition_date"] == "2026-11-20"

        # FastAPI RequestValidationError -> 400 {"error": ...} (never 422), and 401 before 400
        r_page0 = req_lib.get(f"{base_url}/files?page=0", headers={"x-api-key": "k"})
        assert r_page0.status_code == 400
        assert r_page0.json() == {"error": "Invalid query parameter: page."}
        assert r_page0.headers.get("X-Request-Id")

        r_page0_unauth = req_lib.get(f"{base_url}/files?page=0")
        assert r_page0_unauth.status_code == 401

        r_bad_q = req_lib.get(f"{base_url}/files?pagesize=10", headers={"x-api-key": "k"})
        assert r_bad_q.status_code == 400
        assert r_bad_q.json() == {"error": "Unknown query parameter."}
        assert r_bad_q.headers.get("X-Request-Id")

        r_bad_c = req_lib.get(f"{base_url}/files?condition=covid", headers={"x-api-key": "k"})
        assert r_bad_c.status_code == 400
        assert r_bad_c.json() == {"error": "Unknown condition."}

        client = DataHiveClient(base_url, "k", mode="spec", max_retries=0)
        client.download_image(recs[0].filename)
        r_unserved = req_lib.post(
            f"{base_url}/feedback",
            headers={"x-api-key": "k"},
            json={
                "files": [
                    {"filename": recs[0].filename, "status": "used"},
                    {"filename": recs[1].filename, "status": "used"},
                ]
            },
        )
        assert r_unserved.status_code == 400
        assert "not served" in r_unserved.json()["error"]
        assert store.feedback == []

        r_no_reason = req_lib.post(
            f"{base_url}/feedback",
            headers={"x-api-key": "k"},
            json={"files": [{"filename": recs[0].filename, "status": "invalid"}]},
        )
        assert r_no_reason.status_code == 400
        assert "reason is required" in r_no_reason.json()["error"]
        assert store.feedback == []

        # 500 chars + trailing space = 501 stored chars -> must be rejected
        r_long_reason = req_lib.post(
            f"{base_url}/feedback",
            headers={"x-api-key": "k"},
            json={"files": [{"filename": recs[0].filename, "status": "invalid", "reason": ("x" * 500) + " "}]},
        )
        assert r_long_reason.status_code == 400
        assert "500" in r_long_reason.json()["error"]
        assert store.feedback == []

        # Missing required field in feedback item -> 400 naming files[0] (not 422)
        r_missing_field = req_lib.post(
            f"{base_url}/feedback",
            headers={"x-api-key": "k"},
            json={"files": [{"filename": recs[0].filename}]},
        )
        assert r_missing_field.status_code == 400
        assert "files[0]" in r_missing_field.json()["error"]

        # Raw body > 1 MiB -> 400 Request body too large.
        oversized = (f'{{"files":[{{"filename":"{recs[0].filename}","status":"used"}}]}}' + (" " * (1024 * 1024))).encode()
        r_big = req_lib.post(
            f"{base_url}/feedback",
            headers={"x-api-key": "k", "Content-Type": "application/json"},
            data=oversized,
        )
        assert r_big.status_code == 400
        assert r_big.json() == {"error": "Request body too large."}
        assert store.feedback == []

        r_dup = req_lib.post(
            f"{base_url}/feedback",
            headers={"x-api-key": "k"},
            json={
                "files": [
                    {"filename": recs[0].filename, "status": "used"},
                    {"filename": recs[0].filename, "status": "used"},
                ]
            },
        )
        assert r_dup.status_code == 400
        assert "duplicate filename" in r_dup.json()["error"]
        assert store.feedback == []

        r_usage_bad = req_lib.get(f"{base_url}/usage?from=2026-01-01T00:00:00Z", headers={"x-api-key": "k"})
        assert r_usage_bad.status_code == 400

        # Offset-free date/datetime bounds must be rejected with 400
        r_usage_no_tz = req_lib.get(
            f"{base_url}/usage?from=2026-12-01&to=2026-12-02",
            headers={"x-api-key": "k"},
        )
        assert r_usage_no_tz.status_code == 400

        assert client.list_dates()
        assert client.reset() == {"reset": True}
        assert any(e["type"] == "dates_listed" and e.get("status") == 200 for e in store.events)
        assert any(e["type"] == "reset" and e.get("status") == 200 for e in store.events)


def test_usage_audit_handles_draft3_status_and_new_event_types():
    local = [
        {"event_type": "listed", "filename": None},
        {"event_type": "listed", "filename": None},
        {"event_type": "url_issued", "filename": "1.2.1.png"},
        {"event_type": "url_issued", "filename": "1.2.1.png"},
        {"event_type": "downloaded", "filename": "1.2.1.png"},
    ]
    remote_clean = [
        {"at": "2026-12-10T10:00:00Z", "type": "dates_listed", "status": 200, "filename": None, "ip": "203.0.113.10"},
        {"at": "2026-12-10T10:00:01Z", "type": "listed", "status": 429, "filename": None, "ip": "203.0.113.10"},
        {"at": "2026-12-10T10:00:05Z", "type": "listed", "status": 200, "filename": None, "ip": "203.0.113.10"},
        {"at": "2026-12-10T10:00:06Z", "type": "url_issued", "status": 429, "filename": "1.2.1.png", "ip": "203.0.113.10"},
        {"at": "2026-12-10T10:00:10Z", "type": "url_issued", "status": 200, "filename": "1.2.1.png", "ip": "203.0.113.10"},
        {"at": "2026-12-10T10:00:12Z", "type": "downloaded", "filename": "1.2.1.png", "ip": "203.0.113.10"},
        {"at": "2026-12-10T10:01:00Z", "type": "feedback_sent", "status": 200, "filename": None, "ip": "203.0.113.10"},
        {"at": "2026-12-10T10:02:00Z", "type": "usage_read", "status": 200, "filename": None, "ip": "203.0.113.10"},
    ]
    assert usage_audit.reconcile_usage_events(remote_clean, local, expected_ip="203.0.113.10") == []

    remote_bad = [
        {"at": "2026-12-10T10:03:00Z", "type": "feedback_sent", "status": 200, "filename": None, "ip": "198.51.100.77"},
        {"at": "2026-12-10T10:03:01Z", "type": "dates_listed", "status": 403, "filename": None, "ip": "203.0.113.10"},
    ]
    findings = usage_audit.reconcile_usage_events(remote_bad, local, expected_ip="203.0.113.10")
    assert {f.code for f in findings} == {"FOREIGN_IP", "FORBIDDEN_ACCESS"}
