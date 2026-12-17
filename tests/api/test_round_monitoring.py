"""Tests for round monitoring API routes and `radiant-sdk rounds` CLI formatting."""

from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any

from fastapi.testclient import TestClient

from api import server
from radiant_sdk.cli import format_round_detail, format_rounds_list, main as sdk_main


class _Cursor:
    def __init__(self, rows: list[dict[str, Any]] | None = None) -> None:
        self._rows = list(rows or [])

    def fetchone(self) -> dict[str, Any] | None:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> list[dict[str, Any]]:
        return list(self._rows)


class _FakeApiConn:
    def __init__(self) -> None:
        self.t0 = datetime(2026, 11, 29, 21, 0, 0, tzinfo=timezone.utc)
        self.campaign = {
            "id": "testnet-cxr-01",
            "title": "Testnet CXR",
            "status": "open",
            "manifest_version": 1,
            "manifest": {"rounds": {"round_size": 10, "round_max_size": 15, "round_max_wait_s": 129600}},
            "manifest_hash": "sha256:" + "1" * 64,
            "submission_fee_history": [{"amount_tao": "0.01", "recipient": "5A", "effective_from_block": 0}],
            "visibility": {"mode": "public_after_reveal", "reveal_delay_s": 172800,
                           "fast_reveal_quality_threshold": None, "fast_reveal_delay_s": None},
            "opened_at_block": 100,
            "created_at": self.t0,
            "updated_at": self.t0,
        }
        self.round_row = {
            "id": 12,
            "campaign_id": "testnet-cxr-01",
            "round_ordinal": 3,
            "status": "completed",
            "void_reason": None,
            "seed_block": 8549100,
            "leader_submission_id": 31,
            "winner_submission_id": 42,
            "leader_quality": 0.8421,
            "overtaken": True,
            "eligible_labels": ["fibrosis", "pneumonia"],
            "skipped_labels": [],
            "started_at": self.t0,
            "heartbeat_at": self.t0,
            "settled_at": self.t0,
            "entry_count": 2,
        }
        self.entries = [
            {
                "entry_id": 201,
                "round_id": 12,
                "round_ordinal": 3,
                "round_status": "completed",
                "submission_id": 42,
                "sha256": "sha256:" + "a" * 64,
                "hotkey": "5GZ9S5qgBrHCMr3kdvQ8hXdpZqz9D4eW7xvYxpRQHoVUuGKi",
                "role": "challenger",
                "status": "scored",
                "reason_code": None,
                "gpu_requested": "T4",
                "gpu_observed": "T4",
                "host_load_s": 11.2,
                "host_eval_s": 8.34,
                "sandbox_wall_s": 19.54,
                "cost_usd": 0.00444,
                "quality_score": 0.8421,
                "speed_score": 0.951,
                "cost_score": 1.0,
                "final_score": 0.8812,
                "per_label_metrics": {
                    "fibrosis": {"auroc": 0.88, "quality": 0.85},
                    "pneumonia": {"auroc": 0.86, "quality": 0.83},
                },
                "failed_items": 0,
                "completed_at": self.t0,
                "campaign_id": "testnet-cxr-01",
                "eligible_labels": ["fibrosis", "pneumonia"],
                "skipped_labels": [],
                "settled_at": self.t0,
            },
            {
                "entry_id": 200,
                "round_id": 12,
                "round_ordinal": 3,
                "round_status": "completed",
                "submission_id": 31,
                "sha256": "sha256:" + "b" * 64,
                "hotkey": "5HK123456789012345678901234567890123456789012xyz",
                "role": "leader",
                "status": "scored",
                "reason_code": None,
                "gpu_requested": "L4",
                "gpu_observed": "L4",
                "host_load_s": 10.0,
                "host_eval_s": 7.93,
                "sandbox_wall_s": 17.93,
                "cost_usd": 0.00617,
                "quality_score": 0.8001,
                "speed_score": 1.0,
                "cost_score": 0.72,
                "final_score": 0.8105,
                "per_label_metrics": {"fibrosis": {"auroc": 0.82, "quality": 0.80}},
                "failed_items": 0,
                "completed_at": self.t0,
                "campaign_id": "testnet-cxr-01",
                "eligible_labels": ["fibrosis", "pneumonia"],
                "skipped_labels": [],
                "settled_at": self.t0,
            },
        ]

        self.submissions = [
            {
                "id": 42,
                "campaign_id": "testnet-cxr-01",
                "hotkey": self.entries[0]["hotkey"],
                "sha256": "sha256:" + "a" * 64,
                "code_sha256": "sha256:" + "c" * 64,
                "state": "scored",
                "gpu": "T4",
                "commit_block": 8549050,
                "reason_code": None,
                "reason_detail": None,
                "pin_repo": "radiant-bittensor/rad-testnet-cxr-01-hk-s42",
                "revealed_at": None,
                "payment_block": 8549049,
                "payment_tx": 3,
                "created_at": self.t0,
                "updated_at": self.t0,
                "latest_round_id": 12,
                "latest_score": 0.8812,
                "latest_quality": 0.8421,
            },
            {
                "id": 43,
                "campaign_id": "testnet-cxr-01",
                "hotkey": self.entries[1]["hotkey"],
                "sha256": "sha256:" + "d" * 64,
                "code_sha256": "sha256:" + "e" * 64,
                "state": "queued",
                "gpu": "L4",
                "commit_block": 8549060,
                "reason_code": None,
                "reason_detail": None,
                "pin_repo": "radiant-bittensor/rad-testnet-cxr-01-hk-s43",
                "revealed_at": self.t0,
                "payment_block": 8549059,
                "payment_tx": 4,
                "created_at": self.t0,
                "updated_at": self.t0,
                "latest_round_id": None,
                "latest_score": None,
                "latest_quality": None,
            },
        ]

    def execute(self, query: str, params: tuple[Any, ...] = ()) -> _Cursor:
        q = " ".join(query.split())
        if "FROM campaigns WHERE id = %s" in q:
            return _Cursor([self.campaign] if params[0] == "testnet-cxr-01" else [])
        if "SELECT count(*) AS n FROM submissions WHERE campaign_id = %s AND state = 'queued'" in q:
            return _Cursor([{"n": 2}])
        if "SELECT count(*) AS n FROM rounds WHERE campaign_id = %s" in q:
            return _Cursor([{"n": 1}])
        if "SELECT count(*) AS n FROM submissions s WHERE " in q:
            rows = [r for r in self.submissions if r["campaign_id"] == params[0]]
            idx = 1
            if "s.hotkey = %s" in q:
                hk = params[idx]
                idx += 1
                rows = [r for r in rows if r["hotkey"] == hk]
            if "s.state = %s" in q:
                st = params[idx]
                idx += 1
                rows = [r for r in rows if r["state"] == st]
            return _Cursor([{"n": len(rows)}])
        if "FROM rounds r WHERE r.campaign_id = %s" in q:
            lim = int(params[1]) if len(params) > 1 else 20
            off = int(params[2]) if len(params) > 2 else 0
            return _Cursor([self.round_row][off:off + lim])
        if "FROM rounds WHERE campaign_id = %s ORDER BY round_ordinal DESC LIMIT %s" in q:
            return _Cursor([self.round_row])
        if "FROM rounds WHERE campaign_id = %s ORDER BY round_ordinal DESC LIMIT 1" in q:
            return _Cursor([self.round_row])
        if "FROM rounds WHERE campaign_id = %s AND round_ordinal = %s" in q:
            hit = (
                [self.round_row]
                if params[0] == "testnet-cxr-01" and params[1] == self.round_row["round_ordinal"]
                else []
            )
            return _Cursor(hit)
        if "FROM rounds WHERE id = %s" in q:
            return _Cursor([self.round_row] if params[0] == 12 else [])
        if "WHERE re.round_id = ANY(%s)" in q:
            wanted = set(params[0])
            return _Cursor([e for e in self.entries if e["round_id"] in wanted])
        if "FROM round_entries re JOIN submissions s ON s.id = re.submission_id WHERE re.round_id = %s" in q:
            return _Cursor(self.entries if params[0] == 12 else [])
        if "WHERE re.round_id = %s AND re.id = %s" in q:
            hit = [e for e in self.entries if e["round_id"] == params[0] and e["entry_id"] == params[1]]
            return _Cursor(hit)
        if "FROM leader_history lh" in q:
            return _Cursor([{
                "id": 9,
                "round_id": 12,
                "round_ordinal": 3,
                "submission_id": 42,
                "sha256": "sha256:" + "a" * 64,
                "hotkey": self.entries[0]["hotkey"],
                "event": "overtaken",
                "won_at_block": 8549100,
                "is_seed_leader": False,
                "score": 0.8812,
                "quality": 0.8421,
                "created_at": self.t0,
            }])
        if "FROM submissions s LEFT JOIN LATERAL" in q:
            rows = [r for r in self.submissions if r["campaign_id"] == params[0]]
            idx = 1
            if "s.hotkey = %s" in q:
                hk = params[idx]
                idx += 1
                rows = [r for r in rows if r["hotkey"] == hk]
            if "s.state = %s" in q:
                st = params[idx]
                idx += 1
                rows = [r for r in rows if r["state"] == st]
            lim = int(params[idx])
            off = int(params[idx + 1]) if len(params) > idx + 1 else 0
            return _Cursor(rows[off:off + lim])
        if "FROM submissions WHERE campaign_id = %s AND sha256 = %s" in q:
            return _Cursor([
                r for r in self.submissions
                if r["campaign_id"] == params[0] and r["sha256"] == params[1]
            ])
        if "FROM submissions WHERE sha256 = %s" in q:
            return _Cursor([r for r in self.submissions if r["sha256"] == params[0]])
        if "FROM round_entries re JOIN rounds rd ON rd.id = re.round_id WHERE re.submission_id = %s" in q:
            return _Cursor([e for e in self.entries if e["submission_id"] == params[0]])
        if "FROM submission_events" in q:
            return _Cursor([{"state": "scored", "at": self.t0}])
        if "FROM intake_rejections" in q:
            return _Cursor([])
        raise AssertionError(f"Unexpected SQL in _FakeApiConn: {q}")


def test_round_monitoring_routes_and_cli(monkeypatch, capsys) -> None:
    fake_conn = _FakeApiConn()

    @contextmanager
    def _fake_connect(*_args, **_kwargs):
        yield fake_conn

    monkeypatch.setattr(server, "connect", _fake_connect)
    client = TestClient(server.app)

    # 1. List rounds + queued count + pagination metadata
    r = client.get("/v1/campaigns/testnet-cxr-01/rounds?limit=10&offset=0")
    assert r.status_code == 200
    assert r.headers["cache-control"] == "public, max-age=10"
    assert r.headers["x-cache"] == "MISS"
    list_body = r.json()
    assert list_body["total"] == 1
    assert list_body["limit"] == 10
    assert list_body["offset"] == 0
    assert list_body["queued_challengers"] == 2
    assert list_body["round_size"] == 10
    assert list_body["round_max_size"] == 15
    assert list_body["round_max_wait_s"] == 129600
    assert list_body["rounds"][0]["round_id"] == 12
    assert client.get("/v1/campaigns/missing/rounds").status_code == 404

    # 1b. Score progress series
    r_sp = client.get("/v1/campaigns/testnet-cxr-01/score-progress")
    assert r_sp.status_code == 200
    sp_body = r_sp.json()
    assert sp_body["campaign_id"] == "testnet-cxr-01"
    assert len(sp_body["points"]) == 1
    assert sp_body["points"][0]["round_ordinal"] == 3
    assert sp_body["points"][0]["leader_score"] == 0.8812
    assert len(sp_body["points"][0]["entries"]) == 2
    assert client.get("/v1/campaigns/missing/score-progress").status_code == 404

    # 2. Latest round, ordinal-addressed round, & /v1/rounds/{id} — zero predictions_json or raw tokens
    r_lat = client.get("/v1/campaigns/testnet-cxr-01/rounds/latest")
    assert r_lat.status_code == 200
    detail = r_lat.json()
    assert detail == client.get("/v1/rounds/12").json()
    assert detail == client.get("/v1/campaigns/testnet-cxr-01/rounds/3").json()
    assert client.get("/v1/campaigns/testnet-cxr-01/rounds/99").status_code == 404
    assert client.get("/v1/campaigns/testnet-cxr-01/rounds/0").status_code == 404
    assert client.get("/v1/campaigns/missing/rounds/3").status_code == 404
    assert len(detail["entries"]) == 2
    assert detail["entries"][0]["final_score"] == 0.8812
    for entry in detail["entries"]:
        assert "predictions_json" not in entry
        assert "volume_token" not in entry
        assert "filename" not in entry
    assert client.get("/v1/rounds/999").status_code == 404

    # 3. Single entry report
    r_rep = client.get("/v1/rounds/12/entries/201/report")
    assert r_rep.status_code == 200
    assert r_rep.json()["per_label_metrics"]["fibrosis"]["auroc"] == 0.88
    assert client.get("/v1/rounds/12/entries/999/report").status_code == 404

    # 4. Leader history & campaign submissions (with pagination)
    r_lh = client.get("/v1/campaigns/testnet-cxr-01/leader-history")
    assert r_lh.status_code == 200
    assert r_lh.json()["history"][0]["event"] == "overtaken"
    assert r_lh.json()["history"][0]["round_ordinal"] == 3

    r_all_subs = client.get("/v1/campaigns/testnet-cxr-01/submissions?limit=1&offset=1")
    assert r_all_subs.status_code == 200
    assert r_all_subs.json()["total"] == 2
    assert r_all_subs.json()["limit"] == 1
    assert r_all_subs.json()["offset"] == 1
    assert len(r_all_subs.json()["submissions"]) == 1
    assert r_all_subs.json()["submissions"][0]["submission_id"] == 43

    r_subs = client.get("/v1/campaigns/testnet-cxr-01/submissions?state=scored")
    assert r_subs.status_code == 200
    assert r_subs.json()["total"] == 1
    scored_subs = r_subs.json()["submissions"]
    assert len(scored_subs) == 1
    assert scored_subs[0]["submission_id"] == 42
    assert scored_subs[0]["state"] == "scored"
    assert scored_subs[0]["latest_score"] == 0.8812

    r_queued = client.get("/v1/campaigns/testnet-cxr-01/submissions?state=queued")
    assert r_queued.status_code == 200
    queued_subs = r_queued.json()["submissions"]
    assert len(queued_subs) == 1 and queued_subs[0]["submission_id"] == 43

    # 5. Enriched /v1/submissions/{sha256} includes round_entries scores, metadata, and withholds pin_repo until revealed
    r_sub = client.get(f"/v1/submissions/sha256:{'a' * 64}")
    assert r_sub.status_code == 200
    sub_body = r_sub.json()["submissions"][0]
    assert len(sub_body["round_entries"]) == 1
    assert sub_body["round_entries"][0]["final_score"] == 0.8812
    assert sub_body["gpu"] == "T4"
    assert sub_body["code_sha256"] == f"sha256:{'c' * 64}"
    assert sub_body["created_at"] is not None
    assert sub_body["revealed"] is False
    assert sub_body["revealed_at"] is None
    assert sub_body["pin_repo"] is None
    assert sub_body["pin_public"] is False

    r_sub_rev = client.get(f"/v1/submissions/sha256:{'d' * 64}")
    assert r_sub_rev.status_code == 200
    rev_body = r_sub_rev.json()["submissions"][0]
    assert rev_body["revealed"] is True
    assert rev_body["revealed_at"] is not None
    assert rev_body["pin_repo"] == "radiant-bittensor/rad-testnet-cxr-01-hk-s43"

    # 5b. Campaign-scoped submission detail
    r_csub = client.get(f"/v1/campaigns/testnet-cxr-01/submissions/sha256:{'a' * 64}")
    assert r_csub.status_code == 200
    assert r_csub.json()["campaign_id"] == "testnet-cxr-01"
    assert r_csub.json()["submission"] == sub_body
    assert r_csub.json()["rejections"] == []
    assert client.get("/v1/campaigns/testnet-cxr-01/submissions/bad-hash").status_code == 400
    assert client.get(f"/v1/campaigns/missing/submissions/sha256:{'a' * 64}").status_code == 404
    assert client.get(f"/v1/campaigns/testnet-cxr-01/submissions/sha256:{'f' * 64}").status_code == 404

    # 6. Terminal formatters & `radiant-sdk rounds` CLI
    list_txt = format_rounds_list(list_body)
    assert "Queued challengers: 2/10 (max 15)" in list_txt and "#3" in list_txt
    detail_txt = format_round_detail(detail)
    assert "*WINNER" in detail_txt and "fibrosis:auroc=0.880/q=0.850" in detail_txt

    monkeypatch.setattr(
        "radiant_sdk.submit._http",
        lambda _method, url: detail if url.endswith("/rounds/latest") else list_body,
    )
    assert sdk_main(["rounds", "--campaign", "testnet-cxr-01", "--api-url", "http://127.0.0.1:8000"]) == 0
    assert "Queued challengers: 2/10 (max 15)" in capsys.readouterr().out

    assert sdk_main(["rounds", "--campaign", "testnet-cxr-01", "--round", "latest",
                     "--api-url", "http://127.0.0.1:8000", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["round_id"] == 12


def test_entry_report_returns_two_factor_auroc_fbeta_quality_breakdown(monkeypatch) -> None:
    fake_conn = _FakeApiConn()
    fake_conn.campaign["manifest"]["scoring_rule"] = {
        "metric": "auroc_fbeta",
        "auroc": {"weight": 0.8, "curve": {"chance": 0.5, "knee": 0.8, "knee_value": 0.8, "curvature": 2.0}},
        "fbeta": {"weight": 0.2, "beta": 2.0, "threshold": 0.5, "curve": {"chance": 0.0, "knee": 0.6, "knee_value": 0.8, "curvature": 2.0}},
    }
    fake_conn.entries[0]["per_label_metrics"] = {
        "fibrosis": {
            "included": True, "metric": "auroc_fbeta", "weight": 1.0,
            "auroc": 0.90, "q_auroc": 0.95,
            "fbeta": 0.85, "chance_baseline": 0.55, "adjusted_fbeta": 0.666667, "q_fbeta": 0.855556,
            "q": 0.931111,
        },
        "pneumonia": {
            "included": True, "metric": "auroc_fbeta", "weight": 1.0,
            "auroc": 0.80, "q_auroc": 0.80,
            "fbeta": 0.75, "chance_baseline": 0.50, "adjusted_fbeta": 0.50, "q_fbeta": 0.666667,
            "q": 0.773333,
        },
    }

    @contextmanager
    def _fake_connect(*_args, **_kwargs):
        yield fake_conn

    monkeypatch.setattr(server, "connect", _fake_connect)
    client = TestClient(server.app)

    rep = client.get("/v1/rounds/12/entries/201/report").json()
    qb = rep["quality_breakdown"]
    assert qb["metric"] == "auroc_fbeta"
    assert "metric_aggregation" not in qb
    assert "label_aggregation" not in qb
    assert qb["auroc"] == {"weight": 0.8, "mean_raw": 0.85, "quality_score": 0.875}
    assert qb["fbeta"] == {
        "weight": 0.2,
        "beta": 2.0,
        "threshold": 0.5,
        "mean_raw": 0.8,
        "mean_adjusted": 0.583333,
        "quality_score": 0.761111,
    }

    # When clinical screening extensions are configured, quality_breakdown surfaces them cleanly.
    fake_conn.entries[0]["entry_id"] = 205
    fake_conn.campaign["manifest"]["scoring_rule"].update({
        "metric_aggregation": "geometric",
        "label_aggregation": "geometric",
        "healthy_negative_weight": 0.55,
        "auroc": {"weight": 0.6, "max_fpr": 0.3, "curve": {"chance": 0.5, "knee": 0.85, "knee_value": 0.7, "lower_curvature": 2.0, "curvature": 2.0}},
        "fbeta": {"weight": 0.4, "beta": 2.0, "threshold": 0.2, "target_prevalence": 0.05, "curve": {"chance": 0.0, "knee": 0.8, "knee_value": 0.8, "lower_curvature": 2.0, "curvature": 2.0}},
    })
    rep2 = client.get("/v1/rounds/12/entries/205/report").json()
    qb2 = rep2["quality_breakdown"]
    assert qb2["metric_aggregation"] == "geometric"
    assert qb2["label_aggregation"] == "geometric"
    assert qb2["healthy_negative_weight"] == 0.55
    assert qb2["auroc"]["max_fpr"] == 0.3
    assert qb2["fbeta"]["target_prevalence"] == 0.05
