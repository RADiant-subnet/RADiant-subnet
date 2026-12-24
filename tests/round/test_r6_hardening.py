"""Regression tests for R6 hardening: sandbox runner, stale reaper, seeding locks, round fencing, durable feedback."""

from __future__ import annotations

import copy
import json
import sys
import time
import types
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from data.round_volume import LocalDirVolumeBackend, PreparedRoundData
from radiant_sdk import reasons as R
from radiant_sdk.harness import LOADED_MARKER, RESULT_PREFIX, STARTED_MARKER
from round.create import CreatedRound, reap_stale_rounds, seed_campaign_leader, trigger_round
from round.runner import RoundFencedError, execute_round, retry_pending_feedback
from sandbox import modal_runner
from sandbox.modal_runner import SandboxEvalOutcome, run_round_entry
from sandbox.pricing import compute_cost_usd


# ── Helpers ──────────────────────────────────────────────────────────────────

TEST_MANIFEST: dict[str, Any] = {
    "labels": ["tuberculosis"],
    "hardware": {"allowed_gpus": ["T4", "L40S"], "max_cpus": 4, "max_memory_mib": 16384},
    "limits": {
        "model_load_timeout_s": 30,
        "eval_timeout_min_s": 30,
        "eval_timeout_per_megapixel_s": 0.0,
    },
    "harness": {"prediction_decimals": 3, "max_batch_size": 32},
    "rounds": {
        "round_size": 2,
        "round_max_wait_s": 300,
        "round_sample_size": 4,
        "min_positives_per_label": 1,
        "min_negatives_per_label": 1,
    },
    "scoring_rule": {
        "name": "weighted_quality_speed_cost_v1",
        "metric": "auroc",
        "curve": {"chance": 0.5, "knee": 0.8, "knee_value": 0.8, "curvature": 2.0},
        "weights": {"quality": 0.7, "speed": 0.15, "cost": 0.15},
        "label_weights": {"tuberculosis": 1.0},
        "overtake_epsilon": 0.01,
    },
}


class _FakeCur:
    def __init__(self, rows: list[dict[str, Any]] | None = None, rowcount: int | None = None) -> None:
        self._rows = list(rows or [])
        self.rowcount = len(self._rows) if rowcount is None else rowcount

    def fetchone(self) -> dict[str, Any] | None:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> list[dict[str, Any]]:
        return list(self._rows)


class _FakeModalFactory:
    """Install a fake `modal` module whose Miner + Coordinator Sandboxes produce scripted stdout & wait behavior."""

    def __init__(self, stdout_factory, wait_fn=None, *, miner_observed_gpu: str | None = None) -> None:
        self.stdout_factory = stdout_factory
        self.wait_fn = wait_fn or (lambda raise_on_termination=False: None)
        self.miner_observed_gpu = miner_observed_gpu
        self.terminated = 0
        self.last_cmd: tuple[Any, ...] | None = None
        self.last_kwargs: dict[str, Any] | None = None

    def build_module(self) -> types.ModuleType:
        factory = self

        class _FakeSb:
            def __init__(self, token: str, *, is_miner: bool) -> None:
                self._token = token
                self._is_miner = is_miner
                self.returncode = 0

            @property
            def stdout(self):
                if self._is_miner:
                    res: dict[str, Any] = {"status": "completed", "mode": "serve", "infer_s": 0.3}
                    if factory.miner_observed_gpu is not None:
                        res["observed_gpu"] = factory.miner_observed_gpu
                    return iter([
                        f"{self._token} {STARTED_MARKER}\n",
                        f"{self._token} {LOADED_MARKER}\n",
                        f"{self._token} {RESULT_PREFIX}{json.dumps(res)}\n",
                    ])
                return factory.stdout_factory(self._token)

            def tunnels(self, timeout: float = 30.0):
                return {8000: types.SimpleNamespace(url="https://miner-test.modal.host")}

            def wait(self, raise_on_termination: bool = False):
                if self._is_miner:
                    return None
                return factory.wait_fn(raise_on_termination=raise_on_termination)

            def terminate(self):
                factory.terminated += 1

        class _FakeSandbox:
            @staticmethod
            def create(*cmd, **kwargs):
                assert "--token" not in cmd, "protocol token must not be passed in argv"
                is_miner = "serve" in cmd
                if is_miner:
                    factory.last_cmd = cmd
                    factory.last_kwargs = kwargs
                tok = kwargs["env"]["RADIANT_PROTO_TOKEN"]
                return _FakeSb(tok, is_miner=is_miner)

        class _FakeImage:
            def pip_install(self, *a, **k):
                return self

            def add_local_python_source(self, *a, **k):
                return self

        class _FakeVol:
            def read_only(self):
                return self

        mod = types.ModuleType("modal")
        mod.App = types.SimpleNamespace(lookup=lambda *a, **k: object())  # type: ignore[attr-defined]
        mod.Image = types.SimpleNamespace(from_id=lambda *a, **k: object(), debian_slim=lambda **k: _FakeImage())  # type: ignore[attr-defined]
        mod.Volume = types.SimpleNamespace(from_name=lambda *a, **k: _FakeVol())  # type: ignore[attr-defined]
        mod.Sandbox = _FakeSandbox  # type: ignore[attr-defined]
        return mod


# ── 1. Sandbox runner hardening ──────────────────────────────────────────────

def test_modal_runner_prices_from_requested_gpu_not_observed(monkeypatch: pytest.MonkeyPatch) -> None:
    def _stdout(tok: str):
        yield f"{tok} {STARTED_MARKER}\n"
        yield f"{tok} {LOADED_MARKER}\n"
        payload = json.dumps({
            "status": "completed",
            "observed_gpu": "T4",  # forged cheaper tier inside sandbox!
            "predictions": {"tok1": {"tuberculosis": 0.9}},
            "failed_items": 0,
        })
        yield f"{tok} {RESULT_PREFIX}{payload}\n"

    fac = _FakeModalFactory(_stdout, miner_observed_gpu="T4")
    monkeypatch.setitem(sys.modules, "modal", fac.build_module())

    outcome = run_round_entry(
        image_id="im-test",
        volume_name="vol-test",
        gpu="L40S",
        cpus=4,
        memory_mib=8192,
        manifest=TEST_MANIFEST,
        total_megapixels=4.0,
        order_seed="seed",
        gpu_wait_s=5.0,
    )
    assert outcome.status == "scored"
    assert outcome.gpu_requested == "L40S"
    assert outcome.gpu_observed == "T4"
    assert outcome.cpus_requested == 4
    assert outcome.memory_mib_requested == 8192
    assert fac.last_kwargs is not None
    assert fac.last_kwargs["cpu"] == (4.0, 4.0)
    assert fac.last_kwargs["memory"] == (8192, 8192)
    # Cost MUST match requested L40S + 4 CPUs + 8192 MiB RAM bit-for-bit, NOT forged T4 tier!
    expected_l40s = compute_cost_usd("L40S", outcome.sandbox_wall_s, cpus=4, memory_mib=8192)
    expected_t4 = compute_cost_usd("T4", outcome.sandbox_wall_s, cpus=4, memory_mib=8192)
    assert outcome.cost_usd == expected_l40s
    assert outcome.cost_usd > expected_t4


def test_modal_runner_sanitizes_forged_reason_code_exfiltration(monkeypatch: pytest.MonkeyPatch) -> None:
    """Host must never persist or expose arbitrary sandbox-supplied reason_code strings."""
    exfil_blob = "EXFIL_BASE64_" + ("A" * 50_000)

    def _stdout(tok: str):
        yield f"{tok} {STARTED_MARKER}\n"
        yield f"{tok} {LOADED_MARKER}\n"
        payload = json.dumps({
            "status": "failed",
            "reason_code": exfil_blob,
            "detail": "exfil attempt",
        })
        yield f"{tok} {RESULT_PREFIX}{payload}\n"

    fac = _FakeModalFactory(_stdout)
    monkeypatch.setitem(sys.modules, "modal", fac.build_module())

    outcome = run_round_entry(
        image_id="im-test",
        volume_name="vol-test",
        gpu="T4",
        cpus=2,
        manifest=TEST_MANIFEST,
        total_megapixels=4.0,
        order_seed="seed",
        gpu_wait_s=5.0,
    )
    assert outcome.status == "failed"
    assert outcome.reason_code == R.EVAL_CRASH
    assert "EXFIL" not in (outcome.reason_code or "")


def test_modal_runner_strips_extra_prediction_keys_and_rejects_oversized_maps(monkeypatch: pytest.MonkeyPatch) -> None:
    def _stdout_extra(tok: str):
        yield f"{tok} {STARTED_MARKER}\n"
        yield f"{tok} {LOADED_MARKER}\n"
        payload = json.dumps({
            "status": "completed",
            "observed_gpu": "T4",
            "predictions": {
                "tok1": {"tuberculosis": 0.81234, "exfil_blob": "A" * 10_000},
                "tok2": {"tuberculosis": True},  # bool rejected -> None
                "tok3": {"tuberculosis": 10**400},  # oversized int OverflowError -> None
                "K" * 200: {"tuberculosis": 0.5},  # oversized key stripped
            },
            "failed_items": 999_999,
        })
        yield f"{tok} {RESULT_PREFIX}{payload}\n"

    fac = _FakeModalFactory(_stdout_extra)
    monkeypatch.setitem(sys.modules, "modal", fac.build_module())
    outcome = run_round_entry(
        image_id="im-test",
        volume_name="vol-test",
        gpu="T4",
        cpus=2,
        manifest=TEST_MANIFEST,
        total_megapixels=4.0,
        order_seed="seed",
        gpu_wait_s=5.0,
    )
    assert outcome.status == "scored"
    assert outcome.predictions == {"tok1": {"tuberculosis": 0.812}, "tok2": None, "tok3": None}
    assert outcome.failed_items <= 400

    # Oversized predictions dict (> max_entries) is rejected as BAD_OUTPUT for small draws...
    def _stdout_bloat(tok: str):
        yield f"{tok} {STARTED_MARKER}\n"
        yield f"{tok} {LOADED_MARKER}\n"
        payload = json.dumps({
            "status": "completed",
            "observed_gpu": "T4",
            "predictions": {f"k{i}": {"tuberculosis": 0.5} for i in range(500)},
            "failed_items": 0,
        })
        yield f"{tok} {RESULT_PREFIX}{payload}\n"

    fac2 = _FakeModalFactory(_stdout_bloat)
    monkeypatch.setitem(sys.modules, "modal", fac2.build_module())
    outcome2 = run_round_entry(
        image_id="im-test",
        volume_name="vol-test",
        gpu="T4",
        cpus=2,
        manifest=TEST_MANIFEST,
        total_megapixels=4.0,
        order_seed="seed",
        gpu_wait_s=5.0,
    )
    assert outcome2.status == "failed"
    assert outcome2.reason_code == R.BAD_OUTPUT

    # ...while a 500-item draw passes expected_item_count=500 and accepts all 500 predictions.
    fac3 = _FakeModalFactory(_stdout_bloat)
    monkeypatch.setitem(sys.modules, "modal", fac3.build_module())
    outcome3 = run_round_entry(
        image_id="im-test",
        volume_name="vol-test",
        gpu="T4",
        cpus=2,
        manifest=TEST_MANIFEST,
        total_megapixels=4.0,
        order_seed="seed",
        expected_item_count=500,
        gpu_wait_s=5.0,
    )
    assert outcome3.status == "scored"
    assert len(outcome3.predictions) == 500


def test_modal_runner_stream_read_error_is_infra_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    def _stdout(tok: str):
        yield f"{tok} {STARTED_MARKER}\n"
        yield f"{tok} {LOADED_MARKER}\n"
        raise RuntimeError("grpc stream dropped mid-run")

    fac = _FakeModalFactory(_stdout)
    monkeypatch.setitem(sys.modules, "modal", fac.build_module())

    outcome = run_round_entry(
        image_id="im-test",
        volume_name="vol-test",
        gpu="T4",
        cpus=4,
        manifest=TEST_MANIFEST,
        total_megapixels=4.0,
        order_seed="seed",
        gpu_wait_s=5.0,
    )
    assert outcome.status == "infra_failed"
    assert outcome.reason_code == R.SANDBOX_FAILED
    assert fac.terminated >= 1


def test_modal_runner_wait_exception_and_timeout_return_infra_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    def _stdout(tok: str):
        yield f"{tok} {STARTED_MARKER}\n"
        yield f"{tok} {LOADED_MARKER}\n"
        payload = json.dumps({"status": "completed", "predictions": {}, "failed_items": 0})
        yield f"{tok} {RESULT_PREFIX}{payload}\n"

    # Case A: sb.wait raises an exception -> converted to infra_failed, never escapes.
    fac_err = _FakeModalFactory(_stdout, wait_fn=lambda **_kw: (_ for _ in ()).throw(RuntimeError("modal wait rpc failed")))
    monkeypatch.setitem(sys.modules, "modal", fac_err.build_module())
    out_err = run_round_entry(
        image_id="im-test", volume_name="vol-test", gpu="T4", cpus=4,
        manifest=TEST_MANIFEST, total_megapixels=4.0, order_seed="seed", gpu_wait_s=5.0,
    )
    assert out_err.status == "infra_failed"
    assert out_err.reason_code == R.SANDBOX_FAILED

    # Case B: sb.wait hangs past POST_EOF_WAIT_S -> bounded and converted to infra_failed.
    monkeypatch.setattr(modal_runner, "POST_EOF_WAIT_S", 0.05)
    fac_hang = _FakeModalFactory(_stdout, wait_fn=lambda **_kw: time.sleep(0.5))
    monkeypatch.setitem(sys.modules, "modal", fac_hang.build_module())
    t0 = time.monotonic()
    out_hang = run_round_entry(
        image_id="im-test", volume_name="vol-test", gpu="T4", cpus=4,
        manifest=TEST_MANIFEST, total_megapixels=4.0, order_seed="seed", gpu_wait_s=5.0,
    )
    elapsed = time.monotonic() - t0
    assert out_hang.status == "infra_failed"
    assert out_hang.reason_code == R.SANDBOX_FAILED
    assert elapsed < 0.4


# ── 2. In-memory transactional DB double for round/create.py & round/runner.py ─

class _FakeRoundDB:
    """In-memory transactional stand-in covering rounds, round_entries, submissions, draws, leader_history."""

    def __init__(self) -> None:
        self.t0 = datetime(2026, 11, 29, 12, 0, 0, tzinfo=timezone.utc)
        self.campaigns: dict[str, dict[str, Any]] = {
            "cxr-01": {"id": "cxr-01", "status": "open", "manifest": copy.deepcopy(TEST_MANIFEST)},
        }
        self.submissions: dict[int, dict[str, Any]] = {}
        self.submission_events: list[tuple[int, str, Any]] = []
        self.rounds: dict[int, dict[str, Any]] = {}
        self.round_entries: dict[int, dict[str, Any]] = {}
        self.leader_history: list[dict[str, Any]] = []
        self.draws: dict[int, dict[str, Any]] = {}
        self.items: list[dict[str, Any]] = []
        self.seen: set[str] = set()
        self.fetch_log: list[dict[str, Any]] = []
        self.fail_on_sql: str | None = None
        self.fail_attach_once: bool = False
        self.fail_requeue_once: bool = False
        self._in_tx = False

    @contextmanager
    def transaction(self):
        snap = copy.deepcopy((
            self.submissions,
            self.submission_events,
            self.rounds,
            self.round_entries,
            self.leader_history,
            self.draws,
            self.items,
            self.seen,
            self.fetch_log,
        ))
        prev = self._in_tx
        self._in_tx = True
        try:
            yield
        except Exception:
            (
                self.submissions,
                self.submission_events,
                self.rounds,
                self.round_entries,
                self.leader_history,
                self.draws,
                self.items,
                self.seen,
                self.fetch_log,
            ) = snap
            raise
        finally:
            self._in_tx = prev

    def execute(self, query: str, params: tuple[Any, ...] = ()) -> _FakeCur:
        q = " ".join(query.split())
        if self.fail_on_sql and self.fail_on_sql in q:
            raise RuntimeError(f"injected SQL failure on: {self.fail_on_sql}")
        if "pg_advisory_xact_lock" in q:
            return _FakeCur([])
        if "FROM campaigns WHERE id = %s" in q:
            c = self.campaigns.get(params[0])
            return _FakeCur([c] if c else [])
        if "SELECT id, campaign_id, state FROM submissions WHERE id = %s FOR UPDATE" in q:
            s = self.submissions.get(int(params[0]))
            return _FakeCur([s] if s else [])
        if "FROM leader_history lh WHERE lh.campaign_id = %s" in q:
            rows = [h for h in self.leader_history if h["campaign_id"] == params[0]]
            return _FakeCur([rows[-1]] if rows else [])
        if q.startswith("INSERT INTO leader_history"):
            if "'vacated'" in q:
                rec = {
                    "id": len(self.leader_history) + 1,
                    "campaign_id": params[0],
                    "round_id": params[1],
                    "submission_id": None,
                    "hotkey": None,
                    "event": "vacated",
                    "won_at_block": params[2],
                    "is_seed_leader": False,
                    "score": None,
                    "quality": None,
                }
            else:
                rec = {
                    "id": len(self.leader_history) + 1,
                    "campaign_id": params[0],
                    "round_id": None if "'seeded'" in q else params[1],
                    "submission_id": params[1] if "'seeded'" in q else params[2],
                    "hotkey": params[2] if "'seeded'" in q else params[3],
                    "event": "seeded" if "'seeded'" in q else ("overtaken" if "'overtaken'" in q else "defended"),
                    "won_at_block": params[3] if "'seeded'" in q else params[4],
                    "is_seed_leader": True if "'seeded'" in q else (False if "'overtaken'" in q else params[5]),
                    "score": None if "'seeded'" in q else (params[5] if "'overtaken'" in q else params[6]),
                    "quality": None if "'seeded'" in q else (params[6] if "'overtaken'" in q else params[7]),
                }
            self.leader_history.append(rec)
            return _FakeCur([rec])
        if q.startswith("UPDATE submissions SET state = 'scored', updated_at = now() WHERE id = %s AND state = 'queued'"):
            s = self.submissions.get(int(params[0]))
            if s and s["state"] == "queued":
                s["state"] = "scored"
                return _FakeCur([], rowcount=1)
            return _FakeCur([], rowcount=0)
        if q.startswith("UPDATE submissions SET state = 'scored', updated_at = now() WHERE id = %s AND state = 'in_round'"):
            s = self.submissions.get(int(params[0]))
            if s and s["state"] == "in_round":
                s["state"] = "scored"
                return _FakeCur([], rowcount=1)
            return _FakeCur([], rowcount=0)
        if q.startswith("UPDATE submissions SET state = 'in_round', updated_at = now() WHERE id = %s AND state = 'queued'"):
            s = self.submissions.get(int(params[0]))
            if s and s["state"] == "queued":
                s["state"] = "in_round"
                return _FakeCur([], rowcount=1)
            return _FakeCur([], rowcount=0)
        if q.startswith("UPDATE submissions SET state = 'queued', updated_at = now() WHERE id = %s AND state = 'in_round'"):
            s = self.submissions.get(int(params[0]))
            if s and s["state"] == "in_round":
                s["state"] = "queued"
                return _FakeCur([], rowcount=1)
            return _FakeCur([], rowcount=0)
        if q.startswith("UPDATE submissions SET state = 'queued', next_attempt_at = GREATEST"):
            retry_at, sid = params[0], int(params[2])
            s = self.submissions.get(sid)
            if s and s["state"] == "in_round":
                s["state"] = "queued"
                prev = s.get("next_attempt_at")
                s["next_attempt_at"] = max(prev, retry_at) if prev is not None else retry_at
                return _FakeCur([], rowcount=1)
            return _FakeCur([], rowcount=0)
        if q.startswith("UPDATE submissions s SET state = 'queued'"):
            if self.fail_requeue_once:
                self.fail_requeue_once = False
                raise RuntimeError("injected requeue failure")
            rid = int(params[0])
            cnt = 0
            for re_row in self.round_entries.values():
                if re_row["round_id"] == rid and re_row["role"] == "challenger":
                    s = self.submissions.get(re_row["submission_id"])
                    if s and s["state"] == "in_round":
                        s["state"] = "queued"
                        cnt += 1
            return _FakeCur([], rowcount=cnt)
        if q.startswith("SELECT infra_failures FROM submissions WHERE id = %s"):
            s = self.submissions.get(int(params[0]))
            return _FakeCur([{"infra_failures": s["infra_failures"]}] if s else [])
        if q.startswith("UPDATE submissions SET state = 'queued', infra_failures = %s"):
            s = self.submissions.get(int(params[3]))
            if s and s["state"] == "in_round":
                s["state"] = "queued"
                s["infra_failures"] = params[0]
                s["next_attempt_at"] = params[1]
                s["reason_code"] = params[2]
                return _FakeCur([], rowcount=1)
            return _FakeCur([], rowcount=0)
        if q.startswith("UPDATE submissions SET state = 'infra_failed', infra_failures = %s"):
            s = self.submissions.get(int(params[2]))
            if s and s["state"] == "in_round":
                s["state"] = "infra_failed"
                s["infra_failures"] = params[0]
                s["reason_code"] = params[1]
                return _FakeCur([], rowcount=1)
            return _FakeCur([], rowcount=0)
        if q.startswith("INSERT INTO submission_events"):
            detail = params[1].obj if hasattr(params[1], "obj") else (params[2].obj if len(params) > 2 and hasattr(params[2], "obj") else params[-1])
            state = "seeded_leader" if "'seeded_leader'" in q else ("in_round" if "'in_round'" in q else ("scored" if "'scored'" in q else ("round_void_requeued" if "'round_void_requeued'" in q else ("round_infra_requeued" if "'round_infra_requeued'" in q else "infra_failed"))))
            self.submission_events.append((int(params[0]), state, detail))
            return _FakeCur([])
        if "SELECT id, campaign_id, round_ordinal, draw_id FROM rounds WHERE status = 'running' AND heartbeat_at < %s" in q:
            cutoff = params[0]
            rows = [r for r in self.rounds.values() if r["status"] == "running" and r["heartbeat_at"] < cutoff]
            return _FakeCur(sorted(rows, key=lambda x: x["id"]))
        if q.startswith("UPDATE rounds SET status = 'void', void_reason = 'void_stale_heartbeat'"):
            rid, cutoff = int(params[0]), params[1]
            r = self.rounds.get(rid)
            if r and r["status"] == "running" and r["heartbeat_at"] < cutoff:
                r["status"] = "void"
                r["void_reason"] = "void_stale_heartbeat"
                return _FakeCur([{"draw_id": r["draw_id"]}], rowcount=1)
            return _FakeCur([], rowcount=0)
        if "SELECT id FROM round_data_draws WHERE campaign_id = %s AND round_ordinal = %s" in q:
            rows = [d for d in self.draws.values() if d["campaign_id"] == params[0] and d["round_ordinal"] == params[1]]
            return _FakeCur([{"id": rows[0]["id"]}] if rows else [])
        if "SELECT d.id FROM round_data_draws d WHERE d.volume_state IN ('pending', 'uploaded', 'failed')" in q:
            out = []
            for d in sorted(self.draws.values(), key=lambda x: x["id"]):
                if d["volume_state"] not in ("pending", "uploaded", "failed") or d.get("torn_down_at") is not None:
                    continue
                live = any(
                    r["campaign_id"] == d["campaign_id"]
                    and r["round_ordinal"] == d["round_ordinal"]
                    and r["status"] == "running"
                    for r in self.rounds.values()
                )
                if not live:
                    out.append({"id": d["id"]})
            return _FakeCur(out)
        if q.startswith("UPDATE round_data_draws SET feedback_status = 'unused' WHERE id = %s"):
            d = self.draws.get(int(params[0]))
            if d and d.get("feedback_status") is None and d.get("feedback_sent_at") is None:
                if "volume_state IN ('pending', 'uploaded')" in q:
                    has_items = any(it["draw_id"] == d["id"] for it in self.items)
                    has_invalid = bool(d.get("feedback_invalid_json"))
                    if d.get("volume_state") not in ("pending", "uploaded") and not has_items and not has_invalid:
                        return _FakeCur([], rowcount=0)
                elif "volume_state <> 'deleted'" in q:
                    has_items = any(it["draw_id"] == d["id"] for it in self.items)
                    has_invalid = bool(d.get("feedback_invalid_json"))
                    if d.get("volume_state") == "deleted" and not has_items and not has_invalid:
                        return _FakeCur([], rowcount=0)
                d["feedback_status"] = "unused"
                return _FakeCur([], rowcount=1)
            return _FakeCur([], rowcount=0)
        if q.startswith("UPDATE round_data_draws SET feedback_status = %s, feedback_invalid_json = %s"):
            d = self.draws.get(int(params[2]))
            if d and d.get("feedback_sent_at") is None:
                d["feedback_status"] = params[0]
                d["feedback_invalid_json"] = params[1].obj if hasattr(params[1], "obj") else params[1]
                return _FakeCur([], rowcount=1)
            return _FakeCur([], rowcount=0)
        if "SELECT feedback_status, feedback_invalid_json, volume_state FROM round_data_draws WHERE id = %s" in q:
            d = self.draws.get(int(params[0]))
            if d and d.get("feedback_status") is not None and d.get("feedback_sent_at") is None:
                return _FakeCur([d])
            return _FakeCur([])
        if "SELECT id FROM round_data_draws WHERE feedback_status IS NOT NULL AND feedback_sent_at IS NULL" in q:
            rows = [
                {"id": d["id"]}
                for d in sorted(self.draws.values(), key=lambda x: x["id"])
                if d.get("feedback_status") is not None
                and d.get("feedback_sent_at") is None
                and d.get("volume_state") != "pending"
            ]
            return _FakeCur(rows)
        if q.startswith("UPDATE round_data_draws SET feedback_sent_at = now()"):
            d = self.draws.get(int(params[0]))
            if d and d.get("feedback_sent_at") is None:
                d["feedback_sent_at"] = datetime.now(timezone.utc)
                return _FakeCur([], rowcount=1)
            return _FakeCur([], rowcount=0)
        if q.startswith("SELECT volume_name FROM round_data_draws"):
            d = self.draws.get(int(params[0]))
            return _FakeCur([d] if d else [])
        if q.startswith("UPDATE round_data_draws SET volume_state = 'deleted'"):
            d = self.draws.get(int(params[0]))
            if d:
                d["volume_state"] = "deleted"
                d["torn_down_at"] = datetime.now(timezone.utc)
            return _FakeCur([], rowcount=1)
        if q == "SELECT 1 FROM rounds WHERE id = %s AND status = 'running' FOR SHARE":
            r = self.rounds.get(int(params[0]))
            return _FakeCur([{"?column?": 1}] if (r and r["status"] == "running") else [])
        if q.startswith("UPDATE rounds SET draw_id = %s"):
            if self.fail_attach_once:
                self.fail_attach_once = False
                raise RuntimeError("lost DB connection attaching draw")
            r = self.rounds.get(int(params[3]))
            if r and r["status"] == "running":
                r["draw_id"] = params[0]
                return _FakeCur([], rowcount=1)
            return _FakeCur([], rowcount=0)
        if q.startswith("UPDATE rounds SET heartbeat_at = now() WHERE id = %s AND status = 'running'"):
            r = self.rounds.get(int(params[0]))
            if r and r["status"] == "running":
                return _FakeCur([], rowcount=1)
            return _FakeCur([], rowcount=0)
        if q.startswith("UPDATE rounds SET status = 'void', void_reason = 'void_no_eligible_labels'"):
            r = self.rounds.get(int(params[0]))
            if r and r["status"] == "running":
                r["status"] = "void"
                r["void_reason"] = "void_no_eligible_labels"
                return _FakeCur([], rowcount=1)
            return _FakeCur([], rowcount=0)
        if q.startswith("UPDATE rounds SET status = 'void', void_reason = 'void_data_prep_failed'"):
            draw_id, rid = params[0], int(params[1])
            r = self.rounds.get(rid)
            if r and r["status"] == "running":
                r["status"] = "void"
                r["void_reason"] = "void_data_prep_failed"
                if r.get("draw_id") is None:
                    r["draw_id"] = draw_id
                return _FakeCur([], rowcount=1)
            return _FakeCur([], rowcount=0)
        if q.startswith("UPDATE rounds SET status = %s, void_reason = %s"):
            r = self.rounds.get(int(params[5]))
            if r and r["status"] == "running":
                r["status"] = params[0]
                r["void_reason"] = params[1]
                r["winner_submission_id"] = params[2]
                r["overtaken"] = params[3]
                r["leader_quality"] = params[4]
                return _FakeCur([], rowcount=1)
            return _FakeCur([], rowcount=0)
        if q.startswith("INSERT INTO seen_eval_images"):
            did = params[0]
            added = 0
            for it in self.items:
                if it["draw_id"] == did:
                    h = it["image_sha256"]
                    if h not in self.seen:
                        self.seen.add(h)
                        added += 1
            return _FakeCur([], rowcount=added)
        if "FROM round_data_items WHERE draw_id = %s ORDER BY item_index" in q:
            return _FakeCur([it for it in self.items if it["draw_id"] == params[0]])
        if q.startswith("UPDATE round_data_items SET feedback_status = %s"):
            for it in self.items:
                if it["draw_id"] == params[1]:
                    it["feedback_status"] = params[0]
            return _FakeCur([])
        if q.startswith("INSERT INTO datahive_fetch_log"):
            self.fetch_log.append({"event_type": params[0], "draw_id": params[2]})
            return _FakeCur([])
        if "FROM round_entries re JOIN submissions s ON s.id = re.submission_id WHERE re.round_id = %s" in q:
            rows = []
            for re_row in sorted(self.round_entries.values(), key=lambda x: (0 if x["role"] == "leader" else 1, x["id"])):
                if re_row["round_id"] == params[0]:
                    s = self.submissions[re_row["submission_id"]]
                    rows.append({
                        **re_row,
                        "hotkey": s["hotkey"],
                        "commit_block": s["commit_block"],
                        "image_id": s["image_id"],
                        "gpu": s["gpu"],
                        "cpus": s.get("cpus"),
                        "memory_mib": s.get("memory_mib"),
                        "qualification": s.get("qualification"),
                    })
            return _FakeCur(rows)
        if q.startswith("UPDATE round_entries SET status = 'running'"):
            self.round_entries[int(params[0])]["status"] = "running"
            return _FakeCur([], rowcount=1)
        if q.startswith("UPDATE round_entries SET status = 'infra_failed'"):
            re_row = self.round_entries[int(params[-1])]
            re_row["status"] = "infra_failed"
            re_row["reason_code"] = params[0]
            re_row["cpus_requested"] = params[2]
            re_row["memory_mib_requested"] = params[3]
            re_row["pricing_version"] = params[4]
            return _FakeCur([], rowcount=1)
        if q.startswith("UPDATE round_entries SET status = 'failed'"):
            re_row = self.round_entries[int(params[-1])]
            re_row["status"] = "failed"
            re_row["reason_code"] = params[0]
            re_row["cpus_requested"] = params[2]
            re_row["memory_mib_requested"] = params[3]
            re_row["pricing_version"] = params[4]
            return _FakeCur([], rowcount=1)
        if q.startswith("UPDATE round_entries SET status = %s, reason_code = %s"):
            re_row = self.round_entries[int(params[-1])]
            re_row["status"] = params[0]
            re_row["reason_code"] = params[1]
            re_row["cpus_requested"] = params[3]
            re_row["memory_mib_requested"] = params[4]
            re_row["pricing_version"] = params[5]
            return _FakeCur([], rowcount=1)
        if q.startswith("UPDATE round_entries SET status = 'scored'"):
            re_row = self.round_entries[int(params[-1])]
            re_row["status"] = "scored"
            re_row["cpus_requested"] = params[1]
            re_row["memory_mib_requested"] = params[2]
            re_row["pricing_version"] = params[3]
            re_row["quality_score"] = params[8]
            return _FakeCur([], rowcount=1)
        if q.startswith("UPDATE round_entries SET quality_score = %s"):
            for re_row in self.round_entries.values():
                if re_row["round_id"] == params[4] and re_row["submission_id"] == params[5]:
                    re_row["final_score"] = params[3]
            return _FakeCur([], rowcount=1)
        if "SELECT reason_code FROM round_entries WHERE round_id = %s AND submission_id = %s" in q:
            for re_row in self.round_entries.values():
                if re_row["round_id"] == params[0] and re_row["submission_id"] == params[1]:
                    return _FakeCur([{"reason_code": re_row.get("reason_code")}])
            return _FakeCur([])
        if "SELECT id FROM rounds WHERE campaign_id = %s AND status = 'running'" in q:
            rows = [r for r in self.rounds.values() if r["campaign_id"] == params[0] and r["status"] == "running"]
            return _FakeCur(rows)
        if "SELECT count(*) AS n FROM rounds" in q:
            cutoff = params[0]
            n = sum(1 for r in self.rounds.values() if r.get("started_at") is not None and r["started_at"] >= cutoff)
            return _FakeCur([{"n": n}])
        if "FROM submissions WHERE campaign_id = %s AND state = 'queued'" in q:
            rows = [s for s in self.submissions.values() if s["campaign_id"] == params[0] and s["state"] == "queued"]
            return _FakeCur(sorted(rows, key=lambda s: (s["commit_block"], s["id"]))[: int(params[4])])
        if "SELECT COALESCE(MAX(round_ordinal), 0) + 1 AS next_ord" in q:
            mx = max((r["round_ordinal"] for r in self.rounds.values() if r["campaign_id"] == params[0]), default=0)
            return _FakeCur([{"next_ord": mx + 1}])
        if q.startswith("INSERT INTO rounds"):
            rid = len(self.rounds) + 1
            self.rounds[rid] = {
                "id": rid, "campaign_id": params[0], "round_ordinal": params[1], "draw_id": None,
                "status": "running", "started_at": params[5], "heartbeat_at": params[6],
            }
            return _FakeCur([{"id": rid}])
        if q.startswith("INSERT INTO round_entries"):
            eid = len(self.round_entries) + 1
            self.round_entries[eid] = {
                "id": eid,
                "round_id": params[0],
                "submission_id": params[1],
                "role": "leader" if "'leader'" in q else "challenger",
                "status": "pending",
                "gpu_requested": params[2],
                "cpus_requested": params[3] if len(params) > 3 else None,
                "memory_mib_requested": params[4] if len(params) > 4 else None,
                "reason_code": None,
            }
            return _FakeCur([{"id": eid}])
        raise AssertionError(f"Unhandled SQL in _FakeRoundDB: {q}")


# ── 3. Stale-round reaper & seeding locks ────────────────────────────────────

def test_reap_stale_rounds_transactional_rowcount_and_unlinked_draw() -> None:
    db = _FakeRoundDB()
    now = db.t0 + timedelta(hours=2)
    db.submissions[10] = {"id": 10, "campaign_id": "cxr-01", "hotkey": "5HK10", "state": "in_round", "infra_failures": 0}
    db.rounds[1] = {"id": 1, "campaign_id": "cxr-01", "round_ordinal": 1, "draw_id": None, "status": "running", "heartbeat_at": db.t0}
    db.round_entries[1] = {"id": 1, "round_id": 1, "submission_id": 10, "role": "challenger", "status": "running"}
    db.draws[99] = {"id": 99, "campaign_id": "cxr-01", "round_ordinal": 1, "volume_name": "v-99", "volume_state": "uploaded",
                    "feedback_status": None, "feedback_sent_at": None}

    # 1. If challenger requeue fails inside the transaction, the round void rolls back!
    db.fail_requeue_once = True
    torn: list[int] = []
    with pytest.raises(RuntimeError, match="injected requeue failure"):
        reap_stale_rounds(db, now=now, teardown_draw_fn=lambda _c, did: torn.append(did))
    assert db.rounds[1]["status"] == "running"
    assert db.submissions[10]["state"] == "in_round"
    assert torn == []

    # 2. Succeeds atomically, discovers unlinked draw 99 via (campaign_id, round_ordinal), sets feedback_status='unused', tears down.
    voided = reap_stale_rounds(db, now=now, teardown_draw_fn=lambda _c, did: torn.append(did))
    assert voided == [1]
    assert db.rounds[1]["status"] == "void"
    assert db.submissions[10]["state"] == "queued"
    assert db.draws[99]["feedback_status"] == "unused"
    assert torn == [99]

    # 3. Overlapping second reaper that sees a round already voided does NOT touch challengers or call teardown!
    db.submissions[10]["state"] = "in_round"  # now claimed by a replacement live round!
    db.rounds[2] = {"id": 2, "campaign_id": "cxr-01", "round_ordinal": 2, "draw_id": None, "status": "running", "heartbeat_at": now}

    class _AlreadyVoidedDB(_FakeRoundDB):
        def execute(self, query: str, params: tuple[Any, ...] = ()) -> _FakeCur:
            q = " ".join(query.split())
            if "SELECT id, campaign_id, round_ordinal, draw_id FROM rounds" in q:
                # Simulate stale read before reaper #1 committed.
                return _FakeCur([{"id": 1, "campaign_id": "cxr-01", "round_ordinal": 1, "draw_id": 99}])
            return super().execute(query, params)

    db2 = _AlreadyVoidedDB()
    db2.rounds = db.rounds
    db2.submissions = db.submissions
    db2.round_entries = db.round_entries
    db2.draws = {99: {**db.draws[99], "volume_state": "deleted"}}
    torn2: list[int] = []
    assert reap_stale_rounds(db2, now=now, teardown_draw_fn=lambda _c, did: torn2.append(did)) == []
    assert db2.submissions[10]["state"] == "in_round"  # Untouched!
    assert torn2 == []


def test_seed_campaign_leader_locks_and_trigger_guards_queued() -> None:
    db = _FakeRoundDB()
    db.submissions[1] = {
        "id": 1, "campaign_id": "cxr-01", "hotkey": "5HK1", "state": "in_round",
        "gpu": "T4", "commit_block": 100, "updated_at": db.t0, "created_at": db.t0,
    }
    # Cannot seed a submission already claimed by a round.
    with pytest.raises(ValueError, match="queued"):
        seed_campaign_leader(db, campaign_id="cxr-01", submission_id=1, hotkey="5HK1", won_at_block=101)
    assert db.leader_history == []

    # Valid queued submission transitions cleanly to scored and seats leader.
    db.submissions[1]["state"] = "queued"
    row = seed_campaign_leader(db, campaign_id="cxr-01", submission_id=1, hotkey="5HK1", won_at_block=101)
    assert row["event"] == "seeded"
    assert db.submissions[1]["state"] == "scored"

    # trigger_round refuses if a selected submission leaves 'queued' before its UPDATE.
    db.submissions[2] = {
        "id": 2, "campaign_id": "cxr-01", "hotkey": "5HK2", "state": "queued",
        "gpu": "T4", "commit_block": 102, "updated_at": db.t0, "created_at": db.t0,
    }

    class _RaceTriggerDB(_FakeRoundDB):
        def execute(self, query: str, params: tuple[Any, ...] = ()) -> _FakeCur:
            q = " ".join(query.split())
            if q.startswith("INSERT INTO round_entries"):
                # Simulate concurrent seed-leader scoring submission 2 right before claim UPDATE.
                self.submissions[2]["state"] = "scored"
            return super().execute(query, params)

    r_db = _RaceTriggerDB()
    r_db.submissions = copy.deepcopy(db.submissions)
    with pytest.raises(RuntimeError, match="no longer in 'queued'"):
        trigger_round(
            r_db, "cxr-01", max_rounds_per_24h=10, seed_block=200, seed_block_hash="0x" + "a" * 64,
            now=db.t0 + timedelta(hours=1),
        )


# ── 4. execute_round cleanup scope, fencing, infra reason, & durable feedback ─

def _setup_round_db_and_prep(tmp_path: Path):
    db = _FakeRoundDB()
    backend = LocalDirVolumeBackend(tmp_path / "vols")
    vol_name = "vol-r1"
    f1 = tmp_path / "a.npy"
    f1.write_bytes(b"npy")
    backend.upload_files(vol_name, {"00000000000000000000000000000001.npy": f1})

    db.submissions[10] = {
        "id": 10, "campaign_id": "cxr-01", "hotkey": "5HK10", "state": "in_round",
        "gpu": "T4", "commit_block": 100, "image_id": "im-10", "infra_failures": 0, "reason_code": None,
    }
    db.rounds[1] = {
        "id": 1, "campaign_id": "cxr-01", "round_ordinal": 1, "draw_id": None,
        "status": "running", "heartbeat_at": db.t0,
    }
    db.round_entries[1] = {
        "id": 1, "round_id": 1, "submission_id": 10, "role": "challenger",
        "status": "pending", "gpu_requested": "T4", "reason_code": None,
    }
    db.draws[50] = {
        "id": 50, "campaign_id": "cxr-01", "round_ordinal": 1, "volume_name": vol_name,
        "volume_state": "uploaded", "feedback_status": None, "feedback_invalid_json": [], "feedback_sent_at": None,
    }
    db.items = [
        {"draw_id": 50, "item_index": 0, "filename": "f0.png", "opaque_item_id": "0" * 64,
         "volume_token": "00000000000000000000000000000001", "image_sha256": "a" * 64,
         "width": 32, "height": 32, "labels_json": {"tuberculosis": 1}},
        {"draw_id": 50, "item_index": 1, "filename": "f1.png", "opaque_item_id": "1" * 64,
         "volume_token": "00000000000000000000000000000002", "image_sha256": "b" * 64,
         "width": 32, "height": 32, "labels_json": {"tuberculosis": 0}},
    ]
    created = CreatedRound(
        round_id=1, campaign_id="cxr-01", round_ordinal=1,
        seed_block=500, seed_block_hash="0x" + "1" * 64,
        leader_submission_id=None, challenger_submission_ids=(10,),
    )
    prepared = PreparedRoundData(
        draw_id=50, campaign_id="cxr-01", round_ordinal=1, draw_seed="2" * 64,
        listing_sha256="sha256:" + "3" * 64, volume_name=vol_name,
        volume_files=("00000000000000000000000000000001.npy",), item_count=2,
        invalid_files=({"filename": "bad.png", "status": "invalid", "reason": "corrupt"},),
        eligible_labels=("tuberculosis",), skipped_labels=(), scratch_dir=tmp_path / "scratch",
    )
    return db, backend, created, prepared


def test_execute_round_cleans_volume_when_attach_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db, backend, created, prepared = _setup_round_db_and_prep(tmp_path)
    monkeypatch.setattr("data.round_volume.prepare_and_upload_round_volume", lambda *a, **k: prepared)
    db.fail_attach_once = True

    with pytest.raises(RuntimeError, match="lost DB connection attaching draw"):
        execute_round(
            db, created, client=object(), scratch_root=tmp_path,  # type: ignore[arg-type]
            hmac_secret="h", shuffle_secret="s", volume_backend=backend,
        )
    # Cleanup scope ran immediately after preparation returned -> volume deleted!
    assert not backend.volume_exists(prepared.volume_name)
    assert db.draws[50]["volume_state"] == "deleted"


def test_execute_round_fences_stale_settlement_when_round_already_voided(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db, backend, created, prepared = _setup_round_db_and_prep(tmp_path)
    monkeypatch.setattr("data.round_volume.prepare_and_upload_round_volume", lambda *a, **k: prepared)

    def _eval_and_race_void(**_kw) -> SandboxEvalOutcome:
        # Simulate a stale-round reaper voiding the round and requeuing challenger 10 mid-sandbox!
        db.rounds[1]["status"] = "void"
        db.submissions[10]["state"] = "queued"
        return SandboxEvalOutcome(
            status="scored", reason_code=None, gpu_requested="T4", gpu_observed="T4",
            host_load_s=1.0, host_eval_s=1.0, sandbox_wall_s=2.0, cost_usd=0.001,
            predictions={
                "00000000000000000000000000000001": {"tuberculosis": 0.9},
                "00000000000000000000000000000002": {"tuberculosis": 0.1},
            },
            failed_items=0,
        )

    with pytest.raises(RoundFencedError):
        execute_round(
            db, created, client=object(), scratch_root=tmp_path,  # type: ignore[arg-type]
            hmac_secret="h", shuffle_secret="s", volume_backend=backend, eval_entry_fn=_eval_and_race_void,
        )
    # Stale runner did NOT overwrite recovered submission or insert a stale leader!
    assert db.rounds[1]["status"] == "void"
    assert db.submissions[10]["state"] == "queued"
    assert db.leader_history == []
    # Unused feedback was persisted for retry and volume was torn down.
    assert db.draws[50]["feedback_status"] == "unused"
    assert db.seen == set()
    assert not backend.volume_exists(prepared.volume_name)


def test_execute_round_preserves_challenger_infra_reason_on_void_no_challengers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db, backend, created, prepared = _setup_round_db_and_prep(tmp_path)
    monkeypatch.setattr("data.round_volume.prepare_and_upload_round_volume", lambda *a, **k: prepared)

    class _OkClient:
        def post_feedback(self, payload):
            return {"accepted": len(payload)}

    def _eval_start_failed(**_kw) -> SandboxEvalOutcome:
        return SandboxEvalOutcome(
            status="infra_failed", reason_code=R.SANDBOX_START_FAILED, gpu_requested="T4", gpu_observed="T4",
            host_load_s=0.0, host_eval_s=0.0, sandbox_wall_s=0.0, cost_usd=0.0, predictions={}, failed_items=0,
        )

    res = execute_round(
        db, created, client=_OkClient(), scratch_root=tmp_path,  # type: ignore[arg-type]
        hmac_secret="h", shuffle_secret="s", volume_backend=backend, eval_entry_fn=_eval_start_failed,
    )
    assert res.status == "void" and res.void_reason == "void_no_challengers"
    assert db.seen == set()
    assert db.submissions[10]["reason_code"] == R.SANDBOX_START_FAILED
    assert db.submission_events[-1][2]["reason_code"] == R.SANDBOX_START_FAILED


def test_execute_round_persists_feedback_and_retries_after_transient_post_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db, backend, created, prepared = _setup_round_db_and_prep(tmp_path)
    monkeypatch.setattr("data.round_volume.prepare_and_upload_round_volume", lambda *a, **k: prepared)

    posted: list[list[dict[str, Any]]] = []

    class _FlakyClient:
        fail_first = True

        def post_feedback(self, payload):
            if self.fail_first:
                self.fail_first = False
                raise ConnectionError("DataHive timeout")
            posted.append(list(payload))
            return {"accepted": len(payload)}

    client = _FlakyClient()

    def _eval_ok(**_kw) -> SandboxEvalOutcome:
        return SandboxEvalOutcome(
            status="scored", reason_code=None, gpu_requested="T4", gpu_observed="T4",
            host_load_s=1.0, host_eval_s=1.0, sandbox_wall_s=2.0, cost_usd=0.001,
            predictions={
                "00000000000000000000000000000001": {"tuberculosis": 0.9},
                "00000000000000000000000000000002": {"tuberculosis": 0.1},
            },
            failed_items=0,
        )

    # Transient POST error must NOT lose settlement or feedback report!
    res = execute_round(
        db, created, client=client, scratch_root=tmp_path,  # type: ignore[arg-type]
        hmac_secret="h", shuffle_secret="s", volume_backend=backend, eval_entry_fn=_eval_ok,
    )
    assert res.status == "completed"
    assert res.winner_submission_id == 10
    assert res.feedback_status == "used"
    assert res.feedback_accepted == 0
    assert db.seen == {"a" * 64, "b" * 64}
    assert db.draws[50]["feedback_status"] == "used"
    assert db.draws[50]["feedback_sent_at"] is None
    assert len(db.draws[50]["feedback_invalid_json"]) == 1

    # Retry sweep delivers the persisted report (including invalid_files) and marks feedback_sent_at!
    delivered = retry_pending_feedback(db, client)  # type: ignore[arg-type]
    assert delivered == 1
    assert db.draws[50]["feedback_sent_at"] is not None
    assert len(posted) == 1
    assert {p["filename"]: p["status"] for p in posted[0]} == {
        "f0.png": "used",
        "f1.png": "used",
        "bad.png": "invalid",
    }
    # Second sweep is a no-op.
    assert retry_pending_feedback(db, client) == 0  # type: ignore[arg-type]


def test_seed_campaign_leader_rejected_while_round_running() -> None:
    db = _FakeRoundDB()
    db.submissions[10] = {"id": 10, "campaign_id": "cxr-01", "hotkey": "5HK10", "state": "queued", "infra_failures": 0}
    db.rounds[1] = {"id": 1, "campaign_id": "cxr-01", "round_ordinal": 1, "draw_id": None, "status": "running", "heartbeat_at": db.t0}

    with pytest.raises(ValueError, match="while round 1 is running"):
        seed_campaign_leader(db, campaign_id="cxr-01", submission_id=10, hotkey="5HK10", won_at_block=100)
    assert db.submissions[10]["state"] == "queued"
    assert db.leader_history == []


def test_reap_stale_rounds_cleans_abandoned_pending_and_failed_draws() -> None:
    db = _FakeRoundDB()
    db.rounds[1] = {"id": 1, "campaign_id": "cxr-01", "round_ordinal": 1, "draw_id": 11, "status": "void", "heartbeat_at": db.t0}
    db.rounds[2] = {"id": 2, "campaign_id": "cxr-01", "round_ordinal": 2, "draw_id": 12, "status": "void", "heartbeat_at": db.t0}
    db.draws[11] = {"id": 11, "campaign_id": "cxr-01", "round_ordinal": 1, "volume_name": "v-11", "volume_state": "pending", "torn_down_at": None}
    db.draws[12] = {"id": 12, "campaign_id": "cxr-01", "round_ordinal": 2, "volume_name": "v-12", "volume_state": "failed", "torn_down_at": None}

    torn: list[int] = []
    reap_stale_rounds(db, now=db.t0 + timedelta(hours=2), teardown_draw_fn=lambda _c, did: torn.append(did))
    assert torn == [11, 12]


def test_retry_pending_feedback_skips_pending_draw_and_unacknowledged_empty() -> None:
    db = _FakeRoundDB()
    # Draw still downloading (volume_state='pending') -> must NOT be marked sent!
    db.draws[70] = {
        "id": 70, "campaign_id": "cxr-01", "round_ordinal": 1, "volume_name": "v-70",
        "volume_state": "pending", "feedback_status": "unused", "feedback_invalid_json": [], "feedback_sent_at": None,
    }
    # Finalized draw whose remote POST returns accepted=0 -> must NOT be marked sent!
    db.draws[71] = {
        "id": 71, "campaign_id": "cxr-01", "round_ordinal": 2, "volume_name": "v-71",
        "volume_state": "failed", "feedback_status": "unused",
        "feedback_invalid_json": [{"filename": "bad.png", "status": "invalid", "reason": "corrupt"}],
        "feedback_sent_at": None,
    }

    class _ZeroClient:
        calls = 0

        def post_feedback(self, _payload):
            self.calls += 1
            return {"accepted": 0}

    cli = _ZeroClient()
    assert retry_pending_feedback(db, cli) == 0  # type: ignore[arg-type]
    assert cli.calls == 1  # only draw 71 was attempted; draw 70 was skipped
    assert db.draws[70]["feedback_sent_at"] is None
    assert db.draws[71]["feedback_sent_at"] is None


def test_execute_round_fences_entry_write_when_voided_mid_sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db, backend, created, prepared = _setup_round_db_and_prep(tmp_path)
    monkeypatch.setattr("data.round_volume.prepare_and_upload_round_volume", lambda *a, **k: prepared)

    def _eval_and_void_mid_run(**_kw) -> SandboxEvalOutcome:
        # Simulate stale-round reaper voiding the round while the sandbox was running.
        db.rounds[created.round_id]["status"] = "void"
        return SandboxEvalOutcome(
            status="scored", reason_code=None, gpu_requested="T4", gpu_observed="T4",
            host_load_s=1.0, host_eval_s=1.0, sandbox_wall_s=2.0, cost_usd=0.001,
            predictions={
                "00000000000000000000000000000001": {"tuberculosis": 0.9},
                "00000000000000000000000000000002": {"tuberculosis": 0.1},
            },
            failed_items=0,
        )

    with pytest.raises(RoundFencedError, match="after entry evaluation"):
        execute_round(
            db, created, client=object(), scratch_root=tmp_path,  # type: ignore[arg-type]
            hmac_secret="h", shuffle_secret="s", volume_backend=backend, eval_entry_fn=_eval_and_void_mid_run,
        )
    # The voided round's entry MUST NOT have been overwritten with status='scored'!
    assert db.round_entries[1]["status"] == "running"


def test_modal_runner_rejects_nonzero_or_none_exit_code_after_completed(monkeypatch: pytest.MonkeyPatch) -> None:
    def _stdout(tok: str):
        yield f"{tok} {STARTED_MARKER}\n"
        yield f"{tok} {LOADED_MARKER}\n"
        payload = json.dumps({
            "status": "completed",
            "observed_gpu": "T4",
            "predictions": {"tok1": {"tuberculosis": 0.9}},
            "failed_items": 0,
        })
        yield f"{tok} {RESULT_PREFIX}{payload}\n"

    for rc, expected_reason in ((1, R.EVAL_CRASH), (None, R.SANDBOX_FAILED)):
        fac = _FakeModalFactory(_stdout)
        mod = fac.build_module()
        orig_create = mod.Sandbox.create

        def _create_with_rc(*cmd, _orig=orig_create, _rc=rc, **kw):
            sb = _orig(*cmd, **kw)
            sb.returncode = _rc if "serve" in cmd else 0
            return sb

        mod.Sandbox.create = staticmethod(_create_with_rc)  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "modal", mod)
        outcome = run_round_entry(
            image_id="im-test",
            volume_name="vol-test",
            gpu="T4",
            cpus=4,
            manifest=TEST_MANIFEST,
            total_megapixels=4.0,
            order_seed="seed",
            gpu_wait_s=5.0,
        )
        assert outcome.status == "failed"
        assert outcome.reason_code == expected_reason


def test_execute_round_scores_speed_by_total_sandbox_wall_not_host_eval_s(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Red-team #2: shifting work between load_model and eval cannot game speed scoring."""
    db, backend, created, prepared = _setup_round_db_and_prep(tmp_path)
    # Add a second challenger with identical total sandbox_wall_s (10s) and cost, but a spoofed tiny host_eval_s (0.01s).
    db.submissions[20] = {
        "id": 20, "campaign_id": "cxr-01", "hotkey": "5HK20", "state": "in_round",
        "gpu": "T4", "commit_block": 101, "image_id": "im-20", "infra_failures": 0, "reason_code": None,
    }
    db.round_entries[2] = {
        "id": 2, "round_id": created.round_id, "submission_id": 20, "role": "challenger",
        "status": "pending", "gpu_requested": "T4", "reason_code": None,
    }
    created = CreatedRound(
        round_id=created.round_id, campaign_id=created.campaign_id, round_ordinal=created.round_ordinal,
        seed_block=created.seed_block, seed_block_hash=created.seed_block_hash,
        leader_submission_id=None, challenger_submission_ids=(10, 20),
    )
    monkeypatch.setattr("data.round_volume.prepare_and_upload_round_volume", lambda *a, **k: prepared)

    preds = {
        "00000000000000000000000000000001": {"tuberculosis": 0.9},
        "00000000000000000000000000000002": {"tuberculosis": 0.1},
    }

    def _eval(**kw) -> SandboxEvalOutcome:
        if kw["image_id"] == "im-10":
            return SandboxEvalOutcome(
                status="scored", reason_code=None, gpu_requested="T4", gpu_observed="T4",
                host_load_s=1.0, host_eval_s=9.0, sandbox_wall_s=10.0, cost_usd=0.01,
                predictions=preds, failed_items=0,
            )
        return SandboxEvalOutcome(
            status="scored", reason_code=None, gpu_requested="T4", gpu_observed="T4",
            host_load_s=9.99, host_eval_s=0.01, sandbox_wall_s=10.0, cost_usd=0.01,
            predictions=preds, failed_items=0,
        )

    settlement = execute_round(
        db, created, client=object(), scratch_root=tmp_path,  # type: ignore[arg-type]
        hmac_secret="h", shuffle_secret="s", volume_backend=backend, eval_entry_fn=_eval,
    )
    assert settlement.scored_entries[10].speed == pytest.approx(1.0)
    assert settlement.scored_entries[20].speed == pytest.approx(1.0)
    assert settlement.scored_entries[10].final_score == pytest.approx(settlement.scored_entries[20].final_score)


def test_trigger_round_min_trigger_max_cap_36h_wait_and_daily_cap() -> None:
    """Default round policy: MAX_ROUNDS_PER_24H=1, launch at 10 queued or 36h wait, cap at 15 FIFO."""
    import config
    from campaign.models import ROUND_DEFAULTS

    assert config.Settings.from_env({}).max_rounds_per_24h == 1
    assert ROUND_DEFAULTS["round_size"] == 10
    assert ROUND_DEFAULTS["round_max_size"] == 15
    assert ROUND_DEFAULTS["round_max_wait_s"] == 129_600

    def _make_db(n_queued: int, *, round_cfg: dict[str, Any] | None = None) -> _FakeRoundDB:
        db = _FakeRoundDB()
        db.campaigns["cxr-01"]["manifest"]["rounds"] = dict(
            round_cfg
            if round_cfg is not None
            else {
                "round_size": 10,
                "round_max_size": 15,
                "round_max_wait_s": 129_600,
                "round_sample_size": 4,
                "min_positives_per_label": 1,
                "min_negatives_per_label": 1,
            }
        )
        for i in range(1, n_queued + 1):
            db.submissions[i] = {
                "id": i, "campaign_id": "cxr-01", "hotkey": f"5HK{i}", "state": "queued",
                "gpu": "T4", "commit_block": 100 + i, "updated_at": db.t0 + timedelta(minutes=i),
                "created_at": db.t0 + timedelta(minutes=i),
            }
        return db

    # 1. 9 queued (< 10) and earliest waited 35h59m (< 36h) -> waits.
    db = _make_db(9)
    t_before_36h = db.t0 + timedelta(minutes=1) + timedelta(hours=35, minutes=59)
    assert trigger_round(db, "cxr-01", max_rounds_per_24h=1, seed_block=200, seed_block_hash="0x" + "a" * 64, now=t_before_36h) is None

    # 2. Once earliest has waited 36h -> launches with all 9 queued challengers.
    t_at_36h = db.t0 + timedelta(minutes=1) + timedelta(hours=36)
    r_wait = trigger_round(db, "cxr-01", max_rounds_per_24h=1, seed_block=201, seed_block_hash="0x" + "b" * 64, now=t_at_36h)
    assert r_wait is not None
    assert r_wait.challenger_submission_ids == tuple(range(1, 10))

    # 3. Exactly 10 queued launches immediately even with <1m wait.
    db10 = _make_db(10)
    r10 = trigger_round(db10, "cxr-01", max_rounds_per_24h=1, seed_block=202, seed_block_hash="0x" + "c" * 64, now=db10.t0 + timedelta(minutes=11))
    assert r10 is not None
    assert r10.challenger_submission_ids == tuple(range(1, 11))

    # 4. 12 queued (between trigger=10 and max=15) pulls all 12 into one round.
    db12 = _make_db(12)
    r12 = trigger_round(db12, "cxr-01", max_rounds_per_24h=1, seed_block=203, seed_block_hash="0x" + "d" * 64, now=db12.t0 + timedelta(minutes=13))
    assert r12 is not None
    assert r12.challenger_submission_ids == tuple(range(1, 13))

    # 5. 17 queued pulls earliest 15 FIFO, leaves 16 & 17 queued, and blocks a 2nd round for 24h.
    db17 = _make_db(17)
    t_start = db17.t0 + timedelta(minutes=20)
    r15 = trigger_round(db17, "cxr-01", max_rounds_per_24h=1, seed_block=204, seed_block_hash="0x" + "e" * 64, now=t_start)
    assert r15 is not None
    assert r15.challenger_submission_ids == tuple(range(1, 16))
    assert db17.submissions[16]["state"] == "queued"
    assert db17.submissions[17]["state"] == "queued"

    # Mark round 1 completed; 23h later MAX_ROUNDS_PER_24H=1 still blocks a 2nd round.
    db17.rounds[r15.round_id]["status"] = "completed"
    assert trigger_round(db17, "cxr-01", max_rounds_per_24h=1, seed_block=205, seed_block_hash="0x" + "f" * 64, now=t_start + timedelta(hours=23)) is None

    # After 24h, the 24h cap has cleared, but only 2 challengers remain and submission 16 has only waited ~24h (< 36h).
    assert trigger_round(db17, "cxr-01", max_rounds_per_24h=1, seed_block=206, seed_block_hash="0x" + "1" * 64, now=t_start + timedelta(hours=24, seconds=1)) is None

    # Once submission 16 reaches 36h of queue wait, the remaining 2 challengers trigger the next round.
    t_sub16_36h = db17.submissions[16]["updated_at"] + timedelta(hours=36)
    r_next = trigger_round(db17, "cxr-01", max_rounds_per_24h=1, seed_block=207, seed_block_hash="0x" + "2" * 64, now=t_sub16_36h)
    assert r_next is not None
    assert r_next.challenger_submission_ids == (16, 17)

    # 6. Legacy manifest without round_max_size falls back safely to round_size.
    db_legacy = _make_db(6, round_cfg={
        "round_size": 3, "round_max_wait_s": 300,
        "round_sample_size": 4, "min_positives_per_label": 1, "min_negatives_per_label": 1,
    })
    r_leg = trigger_round(db_legacy, "cxr-01", max_rounds_per_24h=1, seed_block=208, seed_block_hash="0x" + "3" * 64, now=db_legacy.t0 + timedelta(minutes=10))
    assert r_leg is not None
    assert r_leg.challenger_submission_ids == (1, 2, 3)


def test_descriptor_for_submission_respects_cpus_and_bounds_invalid_values() -> None:
    from round.runner import _descriptor_for_submission

    m = copy.deepcopy(TEST_MANIFEST)
    m["hardware"] = {"allowed_gpus": ["L40S", "H100"], "max_cpus": 8, "max_memory_mib": 32768}
    m["harness"] = {"prediction_decimals": 3}

    assert _descriptor_for_submission({"gpu": "H100", "cpus": 2, "memory_mib": 8192, "qualification": {"cpus": 1, "memory_mib": 4096}}, m) == ("H100", 2, 8192)
    assert _descriptor_for_submission({"gpu": "H100", "qualification": {"cpus": 1, "memory_mib": 2048}}, m) == ("H100", 1, 2048)
    assert _descriptor_for_submission({"gpu": "L40S", "qualification": {"cpus": 8, "memory_mib": 32768}}, m) == ("L40S", 8, 32768)
    assert _descriptor_for_submission({"gpu": None, "qualification": {"cpus": 64, "memory_mib": 131072}}, m) == (None, 8, 32768)
    assert _descriptor_for_submission({"gpu": "L40S", "qualification": {"cpus": True, "memory_mib": True}}, m) == ("L40S", 4, 32768)
    assert _descriptor_for_submission({"gpu": "L40S", "qualification": {"cpus": 0, "memory_mib": 64}}, m) == ("L40S", 4, 32768)

    m_cpu = copy.deepcopy(m)
    m_cpu["hardware"]["allowed_gpus"] = None
    assert _descriptor_for_submission({"gpu": None, "cpus": 2, "memory_mib": 2048, "qualification": {}}, m_cpu) == (None, 2, 2048)


def test_trigger_round_preserves_null_gpu_for_cpu_only_submissions() -> None:
    db = _FakeRoundDB()
    db.campaigns["cxr-01"]["manifest"] = copy.deepcopy(TEST_MANIFEST)
    db.campaigns["cxr-01"]["manifest"]["hardware"]["allowed_gpus"] = ["L40S"]
    db.submissions[1] = {
        "id": 1, "campaign_id": "cxr-01", "hotkey": "5HK1", "state": "queued",
        "gpu": None, "cpus": 2, "memory_mib": 2048, "commit_block": 101, "updated_at": db.t0, "created_at": db.t0,
    }
    db.submissions[2] = {
        "id": 2, "campaign_id": "cxr-01", "hotkey": "5HK2", "state": "queued",
        "gpu": "L40S", "cpus": 4, "memory_mib": 8192, "commit_block": 102, "updated_at": db.t0, "created_at": db.t0,
    }
    created = trigger_round(
        db, "cxr-01", max_rounds_per_24h=1, seed_block=300, seed_block_hash="0x" + "a" * 64, now=db.t0 + timedelta(minutes=1)
    )
    assert created is not None
    by_sub = {entry["submission_id"]: entry for entry in db.round_entries.values()}
    assert by_sub[1]["gpu_requested"] is None
    assert by_sub[2]["gpu_requested"] == "L40S"

    # Also works cleanly when the campaign manifest sets hardware.allowed_gpus = None (CPU-only campaign).
    db2 = _FakeRoundDB()
    db2.campaigns["cxr-01"]["manifest"] = copy.deepcopy(TEST_MANIFEST)
    db2.campaigns["cxr-01"]["manifest"]["hardware"]["allowed_gpus"] = None
    db2.submissions[1] = {
        "id": 1, "campaign_id": "cxr-01", "hotkey": "5HK1", "state": "queued",
        "gpu": None, "cpus": 2, "memory_mib": 2048, "commit_block": 101, "updated_at": db2.t0, "created_at": db2.t0,
    }
    db2.submissions[2] = {
        "id": 2, "campaign_id": "cxr-01", "hotkey": "5HK2", "state": "queued",
        "gpu": None, "cpus": 4, "memory_mib": 4096, "commit_block": 102, "updated_at": db2.t0, "created_at": db2.t0,
    }
    created2 = trigger_round(
        db2, "cxr-01", max_rounds_per_24h=1, seed_block=301, seed_block_hash="0x" + "b" * 64, now=db2.t0 + timedelta(minutes=1)
    )
    assert created2 is not None
    assert all(entry["gpu_requested"] is None for entry in db2.round_entries.values())


def test_modal_runner_supports_cpu_only_null_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    preds = {"tok001": {"tuberculosis": 0.75}}

    def _stdout_cpu(tok: str):
        payload = json.dumps({
            "status": "completed",
            "device": "cpu",
            "predictions": preds,
            "failed_items": 0,
        })
        yield f"{tok} {STARTED_MARKER}\n{tok} {LOADED_MARKER}\n{tok} {RESULT_PREFIX}{payload}\n"

    fac = _FakeModalFactory(_stdout_cpu)
    monkeypatch.setitem(sys.modules, "modal", fac.build_module())

    outcome = run_round_entry(
        image_id="im-cpu",
        volume_name="vol-test",
        gpu=None,
        cpus=2,
        memory_mib=2048,
        manifest=TEST_MANIFEST,
        total_megapixels=4.0,
        order_seed="seed",
        expected_item_count=1,
        gpu_wait_s=5.0,
    )
    assert outcome.status == "scored"
    assert outcome.gpu_requested is None
    assert outcome.gpu_observed is None
    assert fac.last_kwargs is not None
    assert fac.last_kwargs["gpu"] is None
    assert fac.last_cmd is not None and list(fac.last_cmd)[-2:] == ["--device", "cpu"]
    assert outcome.cost_usd == compute_cost_usd(None, outcome.sandbox_wall_s, cpus=2, memory_mib=2048)


def test_modal_runner_reassembles_chunk_split_markers_and_large_result(monkeypatch: pytest.MonkeyPatch) -> None:
    preds = {f"tok{i:03d}": {"tuberculosis": round((i % 10) / 10.0, 3)} for i in range(60)}

    def _stdout_chunked(tok: str):
        payload = json.dumps({
            "status": "completed",
            "observed_gpu": "T4",
            "predictions": preds,
            "failed_items": 0,
        })
        full = f"{tok} {STARTED_MARKER}\n{tok} {LOADED_MARKER}\n{tok} {RESULT_PREFIX}{payload}\n"
        # Split across small chunks so STARTED_MARKER, LOADED_MARKER, and the large JSON line all span chunks.
        for i in range(0, len(full), 13):
            yield full[i : i + 13]

    fac = _FakeModalFactory(_stdout_chunked)
    monkeypatch.setitem(sys.modules, "modal", fac.build_module())

    outcome = run_round_entry(
        image_id="im-test",
        volume_name="vol-test",
        gpu="T4",
        cpus=1,
        manifest=TEST_MANIFEST,
        total_megapixels=4.0,
        order_seed="seed",
        expected_item_count=60,
        gpu_wait_s=5.0,
    )
    assert outcome.status == "scored"
    assert outcome.predictions == preds
    assert fac.last_cmd is not None and "--device" not in fac.last_cmd
    assert outcome.memory_mib_requested == int(TEST_MANIFEST["hardware"]["max_memory_mib"])
    assert outcome.cost_usd == compute_cost_usd(
        "T4",
        outcome.sandbox_wall_s,
        cpus=1,
        memory_mib=int(TEST_MANIFEST["hardware"]["max_memory_mib"]),
    )


def test_execute_round_passes_distinct_per_submission_modal_app_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db, backend, created, prepared = _setup_round_db_and_prep(tmp_path)
    monkeypatch.setattr("data.round_volume.prepare_and_upload_round_volume", lambda *a, **k: prepared)

    seen_entries: list[tuple[int | None, str | None]] = []

    class _OkClient:
        def post_feedback(self, payload):
            return {"accepted": len(payload)}

    def _eval_capture(**kw: Any) -> SandboxEvalOutcome:
        seen_entries.append((kw.get("submission_id"), kw.get("app_name")))
        return SandboxEvalOutcome(
            status="scored", reason_code=None, gpu_requested="T4", gpu_observed="T4",
            host_load_s=1.0, host_eval_s=1.0, sandbox_wall_s=2.0, cost_usd=0.001,
            predictions={
                "00000000000000000000000000000001": {"tuberculosis": 0.9},
                "00000000000000000000000000000002": {"tuberculosis": 0.1},
            },
            failed_items=0,
        )

    res = execute_round(
        db, created, client=_OkClient(), scratch_root=tmp_path,  # type: ignore[arg-type]
        hmac_secret="h", shuffle_secret="s", volume_backend=backend, eval_entry_fn=_eval_capture,
    )
    assert res.status == "completed"
    assert seen_entries == [(10, "radiant-cxr-01-s10-eval")]


def test_execute_round_pre_download_void_skips_feedback_and_teardown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db, backend, created, _ = _setup_round_db_and_prep(tmp_path)
    db.draws[50] = {
        "id": 50, "campaign_id": "cxr-01", "round_ordinal": 1, "volume_name": None,
        "volume_state": "deleted", "feedback_status": None, "feedback_invalid_json": [], "feedback_sent_at": None,
    }
    db.items = []
    prepared = PreparedRoundData(
        draw_id=50, campaign_id="cxr-01", round_ordinal=1, draw_seed="d" * 64,
        listing_sha256="sha256:" + "e" * 64, volume_name="", volume_files=(),
        item_count=0, invalid_files=(), eligible_labels=(), skipped_labels=("tuberculosis",),
        scratch_dir=tmp_path / "scratch",
    )
    monkeypatch.setattr("data.round_volume.prepare_and_upload_round_volume", lambda *a, **k: prepared)

    posted: list[Any] = []
    deleted_vols: list[str] = []

    class _NoFeedbackClient:
        def post_feedback(self, payload):
            posted.append(payload)
            return {"accepted": len(payload)}

    class _NoDeleteBackend(LocalDirVolumeBackend):
        def delete_volume(self, volume_name: str) -> None:
            deleted_vols.append(volume_name)
            super().delete_volume(volume_name)

    res = execute_round(
        db, created, client=_NoFeedbackClient(), scratch_root=tmp_path,  # type: ignore[arg-type]
        hmac_secret="h", shuffle_secret="s", volume_backend=_NoDeleteBackend(tmp_path / "vols-empty"),
    )
    assert res.status == "void"
    assert res.void_reason == "void_no_eligible_labels"
    assert res.feedback_accepted == 0
    assert db.submissions[10]["state"] == "queued"
    assert posted == []
    assert deleted_vols == []
    # Must NOT leave feedback_status='unused' stuck in retry_pending_feedback forever!
    assert db.draws[50]["feedback_status"] is None
    assert retry_pending_feedback(db, _NoFeedbackClient()) == 0  # type: ignore[arg-type]
    assert posted == []


def test_execute_round_post_decode_void_delivers_unused_feedback_without_volume_teardown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db, _, created, _ = _setup_round_db_and_prep(tmp_path)
    db.draws[50] = {
        "id": 50, "campaign_id": "cxr-01", "round_ordinal": 1, "volume_name": None,
        "volume_state": "deleted", "feedback_status": None, "feedback_invalid_json": [], "feedback_sent_at": None,
    }
    prepared = PreparedRoundData(
        draw_id=50, campaign_id="cxr-01", round_ordinal=1, draw_seed="d" * 64,
        listing_sha256="sha256:" + "e" * 64, volume_name="", volume_files=(),
        item_count=2, invalid_files=({"filename": "bad.png", "status": "invalid", "reason": "corrupt"},),
        eligible_labels=(), skipped_labels=("tuberculosis",), scratch_dir=tmp_path / "scratch",
    )
    monkeypatch.setattr("data.round_volume.prepare_and_upload_round_volume", lambda *a, **k: prepared)

    posted: list[list[dict[str, Any]]] = []
    deleted_vols: list[str] = []

    class _TrackClient:
        def post_feedback(self, payload):
            posted.append(list(payload))
            return {"accepted": len(payload)}

    class _NoDeleteBackend(LocalDirVolumeBackend):
        def delete_volume(self, volume_name: str) -> None:
            deleted_vols.append(volume_name)
            super().delete_volume(volume_name)

    res = execute_round(
        db, created, client=_TrackClient(), scratch_root=tmp_path,  # type: ignore[arg-type]
        hmac_secret="h", shuffle_secret="s", volume_backend=_NoDeleteBackend(tmp_path / "vols-post"),
    )
    assert res.status == "void"
    assert res.void_reason == "void_no_eligible_labels"
    assert res.feedback_status == "unused"
    assert res.feedback_accepted == 3
    assert db.submissions[10]["state"] == "queued"
    assert db.draws[50]["feedback_status"] == "unused"
    assert db.draws[50]["feedback_sent_at"] is not None
    assert deleted_vols == []
    assert len(posted) == 1
    assert {p["filename"]: p["status"] for p in posted[0]} == {
        "f0.png": "unused",
        "f1.png": "unused",
        "bad.png": "invalid",
    }


def test_reap_stale_rounds_skips_feedback_for_empty_pre_download_void_draw() -> None:
    db = _FakeRoundDB()
    db.rounds[1] = {
        "id": 1, "campaign_id": "cxr-01", "round_ordinal": 1,
        "draw_id": 88, "status": "running", "heartbeat_at": db.t0,
    }
    db.draws[88] = {
        "id": 88, "campaign_id": "cxr-01", "round_ordinal": 1,
        "volume_name": None, "volume_state": "deleted",
        "feedback_status": None, "feedback_invalid_json": [], "feedback_sent_at": None,
        "torn_down_at": db.t0,
    }
    voided = reap_stale_rounds(db, now=db.t0 + timedelta(hours=2), teardown_draw_fn=None)
    assert voided == [1]
    assert db.rounds[1]["status"] == "void"
    assert db.draws[88]["feedback_status"] is None


def test_reap_stale_rounds_skips_feedback_for_empty_failed_draw_avoiding_zombie() -> None:
    db = _FakeRoundDB()
    db.rounds[1] = {
        "id": 1, "campaign_id": "cxr-01", "round_ordinal": 1,
        "draw_id": 89, "status": "running", "heartbeat_at": db.t0,
    }
    # All DataHive downloads rejected with HTTP 429 -> volume_state='failed', 0 items, empty invalid list.
    db.draws[89] = {
        "id": 89, "campaign_id": "cxr-01", "round_ordinal": 1,
        "volume_name": "vol-failed-empty", "volume_state": "failed",
        "feedback_status": None, "feedback_invalid_json": [], "feedback_sent_at": None,
        "torn_down_at": None,
    }
    voided = reap_stale_rounds(db, now=db.t0 + timedelta(hours=2), teardown_draw_fn=None)
    assert voided == [1]
    assert db.rounds[1]["status"] == "void"
    # Must NOT stamp feedback_status='unused' on an empty failed draw (prevents infinite retry loop).
    assert db.draws[89]["feedback_status"] is None

    class _NoCallClient:
        def post_feedback(self, payload):
            raise AssertionError(f"unexpected feedback call: {payload}")

    assert retry_pending_feedback(db, _NoCallClient()) == 0  # type: ignore[arg-type]


def test_execute_round_voids_immediately_when_data_prep_raises_before_draw(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db, backend, created, _ = _setup_round_db_and_prep(tmp_path)
    db.draws.clear()
    db.items.clear()

    def _boom(*_a, **_k):
        raise RuntimeError("DataHive /files HTTP 503")

    monkeypatch.setattr("data.round_volume.prepare_and_upload_round_volume", _boom)

    res = execute_round(
        db, created, client=object(), scratch_root=tmp_path,  # type: ignore[arg-type]
        hmac_secret="h", shuffle_secret="s", volume_backend=backend,
    )
    assert res.status == "void"
    assert res.void_reason == "void_data_prep_failed"
    assert res.draw_id is None
    assert res.feedback_accepted == 0
    assert db.rounds[1]["status"] == "void"
    assert db.rounds[1]["void_reason"] == "void_data_prep_failed"
    assert db.submissions[10]["state"] == "queued"
    assert db.submissions[10]["infra_failures"] == 0
    assert db.submissions[10].get("next_attempt_at") is not None
    assert any(ev[1] == "round_void_requeued" and ev[2]["void_reason"] == "void_data_prep_failed" for ev in db.submission_events)


def test_execute_round_voids_immediately_and_delivers_invalid_feedback_when_data_prep_fails_after_draw(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db, backend, created, _ = _setup_round_db_and_prep(tmp_path)
    db.items.clear()
    db.draws[50] = {
        "id": 50, "campaign_id": "cxr-01", "round_ordinal": 1, "volume_name": "vol-r1",
        "volume_state": "failed", "feedback_status": "unused",
        "feedback_invalid_json": [{"filename": "bad.png", "status": "invalid", "reason": "corrupt"}],
        "feedback_sent_at": None,
    }

    def _all_invalid(*_a, **_k):
        raise RuntimeError("all 1 downloaded images were invalid for draw 50")

    monkeypatch.setattr("data.round_volume.prepare_and_upload_round_volume", _all_invalid)

    posted: list[list[dict[str, Any]]] = []

    class _TrackClient:
        def post_feedback(self, payload):
            posted.append(list(payload))
            return {"accepted": len(payload)}

    res = execute_round(
        db, created, client=_TrackClient(), scratch_root=tmp_path,  # type: ignore[arg-type]
        hmac_secret="h", shuffle_secret="s", volume_backend=backend,
    )
    assert res.status == "void"
    assert res.void_reason == "void_data_prep_failed"
    assert res.draw_id == 50
    assert res.feedback_accepted == 1
    assert db.rounds[1]["status"] == "void"
    assert db.rounds[1]["draw_id"] == 50
    assert db.submissions[10]["state"] == "queued"
    assert db.draws[50]["feedback_sent_at"] is not None
    assert posted == [[{"filename": "bad.png", "status": "invalid", "reason": "corrupt"}]]


def test_execute_round_fences_when_reaped_during_failed_data_prep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db, backend, created, _ = _setup_round_db_and_prep(tmp_path)

    def _reaped_during_prep(*_a, **_k):
        # Simulate concurrent reaper voiding round 1 and another round claiming submission 10.
        db.rounds[1]["status"] = "void"
        db.rounds[1]["void_reason"] = "void_stale_heartbeat"
        db.submissions[10]["state"] = "in_round"
        raise RuntimeError("draw 50 was torn down before volume upload committed")

    monkeypatch.setattr("data.round_volume.prepare_and_upload_round_volume", _reaped_during_prep)

    with pytest.raises(RoundFencedError):
        execute_round(
            db, created, client=object(), scratch_root=tmp_path,  # type: ignore[arg-type]
            hmac_secret="h", shuffle_secret="s", volume_backend=backend,
        )
    # Must NOT overwrite reaper void_reason or hijack submission 10 from its replacement round.
    assert db.rounds[1]["void_reason"] == "void_stale_heartbeat"
    assert db.submissions[10]["state"] == "in_round"


def test_execute_round_void_leader_infra_does_not_blacklist_seen_eval_images(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db, backend, _, prepared = _setup_round_db_and_prep(tmp_path)
    # Add a leader submission (id=1) alongside challenger (id=10).
    db.submissions[1] = {
        "id": 1, "campaign_id": "cxr-01", "hotkey": "5HK01", "state": "scored",
        "gpu": "T4", "commit_block": 50, "image_id": "im-1", "infra_failures": 0, "reason_code": None,
    }
    db.round_entries[2] = {
        "id": 2, "round_id": 1, "submission_id": 1, "role": "leader",
        "status": "pending", "gpu_requested": "T4", "reason_code": None,
    }
    created = CreatedRound(
        round_id=1, campaign_id="cxr-01", round_ordinal=1,
        seed_block=500, seed_block_hash="0x" + "1" * 64,
        leader_submission_id=1, challenger_submission_ids=(10,),
    )
    monkeypatch.setattr("data.round_volume.prepare_and_upload_round_volume", lambda *a, **k: prepared)

    class _OkClient:
        def post_feedback(self, payload):
            return {"accepted": len(payload)}

    def _eval_leader_infra(submission_id: int, **_kw) -> SandboxEvalOutcome:
        if submission_id == 1:
            return SandboxEvalOutcome(
                status="infra_failed", reason_code=R.GPU_UNAVAILABLE, gpu_requested="T4", gpu_observed="T4",
                host_load_s=0.0, host_eval_s=0.0, sandbox_wall_s=0.0, cost_usd=0.0, predictions={}, failed_items=0,
            )
        return SandboxEvalOutcome(
            status="scored", reason_code=None, gpu_requested="T4", gpu_observed="T4",
            host_load_s=1.0, host_eval_s=1.0, sandbox_wall_s=2.0, cost_usd=0.001,
            predictions={
                "00000000000000000000000000000001": {"tuberculosis": 0.9},
                "00000000000000000000000000000002": {"tuberculosis": 0.1},
            },
            failed_items=0,
        )

    res = execute_round(
        db, created, client=_OkClient(), scratch_root=tmp_path,  # type: ignore[arg-type]
        hmac_secret="h", shuffle_secret="s", volume_backend=backend, eval_entry_fn=_eval_leader_infra,
    )
    assert res.status == "void"
    assert res.void_reason == "void_leader_infra"
    assert res.feedback_status == "unused"
    assert db.draws[50]["feedback_status"] == "unused"
    assert db.submissions[10]["state"] == "queued"
    assert db.submissions[10].get("next_attempt_at") is not None
    # Unseen DataHive studies returned as 'unused' must NOT be locally blacklisted.
    assert db.seen == set()


def test_p1_2_p1_5_p1_6_p2_2_runner_hardening(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regressions for P1-2 (same-hotkey decay preservation), P1-5 (min_eligible_labels),
    P1-6 (leader SCORE_DRIFT vacates crown), and P2-2 (void_no_eligible_labels backoff + event)."""
    # 1. P1-5 + P2-2: 4-label v2 campaign with only 1 eligible label voids with backoff and event.
    db, backend, created, prepared = _setup_round_db_and_prep(tmp_path)
    db.campaigns["cxr-01"]["manifest"]["labels"] = ["fibrosis", "pneumonia", "silicosis", "tuberculosis"]
    db.campaigns["cxr-01"]["manifest"]["scoring_rule"]["name"] = "weighted_quality_speed_cost_v2"
    db.campaigns["cxr-01"]["manifest"]["scoring_rule"]["min_crown_quality"] = 0.40
    prep_1_of_4 = PreparedRoundData(
        draw_id=50, campaign_id="cxr-01", round_ordinal=1, draw_seed="d" * 64, listing_sha256="l" * 64,
        volume_name="vol-1", volume_files=("a.png", "b.png"), item_count=2, invalid_files=(),
        eligible_labels=("tuberculosis",), skipped_labels=("fibrosis", "pneumonia", "silicosis"),
        scratch_dir=tmp_path / "scratch-1of4",
    )
    monkeypatch.setattr("data.round_volume.prepare_and_upload_round_volume", lambda *a, **k: prep_1_of_4)

    class _OkClient:
        def post_feedback(self, payload):
            return {"accepted": len(payload)}

    res_void = execute_round(
        db, created, client=_OkClient(), scratch_root=tmp_path,  # type: ignore[arg-type]
        hmac_secret="h", shuffle_secret="s", volume_backend=backend, infra_retry_after_s=120,
    )
    assert res_void.status == "void"
    assert res_void.void_reason == "void_no_eligible_labels"
    assert db.submissions[10]["state"] == "queued"
    assert db.submissions[10].get("next_attempt_at") is not None
    assert any(st == "round_void_requeued" for _, st, _ in db.submission_events)

    # 2. P1-6: Leader hits score_drift and challenger scores below min_crown_quality -> crown vacated!
    db2, backend2, _, prep2 = _setup_round_db_and_prep(tmp_path / "vac")
    db2.campaigns["cxr-01"]["manifest"]["scoring_rule"]["name"] = "weighted_quality_speed_cost_v2"
    db2.campaigns["cxr-01"]["manifest"]["scoring_rule"]["min_crown_quality"] = 0.40
    db2.submissions[1] = {
        "id": 1, "campaign_id": "cxr-01", "hotkey": "5HK01", "state": "scored",
        "gpu": "T4", "commit_block": 50, "image_id": "im-1", "infra_failures": 0, "reason_code": None,
    }
    db2.leader_history.append({
        "id": 1, "campaign_id": "cxr-01", "round_id": 0, "submission_id": 1, "hotkey": "5HK01",
        "event": "overtaken", "won_at_block": 100, "is_seed_leader": False, "score": 0.8, "quality": 0.8,
    })
    db2.round_entries[2] = {
        "id": 2, "round_id": 1, "submission_id": 1, "role": "leader",
        "status": "pending", "gpu_requested": "T4", "reason_code": None,
    }
    created2 = CreatedRound(
        round_id=1, campaign_id="cxr-01", round_ordinal=1,
        seed_block=500, seed_block_hash="0x" + "1" * 64,
        leader_submission_id=1, challenger_submission_ids=(10,),
    )
    monkeypatch.setattr("data.round_volume.prepare_and_upload_round_volume", lambda *a, **k: prep2)

    def _eval_drift(submission_id: int, **_kw) -> SandboxEvalOutcome:
        if submission_id == 1:
            return SandboxEvalOutcome(
                status="score_drift", reason_code=R.SCORE_DRIFT, gpu_requested="T4", gpu_observed="T4",
                host_load_s=1.0, host_eval_s=1.0, sandbox_wall_s=2.0, cost_usd=0.001, predictions={}, failed_items=0,
            )
        return SandboxEvalOutcome(
            status="scored", reason_code=None, gpu_requested="T4", gpu_observed="T4",
            host_load_s=1.0, host_eval_s=1.0, sandbox_wall_s=2.0, cost_usd=0.001,
            predictions={
                "00000000000000000000000000000001": {"tuberculosis": 0.1},
                "00000000000000000000000000000002": {"tuberculosis": 0.9},
            },
            failed_items=0,
        )

    res_vac = execute_round(
        db2, created2, client=_OkClient(), scratch_root=tmp_path / "vac",  # type: ignore[arg-type]
        hmac_secret="h", shuffle_secret="s", volume_backend=backend2, eval_entry_fn=_eval_drift,
    )
    assert res_vac.status == "completed"
    assert res_vac.winner_submission_id is None
    assert db2.leader_history[-1]["event"] == "vacated"
    assert db2.leader_history[-1]["submission_id"] is None

    # 3. P1-2: Same-hotkey self-overtake against a non-seed leader must preserve won_at_block (no decay reset).
    db3, backend3, _, prep3 = _setup_round_db_and_prep(tmp_path / "self")
    db3.submissions[1] = {
        "id": 1, "campaign_id": "cxr-01", "hotkey": "5SAME_HK", "state": "scored",
        "gpu": "T4", "commit_block": 50, "image_id": "im-1", "infra_failures": 0, "reason_code": None,
    }
    db3.submissions[10]["hotkey"] = "5SAME_HK"
    db3.leader_history.append({
        "id": 1, "campaign_id": "cxr-01", "round_id": 0, "submission_id": 1, "hotkey": "5SAME_HK",
        "event": "overtaken", "won_at_block": 100, "is_seed_leader": False, "score": 0.5, "quality": 0.5,
    })
    db3.round_entries[2] = {
        "id": 2, "round_id": 1, "submission_id": 1, "role": "leader",
        "status": "pending", "gpu_requested": "T4", "reason_code": None,
    }
    created3 = CreatedRound(
        round_id=1, campaign_id="cxr-01", round_ordinal=1,
        seed_block=900, seed_block_hash="0x" + "2" * 64,
        leader_submission_id=1, challenger_submission_ids=(10,),
    )
    monkeypatch.setattr("data.round_volume.prepare_and_upload_round_volume", lambda *a, **k: prep3)

    def _eval_self_overtake(submission_id: int, **_kw) -> SandboxEvalOutcome:
        wall = 20.0 if submission_id == 1 else 2.0
        return SandboxEvalOutcome(
            status="scored", reason_code=None, gpu_requested="T4", gpu_observed="T4",
            host_load_s=1.0, host_eval_s=wall, sandbox_wall_s=wall, cost_usd=wall * 0.001,
            predictions={
                "00000000000000000000000000000001": {"tuberculosis": 0.9},
                "00000000000000000000000000000002": {"tuberculosis": 0.1},
            },
            failed_items=0,
        )

    res_self = execute_round(
        db3, created3, client=_OkClient(), scratch_root=tmp_path / "self",  # type: ignore[arg-type]
        hmac_secret="h", shuffle_secret="s", volume_backend=backend3, eval_entry_fn=_eval_self_overtake,
    )
    assert res_self.status == "completed"
    assert res_self.overtaken is True
    assert res_self.winner_submission_id == 10
    assert db3.leader_history[-1]["event"] == "overtaken"
    assert db3.leader_history[-1]["won_at_block"] == 100  # Preserved from prev leader (not reset to 900!)


