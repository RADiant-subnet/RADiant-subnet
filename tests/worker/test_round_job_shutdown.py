"""Unit tests for graceful SIGTERM drain in worker/round_job.py."""

from __future__ import annotations

import threading
import types

import config
from worker import round_job


def _settings() -> config.Settings:
    return config.Settings.from_env({
        "RADIANT_NETWORK": "local",
        "RADIANT_DATABASE_URL": "postgresql://u:p@127.0.0.1/db",
        "DATAHIVE_API_BASE": "https://api-stg.example.invalid/api",
        "DATAHIVE_API_KEY": "test-key",
        "RADIANT_AUDIT_HMAC_SECRET": "a" * 64,
        "RADIANT_SHUFFLE_SECRET": "b" * 64,
        "RADIANT_POLL_INTERVAL_S": "30",
    })


def test_round_job_run_once_drains_current_round_and_skips_next_campaign_on_stop(monkeypatch):
    stop_event = threading.Event()
    triggered: list[str] = []
    executed: list[int] = []

    class _FakeTx:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class _FakeConn:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def transaction(self):
            return _FakeTx()

        def execute(self, _sql):
            return types.SimpleNamespace(fetchall=lambda: [{"id": "camp-1"}, {"id": "camp-2"}])

    monkeypatch.setattr(round_job, "connect", lambda *a, **k: _FakeConn())
    monkeypatch.setattr(round_job, "reap_stale_rounds", lambda *a, **k: [])
    monkeypatch.setattr(round_job, "retry_pending_feedback", lambda *a, **k: 0)
    monkeypatch.setattr(round_job, "can_start_round", lambda *a, **k: (True, 0))
    monkeypatch.setattr(round_job, "_seed_block_and_hash", lambda _s: (100, "0x" + "1" * 64))

    def _fake_trigger(_conn, cid, **_kw):
        triggered.append(cid)
        return types.SimpleNamespace(
            round_id=42,
            campaign_id=cid,
            round_ordinal=1,
            leader_submission_id=None,
            challenger_submission_ids=(1,),
        )

    def _fake_execute(_conn, created, _client, **_kw):
        # Simulate SIGTERM arriving mid-round: this round must settle, next campaign must be skipped.
        stop_event.set()
        executed.append(created.round_id)
        return types.SimpleNamespace(
            round_id=created.round_id,
            campaign_id=created.campaign_id,
            status="completed",
            winner_submission_id=1,
            overtaken=True,
            void_reason=None,
        )

    monkeypatch.setattr(round_job, "trigger_round", _fake_trigger)
    monkeypatch.setattr(round_job, "execute_round", _fake_execute)

    settled = round_job.run_once(_settings(), stop_event=stop_event)
    assert triggered == ["camp-1"]
    assert executed == [42]
    assert len(settled) == 1
    assert settled[0]["status"] == "completed"


def test_round_job_main_exits_cleanly_on_sigterm_during_sleep(monkeypatch):
    monkeypatch.setattr(round_job.config, "settings", _settings)
    captured_handlers: dict[int, object] = {}

    def _fake_signal(sig, handler):
        captured_handlers[sig] = handler

    monkeypatch.setattr(round_job.signal, "signal", _fake_signal)

    def _fake_run_once(_s, *, stop_event=None):
        assert stop_event is not None
        # Trigger the registered SIGTERM handler right after run_once completes.
        captured_handlers[round_job.signal.SIGTERM](round_job.signal.SIGTERM, None)
        return []

    monkeypatch.setattr(round_job, "run_once", _fake_run_once)
    assert round_job.main([]) == 0


def test_signal_stopper_wakes_immediately_on_real_signal():
    import os
    import signal
    import time

    stopper = round_job._SignalStopper()
    prev = signal.signal(signal.SIGUSR1, stopper.request_stop)
    t0 = time.monotonic()

    def _send():
        time.sleep(0.05)
        os.kill(os.getpid(), signal.SIGUSR1)

    sender = threading.Thread(target=_send, daemon=True)
    sender.start()
    try:
        assert stopper.wait(5.0) is True
        elapsed = time.monotonic() - t0
        assert elapsed < 1.5
        assert stopper.is_set() is True
    finally:
        sender.join(timeout=1.0)
        signal.signal(signal.SIGUSR1, prev)
        stopper.close()
