"""Worker-side release coordination: claim gate + shared activity lock.

Inspired by SN10 Pareton's ``worker/coordination.py``. Before claiming a round
or gating a submission, workers acquire a shared ``flock`` on the activity lock
and verify the deploy coordinator's runtime state is ``idle``. The shared lock
is held for the full claim/execution/cleanup cycle so ``ops/deploy.py`` (which
takes the exclusive side of the same lock) can never pull code, mutate the
venv, or restart services mid-round or mid-gating.

Production systemd units set ``RADIANT_DEPLOY_COORDINATION=1``. Without it
(local dev, Docker Compose, plain unit tests), ``claim_guard`` is a no-op so
local runs never need ``/run/radiant-deploy``.

Workers open ``activity.lock`` read-only (``O_RDONLY``) because Linux/BSD
``flock(2)`` does not require write permission on the file, preserving
``ProtectSystem=strict`` sandboxing on ``radiant-worker`` and
``radiant-round-worker``.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
import fcntl
import json
import logging
import os
from pathlib import Path
import time

logger = logging.getLogger("radiant.coordination")

SCHEMA_VERSION = 1
VALID_PHASES = frozenset({"idle", "draining", "applying"})
GATE_POLL_S = 5.0
LOG_INTERVAL_S = 30.0


class ClaimAborted(Exception):
    """Raised when a claim wait is cut short by shutdown or ``--once`` under a closed gate."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def coordination_enabled() -> bool:
    return os.environ.get("RADIANT_DEPLOY_COORDINATION", "").strip() == "1"


def runtime_dir() -> Path:
    return Path(os.environ.get("RADIANT_DEPLOY_RUNTIME_DIR", "/run/radiant-deploy"))


def activity_lock_path() -> Path:
    override = os.environ.get("RADIANT_DEPLOY_ACTIVITY_LOCK", "").strip()
    return Path(override) if override else runtime_dir() / "activity.lock"


def state_path() -> Path:
    override = os.environ.get("RADIANT_DEPLOY_STATE", "").strip()
    return Path(override) if override else runtime_dir() / "state.json"


def gate_open(path: Path | None = None) -> tuple[bool, str]:
    """Return ``(is_open, reason)`` from the deploy coordinator's runtime state.

    - Missing ``state.json`` -> open (fresh boot before first deploy tick).
    - Valid ``state.json`` with ``phase == "idle"`` -> open.
    - Valid ``state.json`` with ``phase in ("draining", "applying")`` -> closed.
    - Corrupt / unreadable ``state.json`` -> closed (fail closed during unknown deploy state).
    """
    target = path or state_path()
    try:
        raw = target.read_text(encoding="utf-8")
    except FileNotFoundError:
        return True, "no-state"
    except OSError as exc:
        return False, f"state-unreadable:{exc.__class__.__name__}"

    try:
        data = json.loads(raw)
    except ValueError:
        return False, "state-corrupt"

    if not isinstance(data, dict) or data.get("schema_version") != SCHEMA_VERSION:
        return False, "state-corrupt"
    phase = data.get("phase")
    if phase not in VALID_PHASES:
        return False, "state-corrupt"
    if phase == "idle":
        return True, "idle"
    return False, f"phase={phase}"


def should_defer_new_work() -> bool:
    """Fast non-blocking check used between items inside an already-locked cycle.

    Returns True when coordination is enabled and the deploy gate is closed
    (e.g., a deploy started draining while we were executing the previous item),
    so workers finish the current item cleanly and yield the activity lock
    rather than starting another long task.
    """
    if not coordination_enabled():
        return False
    open_, _ = gate_open()
    return not open_


def _wait_abortable(seconds: float, should_abort: Callable[[], bool] | None) -> None:
    deadline = time.monotonic() + max(0.0, seconds)
    while True:
        if should_abort is not None and should_abort():
            raise ClaimAborted("shutdown")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(0.5, remaining))


def maintenance_allowed(path: Path | None = None) -> tuple[bool, str]:
    """Return ``(allowed, reason)`` for non-claiming maintenance (e.g. stale-round reaping).

    Permitted during ``idle`` and ``draining`` (and when no state file exists) so
    a restarted round worker can reap a crashed round whose stale ``running`` row
    would otherwise deadlock a draining deploy. Refused during ``applying`` or
    corrupt/unreadable state.
    """
    target = path or state_path()
    try:
        raw = target.read_text(encoding="utf-8")
    except FileNotFoundError:
        return True, "no-state"
    except OSError as exc:
        return False, f"state-unreadable:{exc.__class__.__name__}"

    try:
        data = json.loads(raw)
    except ValueError:
        return False, "state-corrupt"

    if not isinstance(data, dict) or data.get("schema_version") != SCHEMA_VERSION:
        return False, "state-corrupt"
    phase = data.get("phase")
    if phase not in VALID_PHASES:
        return False, "state-corrupt"
    if phase in ("idle", "draining"):
        return True, str(phase)
    return False, f"phase={phase}"


@contextmanager
def maintenance_guard(
    should_abort: Callable[[], bool] | None = None,
    *,
    once: bool = False,
    poll_s: float = GATE_POLL_S,
):
    """Hold the shared activity lock for a cycle that may run maintenance during ``draining``.

    Yields ``(claims_open, reason)`` where ``claims_open`` is True only when the
    deploy gate is ``idle`` (or coordination is disabled). Never enters during
    ``applying`` or while deploy holds the exclusive activity lock.
    """
    if not coordination_enabled():
        yield True, "disabled"
        return

    fd, claims_open, reason = _acquire_shared_gate(
        should_abort,
        once=once,
        poll_s=poll_s,
        allow_draining=True,
    )
    try:
        yield claims_open, reason
    finally:
        if fd is not None:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)


@contextmanager
def claim_guard(
    should_abort: Callable[[], bool] | None = None,
    *,
    once: bool = False,
    poll_s: float = GATE_POLL_S,
):
    """Hold the shared activity lock across one complete claim + execution cycle.

    If ``RADIANT_DEPLOY_COORDINATION != "1"``, this is a no-op.
    """
    if not coordination_enabled():
        yield
        return

    fd, _open, _reason = _acquire_shared_gate(
        should_abort,
        once=once,
        poll_s=poll_s,
        allow_draining=False,
    )
    try:
        yield
    finally:
        if fd is not None:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)


def _acquire_shared_gate(
    should_abort: Callable[[], bool] | None,
    *,
    once: bool,
    poll_s: float,
    allow_draining: bool,
) -> tuple[int | None, bool, str]:
    lock_file = activity_lock_path()
    last_log = 0.0
    check_fn = maintenance_allowed if allow_draining else gate_open
    while True:
        if should_abort is not None and should_abort():
            raise ClaimAborted("shutdown")

        try:
            fd = os.open(str(lock_file), os.O_RDONLY)
        except FileNotFoundError:
            ok, reason = check_fn()
            if ok:
                claims_open, claims_reason = gate_open()
                return None, claims_open, claims_reason
            if once:
                raise ClaimAborted(reason)
            now = time.monotonic()
            if now - last_log >= LOG_INTERVAL_S:
                logger.info("deploy gate closed (%s); deferring worker cycle", reason)
                last_log = now
            _wait_abortable(poll_s, should_abort)
            continue
        except OSError as exc:
            reason = f"activity-lock-unreadable:{exc.__class__.__name__}"
            if once:
                raise ClaimAborted(reason)
            now = time.monotonic()
            if now - last_log >= LOG_INTERVAL_S:
                logger.warning("deploy activity lock error (%s); deferring worker cycle", reason)
                last_log = now
            _wait_abortable(poll_s, should_abort)
            continue

        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            if once:
                raise ClaimAborted("activity-lock")
            now = time.monotonic()
            if now - last_log >= LOG_INTERVAL_S:
                logger.info("deploy holds exclusive activity lock; deferring worker cycle")
                last_log = now
            _wait_abortable(poll_s, should_abort)
            continue

        ok, reason = check_fn()
        if ok:
            claims_open, claims_reason = gate_open()
            return fd, claims_open, claims_reason

        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)
        if once:
            raise ClaimAborted(reason)
        now = time.monotonic()
        if now - last_log >= LOG_INTERVAL_S:
            if reason.startswith("state-"):
                logger.warning("deploy state error (%s); parking without claiming", reason)
            else:
                logger.info("deploy gate closed (%s); deferring worker cycle", reason)
            last_log = now
        _wait_abortable(poll_s, should_abort)
