"""Unit tests for worker release coordination (`worker/coordination.py`) and
the pull-based auto-deploy coordinator (`ops/deploy.py`).
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
from typing import Any

import pytest

from ops import deploy
from worker import coordination


# ── helpers ──────────────────────────────────────────────────────────────────

_GIT_ENV_VARS = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_COMMON_DIR",
    "GIT_PREFIX",
    "GIT_SUPER_PREFIX",
)


@pytest.fixture(autouse=True)
def _isolate_git_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Strip inherited Git repo-location env vars so temp-repo tests never touch an outer repo."""
    for var in _GIT_ENV_VARS:
        monkeypatch.delenv(var, raising=False)


def _git(cwd: Path, *args: str) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "RADiant Test",
        "GIT_AUTHOR_EMAIL": "test@joinradiant.app",
        "GIT_COMMITTER_NAME": "RADiant Test",
        "GIT_COMMITTER_EMAIL": "test@joinradiant.app",
    }
    proc = subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True, env=env, check=True)
    return proc.stdout.strip()


def _init_origin_and_clone(tmp_path: Path) -> tuple[Path, Path, Path, str]:
    """Create a bare origin repo, an upstream pusher clone, and the host deploy clone."""
    bare = tmp_path / "origin.git"
    pusher = tmp_path / "pusher"
    host_repo = tmp_path / "host-repo"

    _git(tmp_path, "init", "--bare", "-b", "main", str(bare))
    _git(tmp_path, "clone", str(bare), str(pusher))
    _git(pusher, "checkout", "-b", "main")

    (pusher / "db" / "migrations").mkdir(parents=True)
    mig1 = "CREATE TABLE t1 (id INT);\n"
    (pusher / "db" / "migrations" / "0001_init.sql").write_text(mig1, encoding="utf-8")
    (pusher / "Caddyfile").write_text(":80 { respond ok }\n", encoding="utf-8")
    (pusher / "app.py").write_text("VERSION = 1\n", encoding="utf-8")
    _git(pusher, "add", ".")
    _git(pusher, "commit", "-m", "initial")
    _git(pusher, "push", "-u", "origin", "main")

    _git(tmp_path, "clone", str(bare), str(host_repo))
    mig1_sha = hashlib.sha256(mig1.encode()).hexdigest()
    return bare, pusher, host_repo, mig1_sha


def _make_cfg(tmp_path: Path, host_repo: Path) -> deploy.DeployConfig:
    return deploy.DeployConfig(
        repo_dir=host_repo,
        branch="main",
        remote="origin",
        install_dir=tmp_path / "opt-radiant",
        etc_dir=tmp_path / "etc-radiant",
        runtime_dir=tmp_path / "run-deploy",
        state_dir=tmp_path / "var-deploy",
        api_health_url="http://127.0.0.1:8000/health",
        health_timeout_s=5,
        stop_timeout_s=5,
        drain_warn_s=60,
        soak_s=0,
        notify_on_success=False,
    )


def _make_fake_ops(
    *,
    applied_migrations: dict[str, str],
    running_rounds: list[dict[str, Any]] | None = None,
    gating_submissions: list[dict[str, Any]] | None = None,
    db_ok: bool = True,
    service_states: dict[str, str] | None = None,
    installer_ok: bool = True,
    health_ok: bool = True,
    caddy_reload_ok: bool = True,
) -> tuple[deploy.SystemOps, dict[str, Any]]:
    states = dict(
        service_states
        or {
            "radiant-api": "active",
            "radiant-watcher": "active",
            "radiant-worker": "active",
            "radiant-round-worker": "active",
            "radiant-weights": "active",
            "caddy": "active",
            "radiant-db-backup": "inactive",
            "radiant-usage-audit": "inactive",
        }
    )
    log: dict[str, Any] = {
        "stopped": [],
        "started": [],
        "restarted": [],
        "installed_commits": [],
        "caddy_reloaded": 0,
        "alerts": [],
        "states": states,
        "installer_ok": installer_ok,
        "health_ok": health_ok,
        "rollback_installer_ok": True,
        "rollback_health_ok": True,
        "applied_migrations": dict(applied_migrations),
        "running_rounds": list(running_rounds or []),
        "gating_submissions": list(gating_submissions or []),
        "db_ok": db_ok,
    }

    def _probe(_cfg: deploy.DeployConfig) -> deploy.DbProbeResult:
        if not log["db_ok"]:
            return deploy.DbProbeResult(ok=False, error="connection refused")
        return deploy.DbProbeResult(
            ok=True,
            applied_migrations=dict(log["applied_migrations"]),
            running_rounds=list(log["running_rounds"]),
            gating_submissions=list(log["gating_submissions"]),
        )

    def _stop(units: list[str], _timeout_s: int) -> tuple[bool, str]:
        log["stopped"].append(list(units))
        for u in units:
            states[u] = "inactive"
        return True, ""

    def _start(units: list[str]) -> tuple[bool, str]:
        log["started"].append(list(units))
        for u in units:
            states[u] = "active"
        return True, ""

    def _restart(unit: str) -> tuple[bool, str]:
        log["restarted"].append(unit)
        states[unit] = "active"
        return True, ""

    def _install(cfg: deploy.DeployConfig) -> tuple[bool, str]:
        head = _git(cfg.repo_dir, "rev-parse", "HEAD")
        log["installed_commits"].append(head)
        is_rollback = len(log["installed_commits"]) > 1
        ok = log["rollback_installer_ok"] if is_rollback else log["installer_ok"]
        return (True, "") if ok else (False, "uv sync failed")

    def _reload_caddy() -> tuple[bool, str]:
        log["caddy_reloaded"] += 1
        return (True, "") if caddy_reload_ok else (False, "caddy validate failed")

    def _health(_url: str) -> bool:
        is_rollback = len(log["installed_commits"]) > 1
        return log["rollback_health_ok"] if is_rollback else log["health_ok"]

    def _alert(_cfg: deploy.DeployConfig, *, severity: str, title: str, detail: str) -> bool:
        log["alerts"].append({"severity": severity, "title": title, "detail": detail})
        return True

    ops = deploy.SystemOps(
        run_git=deploy._run_git,
        read_git_migrations=deploy.read_git_migrations,
        probe_db=_probe,
        service_active_state=lambda u: states.get(u, "inactive"),
        stop_services=_stop,
        start_services=_start,
        restart_service=_restart,
        run_installer=_install,
        reload_caddy=_reload_caddy,
        check_api_health=_health,
        send_alert=_alert,
        sleep=lambda _s: None,
    )
    return ops, log


# ── 1. Worker coordination tests ─────────────────────────────────────────────

def test_coordination_disabled_is_noop(monkeypatch, tmp_path):
    monkeypatch.delenv("RADIANT_DEPLOY_COORDINATION", raising=False)
    monkeypatch.setenv("RADIANT_DEPLOY_RUNTIME_DIR", str(tmp_path))
    assert not coordination.coordination_enabled()
    assert not coordination.should_defer_new_work()
    with coordination.claim_guard(once=True):
        pass


def test_coordination_shared_lock_blocks_deploy_exclusive_lock(monkeypatch, tmp_path):
    monkeypatch.setenv("RADIANT_DEPLOY_COORDINATION", "1")
    monkeypatch.setenv("RADIANT_DEPLOY_RUNTIME_DIR", str(tmp_path))
    lock_file = tmp_path / "activity.lock"
    lock_file.write_bytes(b"")
    os.chmod(lock_file, 0o644)
    deploy.write_json_atomic(
        tmp_path / "state.json",
        {"schema_version": 1, "phase": "idle", "target_commit": "abc"},
    )

    with coordination.claim_guard(once=True):
        # Deploy's non-blocking exclusive lock must fail while worker holds O_RDONLY shared lock.
        assert deploy._FileLock.try_acquire(lock_file) is None

    # After worker exits claim_guard, deploy can acquire exclusive lock.
    ex = deploy._FileLock.try_acquire(lock_file)
    assert ex is not None
    ex.release()


@pytest.mark.parametrize(
    "raw_state,expected_open",
    [
        (None, True),
        (json.dumps({"schema_version": 1, "phase": "idle"}), True),
        (json.dumps({"schema_version": 1, "phase": "draining"}), False),
        (json.dumps({"schema_version": 1, "phase": "applying"}), False),
        (json.dumps({"schema_version": 99, "phase": "idle"}), False),
        ("{corrupt-json", False),
    ],
)
def test_coordination_gate_matrix(monkeypatch, tmp_path, raw_state, expected_open):
    monkeypatch.setenv("RADIANT_DEPLOY_COORDINATION", "1")
    monkeypatch.setenv("RADIANT_DEPLOY_RUNTIME_DIR", str(tmp_path))
    lock_file = tmp_path / "activity.lock"
    lock_file.write_bytes(b"")
    if raw_state is not None:
        (tmp_path / "state.json").write_text(raw_state, encoding="utf-8")

    open_, _reason = coordination.gate_open()
    assert open_ is expected_open
    assert coordination.should_defer_new_work() is (not expected_open)

    if expected_open:
        with coordination.claim_guard(once=True):
            pass
    else:
        with pytest.raises(coordination.ClaimAborted):
            with coordination.claim_guard(once=True):
                pass


def test_coordination_exclusive_lock_blocks_worker_claim(monkeypatch, tmp_path):
    monkeypatch.setenv("RADIANT_DEPLOY_COORDINATION", "1")
    monkeypatch.setenv("RADIANT_DEPLOY_RUNTIME_DIR", str(tmp_path))
    lock_file = tmp_path / "activity.lock"
    ex = deploy._FileLock.try_acquire(lock_file)
    assert ex is not None
    try:
        with pytest.raises(coordination.ClaimAborted, match="activity-lock"):
            with coordination.claim_guard(once=True):
                pass
    finally:
        ex.release()


# ── 2. Auto-deploy coordinator tests ─────────────────────────────────────────

def test_tick_up_to_date_is_noop(tmp_path):
    _, _, host_repo, mig1_sha = _init_origin_and_clone(tmp_path)
    cfg = _make_cfg(tmp_path, host_repo)
    ops, log = _make_fake_ops(applied_migrations={"0001_init": mig1_sha})

    assert deploy.tick(cfg, ops=ops) == 0
    assert log["installed_commits"] == []
    assert log["stopped"] == []
    assert deploy.read_json(cfg.runtime_state_path)["phase"] == "idle"
    assert deploy.read_json(cfg.persistent_state_path)["last_step"] == "up-to-date"


def test_tick_deploys_new_commit_and_reloads_caddy_only_when_caddyfile_changes(tmp_path):
    _, pusher, host_repo, mig1_sha = _init_origin_and_clone(tmp_path)
    cfg = _make_cfg(tmp_path, host_repo)
    ops, log = _make_fake_ops(applied_migrations={"0001_init": mig1_sha})

    # Commit 1: app change only (no Caddyfile edit)
    (pusher / "app.py").write_text("VERSION = 2\n", encoding="utf-8")
    _git(pusher, "add", "app.py")
    _git(pusher, "commit", "-m", "bump app")
    _git(pusher, "push", "origin", "main")
    c2 = _git(pusher, "rev-parse", "HEAD")

    assert deploy.tick(cfg, ops=ops) == 0
    assert _git(host_repo, "rev-parse", "HEAD") == c2
    assert log["installed_commits"] == [c2]
    assert log["caddy_reloaded"] == 0
    assert log["restarted"] == ["radiant-api"]
    assert deploy.read_json(cfg.runtime_state_path)["phase"] == "idle"
    assert deploy.read_json(cfg.persistent_state_path)["verified_commit"] == c2

    # Commit 2: Caddyfile changed -> triggers caddy reload
    (pusher / "Caddyfile").write_text(":80 { respond v2 }\n", encoding="utf-8")
    _git(pusher, "add", "Caddyfile")
    _git(pusher, "commit", "-m", "update caddy")
    _git(pusher, "push", "origin", "main")
    c3 = _git(pusher, "rev-parse", "HEAD")

    assert deploy.tick(cfg, ops=ops) == 0
    assert _git(host_repo, "rev-parse", "HEAD") == c3
    assert log["caddy_reloaded"] == 1


def test_tick_manual_migration_gate_defers_without_blocking_workers(tmp_path):
    _, pusher, host_repo, mig1_sha = _init_origin_and_clone(tmp_path)
    cfg = _make_cfg(tmp_path, host_repo)
    ops, log = _make_fake_ops(applied_migrations={"0001_init": mig1_sha})

    mig2 = "CREATE TABLE t2 (id INT);\n"
    (pusher / "db" / "migrations" / "0002_new.sql").write_text(mig2, encoding="utf-8")
    _git(pusher, "add", ".")
    _git(pusher, "commit", "-m", "add migration 0002")
    _git(pusher, "push", "origin", "main")
    c2 = _git(pusher, "rev-parse", "HEAD")
    head_before = _git(host_repo, "rev-parse", "HEAD")

    # Tick 1: unapplied migration -> defer cleanly, keep runtime phase=idle, alert once.
    assert deploy.tick(cfg, ops=ops) == 0
    assert _git(host_repo, "rev-parse", "HEAD") == head_before
    assert log["installed_commits"] == []
    assert deploy.read_json(cfg.runtime_state_path)["phase"] == "idle"
    pers = deploy.read_json(cfg.persistent_state_path)
    assert pers["last_step"] == "pending-migrations"
    assert pers["pending_migrations"] == ["0002_new"]
    assert len(log["alerts"]) == 1

    # Tick 2 within dedup window: still deferred, no duplicate alert spam.
    assert deploy.tick(cfg, ops=ops) == 0
    assert len(log["alerts"]) == 1

    # Operator manually runs db.migrate -> next tick proceeds automatically!
    log["applied_migrations"]["0002_new"] = hashlib.sha256(mig2.encode()).hexdigest()
    assert deploy.tick(cfg, ops=ops) == 0
    assert _git(host_repo, "rev-parse", "HEAD") == c2
    assert deploy.read_json(cfg.persistent_state_path)["verified_commit"] == c2


def test_tick_drains_and_waits_while_round_worker_holds_activity_lock(monkeypatch, tmp_path):
    _, pusher, host_repo, mig1_sha = _init_origin_and_clone(tmp_path)
    cfg = _make_cfg(tmp_path, host_repo)
    ops, log = _make_fake_ops(
        applied_migrations={"0001_init": mig1_sha},
        running_rounds=[{"id": 7, "campaign_id": "testnet-cxr-01", "round_ordinal": 1}],
    )
    monkeypatch.setenv("RADIANT_DEPLOY_COORDINATION", "1")
    monkeypatch.setenv("RADIANT_DEPLOY_RUNTIME_DIR", str(cfg.runtime_dir))
    deploy._ensure_activity_lock_file(cfg.activity_lock_path)

    (pusher / "app.py").write_text("VERSION = 2\n", encoding="utf-8")
    _git(pusher, "add", "app.py")
    _git(pusher, "commit", "-m", "v2")
    _git(pusher, "push", "origin", "main")
    c2 = _git(pusher, "rev-parse", "HEAD")
    head_before = _git(host_repo, "rev-parse", "HEAD")

    # Worker starts a round -> holds O_RDONLY shared lock on activity.lock.
    with coordination.claim_guard(once=True):
        assert deploy.tick(cfg, ops=ops) == 0
        # Deploy must NOT pull or stop workers mid-round, and must close claim gate to draining.
        assert _git(host_repo, "rev-parse", "HEAD") == head_before
        assert log["stopped"] == []
        assert deploy.read_json(cfg.runtime_state_path)["phase"] == "draining"
        # Inside the same round loop, worker sees drain gate closed and won't start a 2nd round.
        assert coordination.should_defer_new_work() is True

    # Even after worker releases lock, DB defense-in-depth still blocks if round is marked running.
    assert deploy.tick(cfg, ops=ops) == 0
    assert _git(host_repo, "rev-parse", "HEAD") == head_before
    assert deploy.read_json(cfg.persistent_state_path)["last_step"] == "draining-db-active-work"

    # Once round settles in DB -> next tick deploys cleanly and reopens gate to idle.
    log["running_rounds"].clear()
    assert deploy.tick(cfg, ops=ops) == 0
    assert _git(host_repo, "rev-parse", "HEAD") == c2
    assert deploy.read_json(cfg.runtime_state_path)["phase"] == "idle"
    assert coordination.should_defer_new_work() is False


def test_tick_defers_when_backup_oneshot_is_running(tmp_path):
    _, pusher, host_repo, mig1_sha = _init_origin_and_clone(tmp_path)
    cfg = _make_cfg(tmp_path, host_repo)
    ops, log = _make_fake_ops(applied_migrations={"0001_init": mig1_sha})
    log["states"]["radiant-db-backup"] = "active"

    (pusher / "app.py").write_text("VERSION = 2\n", encoding="utf-8")
    _git(pusher, "add", "app.py")
    _git(pusher, "commit", "-m", "v2")
    _git(pusher, "push", "origin", "main")
    head_before = _git(host_repo, "rev-parse", "HEAD")

    assert deploy.tick(cfg, ops=ops) == 0
    assert _git(host_repo, "rev-parse", "HEAD") == head_before
    assert deploy.read_json(cfg.persistent_state_path)["last_step"] == "draining-oneshot:radiant-db-backup"


def test_tick_rolls_back_on_health_failure_and_skips_failed_commit_until_retry(tmp_path):
    _, pusher, host_repo, mig1_sha = _init_origin_and_clone(tmp_path)
    cfg = _make_cfg(tmp_path, host_repo)
    ops, log = _make_fake_ops(applied_migrations={"0001_init": mig1_sha}, health_ok=False)

    head_before = _git(host_repo, "rev-parse", "HEAD")
    (pusher / "app.py").write_text("BROKEN = True\n", encoding="utf-8")
    _git(pusher, "add", "app.py")
    _git(pusher, "commit", "-m", "broken commit")
    _git(pusher, "push", "origin", "main")
    broken_sha = _git(pusher, "rev-parse", "HEAD")

    assert deploy.tick(cfg, ops=ops) == 1
    # Rolled back to previous healthy commit.
    assert _git(host_repo, "rev-parse", "HEAD") == head_before
    assert log["installed_commits"] == [broken_sha, head_before]
    assert deploy.read_json(cfg.runtime_state_path)["phase"] == "idle"
    pers = deploy.read_json(cfg.persistent_state_path)
    assert pers["failed_commit"] == broken_sha
    assert pers["verified_commit"] == head_before
    assert pers["last_step"] == "rolled-back"
    assert any(a["severity"] == "critical" for a in log["alerts"])

    # Next 60s tick must skip broken_sha instead of retry-looping.
    log["installed_commits"].clear()
    assert deploy.tick(cfg, ops=ops) == 0
    assert log["installed_commits"] == []
    assert deploy.read_json(cfg.persistent_state_path)["last_step"] == "skipped-failed-commit"

    # After `retry` (and fixing health), it retries and succeeds.
    deploy.cmd_retry(cfg)
    log["health_ok"] = True
    assert deploy.tick(cfg, ops=ops) == 0
    assert _git(host_repo, "rev-parse", "HEAD") == broken_sha
    assert deploy.read_json(cfg.persistent_state_path)["failed_commit"] == ""


def test_tick_guards_hold_dirty_tree_wrong_branch_and_untracked_env(tmp_path):
    _, pusher, host_repo, mig1_sha = _init_origin_and_clone(tmp_path)
    cfg = _make_cfg(tmp_path, host_repo)
    ops, log = _make_fake_ops(applied_migrations={"0001_init": mig1_sha})

    (pusher / "app.py").write_text("VERSION = 2\n", encoding="utf-8")
    _git(pusher, "add", "app.py")
    _git(pusher, "commit", "-m", "v2")
    _git(pusher, "push", "origin", "main")
    c2 = _git(pusher, "rev-parse", "HEAD")
    head_before = _git(host_repo, "rev-parse", "HEAD")

    # 1. Hold pauses deploy
    deploy.cmd_hold(cfg, "maintenance")
    assert deploy.tick(cfg, ops=ops) == 0
    assert _git(host_repo, "rev-parse", "HEAD") == head_before
    deploy.cmd_unhold(cfg)

    # 2. Dirty tracked file pauses deploy
    (host_repo / "app.py").write_text("LOCAL HOTFIX\n", encoding="utf-8")
    assert deploy.tick(cfg, ops=ops) == 0
    assert _git(host_repo, "rev-parse", "HEAD") == head_before
    assert deploy.read_json(cfg.persistent_state_path)["last_step"] == "worktree-dirty"
    _git(host_repo, "checkout", "--", "app.py")

    # 3. Wrong branch pauses deploy
    _git(host_repo, "checkout", "-b", "debug-branch")
    assert deploy.tick(cfg, ops=ops) == 0
    assert deploy.read_json(cfg.persistent_state_path)["last_step"] == "wrong-branch:debug-branch"
    _git(host_repo, "checkout", "main")

    # 4. Untracked .env file must NOT block deploy
    (host_repo / ".env").write_text("SECRET=1\n", encoding="utf-8")
    assert deploy.tick(cfg, ops=ops) == 0
    assert _git(host_repo, "rev-parse", "HEAD") == c2
    assert (host_repo / ".env").exists()


def test_tick_refuses_non_fast_forward_history(tmp_path):
    _, pusher, host_repo, mig1_sha = _init_origin_and_clone(tmp_path)
    cfg = _make_cfg(tmp_path, host_repo)
    ops, log = _make_fake_ops(applied_migrations={"0001_init": mig1_sha})

    # Amend initial commit and force-push origin/main.
    (pusher / "app.py").write_text("REWRITTEN = 1\n", encoding="utf-8")
    _git(pusher, "add", "app.py")
    _git(pusher, "commit", "--amend", "-m", "rewritten history")
    _git(pusher, "push", "--force", "origin", "main")

    assert deploy.tick(cfg, ops=ops) == 1
    assert deploy.read_json(cfg.persistent_state_path)["last_step"] == "non-fast-forward"
    assert any(a["severity"] == "critical" for a in log["alerts"])


def test_installer_timeout_kills_process_group_descendants(tmp_path):
    import time

    marker = tmp_path / "descendant-ran.txt"
    script = tmp_path / "hang.sh"
    script.write_text(
        f"#!/usr/bin/env bash\n(sleep 1.2 && echo alive > '{marker}') &\nwait\n",
        encoding="utf-8",
    )
    script.chmod(0o755)

    rc, _out, _err, timed_out = deploy._run_subprocess_in_pgroup(
        ["bash", str(script)],
        cwd=tmp_path,
        env=dict(os.environ),
        timeout_s=0.25,
        grace_s=0.2,
    )
    assert timed_out is True
    assert rc == -1
    # Wait past the descendant's 1.2s sleep to confirm it was terminated with the process group.
    time.sleep(1.4)
    assert not marker.exists()


def test_tick_preserves_restore_services_across_failed_rollback_and_retry(tmp_path):
    _, pusher, host_repo, mig1_sha = _init_origin_and_clone(tmp_path)
    cfg = _make_cfg(tmp_path, host_repo)
    # Intentionally leave radiant-weights inactive before deploy to verify we never start it.
    initial_states = {
        "radiant-api": "active",
        "radiant-watcher": "active",
        "radiant-worker": "active",
        "radiant-round-worker": "active",
        "radiant-weights": "inactive",
        "caddy": "active",
        "radiant-db-backup": "inactive",
        "radiant-usage-audit": "inactive",
    }
    ops, log = _make_fake_ops(
        applied_migrations={"0001_init": mig1_sha},
        service_states=initial_states,
        installer_ok=False,
    )
    log["rollback_installer_ok"] = False

    (pusher / "app.py").write_text("V2 = True\n", encoding="utf-8")
    _git(pusher, "add", "app.py")
    _git(pusher, "commit", "-m", "v2")
    _git(pusher, "push", "origin", "main")
    c2 = _git(pusher, "rev-parse", "HEAD")

    # Both forward install and rollback install fail -> workers are left stopped,
    # but persistent["restore_services"] must preserve all 4 originally active services.
    assert deploy.tick(cfg, ops=ops) == 1
    assert log["states"]["radiant-worker"] == "inactive"
    assert log["states"]["radiant-round-worker"] == "inactive"
    assert log["states"]["radiant-watcher"] == "inactive"
    pers = deploy.read_json(cfg.persistent_state_path)
    assert pers["last_step"] == "rollback-failed"
    assert pers["restore_services"] == ["radiant-api", "radiant-watcher", "radiant-worker", "radiant-round-worker"]

    # After retry + healthy installer, recovery completes on baseline and forward apply deploys c2;
    # ALL 4 originally active services are restored, while intentionally-inactive radiant-weights stays inactive.
    deploy.cmd_retry(cfg)
    log["installed_commits"].clear()
    log["installer_ok"] = True
    log["rollback_installer_ok"] = True
    assert deploy.tick(cfg, ops=ops) == 0
    assert _git(host_repo, "rev-parse", "HEAD") == c2
    for svc in ("radiant-api", "radiant-watcher", "radiant-worker", "radiant-round-worker"):
        assert log["states"][svc] == "active"
    assert log["states"]["radiant-weights"] == "inactive"
    assert deploy.read_json(cfg.persistent_state_path)["restore_services"] == []


def test_tick_routes_restart_timeout_exception_through_rollback(tmp_path):
    _, pusher, host_repo, mig1_sha = _init_origin_and_clone(tmp_path)
    cfg = _make_cfg(tmp_path, host_repo)
    ops, log = _make_fake_ops(applied_migrations={"0001_init": mig1_sha})

    head_before = _git(host_repo, "rev-parse", "HEAD")
    (pusher / "app.py").write_text("TIMEOUT = True\n", encoding="utf-8")
    _git(pusher, "add", "app.py")
    _git(pusher, "commit", "-m", "timeout on restart")
    _git(pusher, "push", "origin", "main")
    c2 = _git(pusher, "rev-parse", "HEAD")

    orig_restart = ops.restart_service
    restart_calls = 0

    def _flaky_restart(unit: str) -> tuple[bool, str]:
        nonlocal restart_calls
        restart_calls += 1
        if restart_calls == 1:
            raise subprocess.TimeoutExpired(cmd=["systemctl", "restart", unit], timeout=60)
        return orig_restart(unit)

    ops.restart_service = _flaky_restart

    assert deploy.tick(cfg, ops=ops) == 1
    assert _git(host_repo, "rev-parse", "HEAD") == head_before
    pers = deploy.read_json(cfg.persistent_state_path)
    assert pers["failed_commit"] == c2
    assert pers["last_step"] == "rolled-back"
    assert pers["restore_services"] == []
    assert any("TimeoutExpired" in a["detail"] for a in log["alerts"])


def test_maintenance_guard_allows_stale_round_reaping_during_draining_without_new_rounds(monkeypatch, tmp_path):
    import types
    import config
    from worker import round_job

    monkeypatch.setenv("RADIANT_DEPLOY_COORDINATION", "1")
    monkeypatch.setenv("RADIANT_DEPLOY_RUNTIME_DIR", str(tmp_path))
    lock_file = tmp_path / "activity.lock"
    lock_file.write_bytes(b"")
    os.chmod(lock_file, 0o644)

    # During draining: maintenance_guard acquires shared lock and reports claims_open=False.
    deploy.write_json_atomic(tmp_path / "state.json", {"schema_version": 1, "phase": "draining"})
    reaped: list[int] = []
    triggered: list[str] = []

    class _FakeConn:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(round_job, "connect", lambda *a, **k: _FakeConn())
    monkeypatch.setattr(round_job, "reap_stale_rounds", lambda *_a, **_k: reaped.append(99) or [99])
    monkeypatch.setattr(round_job, "retry_pending_feedback", lambda *_a, **_k: 0)
    monkeypatch.setattr(round_job, "can_start_round", lambda *_a, **_k: pytest.fail("must not check budget during drain"))
    monkeypatch.setattr(round_job, "trigger_round", lambda *_a, **_k: triggered.append("x"))

    s = config.Settings.from_env({
        "RADIANT_NETWORK": "local",
        "RADIANT_DATABASE_URL": "postgresql://u:p@127.0.0.1/db",
        "DATAHIVE_API_BASE": "https://api-stg.example.invalid/api",
        "DATAHIVE_API_KEY": "test-key",
        "RADIANT_AUDIT_HMAC_SECRET": "a" * 64,
        "RADIANT_SHUFFLE_SECRET": "b" * 64,
    })

    with coordination.maintenance_guard(once=True) as (claims_open, reason):
        assert claims_open is False
        assert reason == "phase=draining"
        assert deploy._FileLock.try_acquire(lock_file) is None
        settled = round_job.run_once(s, allow_new_rounds=claims_open)
    assert reaped == [99]
    assert triggered == []
    assert settled == []

    # During applying: maintenance_guard must NOT enter.
    deploy.write_json_atomic(tmp_path / "state.json", {"schema_version": 1, "phase": "applying"})
    with pytest.raises(coordination.ClaimAborted, match="phase=applying"):
        with coordination.maintenance_guard(once=True):
            pass


def test_systemd_units_serialize_oneshots_and_budget_rollback_timeout():
    root = Path(__file__).resolve().parents[2]
    deploy_unit = (root / "ops" / "systemd" / "radiant-deploy.service").read_text(encoding="utf-8")
    assert "TimeoutStartSec=45min" in deploy_unit

    for name in ("radiant-db-backup.service", "radiant-usage-audit.service"):
        body = (root / "ops" / "systemd" / name).read_text(encoding="utf-8")
        assert "/usr/bin/flock --shared /run/radiant-deploy/activity.lock" in body


def test_next_tick_completes_install_recovery_before_starting_services_and_propagates_failure(tmp_path):
    _, pusher, host_repo, mig1_sha = _init_origin_and_clone(tmp_path)
    cfg = _make_cfg(tmp_path, host_repo)
    ops, log = _make_fake_ops(applied_migrations={"0001_init": mig1_sha}, installer_ok=False)
    log["rollback_installer_ok"] = False

    head_before = _git(host_repo, "rev-parse", "HEAD")
    (pusher / "app.py").write_text("V2 = True\n", encoding="utf-8")
    _git(pusher, "add", "app.py")
    _git(pusher, "commit", "-m", "v2")
    _git(pusher, "push", "origin", "main")

    assert deploy.tick(cfg, ops=ops) == 1
    pers = deploy.read_json(cfg.persistent_state_path)
    assert pers["install_recovery_needed"] is True
    assert len(pers["restore_services"]) == 5

    # Next tick (while installer still fails): must NOT start services, must return 1 & keep markers.
    log["started"].clear()
    log["restarted"].clear()
    assert deploy.tick(cfg, ops=ops) == 1
    assert log["started"] == []
    assert log["restarted"] == []
    pers = deploy.read_json(cfg.persistent_state_path)
    assert pers["last_step"] == "recovery-failed"
    assert pers["install_recovery_needed"] is True
    assert len(pers["restore_services"]) == 5

    # Once installer recovers: reruns installer on rolled-back HEAD, restarts API + starts workers, clears markers.
    log["rollback_installer_ok"] = True
    log["installer_ok"] = True
    assert deploy.tick(cfg, ops=ops) == 0
    assert log["installed_commits"][-1] == head_before
    assert "radiant-api" in log["restarted"]
    assert all(log["states"][u] == "active" for u in deploy.MANAGED_SERVICES)
    pers = deploy.read_json(cfg.persistent_state_path)
    assert pers["last_step"] == "skipped-failed-commit"
    assert pers["install_recovery_needed"] is False
    assert pers["restore_services"] == []


def test_next_tick_reloads_caddy_before_clearing_caddy_recovery_marker(tmp_path):
    _, pusher, host_repo, mig1_sha = _init_origin_and_clone(tmp_path)
    cfg = _make_cfg(tmp_path, host_repo)
    ops, log = _make_fake_ops(applied_migrations={"0001_init": mig1_sha}, health_ok=False)

    # Forward Caddy reload succeeds, forward health fails; rollback Caddy reload fails.
    caddy_calls = 0

    def _flaky_caddy() -> tuple[bool, str]:
        nonlocal caddy_calls
        caddy_calls += 1
        log["caddy_reloaded"] += 1
        if caddy_calls in (2, 3):  # rollback reload + first recovery tick fail
            return False, "caddy reload failed"
        return True, ""

    ops.reload_caddy = _flaky_caddy

    (pusher / "Caddyfile").write_text(":80 { respond bad }\n", encoding="utf-8")
    _git(pusher, "add", "Caddyfile")
    _git(pusher, "commit", "-m", "caddy change")
    _git(pusher, "push", "origin", "main")

    assert deploy.tick(cfg, ops=ops) == 1
    pers = deploy.read_json(cfg.persistent_state_path)
    assert pers["caddy_reload_needed"] is True
    assert pers["restore_caddy"] is True
    assert pers["install_recovery_needed"] is False

    # Tick 2: Caddy recovery reload still fails -> returns 1, preserves markers, does not clear restore_caddy.
    assert deploy.tick(cfg, ops=ops) == 1
    pers = deploy.read_json(cfg.persistent_state_path)
    assert pers["last_step"] == "recovery-failed"
    assert pers["caddy_reload_needed"] is True
    assert pers["restore_caddy"] is True

    # Tick 3: Caddy recovery reload succeeds -> clears caddy_reload_needed, restore_caddy, and restore_services.
    assert deploy.tick(cfg, ops=ops) == 0
    assert log["caddy_reloaded"] == 4
    pers = deploy.read_json(cfg.persistent_state_path)
    assert pers["last_step"] == "skipped-failed-commit"
    assert pers["caddy_reload_needed"] is False
    assert pers["restore_caddy"] is False
    assert pers["restore_services"] == []


def test_up_to_date_branch_propagates_recovery_failure(tmp_path):
    _, _, host_repo, mig1_sha = _init_origin_and_clone(tmp_path)
    cfg = _make_cfg(tmp_path, host_repo)
    ops, log = _make_fake_ops(applied_migrations={"0001_init": mig1_sha})
    head = _git(host_repo, "rev-parse", "HEAD")

    # Simulate an interrupted prior run where HEAD == origin/main == verified_commit,
    # but radiant-worker is still inactive and restore_services is pending.
    log["states"]["radiant-worker"] = "inactive"
    deploy._save_persistent(
        cfg,
        {
            "verified_commit": head,
            "failed_commit": "",
            "last_step": "rollback-failed",
            "pending_migrations": [],
            "restore_services": ["radiant-api", "radiant-worker"],
            "restore_caddy": False,
            "install_recovery_needed": False,
            "caddy_reload_needed": False,
            "last_alert_key": "",
            "last_alert_at": "",
        },
    )
    ops.start_services = lambda _units: (False, "systemctl start failed")

    assert deploy.tick(cfg, ops=ops) == 1
    pers = deploy.read_json(cfg.persistent_state_path)
    assert pers["last_step"] == "recovery-failed"
    assert pers["restore_services"] == ["radiant-api", "radiant-worker"]


def test_recovery_defers_in_draining_when_db_has_active_round(tmp_path):
    _, pusher, host_repo, mig1_sha = _init_origin_and_clone(tmp_path)
    cfg = _make_cfg(tmp_path, host_repo)
    ops, log = _make_fake_ops(applied_migrations={"0001_init": mig1_sha}, installer_ok=False)
    log["rollback_installer_ok"] = False

    (pusher / "app.py").write_text("V2 = True\n", encoding="utf-8")
    _git(pusher, "add", "app.py")
    _git(pusher, "commit", "-m", "v2")
    _git(pusher, "push", "origin", "main")

    assert deploy.tick(cfg, ops=ops) == 1
    assert deploy.read_json(cfg.persistent_state_path)["install_recovery_needed"] is True

    # Simulate a running round recorded in DB while activity.lock is free.
    log["running_rounds"].append({"id": 42, "campaign_id": "testnet-cxr-01", "round_ordinal": 2})
    log["installed_commits"].clear()
    assert deploy.tick(cfg, ops=ops) == 0
    assert log["installed_commits"] == []
    assert deploy.read_json(cfg.runtime_state_path)["phase"] == "draining"
    assert deploy.read_json(cfg.persistent_state_path)["last_step"] == "recovery-draining"


def test_recovery_stops_activating_watcher_before_install(tmp_path):
    _, pusher, host_repo, mig1_sha = _init_origin_and_clone(tmp_path)
    cfg = _make_cfg(tmp_path, host_repo)
    ops, log = _make_fake_ops(applied_migrations={"0001_init": mig1_sha}, installer_ok=False)
    log["rollback_installer_ok"] = False

    (pusher / "app.py").write_text("V2 = True\n", encoding="utf-8")
    _git(pusher, "add", "app.py")
    _git(pusher, "commit", "-m", "v2")
    _git(pusher, "push", "origin", "main")

    assert deploy.tick(cfg, ops=ops) == 1
    # Simulate radiant-watcher sitting in systemd RestartSec (`activating`).
    log["states"]["radiant-watcher"] = "activating"
    log["stopped"].clear()
    log["rollback_installer_ok"] = True
    log["installer_ok"] = True

    assert deploy.tick(cfg, ops=ops) == 0
    assert log["stopped"], "recovery must explicitly stop saved PRE_APPLY_STOP_SERVICES before install"
    assert "radiant-watcher" in log["stopped"][-1]


def test_concurrent_retry_during_tick_is_not_lost(tmp_path):
    _, pusher, host_repo, mig1_sha = _init_origin_and_clone(tmp_path)
    cfg = _make_cfg(tmp_path, host_repo)
    ops, log = _make_fake_ops(applied_migrations={"0001_init": mig1_sha}, installer_ok=False)
    log["rollback_installer_ok"] = False

    (pusher / "app.py").write_text("V2 = True\n", encoding="utf-8")
    _git(pusher, "add", "app.py")
    _git(pusher, "commit", "-m", "v2")
    _git(pusher, "push", "origin", "main")
    c2 = _git(pusher, "rev-parse", "HEAD")

    assert deploy.tick(cfg, ops=ops) == 1

    # During recovery tick 2, invoke cmd_retry while deploy_lock is held by tick().
    orig_install = ops.run_installer
    retry_called = False

    def _install_with_concurrent_retry(c: deploy.DeployConfig) -> tuple[bool, str]:
        nonlocal retry_called
        if not retry_called:
            retry_called = True
            assert deploy.cmd_retry(c) == 0
            assert c.retry_path.exists()
        return orig_install(c)

    ops.run_installer = _install_with_concurrent_retry
    log["rollback_installer_ok"] = True
    log["installer_ok"] = True

    # Tick 2 completes rollback recovery (and saves its in-memory failed_commit=c2),
    # but retry_path remains on disk for Tick 3.
    assert deploy.tick(cfg, ops=ops) == 0
    assert retry_called is True
    assert cfg.retry_path.exists()

    # Tick 3 consumes retry_path and retries deploying c2 cleanly.
    assert deploy.tick(cfg, ops=ops) == 0
    assert not cfg.retry_path.exists()
    assert _git(host_repo, "rev-parse", "HEAD") == c2
    assert deploy.read_json(cfg.persistent_state_path)["verified_commit"] == c2


def test_recovery_persists_api_restart_across_caddy_retry(tmp_path):
    _, pusher, host_repo, mig1_sha = _init_origin_and_clone(tmp_path)
    cfg = _make_cfg(tmp_path, host_repo)
    ops, log = _make_fake_ops(applied_migrations={"0001_init": mig1_sha}, health_ok=False)

    # Forward API restart succeeds, forward health fails; rollback installs OK, rollback Caddy reload fails
    # before rollback can restart radiant-api (so radiant-api is still active on the failed revision!).
    caddy_calls = 0

    def _flaky_caddy() -> tuple[bool, str]:
        nonlocal caddy_calls
        caddy_calls += 1
        log["caddy_reloaded"] += 1
        if caddy_calls == 2:
            return False, "caddy reload failed on rollback"
        return True, ""

    ops.reload_caddy = _flaky_caddy

    (pusher / "Caddyfile").write_text(":80 { respond bad }\n", encoding="utf-8")
    _git(pusher, "add", "Caddyfile")
    _git(pusher, "commit", "-m", "caddy v2")
    _git(pusher, "push", "origin", "main")

    assert deploy.tick(cfg, ops=ops) == 1
    pers = deploy.read_json(cfg.persistent_state_path)
    assert pers["install_recovery_needed"] is False
    assert pers["caddy_reload_needed"] is True
    assert pers["api_restart_needed"] is True
    assert log["states"]["radiant-api"] == "active"

    # Next tick reloads Caddy AND must restart radiant-api before clearing markers!
    log["restarted"].clear()
    assert deploy.tick(cfg, ops=ops) == 0
    assert log["restarted"] == ["radiant-api"]
    pers = deploy.read_json(cfg.persistent_state_path)
    assert pers["api_restart_needed"] is False
    assert pers["caddy_reload_needed"] is False
    assert pers["restore_services"] == []


def test_recovery_resets_checkout_to_verified_commit_when_rollback_reset_failed(tmp_path):
    _, pusher, host_repo, mig1_sha = _init_origin_and_clone(tmp_path)
    cfg = _make_cfg(tmp_path, host_repo)
    ops, log = _make_fake_ops(applied_migrations={"0001_init": mig1_sha}, installer_ok=False)

    head_before = _git(host_repo, "rev-parse", "HEAD")
    (pusher / "app.py").write_text("BROKEN = True\n", encoding="utf-8")
    _git(pusher, "add", "app.py")
    _git(pusher, "commit", "-m", "broken")
    _git(pusher, "push", "origin", "main")
    c2 = _git(pusher, "rev-parse", "HEAD")

    # Simulate git reset --hard failing during rollback (e.g. transient .git/index.lock).
    reset_attempts = 0
    orig_git = ops.run_git

    def _flaky_git(c: deploy.DeployConfig, *args: str, **kwargs):
        nonlocal reset_attempts
        if len(args) >= 2 and args[0] == "reset" and args[1] == "--hard":
            reset_attempts += 1
            if reset_attempts == 1:
                return subprocess.CompletedProcess(args, 128, "", "Unable to create .git/index.lock")
        return orig_git(c, *args, **kwargs)

    ops.run_git = _flaky_git

    assert deploy.tick(cfg, ops=ops) == 1
    # HEAD was stranded at c2 because rollback's git reset failed,
    # but recovery_commit recorded head_before.
    assert _git(host_repo, "rev-parse", "HEAD") == c2
    pers = deploy.read_json(cfg.persistent_state_path)
    assert pers["recovery_commit"] == head_before
    assert pers["failed_commit"] == c2

    # Next tick (lock gone) must reset HEAD back to head_before BEFORE installing!
    log["installed_commits"].clear()
    log["installer_ok"] = True
    log["rollback_installer_ok"] = True
    assert deploy.tick(cfg, ops=ops) == 0
    assert _git(host_repo, "rev-parse", "HEAD") == head_before
    assert log["installed_commits"] == [head_before]
    pers = deploy.read_json(cfg.persistent_state_path)
    assert pers["recovery_commit"] == ""
    assert pers["verified_commit"] == head_before
    assert pers["last_step"] == "skipped-failed-commit"


def test_probe_db_state_uses_psql_independent_of_venv_and_hides_password_from_argv(monkeypatch, tmp_path):
    etc_dir = tmp_path / "etc-radiant"
    etc_dir.mkdir()
    secret = "s3cr3t%21pw"
    (etc_dir / "api.env").write_text(
        f"RADIANT_DATABASE_URL='postgresql://radiant_api:{secret}@ep-test-pooler.aws.neon.tech:5432/neondb?sslmode=require&channel_binding=require'\n",
        encoding="utf-8",
    )
    # Deliberately point install_dir to a missing directory (broken/absent .venv).
    cfg = deploy.DeployConfig(
        repo_dir=tmp_path / "repo",
        install_dir=tmp_path / "missing-venv-dir",
        etc_dir=etc_dir,
        runtime_dir=tmp_path / "run",
        state_dir=tmp_path / "state",
    )

    seen: dict[str, Any] = {}

    def _fake_run(cmd, *, env=None, **_kw):
        seen["cmd"] = list(cmd)
        seen["env"] = dict(env or {})
        return subprocess.CompletedProcess(
            cmd,
            0,
            json.dumps({
                "ok": True,
                "applied_migrations": {"0001_initial": "abc"},
                "running_rounds": [],
                "gating_submissions": [],
            }),
            "",
        )

    monkeypatch.setattr(deploy.shutil, "which", lambda name: "/usr/bin/psql" if name == "psql" else None)
    monkeypatch.setattr(deploy.subprocess, "run", _fake_run)

    res = deploy.probe_db_state(cfg)
    assert res.ok is True
    assert res.applied_migrations == {"0001_initial": "abc"}
    assert seen["cmd"][0] == "/usr/bin/psql"
    assert all("s3cr3t" not in arg for arg in seen["cmd"])
    assert seen["env"]["PGHOST"] == "ep-test-pooler.aws.neon.tech"
    assert seen["env"]["PGUSER"] == "radiant_api"
    assert seen["env"]["PGPASSWORD"] == "s3cr3t!pw"
    assert seen["env"]["PGDATABASE"] == "neondb"
    assert seen["env"]["PGSSLMODE"] == "require"
    assert seen["env"]["PGCHANNELBINDING"] == "require"


def test_recovery_runs_before_forward_migration_gate_when_origin_advances(tmp_path):
    _, pusher, host_repo, mig1_sha = _init_origin_and_clone(tmp_path)
    cfg = _make_cfg(tmp_path, host_repo)
    ops, log = _make_fake_ops(applied_migrations={"0001_init": mig1_sha}, installer_ok=False)
    log["rollback_installer_ok"] = False

    commit_a = _git(host_repo, "rev-parse", "HEAD")

    # Commit B fails both forward apply and rollback -> workers stopped, recovery_commit = A.
    (pusher / "app.py").write_text("B = True\n", encoding="utf-8")
    _git(pusher, "add", "app.py")
    _git(pusher, "commit", "-m", "commit B")
    _git(pusher, "push", "origin", "main")
    assert deploy.tick(cfg, ops=ops) == 1
    assert log["states"]["radiant-worker"] == "inactive"

    # Origin now advances to commit C which adds an unapplied DB migration.
    (pusher / "db" / "migrations" / "0002_future.sql").write_text("CREATE TABLE t2 (id INT);\n", encoding="utf-8")
    _git(pusher, "add", ".")
    _git(pusher, "commit", "-m", "commit C with migration")
    _git(pusher, "push", "origin", "main")

    # Next tick (installer now healthy): MUST recover A and restore workers FIRST,
    # then pause C at the manual migration gate with workers running!
    log["installer_ok"] = True
    log["rollback_installer_ok"] = True
    assert deploy.tick(cfg, ops=ops) == 0
    assert _git(host_repo, "rev-parse", "HEAD") == commit_a
    assert all(log["states"][u] == "active" for u in deploy.MANAGED_SERVICES)
    pers = deploy.read_json(cfg.persistent_state_path)
    assert pers["recovery_commit"] == ""
    assert pers["restore_services"] == []
    assert pers["last_step"] == "pending-migrations"
    assert pers["pending_migrations"] == ["0002_future"]


def test_rollback_requires_stop_confirmation_and_persists_failed_commit_before_reset(tmp_path):
    _, pusher, host_repo, mig1_sha = _init_origin_and_clone(tmp_path)
    cfg = _make_cfg(tmp_path, host_repo)
    ops, log = _make_fake_ops(applied_migrations={"0001_init": mig1_sha}, health_ok=False)

    head_before = _git(host_repo, "rev-parse", "HEAD")
    (pusher / "app.py").write_text("BAD = True\n", encoding="utf-8")
    _git(pusher, "add", "app.py")
    _git(pusher, "commit", "-m", "bad health")
    _git(pusher, "push", "origin", "main")
    c2 = _git(pusher, "rev-parse", "HEAD")

    stop_calls = 0
    orig_stop = ops.stop_services

    def _fail_rollback_stop(units: list[str], timeout_s: int) -> tuple[bool, str]:
        nonlocal stop_calls
        stop_calls += 1
        if stop_calls == 2:
            # Verify failed_commit and recovery_commit are ALREADY persisted before rollback stop/reset!
            saved = deploy.read_json(cfg.persistent_state_path)
            assert saved["failed_commit"] == c2
            assert saved["recovery_commit"] == head_before
            return False, "timed out waiting for services to stop: ['radiant-watcher']"
        return orig_stop(units, timeout_s)

    ops.stop_services = _fail_rollback_stop

    assert deploy.tick(cfg, ops=ops) == 1
    # Must NOT have run rollback installer or reset while watcher stop was unconfirmed.
    assert log["installed_commits"] == [c2]
    assert _git(host_repo, "rev-parse", "HEAD") == c2
    pers = deploy.read_json(cfg.persistent_state_path)
    assert pers["failed_commit"] == c2
    assert pers["recovery_commit"] == head_before
    assert pers["last_step"] == "rollback-failed"
    assert any("rollback stop failed" in a["detail"] for a in log["alerts"])


def test_deferred_recovery_sends_warning_alert(tmp_path):
    _, pusher, host_repo, mig1_sha = _init_origin_and_clone(tmp_path)
    cfg = _make_cfg(tmp_path, host_repo)
    ops, log = _make_fake_ops(applied_migrations={"0001_init": mig1_sha}, installer_ok=False)
    log["rollback_installer_ok"] = False

    (pusher / "app.py").write_text("V2 = True\n", encoding="utf-8")
    _git(pusher, "add", "app.py")
    _git(pusher, "commit", "-m", "v2")
    _git(pusher, "push", "origin", "main")
    assert deploy.tick(cfg, ops=ops) == 1

    log["alerts"].clear()
    log["db_ok"] = False
    assert deploy.tick(cfg, ops=ops) == 0
    assert deploy.read_json(cfg.persistent_state_path)["last_step"] == "recovery-draining"
    assert any(a["severity"] == "warning" and "DB probe failed" in a["detail"] for a in log["alerts"])


def test_retry_atomic_claim_preserves_newer_retry_published_during_consumption(tmp_path):
    _, _, host_repo, mig1_sha = _init_origin_and_clone(tmp_path)
    cfg = _make_cfg(tmp_path, host_repo)
    ops, _log = _make_fake_ops(applied_migrations={"0001_init": mig1_sha})

    # Publish retry #1 atomically while a lock is held.
    lock = deploy._FileLock.try_acquire(cfg.deploy_lock_path)
    assert lock is not None
    try:
        assert deploy.cmd_retry(cfg) == 0
        assert cfg.retry_path.exists()
        assert (cfg.retry_path.stat().st_mode & 0o777) == 0o644
    finally:
        lock.release()

    # Simulate a second retry published right after tick claims marker #1 and saves state.
    orig_save = deploy._save_persistent
    published_second = False

    def _publish_second_on_first_save(c: deploy.DeployConfig, state: dict[str, Any]) -> None:
        nonlocal published_second
        orig_save(c, state)
        if not published_second:
            published_second = True
            deploy._publish_marker_atomic(c.retry_path, "second\n", mode=0o644)

    monkey = pytest.MonkeyPatch()
    monkey.setattr(deploy, "_save_persistent", _publish_second_on_first_save)
    try:
        assert deploy.tick(cfg, ops=ops) == 0
    finally:
        monkey.undo()

    # The newer retry marker must survive the unlink of the claimed first marker.
    assert cfg.retry_path.exists()
    assert cfg.retry_path.read_text(encoding="utf-8") == "second\n"


def test_rollback_leaves_round_worker_stopped_when_rollback_commit_lacks_open_scoring_rule(tmp_path):
    """Rollback uses a fresh probe, withholds incompatible round-worker, and restores it on next compatible deploy."""
    _, pusher, host_repo, mig1_sha = _init_origin_and_clone(tmp_path)
    cfg = _make_cfg(tmp_path, host_repo)

    # Commit 1 (v1-only baseline): round/score.py has no v2 rule name.
    (pusher / "round").mkdir(exist_ok=True)
    (pusher / "round" / "score.py").write_text(
        '"""v1 scorer only."""\ndef score_round_entries(e, r):\n    return {}\n',
        encoding="utf-8",
    )
    _git(pusher, "add", "round/score.py")
    _git(pusher, "commit", "-m", "v1 scorer baseline")
    _git(pusher, "push", "origin", "main")
    _git(host_repo, "pull", "--ff-only", "origin", "main")
    v1_commit = _git(host_repo, "rev-parse", "HEAD")

    # Commit 2 (v2-capable target) fails health check and triggers rollback to v1_commit.
    (pusher / "round" / "score.py").write_text(
        'SUPPORTED_SCORING_RULES = {"weighted_quality_speed_cost_v1", "weighted_quality_speed_cost_v2"}\n',
        encoding="utf-8",
    )
    _git(pusher, "add", "round/score.py")
    _git(pusher, "commit", "-m", "v2 scorer target")
    _git(pusher, "push", "origin", "main")
    v2_commit = _git(pusher, "rev-parse", "HEAD")

    ops, log = _make_fake_ops(applied_migrations={"0001_init": mig1_sha}, health_ok=False)
    orig_probe = ops.probe_db
    open_rules: list[str] = []
    probe_calls = 0

    def _dynamic_probe(c: deploy.DeployConfig) -> deploy.DbProbeResult:
        nonlocal probe_calls
        probe_calls += 1
        res = orig_probe(c)
        # Pre-drain probes (calls 1-2) see no v2 campaign yet; a v2 campaign opens
        # before rollback restoration (call 3+) so rollback MUST use a fresh probe!
        if probe_calls >= 3 or open_rules:
            res.open_scoring_rules = ("weighted_quality_speed_cost_v2",)
        return res

    ops.probe_db = _dynamic_probe
    assert deploy._incompatible_open_scoring_rules(cfg, ops, v1_commit, ("weighted_quality_speed_cost_v2",)) == [
        "weighted_quality_speed_cost_v2"
    ]

    # Rollback happens when v2_commit fails health check: other services restart, but
    # radiant-round-worker MUST stay stopped on the v1-only commit and be recorded in deferred_services!
    assert deploy.tick(cfg, ops=ops) == 1
    assert deploy._incompatible_open_scoring_rules(cfg, ops, v2_commit, ("weighted_quality_speed_cost_v2",)) == []
    assert _git(host_repo, "rev-parse", "HEAD") == v1_commit
    assert log["states"]["radiant-round-worker"] == "inactive"
    assert any("radiant-round-worker LEFT STOPPED" in a["detail"] for a in log["alerts"])
    pers = deploy.read_json(cfg.persistent_state_path)
    assert pers["deferred_services"] == ["radiant-round-worker"]
    assert pers["restore_services"] == []

    # Commit 3 (fixed v2-capable target) succeeds -> automatically restores deferred radiant-round-worker!
    open_rules.append("weighted_quality_speed_cost_v2")
    (pusher / "app.py").write_text("FIXED_V2 = True\n", encoding="utf-8")
    _git(pusher, "add", "app.py")
    _git(pusher, "commit", "-m", "v2 scorer healthy")
    _git(pusher, "push", "origin", "main")
    v2_fixed = _git(pusher, "rev-parse", "HEAD")

    log["health_ok"] = True
    assert deploy.tick(cfg, ops=ops) == 0
    assert _git(host_repo, "rev-parse", "HEAD") == v2_fixed
    assert log["states"]["radiant-round-worker"] == "active"
    assert deploy.read_json(cfg.persistent_state_path)["deferred_services"] == []


def test_recovery_defers_round_worker_when_probe_fails(tmp_path):
    """A failed DB probe during pending recovery must NOT approve starting radiant-round-worker."""
    _, pusher, host_repo, mig1_sha = _init_origin_and_clone(tmp_path)
    cfg = _make_cfg(tmp_path, host_repo)

    (pusher / "round").mkdir(exist_ok=True)
    (pusher / "round" / "score.py").write_text(
        '"""v1 scorer only."""\ndef score_round_entries(e, r):\n    return {}\n',
        encoding="utf-8",
    )
    _git(pusher, "add", "round/score.py")
    _git(pusher, "commit", "-m", "v1 baseline")
    _git(pusher, "push", "origin", "main")
    _git(host_repo, "pull", "--ff-only", "origin", "main")
    v1_commit = _git(host_repo, "rev-parse", "HEAD")

    ops, log = _make_fake_ops(applied_migrations={"0001_init": mig1_sha})
    log["states"]["radiant-round-worker"] = "inactive"
    log["db_ok"] = False

    # Simulate interrupted recovery where install already finished but radiant-round-worker
    # still sits in restore_services on the v1 baseline.
    deploy.write_json_atomic(
        cfg.persistent_state_path,
        {
            "schema_version": deploy.SCHEMA_VERSION,
            "verified_commit": v1_commit,
            "recovery_commit": v1_commit,
            "install_recovery_needed": False,
            "caddy_reload_needed": False,
            "api_restart_needed": False,
            "restore_services": ["radiant-round-worker"],
            "restore_caddy": False,
        },
    )

    assert deploy.tick(cfg, ops=ops) == 0
    assert log["states"]["radiant-round-worker"] == "inactive"
    pers = deploy.read_json(cfg.persistent_state_path)
    assert pers["last_step"] == "recovery-draining"
    assert pers["restore_services"] == ["radiant-round-worker"]
    assert pers["recovery_commit"] == v1_commit


def test_rollback_defers_round_worker_when_open_campaign_uses_geometric_metric_aggregation(tmp_path):
    """Rolling back to a v2 commit that lacks metric_aggregation='geometric' must keep
    radiant-round-worker stopped when an active campaign pins geometric metric_aggregation."""
    _, pusher, host_repo, mig1_sha = _init_origin_and_clone(tmp_path)
    cfg = _make_cfg(tmp_path, host_repo)

    # Commit 1: v2 rule + label_aggregation='geometric', but NO metric_aggregation support.
    (pusher / "round").mkdir(exist_ok=True)
    (pusher / "round" / "score.py").write_text(
        'SUPPORTED_SCORING_RULES = frozenset({"weighted_quality_speed_cost_v1", "weighted_quality_speed_cost_v2"})\n',
        encoding="utf-8",
    )
    (pusher / "round" / "quality.py").write_text(
        'def compute_entry_quality():\n'
        '    if label_aggregation not in ("arithmetic", "geometric"):\n'
        '        raise ValueError("bad")\n',
        encoding="utf-8",
    )
    _git(pusher, "add", "round/score.py", "round/quality.py")
    _git(pusher, "commit", "-m", "v2 without metric_aggregation")
    _git(pusher, "push", "origin", "main")
    _git(host_repo, "pull", "--ff-only", "origin", "main")
    pre_geom_commit = _git(host_repo, "rev-parse", "HEAD")

    # Commit 2: adds metric_aggregation='geometric' support.
    (pusher / "round" / "quality.py").write_text(
        'def compute_entry_quality():\n'
        '    if metric_aggregation not in ("arithmetic", "geometric"):\n'
        '        raise ValueError("bad")\n'
        '    if label_aggregation not in ("arithmetic", "geometric"):\n'
        '        raise ValueError("bad")\n',
        encoding="utf-8",
    )
    _git(pusher, "add", "round/quality.py")
    _git(pusher, "commit", "-m", "add geometric metric_aggregation")
    _git(pusher, "push", "origin", "main")
    geom_commit = _git(pusher, "rev-parse", "HEAD")

    # Verify _parse_probe_json parses open_scoring_features cleanly.
    parsed = deploy._parse_probe_json(
        '{"ok": true, "open_scoring_rules": ["weighted_quality_speed_cost_v2"], '
        '"open_scoring_features": ["metric_aggregation=geometric", "label_aggregation=geometric"]}'
    )
    assert parsed.ok
    assert parsed.open_scoring_features == ("label_aggregation=geometric", "metric_aggregation=geometric")

    ops, log = _make_fake_ops(applied_migrations={"0001_init": mig1_sha}, health_ok=False)
    orig_probe = ops.probe_db
    probe_calls = 0

    def _dynamic_probe(c: deploy.DeployConfig) -> deploy.DbProbeResult:
        nonlocal probe_calls
        probe_calls += 1
        res = orig_probe(c)
        res.open_scoring_rules = ("weighted_quality_speed_cost_v2",)
        res.open_scoring_features = ("label_aggregation=geometric", "metric_aggregation=geometric")
        return res

    ops.probe_db = _dynamic_probe

    # Pre-geometric v2 commit rejects metric_aggregation=geometric even though rule name is v2!
    assert deploy._incompatible_open_scoring_rules(
        cfg, ops, pre_geom_commit, ("weighted_quality_speed_cost_v2",),
        ("label_aggregation=geometric", "metric_aggregation=geometric"),
    ) == ["metric_aggregation=geometric"]

    # Rollback on failed health check must leave radiant-round-worker stopped on pre_geom_commit!
    assert deploy.tick(cfg, ops=ops) == 1
    assert deploy._incompatible_open_scoring_rules(
        cfg, ops, geom_commit, ("weighted_quality_speed_cost_v2",),
        ("label_aggregation=geometric", "metric_aggregation=geometric"),
    ) == []
    # Unknown future feature is also rejected fail-closed.
    assert deploy._incompatible_open_scoring_rules(
        cfg, ops, geom_commit, ("weighted_quality_speed_cost_v2",),
        ("metric_aggregation=harmonic",),
    ) == ["metric_aggregation=harmonic"]
    # Pre-log_ratio commit rejects efficiency_scaling=log_ratio fail-closed.
    assert deploy._incompatible_open_scoring_rules(
        cfg, ops, geom_commit, ("weighted_quality_speed_cost_v2",),
        ("efficiency_scaling=log_ratio",),
    ) == ["efficiency_scaling=log_ratio"]
    assert _git(host_repo, "rev-parse", "HEAD") == pre_geom_commit
    assert log["states"]["radiant-round-worker"] == "inactive"
    assert deploy.read_json(cfg.persistent_state_path)["deferred_services"] == ["radiant-round-worker"]

    # Fixed healthy geometric commit restores radiant-round-worker automatically.
    (pusher / "app.py").write_text("FIXED_GEOM = True\n", encoding="utf-8")
    _git(pusher, "add", "app.py")
    _git(pusher, "commit", "-m", "healthy geometric commit")
    _git(pusher, "push", "origin", "main")
    log["health_ok"] = True
    assert deploy.tick(cfg, ops=ops) == 0
    assert log["states"]["radiant-round-worker"] == "active"
    assert deploy.read_json(cfg.persistent_state_path)["deferred_services"] == []


def test_rollback_defers_round_worker_when_open_campaign_uses_min_overtake_pauroc_gain(tmp_path):
    """Rolling back to a commit lacking min_overtake_pauroc_gain enforcement must defer radiant-round-worker."""
    _, pusher, host_repo, mig1_sha = _init_origin_and_clone(tmp_path)
    cfg = _make_cfg(tmp_path, host_repo)

    (pusher / "round").mkdir(exist_ok=True)
    (pusher / "round" / "score.py").write_text(
        'SUPPORTED_SCORING_RULES = frozenset({"weighted_quality_speed_cost_v1", "weighted_quality_speed_cost_v2"})\n',
        encoding="utf-8",
    )
    (pusher / "round" / "rank.py").write_text("def rank_round(entries, scored, *, overtake_epsilon=0.01): pass\n", encoding="utf-8")
    (pusher / "round" / "runner.py").write_text("def execute_round(): rank_round([], {})\n", encoding="utf-8")
    _git(pusher, "add", "round/score.py", "round/rank.py", "round/runner.py")
    _git(pusher, "commit", "-m", "v2 without min_overtake_pauroc_gain")
    _git(pusher, "push", "origin", "main")
    _git(host_repo, "pull", "--ff-only", "origin", "main")
    pre_gate_commit = _git(host_repo, "rev-parse", "HEAD")

    (pusher / "round" / "rank.py").write_text(
        "def rank_round(entries, scored, *, overtake_epsilon=0.01, min_overtake_pauroc_gain=0.0): pass\n",
        encoding="utf-8",
    )
    (pusher / "round" / "runner.py").write_text(
        "def execute_round(): rank_round([], {}, min_overtake_pauroc_gain=0.01)\n",
        encoding="utf-8",
    )
    _git(pusher, "add", "round/rank.py", "round/runner.py")
    _git(pusher, "commit", "-m", "add min_overtake_pauroc_gain")
    _git(pusher, "push", "origin", "main")
    gate_commit = _git(pusher, "rev-parse", "HEAD")
    _git(host_repo, "fetch", "origin")

    ops, log = _make_fake_ops(applied_migrations={"0001_init": mig1_sha}, health_ok=False)
    orig_probe = ops.probe_db

    def _dynamic_probe(c: deploy.DeployConfig) -> deploy.DbProbeResult:
        res = orig_probe(c)
        res.open_scoring_rules = ("weighted_quality_speed_cost_v2",)
        res.open_scoring_features = ("min_overtake_pauroc_gain=positive",)
        return res

    ops.probe_db = _dynamic_probe

    assert deploy._incompatible_open_scoring_rules(
        cfg, ops, pre_gate_commit, ("weighted_quality_speed_cost_v2",), ("min_overtake_pauroc_gain=positive",)
    ) == ["min_overtake_pauroc_gain=positive"]
    assert deploy._incompatible_open_scoring_rules(
        cfg, ops, gate_commit, ("weighted_quality_speed_cost_v2",), ("min_overtake_pauroc_gain=positive",)
    ) == []

    # Failed health check rolls back to pre_gate_commit and keeps radiant-round-worker stopped.
    assert deploy.tick(cfg, ops=ops) == 1
    assert _git(host_repo, "rev-parse", "HEAD") == pre_gate_commit
    assert log["states"]["radiant-round-worker"] == "inactive"
    assert deploy.read_json(cfg.persistent_state_path)["deferred_services"] == ["radiant-round-worker"]


def test_post_drain_probe_blocks_deploy_when_gain_campaign_opens_during_drain(tmp_path):
    """If a min_overtake_pauroc_gain campaign opens after the pre-drain probe, post-drain re-check must block apply."""
    _, pusher, host_repo, mig1_sha = _init_origin_and_clone(tmp_path)
    cfg = _make_cfg(tmp_path, host_repo)

    (pusher / "round").mkdir(exist_ok=True)
    (pusher / "round" / "score.py").write_text(
        'SUPPORTED_SCORING_RULES = frozenset({"weighted_quality_speed_cost_v1", "weighted_quality_speed_cost_v2"})\n',
        encoding="utf-8",
    )
    (pusher / "round" / "rank.py").write_text("def rank_round(entries, scored, *, overtake_epsilon=0.01): pass\n", encoding="utf-8")
    (pusher / "round" / "runner.py").write_text("def execute_round(): rank_round([], {})\n", encoding="utf-8")
    _git(pusher, "add", "round/score.py", "round/rank.py", "round/runner.py")
    _git(pusher, "commit", "-m", "v2 without min_overtake_pauroc_gain")
    _git(pusher, "push", "origin", "main")
    _git(host_repo, "pull", "--ff-only", "origin", "main")
    head_before = _git(host_repo, "rev-parse", "HEAD")

    # Advance origin with another commit still lacking min_overtake_pauroc_gain.
    (pusher / "app.py").write_text("NO_GATE_YET = True\n", encoding="utf-8")
    _git(pusher, "add", "app.py")
    _git(pusher, "commit", "-m", "unrelated change without gate")
    _git(pusher, "push", "origin", "main")

    ops, log = _make_fake_ops(applied_migrations={"0001_init": mig1_sha}, health_ok=True)
    orig_probe = ops.probe_db
    probe_count = 0

    def _race_probe(c: deploy.DeployConfig) -> deploy.DbProbeResult:
        nonlocal probe_count
        probe_count += 1
        res = orig_probe(c)
        if probe_count >= 2:
            res.open_scoring_rules = ("weighted_quality_speed_cost_v2",)
            res.open_scoring_features = ("min_overtake_pauroc_gain=positive",)
        return res

    ops.probe_db = _race_probe

    assert deploy.tick(cfg, ops=ops) == 0
    assert probe_count == 2
    assert _git(host_repo, "rev-parse", "HEAD") == head_before
    assert log["installed_commits"] == []
    assert deploy.read_json(cfg.runtime_state_path)["phase"] == "idle"
    assert deploy.read_json(cfg.persistent_state_path)["last_step"] == "unsupported-scoring-rules"


def test_rollback_defers_both_workers_when_open_campaign_is_batch_free(tmp_path):
    """M-1 regression: rolling back to a pre-batch-free commit when an active campaign omits
    harness.max_batch_size must defer BOTH radiant-round-worker and radiant-worker, while
    matching the REAL campaign/models.py + radiant_sdk/{checks,coordinator}.py layout."""
    repo_root = Path(__file__).resolve().parents[2]
    _, pusher, host_repo, mig1_sha = _init_origin_and_clone(tmp_path)
    cfg = _make_cfg(tmp_path, host_repo)

    # Pre-PR #63 commit: validate_harness unconditionally required/injected max_batch_size
    # and radiant_sdk/checks.py indexed harness["max_batch_size"].
    (pusher / "campaign").mkdir(exist_ok=True)
    (pusher / "campaign" / "models.py").write_text(
        'def validate_harness(value):\n    return {"max_batch_size": v.get("max_batch_size", 5)}\n',
        encoding="utf-8",
    )
    (pusher / "radiant_sdk").mkdir(exist_ok=True)
    (pusher / "radiant_sdk" / "checks.py").write_text(
        'def check_hw(harness):\n    return harness["max_batch_size"]\n',
        encoding="utf-8",
    )
    (pusher / "round").mkdir(exist_ok=True)
    (pusher / "round" / "score.py").write_text(
        'SUPPORTED_SCORING_RULES = frozenset({"weighted_quality_speed_cost_v1", "weighted_quality_speed_cost_v2"})\n',
        encoding="utf-8",
    )
    _git(pusher, "add", "campaign/models.py", "radiant_sdk/checks.py", "round/score.py")
    _git(pusher, "commit", "-m", "pre batch-free commit")
    _git(pusher, "push", "origin", "main")
    _git(host_repo, "pull", "--ff-only", "origin", "main")
    pre_bf_commit = _git(host_repo, "rev-parse", "HEAD")

    # PR #63+ commit using the REAL source files from this repository.
    (pusher / "campaign" / "models.py").write_text(
        (repo_root / "campaign" / "models.py").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (pusher / "radiant_sdk" / "checks.py").write_text(
        (repo_root / "radiant_sdk" / "checks.py").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (pusher / "radiant_sdk" / "coordinator.py").write_text(
        (repo_root / "radiant_sdk" / "coordinator.py").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    _git(pusher, "add", "campaign/models.py", "radiant_sdk/checks.py", "radiant_sdk/coordinator.py")
    _git(pusher, "commit", "-m", "batch-free single-image harness (real source)")
    _git(pusher, "push", "origin", "main")
    bf_commit = _git(pusher, "rev-parse", "HEAD")
    _git(host_repo, "fetch", "origin")

    ops, log = _make_fake_ops(applied_migrations={"0001_init": mig1_sha}, health_ok=False)
    orig_probe = ops.probe_db

    def _bf_probe(c: deploy.DeployConfig) -> deploy.DbProbeResult:
        res = orig_probe(c)
        res.open_scoring_rules = ("weighted_quality_speed_cost_v2",)
        res.open_scoring_features = ("harness_batch_free=true",)
        return res

    ops.probe_db = _bf_probe

    assert deploy._incompatible_open_scoring_rules(
        cfg, ops, pre_bf_commit, ("weighted_quality_speed_cost_v2",), ("harness_batch_free=true",)
    ) == ["harness_batch_free=true"]
    assert deploy._incompatible_open_scoring_rules(
        cfg, ops, bf_commit, ("weighted_quality_speed_cost_v2",), ("harness_batch_free=true",)
    ) == []

    # Failed health check rolls back to pre_bf_commit and leaves BOTH workers stopped.
    assert deploy.tick(cfg, ops=ops) == 1
    assert _git(host_repo, "rev-parse", "HEAD") == pre_bf_commit
    assert log["states"]["radiant-round-worker"] == "inactive"
    assert log["states"]["radiant-worker"] == "inactive"
    assert set(deploy.read_json(cfg.persistent_state_path)["deferred_services"]) == {
        "radiant-round-worker",
        "radiant-worker",
    }


def test_interrupted_rollback_persists_round_worker_exclusion_from_restore_services(tmp_path, monkeypatch):
    """If rollback fails or is interrupted after the installer downgrades deploy.py,
    radiant-round-worker must already be removed from persisted restore_services so a
    downgraded coordinator cannot restart an incompatible worker on the next tick."""
    _, pusher, host_repo, mig1_sha = _init_origin_and_clone(tmp_path)
    cfg = _make_cfg(tmp_path, host_repo)

    (pusher / "round").mkdir(exist_ok=True)
    (pusher / "round" / "score.py").write_text(
        'SUPPORTED_SCORING_RULES = frozenset({"weighted_quality_speed_cost_v1", "weighted_quality_speed_cost_v2"})\n',
        encoding="utf-8",
    )
    _git(pusher, "add", "round/score.py")
    _git(pusher, "commit", "-m", "v2 linear-only commit")
    _git(pusher, "push", "origin", "main")
    _git(host_repo, "pull", "--ff-only", "origin", "main")
    pre_log_commit = _git(host_repo, "rev-parse", "HEAD")

    (pusher / "round" / "score.py").write_text(
        'SUPPORTED_SCORING_RULES = frozenset({"weighted_quality_speed_cost_v1", "weighted_quality_speed_cost_v2"})\n'
        'SUPPORTED_EFFICIENCY_SCALINGS = frozenset({"linear", "log_ratio"})\n',
        encoding="utf-8",
    )
    _git(pusher, "add", "round/score.py")
    _git(pusher, "commit", "-m", "v2 log_ratio commit")
    _git(pusher, "push", "origin", "main")
    _git(host_repo, "fetch", "origin")

    ops, log = _make_fake_ops(applied_migrations={"0001_init": mig1_sha}, health_ok=False)
    log["rollback_health_ok"] = False
    orig_probe = ops.probe_db

    def _log_ratio_probe(c: deploy.DeployConfig) -> deploy.DbProbeResult:
        res = orig_probe(c)
        res.open_scoring_rules = ("weighted_quality_speed_cost_v2",)
        res.open_scoring_features = ("efficiency_scaling=log_ratio",)
        return res

    ops.probe_db = _log_ratio_probe

    # Deploy fails health check -> rolls back to pre_log_commit -> rollback installer runs
    # (downgrading deploy.py) and then rollback health check fails, leaving recovery markers persisted.
    assert deploy.tick(cfg, ops=ops) == 1
    assert _git(host_repo, "rev-parse", "HEAD") == pre_log_commit
    persisted = deploy.read_json(cfg.persistent_state_path)
    assert persisted["last_step"] == "rollback-failed"
    assert "radiant-round-worker" not in persisted["restore_services"]
    assert persisted["deferred_services"] == ["radiant-round-worker"]
    assert log["states"]["radiant-round-worker"] == "inactive"

    # Simulate the next tick running on a downgraded base coordinator that omits
    # efficiency_scaling from its compatibility check: recovery must still NOT restart
    # radiant-round-worker because it was already removed from restore_services.
    log["health_ok"] = True
    log["rollback_health_ok"] = True
    monkeypatch.setattr(deploy, "_incompatible_open_scoring_rules", lambda *_a, **_k: [])
    assert deploy.tick(cfg, ops=ops) == 0
    assert log["states"]["radiant-round-worker"] == "inactive"
    assert log["states"]["radiant-api"] == "active"
    persisted_after = deploy.read_json(cfg.persistent_state_path)
    assert persisted_after["restore_services"] == []
    assert persisted_after["deferred_services"] == ["radiant-round-worker"]

    # Pushing a healthy log_ratio commit automatically restores radiant-round-worker from deferred_services.
    (pusher / "app.py").write_text("HEALTHY_LOG_RATIO = True\n", encoding="utf-8")
    _git(pusher, "add", "app.py")
    _git(pusher, "commit", "-m", "healthy log_ratio commit")
    _git(pusher, "push", "origin", "main")
    assert deploy.tick(cfg, ops=ops) == 0
    assert log["states"]["radiant-round-worker"] == "active"
    assert deploy.read_json(cfg.persistent_state_path)["deferred_services"] == []


def test_pending_recovery_persists_round_worker_exclusion_before_installer(tmp_path, monkeypatch):
    """During pending recovery to an incompatible commit, radiant-round-worker must be
    excluded from persisted restore_services BEFORE run_installer can downgrade deploy.py."""
    _, pusher, host_repo, mig1_sha = _init_origin_and_clone(tmp_path)
    cfg = _make_cfg(tmp_path, host_repo)

    (pusher / "round").mkdir(exist_ok=True)
    (pusher / "round" / "score.py").write_text(
        'SUPPORTED_SCORING_RULES = frozenset({"weighted_quality_speed_cost_v1", "weighted_quality_speed_cost_v2"})\n',
        encoding="utf-8",
    )
    _git(pusher, "add", "round/score.py")
    _git(pusher, "commit", "-m", "v2 linear-only commit")
    _git(pusher, "push", "origin", "main")
    _git(host_repo, "pull", "--ff-only", "origin", "main")
    pre_log_commit = _git(host_repo, "rev-parse", "HEAD")

    (pusher / "round" / "score.py").write_text(
        'SUPPORTED_SCORING_RULES = frozenset({"weighted_quality_speed_cost_v1", "weighted_quality_speed_cost_v2"})\n'
        'SUPPORTED_EFFICIENCY_SCALINGS = frozenset({"linear", "log_ratio"})\n',
        encoding="utf-8",
    )
    _git(pusher, "add", "round/score.py")
    _git(pusher, "commit", "-m", "v2 log_ratio commit")
    _git(pusher, "push", "origin", "main")
    _git(host_repo, "pull", "--ff-only", "origin", "main")
    log_commit = _git(host_repo, "rev-parse", "HEAD")

    # Seed persisted state as if an earlier rollback failed before reset/install completed,
    # leaving radiant-round-worker in restore_services and recovery_commit pointing at pre_log_commit.
    cfg.state_dir.mkdir(parents=True, exist_ok=True)
    deploy._save_persistent(
        cfg,
        {
            **deploy._load_persistent(cfg),
            "verified_commit": pre_log_commit,
            "failed_commit": log_commit,
            "recovery_commit": pre_log_commit,
            "install_recovery_needed": True,
            "restore_services": ["radiant-api", "radiant-round-worker"],
            "deferred_services": [],
        },
    )

    ops, log = _make_fake_ops(applied_migrations={"0001_init": mig1_sha}, health_ok=True)
    orig_probe = ops.probe_db

    def _log_ratio_probe(c: deploy.DeployConfig) -> deploy.DbProbeResult:
        res = orig_probe(c)
        res.open_scoring_rules = ("weighted_quality_speed_cost_v2",)
        res.open_scoring_features = ("efficiency_scaling=log_ratio",)
        return res

    ops.probe_db = _log_ratio_probe

    # Interrupt pending recovery inside run_installer (simulating a crash right after
    # the installer replaces deploy.py with the older base coordinator).
    seen_restore_at_install: list[list[str]] = []
    orig_installer = ops.run_installer

    def _interrupting_installer(c: deploy.DeployConfig) -> tuple[bool, str]:
        persisted_now = deploy.read_json(c.persistent_state_path)
        seen_restore_at_install.append(list(persisted_now["restore_services"]))
        return False, "interrupted after coordinator downgrade"

    ops.run_installer = _interrupting_installer

    assert deploy.tick(cfg, ops=ops) == 1
    assert _git(host_repo, "rev-parse", "HEAD") == pre_log_commit
    assert seen_restore_at_install == [["radiant-api"]]
    persisted = deploy.read_json(cfg.persistent_state_path)
    assert "radiant-round-worker" not in persisted["restore_services"]
    assert persisted["deferred_services"] == ["radiant-round-worker"]
    assert log["states"]["radiant-round-worker"] == "inactive"

    # Next tick runs as a downgraded base coordinator (ignoring efficiency_scaling):
    # recovery completes cleanly without ever starting radiant-round-worker.
    ops.run_installer = orig_installer
    monkeypatch.setattr(deploy, "_incompatible_open_scoring_rules", lambda *_a, **_k: [])
    assert deploy.tick(cfg, ops=ops) == 0
    assert log["states"]["radiant-round-worker"] == "inactive"
    assert log["states"]["radiant-api"] == "active"
    assert deploy.read_json(cfg.persistent_state_path)["deferred_services"] == ["radiant-round-worker"]


def test_rollback_guards_anchor_quality_margin_and_efficiency_overtake(tmp_path):
    """Commits lacking anchor_quality_margin or efficiency_overtake must be flagged incompatible."""
    _, pusher, host_repo, mig1_sha = _init_origin_and_clone(tmp_path)
    cfg = _make_cfg(tmp_path, host_repo)

    (pusher / "round").mkdir(exist_ok=True)
    (pusher / "round" / "score.py").write_text(
        'SUPPORTED_SCORING_RULES = frozenset({"weighted_quality_speed_cost_v1", "weighted_quality_speed_cost_v2"})\n',
        encoding="utf-8",
    )
    (pusher / "round" / "rank.py").write_text(
        "def rank_round(entries, scored, *, overtake_epsilon=0.01, min_overtake_pauroc_gain=0.0): pass\n",
        encoding="utf-8",
    )
    (pusher / "round" / "runner.py").write_text(
        "def execute_round(): rank_round([], {}, min_overtake_pauroc_gain=0.01)\n",
        encoding="utf-8",
    )
    _git(pusher, "add", "round/score.py", "round/rank.py", "round/runner.py")
    _git(pusher, "commit", "-m", "before p1 anchor_quality_margin and efficiency_overtake")
    _git(pusher, "push", "origin", "main")
    _git(host_repo, "pull", "--ff-only", "origin", "main")
    old_commit = _git(host_repo, "rev-parse", "HEAD")

    (pusher / "round" / "score.py").write_text(
        'SUPPORTED_SCORING_RULES = frozenset({"weighted_quality_speed_cost_v1", "weighted_quality_speed_cost_v2"})\n'
        "def anchor_quality_margin_for(rule): return rule.get('anchor_quality_margin')\n",
        encoding="utf-8",
    )
    (pusher / "round" / "rank.py").write_text(
        "def rank_round(entries, scored, *, overtake_epsilon=0.01, min_overtake_pauroc_gain=0.0, "
        "require_non_regressing_quality=False, efficiency_overtake=None):\n"
        "    return ('max_label_pauroc_drop', 'max_label_q_drop')\n",
        encoding="utf-8",
    )
    (pusher / "round" / "runner.py").write_text(
        "def execute_round():\n"
        "    return (eligible_label_aurocs, eligible_label_qualities, "
        "rank_round([], {}, min_overtake_pauroc_gain=0.025, require_non_regressing_quality=True, efficiency_overtake=None))\n",
        encoding="utf-8",
    )
    _git(pusher, "add", "round/score.py", "round/rank.py", "round/runner.py")
    _git(pusher, "commit", "-m", "add anchor_quality_margin, require_non_regressing_quality, and efficiency_overtake")
    _git(pusher, "push", "origin", "main")
    new_commit = _git(pusher, "rev-parse", "HEAD")
    _git(host_repo, "fetch", "origin")

    ops, _ = _make_fake_ops(applied_migrations={"0001_init": mig1_sha}, health_ok=True)
    features = (
        "anchor_quality_margin=set",
        "efficiency_overtake=enabled",
        "efficiency_overtake_per_label=enabled",
        "min_overtake_pauroc_gain=positive",
        "require_non_regressing_quality=true",
    )
    assert deploy._incompatible_open_scoring_rules(
        cfg, ops, old_commit, ("weighted_quality_speed_cost_v2",), features
    ) == [
        "anchor_quality_margin=set",
        "efficiency_overtake=enabled",
        "efficiency_overtake_per_label=enabled",
        "require_non_regressing_quality=true",
    ]
    assert deploy._incompatible_open_scoring_rules(
        cfg, ops, new_commit, ("weighted_quality_speed_cost_v2",), features
    ) == []


def test_incompatible_open_scoring_rules_accepts_live_repo_for_testnet_cxr_002() -> None:
    """Live repository files must satisfy every scoring feature pinned by testnet-cxr-002.json,
    including efficiency_overtake_per_label (moved into round/score.py in PR #94) and the
    Path-1 headroom/quality-only pins."""
    repo_root = Path(__file__).resolve().parents[2]

    class _LiveFileOps:
        def run_git(self, _cfg: Any, *args: str) -> subprocess.CompletedProcess[str]:
            assert args[0] == "show" and args[1].startswith("LIVE:")
            rel = args[1].split(":", 1)[1]
            p = repo_root / rel
            if not p.is_file():
                return subprocess.CompletedProcess(["git", *args], 1, stdout="", stderr="missing")
            return subprocess.CompletedProcess(["git", *args], 0, stdout=p.read_text(encoding="utf-8"), stderr="")

    all_002_features = (
        "metric_aggregation=geometric",
        "label_aggregation=geometric",
        "efficiency_scaling=log_ratio",
        "min_overtake_pauroc_gain=positive",
        "min_overtake_error_reduction=set",
        "clinical_overtake_quality_only=true",
        "require_non_regressing_quality=true",
        "anchor_quality_margin=set",
        "efficiency_overtake=enabled",
        "efficiency_overtake_per_label=enabled",
        "harness_batch_free=true",
    )
    assert deploy._incompatible_open_scoring_rules(
        None,  # type: ignore[arg-type]
        _LiveFileOps(),  # type: ignore[arg-type]
        "LIVE",
        ("weighted_quality_speed_cost_v2",),
        all_002_features,
    ) == []

    # Both the preferred psql probe and the Python psycopg fallback probe must emit every
    # open scoring feature checked by _incompatible_open_scoring_rules (preventing probe drift).
    for feat_key in (
        "metric_aggregation",
        "label_aggregation",
        "efficiency_scaling",
        "min_overtake_pauroc_gain",
        "min_overtake_error_reduction",
        "clinical_overtake_quality_only",
        "require_non_regressing_quality",
        "anchor_quality_margin",
        "efficiency_overtake",
        "efficiency_overtake_per_label",
        "harness_batch_free",
    ):
        assert f"'{feat_key}=" in deploy._PSQL_PROBE_SQL, f"missing {feat_key} in _PSQL_PROBE_SQL"
        assert f'"{feat_key}"' in deploy._DB_PROBE_CODE, f"missing {feat_key} in _DB_PROBE_CODE"





