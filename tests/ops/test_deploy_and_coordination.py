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
