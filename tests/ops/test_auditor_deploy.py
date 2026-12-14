"""Focused tests for the minimal 60s auditor auto-updater (`ops/auditor_deploy.py`)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

from ops import auditor_deploy as ad

REPO_ROOT = Path(__file__).resolve().parents[2]


def _git_env() -> dict[str, str]:
    return {
        **ad._clean_git_env(),
        "GIT_AUTHOR_NAME": "RADiant Test",
        "GIT_AUTHOR_EMAIL": "test@radiant.local",
        "GIT_COMMITTER_NAME": "RADiant Test",
        "GIT_COMMITTER_EMAIL": "test@radiant.local",
    }


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(cwd), *args], capture_output=True, text=True, check=True, env=_git_env()
    ).stdout.strip()


def _setup_repos(tmp_path: Path) -> tuple[Path, Path, str]:
    bare, author, repo = tmp_path / "origin.git", tmp_path / "author", tmp_path / "auditor"
    bare.mkdir()
    _git(bare, "init", "--bare", "-b", "main")
    env = _git_env()
    subprocess.run(["git", "clone", str(bare), str(author)], check=True, capture_output=True, env=env)
    _git(author, "checkout", "-B", "main")
    (author / "scripts").mkdir()
    (author / "scripts" / "auditor.py").write_text("V = 1\n", encoding="utf-8")
    (author / "uv.lock").write_text("v = 1\n", encoding="utf-8")
    _git(author, "add", "-A")
    _git(author, "commit", "-m", "init")
    _git(author, "push", "-u", "origin", "main")
    c1 = _git(author, "rev-parse", "HEAD")

    subprocess.run(["git", "clone", "-b", "main", str(bare), str(repo)], check=True, capture_output=True, env=env)
    py = repo / ".venv" / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    py.chmod(0o755)
    return author, repo, c1


def _push(author: Path, files: dict[str, str], msg: str) -> str:
    for rel, content in files.items():
        p = author / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    _git(author, "add", "-A")
    _git(author, "commit", "-m", msg)
    _git(author, "push", "origin", "main")
    return _git(author, "rev-parse", "HEAD")


def test_noop_and_fast_forward_pull_with_conditional_sync(tmp_path: Path) -> None:
    author, repo, _c1 = _setup_repos(tmp_path)
    state = tmp_path / "state"
    syncs: list[str] = []
    restarts: list[str] = []

    def sync_fn(r: Path):
        syncs.append(_git(r, "rev-parse", "HEAD"))
        return True, ""

    def restart_fn(r: Path, *_a):
        restarts.append(_git(r, "rev-parse", "HEAD"))
        return True, ""

    kw = dict(repo=repo, state_dir=state, sync_fn=sync_fn, smoke_fn=lambda _r: (True, ""), restart_fn=restart_fn)

    assert ad.tick(**kw) == 0
    assert syncs == [] and restarts == []

    c2 = _push(author, {"scripts/auditor.py": "V = 2\n"}, "code change")
    assert ad.tick(**kw) == 0
    assert _git(repo, "rev-parse", "HEAD") == c2
    assert syncs == [] and restarts == [c2]
    assert not (state / "auditor-deploy.pending").exists()

    c3 = _push(author, {"uv.lock": "v = 2\n"}, "dep change")
    assert ad.tick(**kw) == 0
    assert _git(repo, "rev-parse", "HEAD") == c3
    assert syncs == [c3] and restarts == [c2, c3]


def test_rollback_on_failure_and_skips_failed_commit_until_newer(tmp_path: Path) -> None:
    author, repo, c1 = _setup_repos(tmp_path)
    state = tmp_path / "state"
    restarts: list[str] = []
    c2 = _push(author, {"scripts/auditor.py": "V = 2\n"}, "broken")

    def smoke_fn(r: Path):
        return (False, "SyntaxError") if _git(r, "rev-parse", "HEAD") == c2 else (True, "")

    def restart_fn(r: Path, *_a):
        restarts.append(_git(r, "rev-parse", "HEAD"))
        return True, ""

    kw = dict(repo=repo, state_dir=state, sync_fn=lambda _r: (True, ""), smoke_fn=smoke_fn, restart_fn=restart_fn)

    assert ad.tick(**kw) == 1
    assert _git(repo, "rev-parse", "HEAD") == c1
    assert restarts == [c1]
    assert not (state / "auditor-deploy.pending").exists()

    restarts.clear()
    assert ad.tick(**kw) == 0
    assert restarts == []

    c3 = _push(author, {"scripts/auditor.py": "V = 3\n"}, "fixed")
    assert ad.tick(**kw) == 0
    assert _git(repo, "rev-parse", "HEAD") == c3
    assert restarts == [c3]


def test_interrupted_apply_and_incomplete_rollback_recover_on_next_tick(tmp_path: Path) -> None:
    author, repo, c1 = _setup_repos(tmp_path)
    state = tmp_path / "state"
    state.mkdir()
    c2 = _push(author, {"scripts/auditor.py": "V = 2\n"}, "c2")

    # 1. Simulate crash right after git merge --ff-only (HEAD == c2, pending apply still on disk).
    _git(repo, "fetch", "origin", "main")
    _git(repo, "merge", "--ff-only", c2)
    (state / "auditor-deploy.pending").write_text(
        json.dumps({"mode": "apply", "rollback": c1, "target": c2, "need_sync": True, "changed": ["uv.lock"]}),
        encoding="utf-8",
    )
    syncs: list[str] = []
    restarts: list[str] = []
    assert (
        ad.tick(
            repo=repo,
            state_dir=state,
            sync_fn=lambda r: (syncs.append(_git(r, "rev-parse", "HEAD")) or True, ""),
            smoke_fn=lambda _r: (True, ""),
            restart_fn=lambda r, *_a: (restarts.append(_git(r, "rev-parse", "HEAD")) or True, ""),
        )
        == 0
    )
    assert syncs == [c2] and restarts == [c2]
    assert not (state / "auditor-deploy.pending").exists()

    # 2. Simulate self-refresh failure + transient rollback restart failure -> next tick retries rollback cleanly.
    c3 = _push(author, {"scripts/auditor.py": "V = 3\n"}, "c3")
    fail_rb_restart = {"fail": True}
    restarts.clear()

    def _restart_flaky(r: Path, *_a):
        head = _git(r, "rev-parse", "HEAD")
        restarts.append(head)
        if fail_rb_restart["fail"]:
            return False, "pm2 temporary error"
        return True, ""

    assert (
        ad.tick(
            repo=repo,
            state_dir=state,
            sync_fn=lambda _r: (True, ""),
            smoke_fn=lambda _r: (True, ""),
            refresh_fn=lambda r, _c: (False, "disk full") if _git(r, "rev-parse", "HEAD") == c3 else (True, ""),
            restart_fn=_restart_flaky,
        )
        == 1
    )
    assert _git(repo, "rev-parse", "HEAD") == c2
    assert (state / "auditor-deploy.pending").is_file()
    assert (state / "auditor-deploy.failed").read_text(encoding="utf-8").strip() == c3

    # Next tick finishes the pending rollback once pm2 recovers, then subsequent ticks skip c3.
    fail_rb_restart["fail"] = False
    restarts.clear()
    assert (
        ad.tick(
            repo=repo,
            state_dir=state,
            sync_fn=lambda _r: (True, ""),
            smoke_fn=lambda _r: (True, ""),
            refresh_fn=lambda _r, _c: (True, ""),
            restart_fn=_restart_flaky,
        )
        == 0
    )
    assert restarts == [c2]
    assert not (state / "auditor-deploy.pending").exists()


def test_skips_dirty_worktree_wrong_branch_and_non_fast_forward(tmp_path: Path) -> None:
    author, repo, _c1 = _setup_repos(tmp_path)
    state = tmp_path / "state"
    _push(author, {"scripts/auditor.py": "V = 2\n"}, "remote")
    kw = dict(repo=repo, state_dir=state, sync_fn=lambda _r: (True, ""), smoke_fn=lambda _r: (True, ""), restart_fn=lambda *_a: (True, ""))

    (repo / "scripts" / "auditor.py").write_text("DIRTY\n", encoding="utf-8")
    assert ad.tick(**kw) == 0
    _git(repo, "checkout", "--", "scripts/auditor.py")

    _git(repo, "checkout", "-b", "other")
    assert ad.tick(**kw) == 0
    _git(repo, "checkout", "main")

    (repo / "scripts" / "auditor.py").write_text("LOCAL\n", encoding="utf-8")
    _git(repo, "add", "scripts/auditor.py")
    _git(repo, "commit", "-m", "diverge")
    diverged = _git(repo, "rev-parse", "HEAD")
    assert ad.tick(**kw) == 0
    assert _git(repo, "rev-parse", "HEAD") == diverged


def test_install_auditor_timer_script(tmp_path: Path) -> None:
    fake_home = tmp_path / "home"
    fake_bin = tmp_path / "bin"
    fake_home.mkdir()
    fake_bin.mkdir()
    fake_pm2 = fake_bin / "pm2"
    fake_pm2.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_pm2.chmod(0o755)
    env = {
        **ad._clean_git_env(),
        "HOME": str(fake_home),
        "PATH": f"{fake_bin}:{os.environ.get('PATH', '')}",
        "DBUS_SESSION_BUS_ADDRESS": "",
        "XDG_RUNTIME_DIR": str(tmp_path / "empty"),
    }
    subprocess.run(
        ["bash", str(REPO_ROOT / "ops" / "install_auditor_timer.sh"), "--service", "my-aud"],
        env=env, check=True, capture_output=True, text=True,
    )
    assert (fake_home / ".local/bin/radiant-auditor-deploy").is_file()
    assert (fake_home / ".config/systemd/user/radiant-auditor-deploy.timer").is_file()
    assert (fake_home / ".config/systemd/user/radiant-auditor-deploy.service").is_file()
    env_text = (fake_home / ".config/radiant/auditor-deploy.env").read_text(encoding="utf-8")
    assert f"RADIANT_AUDITOR_REPO={REPO_ROOT}" in env_text
    assert "RADIANT_AUDITOR_MANAGER=pm2" in env_text
    assert "RADIANT_AUDITOR_SERVICE=my-aud" in env_text
    assert f"RADIANT_AUDITOR_PM2_BIN={fake_pm2}" in env_text
    path_line = next(ln for ln in env_text.splitlines() if ln.startswith("PATH="))
    assert str(fake_bin) in path_line[len("PATH="):].split(":")
