#!/usr/bin/env python3
"""Minimal 60-second pull-based auto-updater for RADiant auditor validators.

Stdlib-only so it can run out-of-repo (``~/.local/bin/radiant-auditor-deploy``)
under system ``python3`` without being affected by ``git merge`` or ``uv sync``.
"""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

DEP_FILES = frozenset({"pyproject.toml", "uv.lock"})
_GIT_ENV_SCRUB = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_COMMON_DIR",
    "GIT_INDEX_FILE",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
)


def _clean_git_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k not in _GIT_ENV_SCRUB}


def _run(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    timeout: int = 120,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
    )


def _git(repo: Path, *args: str, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    return _run(["git", "-C", str(repo), *args], timeout=timeout, env=_clean_git_env())


def _find_uv() -> str:
    explicit = (os.environ.get("RADIANT_AUDITOR_UV_BIN") or "").strip()
    if explicit:
        return explicit
    for cand in (shutil.which("uv"), str(Path.home() / ".local/bin/uv"), "/usr/local/bin/uv"):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return "uv"


def _uv_sync(repo: Path) -> tuple[bool, str]:
    cmd = [_find_uv(), "sync", "--python", "3.12", "--frozen", "--extra", "chain"]
    try:
        proc = _run(cmd, cwd=repo, timeout=600)
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)
    if proc.returncode != 0:
        return False, (proc.stderr or proc.stdout).strip()[-400:]
    return True, ""


def _smoke_check(repo: Path) -> tuple[bool, str]:
    py = repo / ".venv" / "bin" / "python"
    if not py.is_file():
        return False, f"missing venv python: {py}"
    try:
        proc = _run([str(py), "-c", "import scripts.auditor"], cwd=repo, timeout=30)
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)
    if proc.returncode != 0:
        return False, (proc.stderr or proc.stdout).strip()[-400:]
    return True, ""


def _find_pm2() -> str:
    explicit = (os.environ.get("RADIANT_AUDITOR_PM2_BIN") or "").strip()
    if explicit:
        return explicit
    return shutil.which("pm2") or "pm2"


def _restart(repo: Path, manager: str, service: str, restart_cmd: str) -> tuple[bool, str]:
    try:
        if restart_cmd:
            proc = _run(["bash", "-lc", restart_cmd], cwd=repo, timeout=90)
        elif manager == "systemd-user":
            proc = _run(["systemctl", "--user", "restart", service], timeout=90)
        elif manager == "systemd-system":
            proc = _run(["systemctl", "restart", service], timeout=90)
        else:
            proc = _run([_find_pm2(), "restart", service], timeout=90)
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)
    if proc.returncode != 0:
        return False, (proc.stderr or proc.stdout).strip()[-400:]
    return True, ""


def _self_refresh(repo: Path, changed: list[str]) -> tuple[bool, str]:
    if "ops/auditor_deploy.py" not in changed:
        return True, ""
    src = repo / "ops" / "auditor_deploy.py"
    dst = Path.home() / ".local" / "bin" / "radiant-auditor-deploy"
    if not src.is_file() or not dst.is_file() or src.resolve() == dst.resolve():
        return True, ""
    tmp = ""
    try:
        fd, tmp = tempfile.mkstemp(prefix=".radiant-auditor-deploy.", dir=str(dst.parent))
        with os.fdopen(fd, "wb") as f:
            f.write(src.read_bytes())
        os.chmod(tmp, 0o755)
        os.replace(tmp, dst)
        return True, ""
    except OSError as exc:
        if tmp:
            try:
                os.unlink(tmp)
            except OSError:
                pass
        return False, f"self-refresh failed: {exc}"


def _write_json(path: Path, payload: dict) -> None:
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f)
            f.write("\n")
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _read_json(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _run_rollback(
    repo: Path,
    rollback: str,
    *,
    need_sync: bool,
    changed: list[str],
    manager: str,
    service: str,
    restart_cmd: str,
    sync_fn,
    restart_fn,
    refresh_fn,
) -> tuple[bool, str]:
    res = _git(repo, "reset", "--hard", rollback)
    if res.returncode != 0:
        return False, f"git reset failed: {res.stderr.strip()}"
    if need_sync:
        ok, err = sync_fn(repo)
        if not ok:
            return False, f"rollback sync failed: {err}"
    ok, err = refresh_fn(repo, changed)
    if not ok:
        return False, f"rollback refresh failed: {err}"
    ok, err = restart_fn(repo, manager, service, restart_cmd)
    if not ok:
        return False, f"rollback restart failed: {err}"
    return True, ""


def tick(
    *,
    repo: Path | None = None,
    remote: str | None = None,
    branch: str | None = None,
    manager: str | None = None,
    service: str | None = None,
    restart_cmd: str | None = None,
    state_dir: Path | None = None,
    sync_fn=_uv_sync,
    smoke_fn=_smoke_check,
    restart_fn=_restart,
    refresh_fn=_self_refresh,
) -> int:
    repo = (repo or Path(os.environ.get("RADIANT_AUDITOR_REPO") or "~/RADiant-subnet")).expanduser()
    remote = (remote or os.environ.get("RADIANT_AUDITOR_REMOTE") or "origin").strip()
    branch = (branch or os.environ.get("RADIANT_AUDITOR_BRANCH") or "main").strip()
    manager = (manager or os.environ.get("RADIANT_AUDITOR_MANAGER") or "pm2").strip().lower()
    service = (service or os.environ.get("RADIANT_AUDITOR_SERVICE") or "radiant-auditor").strip()
    restart_cmd = (restart_cmd if restart_cmd is not None else os.environ.get("RADIANT_AUDITOR_RESTART_CMD") or "").strip()
    state_dir = (state_dir or Path(os.environ.get("RADIANT_AUDITOR_STATE_DIR") or "~/.local/state/radiant")).expanduser()
    state_dir.mkdir(parents=True, exist_ok=True)

    lock_fd = os.open(str(state_dir / "auditor-deploy.lock"), os.O_RDWR | os.O_CREAT, 0o644)
    try:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 0

        if not (repo / ".git").exists():
            print(f"radiant-auditor-deploy: repo not found: {repo}", file=sys.stderr)
            return 1

        pending_file = state_dir / "auditor-deploy.pending"
        failed_file = state_dir / "auditor-deploy.failed"

        # Finish any interrupted deploy or rollback before checking HEAD == target.
        pending = _read_json(pending_file)
        if pending and pending.get("mode") == "rollback" and pending.get("rollback"):
            rb_ok, rb_err = _run_rollback(
                repo,
                str(pending["rollback"]),
                need_sync=bool(pending.get("need_sync")),
                changed=list(pending.get("changed") or []),
                manager=manager,
                service=service,
                restart_cmd=restart_cmd,
                sync_fn=sync_fn,
                restart_fn=restart_fn,
                refresh_fn=refresh_fn,
            )
            if rb_ok:
                pending_file.unlink(missing_ok=True)
                print(f"radiant-auditor-deploy: completed pending rollback to {str(pending['rollback'])[:12]}")
                return 0
            print(f"radiant-auditor-deploy: pending rollback still failing ({rb_err})", file=sys.stderr)
            return 1

        cur_branch = _git(repo, "rev-parse", "--abbrev-ref", "HEAD")
        if cur_branch.returncode != 0 or cur_branch.stdout.strip() != branch:
            print(f"radiant-auditor-deploy: skipping (branch={cur_branch.stdout.strip()!r}, expected {branch!r})", file=sys.stderr)
            return 0

        dirty = _git(repo, "status", "--porcelain", "--untracked-files=no")
        if dirty.returncode != 0 or dirty.stdout.strip():
            print("radiant-auditor-deploy: skipping (dirty tracked worktree)", file=sys.stderr)
            return 0

        head = _git(repo, "rev-parse", "HEAD").stdout.strip()

        if pending and pending.get("mode") == "apply" and pending.get("target") and pending.get("rollback"):
            target = str(pending["target"])
            rollback = str(pending["rollback"])
            changed = list(pending.get("changed") or [])
            need_sync = bool(pending.get("need_sync")) or (not (repo / ".venv" / "bin" / "python").is_file())
        else:
            fetch = _git(repo, "fetch", "--prune", remote, branch)
            if fetch.returncode != 0:
                print(f"radiant-auditor-deploy: git fetch failed: {fetch.stderr.strip()}", file=sys.stderr)
                return 1

            target = _git(repo, "rev-parse", f"{remote}/{branch}").stdout.strip()
            if not target or head == target:
                return 0

            if failed_file.is_file() and failed_file.read_text(encoding="utf-8").strip() == target:
                return 0

            if _git(repo, "merge-base", "--is-ancestor", head, target).returncode != 0:
                print(f"radiant-auditor-deploy: skipping non-fast-forward {head[:12]} -> {target[:12]}", file=sys.stderr)
                return 0

            diff = _git(repo, "diff", "--name-only", head, target)
            if diff.returncode != 0:
                changed = []
                need_sync = True
            else:
                changed = [ln.strip() for ln in diff.stdout.splitlines() if ln.strip()]
                need_sync = (not (repo / ".venv" / "bin" / "python").is_file()) or any(f in DEP_FILES for f in changed)

            rollback = head
            _write_json(
                pending_file,
                {"mode": "apply", "rollback": rollback, "target": target, "need_sync": need_sync, "changed": changed},
            )

        if head != target:
            merge = _git(repo, "merge", "--ff-only", target)
            if merge.returncode != 0:
                pending_file.unlink(missing_ok=True)
                print(f"radiant-auditor-deploy: git merge failed: {merge.stderr.strip()}", file=sys.stderr)
                return 1

        ok, err = sync_fn(repo) if need_sync else (True, "")
        if ok:
            ok, err = smoke_fn(repo)
        if ok:
            ok, err = refresh_fn(repo, changed)
        if ok:
            ok, err = restart_fn(repo, manager, service, restart_cmd)

        if ok:
            pending_file.unlink(missing_ok=True)
            failed_file.unlink(missing_ok=True)
            print(f"radiant-auditor-deploy: updated {rollback[:12]} -> {target[:12]} and restarted {service}")
            return 0

        # Roll back on sync, smoke-check, refresh, or restart failure; keep pending rollback until all steps succeed.
        print(f"radiant-auditor-deploy: {target[:12]} failed ({err}); rolling back to {rollback[:12]}", file=sys.stderr)
        failed_file.write_text(target + "\n", encoding="utf-8")
        _write_json(
            pending_file,
            {"mode": "rollback", "rollback": rollback, "target": target, "need_sync": need_sync, "changed": changed},
        )
        rb_ok, rb_err = _run_rollback(
            repo,
            rollback,
            need_sync=need_sync,
            changed=changed,
            manager=manager,
            service=service,
            restart_cmd=restart_cmd,
            sync_fn=sync_fn,
            restart_fn=restart_fn,
            refresh_fn=refresh_fn,
        )
        if rb_ok:
            pending_file.unlink(missing_ok=True)
        else:
            print(f"radiant-auditor-deploy: rollback incomplete ({rb_err}); will retry next tick", file=sys.stderr)
        return 1
    finally:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        finally:
            os.close(lock_fd)


if __name__ == "__main__":
    sys.exit(tick())
