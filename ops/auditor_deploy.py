#!/usr/bin/env python3
"""Minimal 60-second pull-based auto-updater for RADiant auditor validators.

Stdlib-only so it can run out-of-repo (``~/.local/bin/radiant-auditor-deploy``)
under system ``python3`` without being affected by ``git merge`` or ``uv sync``.
"""

from __future__ import annotations

import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

DEP_FILES = frozenset({"pyproject.toml", "uv.lock"})


def _run(cmd: list[str], *, cwd: Path | None = None, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=str(cwd) if cwd else None, capture_output=True, text=True, timeout=timeout)


def _git(repo: Path, *args: str, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    return _run(["git", "-C", str(repo), *args], timeout=timeout)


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


def _self_refresh(repo: Path, changed: list[str]) -> None:
    if "ops/auditor_deploy.py" not in changed:
        return
    src = repo / "ops" / "auditor_deploy.py"
    dst = Path.home() / ".local" / "bin" / "radiant-auditor-deploy"
    if not src.is_file() or not dst.is_file() or src.resolve() == dst.resolve():
        return
    fd, tmp = tempfile.mkstemp(prefix=".radiant-auditor-deploy.", dir=str(dst.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(src.read_bytes())
        os.chmod(tmp, 0o755)
        os.replace(tmp, dst)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass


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

        cur_branch = _git(repo, "rev-parse", "--abbrev-ref", "HEAD")
        if cur_branch.returncode != 0 or cur_branch.stdout.strip() != branch:
            print(f"radiant-auditor-deploy: skipping (branch={cur_branch.stdout.strip()!r}, expected {branch!r})", file=sys.stderr)
            return 0

        dirty = _git(repo, "status", "--porcelain", "--untracked-files=no")
        if dirty.returncode != 0 or dirty.stdout.strip():
            print("radiant-auditor-deploy: skipping (dirty tracked worktree)", file=sys.stderr)
            return 0

        head = _git(repo, "rev-parse", "HEAD").stdout.strip()
        fetch = _git(repo, "fetch", "--prune", remote, branch)
        if fetch.returncode != 0:
            print(f"radiant-auditor-deploy: git fetch failed: {fetch.stderr.strip()}", file=sys.stderr)
            return 1

        target = _git(repo, "rev-parse", f"{remote}/{branch}").stdout.strip()
        if not target or head == target:
            return 0

        failed_file = state_dir / "auditor-deploy.failed"
        if failed_file.is_file() and failed_file.read_text(encoding="utf-8").strip() == target:
            return 0

        if _git(repo, "merge-base", "--is-ancestor", head, target).returncode != 0:
            print(f"radiant-auditor-deploy: skipping non-fast-forward {head[:12]} -> {target[:12]}", file=sys.stderr)
            return 0

        diff = _git(repo, "diff", "--name-only", head, target)
        changed = [ln.strip() for ln in diff.stdout.splitlines() if ln.strip()] if diff.returncode == 0 else []
        need_sync = (not (repo / ".venv" / "bin" / "python").is_file()) or any(f in DEP_FILES for f in changed)

        merge = _git(repo, "merge", "--ff-only", target)
        if merge.returncode != 0:
            print(f"radiant-auditor-deploy: git merge failed: {merge.stderr.strip()}", file=sys.stderr)
            return 1

        err = ""
        if need_sync:
            ok, err = sync_fn(repo)
        else:
            ok = True
        if ok:
            ok, err = smoke_fn(repo)
        if ok:
            _self_refresh(repo, changed)
            ok, err = restart_fn(repo, manager, service, restart_cmd)

        if ok:
            failed_file.unlink(missing_ok=True)
            print(f"radiant-auditor-deploy: updated {head[:12]} -> {target[:12]} and restarted {service}")
            return 0

        # Roll back on sync, smoke-check, or restart failure and skip target until a newer commit lands.
        print(f"radiant-auditor-deploy: {target[:12]} failed ({err}); rolling back to {head[:12]}", file=sys.stderr)
        failed_file.write_text(target + "\n", encoding="utf-8")
        _git(repo, "reset", "--hard", head)
        if need_sync:
            sync_fn(repo)
        restart_fn(repo, manager, service, restart_cmd)
        return 1
    finally:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        finally:
            os.close(lock_fd)


if __name__ == "__main__":
    sys.exit(tick())
