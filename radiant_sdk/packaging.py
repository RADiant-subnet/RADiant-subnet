"""``prepare``: a clean solution directory to a deterministic zip.

Only the files a solution may contain are taken (radiant_solution.json, .env,
requirements.lock, model.py, README.md, LICENSE, and src/ text files);
everything else is listed as skipped. The zip is byte-for-byte reproducible:
entries sorted, fixed timestamps and permissions, one compression level, so
the same tree always gives the same sha256.
"""

from __future__ import annotations

import io
import json
import zipfile
from dataclasses import dataclass, asdict
from pathlib import Path

from . import reasons as R
from .checks import REQUIRED_FILES, SRC_SUFFIXES, TOP_LEVEL_OPTIONAL, code_sha256, parse_env

FIXED_TIME = (1980, 1, 1, 0, 0, 0)
SKIP_DIRS = {"__pycache__", ".git", ".radiant", ".venv", "build", ".pytest_cache", ".mypy_cache", ".ruff_cache"}


@dataclass(frozen=True)
class Prepared:
    zip_path: str
    sha256: str
    code_sha256: str
    files: list[str]
    skipped: list[str]


def collect(src: Path) -> tuple[dict[str, bytes], list[str]]:
    src = src.resolve()
    files: dict[str, bytes] = {}
    skipped: list[str] = []
    for path in sorted(src.rglob("*")):
        rel = path.relative_to(src).as_posix()
        if any(part in SKIP_DIRS for part in path.relative_to(src).parts):
            continue
        if path.is_symlink():
            raise R.SolutionRejected(R.SYMLINK, rel)
        if not path.is_file():
            continue
        top_ok = "/" not in rel and (rel in REQUIRED_FILES or rel in TOP_LEVEL_OPTIONAL)
        src_ok = rel.startswith("src/") and rel.lower().endswith(SRC_SUFFIXES)
        if top_ok or src_ok:
            files[rel] = path.read_bytes()
        else:
            skipped.append(rel)
    for required in REQUIRED_FILES:
        if required not in files:
            hint = " (copy .env.template to .env)" if required == ".env" else ""
            raise R.SolutionRejected(R.MISSING_FILE, required + hint)
    parse_env(files[".env"].decode("utf-8"))  # refuse stray keys before anything is zipped
    return files, skipped


def deterministic_zip(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name in sorted(files):
            info = zipfile.ZipInfo(name, date_time=FIXED_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            zf.writestr(info, files[name], compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    return buf.getvalue()


def prepare(src: Path, out: Path) -> Prepared:
    import hashlib

    files, skipped = collect(src)
    data = deterministic_zip(files)
    out.mkdir(parents=True, exist_ok=True)
    zip_path = out / "solution.zip"
    zip_path.write_bytes(data)
    result = Prepared(str(zip_path), "sha256:" + hashlib.sha256(data).hexdigest(), code_sha256(files),
                      sorted(files), skipped)
    (out / "prepare.json").write_text(json.dumps(asdict(result), indent=2) + "\n")
    return result


@dataclass(frozen=True)
class Forked:
    out_dir: str
    campaign_id: str
    sha256: str
    code_sha256: str
    files: list[str]
    pin_repo: str | None
    pin_revision: str | None


def fork_revealed(
    sha256: str,
    campaign_id: str,
    out_dir: Path,
    *,
    api_url: str,
    force: bool = False,
    fetch_json_fn=None,
    fetch_bytes_fn=None,
) -> Forked:
    """Download and verify a revealed submission zip into ``out_dir`` as a clean starting point (R7)."""
    import re
    import urllib.error
    import urllib.request

    from .checks import read_zip

    norm_sha = sha256 if sha256.startswith("sha256:") else "sha256:" + sha256
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", norm_sha):
        raise ValueError(f"expected sha256:<64 hex>, got {sha256!r}")
    base = api_url.rstrip("/")
    if not base.startswith(("http://", "https://")):
        raise ValueError(f"api_url must start with http:// or https://: {api_url!r}")

    def _default_json(url: str) -> dict:
        req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "radiant-sdk"})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:300]
            raise ValueError(f"GET {url} failed ({exc.code}): {body}") from None

    def _default_bytes(url: str) -> bytes:
        req = urllib.request.Request(url, headers={"User-Agent": "radiant-sdk"})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:300]
            raise ValueError(f"GET {url} failed ({exc.code}): {body}") from None

    get_json = fetch_json_fn or _default_json
    get_bytes = fetch_bytes_fn or _default_bytes

    meta_url = f"{base}/v1/campaigns/{campaign_id}/submissions/{norm_sha}/solution"
    meta = get_json(meta_url)
    if not meta.get("revealed"):
        eligible = meta.get("eligible_at")
        hint = f" (eligible at {eligible})" if eligible else ""
        raise ValueError(f"submission {norm_sha} in {campaign_id} is not revealed yet{hint}")

    raw_bytes = get_bytes(f"{meta_url}?raw=1")
    files = read_zip(raw_bytes, max_zip_mb=256, max_unzipped_mb=1024)
    if any(name == ".env" or name.endswith("/.env") for name in files):
        raise ValueError("refusing revealed zip: contains unexpected .env file")
    expected_code = str(meta.get("code_sha256") or "")
    actual_code = code_sha256(files)
    if expected_code and actual_code != expected_code:
        raise ValueError(f"revealed zip code_sha256 mismatch: expected {expected_code}, got {actual_code}")

    target = out_dir.resolve()
    if target.exists() and any(target.iterdir()) and not force:
        raise ValueError(f"output directory {out_dir} is not empty (pass --force to overwrite)")
    target.mkdir(parents=True, exist_ok=True)

    for rel, content in sorted(files.items()):
        dest = (target / rel).resolve()
        if not dest.is_relative_to(target):
            raise ValueError(f"unsafe path in revealed zip: {rel!r}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)

    pin_repo = meta.get("pin_repo") or ""
    pin_revision = meta.get("pin_revision") or ""
    env_template = (
        f"# Forked from {norm_sha} (campaign {campaign_id}).\n"
        f"# Copy this file to .env and update HF_REPO_ID / HF_REVISION / HF_TOKEN before `radiant-sdk prepare`.\n"
        f"HF_REPO_ID={pin_repo}\n"
        f"HF_REVISION={pin_revision}\n"
        f"HF_TOKEN=\n"
    )
    (target / ".env.template").write_text(env_template, encoding="utf-8")

    return Forked(
        out_dir=str(target),
        campaign_id=campaign_id,
        sha256=norm_sha,
        code_sha256=actual_code,
        files=sorted(files),
        pin_repo=meta.get("pin_repo"),
        pin_revision=meta.get("pin_revision"),
    )
