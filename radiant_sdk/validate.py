"""``validate``: run a solution the way the validator will, then write a receipt.

Steps, in the validator's gate order:

1. fetch the campaign (API or a saved API response) and check its hash
2. static checks on the zip (g1 size, g2 archive, descriptor, .env, lockfile, g3 contract)
3. Hugging Face: revision exists and is exact, weights under the cap, LFS hashes match (g5)
4. build the Modal image: the SDK's base image, the hash-locked extras
   (``pip install --no-deps --require-hashes``), the code without .env, and
   the weights (g7). No token or secret reaches the image.
5. qualification in an offline sandbox on the solution's GPU: the harness's
   ``qualify`` mode on the public warmup set (g8)

The full log of steps 4 and 5 is streamed to the terminal, as the validator
shows it to the miner. On success a receipt is written next to the zip;
``submit`` refuses to upload without a matching receipt under 24 hours old.
"""

from __future__ import annotations

import atexit
import base64
import contextlib
import hashlib
import json
import math
import os
import queue
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urljoin, urlparse

from . import DEFAULT_API_URL, SDK_VERSION
from . import reasons as R
from .checks import StaticReport, canonicalize_lock, check_weight_files, read_zip, run_static_checks
from .harness import (
    BATCH_INVARIANCE_TOL,
    HARNESS_PYTHON,
    HARNESS_VENV,
    LOADED_MARKER,
    MINER_VENV,
    RESULT_PREFIX,
    STARTED_MARKER,
    WORKER_PYTHON,
)

RECEIPT_SCHEMA = 1
RECEIPT_MAX_AGE = timedelta(hours=24)
SDK_DIR = Path(__file__).resolve().parent
BASE_REQUIREMENTS = SDK_DIR / "base_image" / "requirements.txt"
HARNESS_REQUIREMENTS = SDK_DIR / "base_image" / "harness-requirements.txt"
# Locked Modal Sandbox list prices (USD per second, `modal billing rates --json`, verified Dec 2026)
# matching sandbox/pricing.py (including Modal's 3x Sandbox multiplier on CPU and memory).
APPROX_USD_PER_S = {
    "T4": 0.000150,
    "L4": 0.000206,
    "A10G": 0.000275,
    "L40S": 0.000553,
    "A100-40GB": 0.000608,
    "A100-80GB": 0.000747,
    "H100": 0.001192,
    "H200": 0.001386,
    "B200": 0.002081,
}
APPROX_CPU_USD_PER_S = 0.00003942        # $0.1419/core-hr (3x Sandbox rate)
APPROX_MEMORY_USD_PER_GIB_S = 0.00000667  # $0.0240/GiB-hr  (3x Sandbox rate)


def approx_sandbox_cost_usd(
    gpu: str | None,
    wall_s: float,
    *,
    cpus: float = 0.0,
    memory_mib: float = 0.0,
) -> float:
    """Estimate Modal Sandbox USD cost from GPU tier (or None for CPU-only), physical CPUs, and RAM (MiB)."""
    if wall_s <= 0:
        return 0.0
    gpu_rate = APPROX_USD_PER_S.get(gpu, 0.0) if gpu is not None else 0.0
    mem_gib = max(0.0, float(memory_mib)) / 1024.0
    rate = (
        gpu_rate
        + max(0.0, float(cpus)) * APPROX_CPU_USD_PER_S
        + mem_gib * APPROX_MEMORY_USD_PER_GIB_S
    )
    return round(wall_s * rate, 8)

Log = Callable[[str, str], None]


def log(stage: str, msg: str) -> None:
    print(f"[radiant-sdk:{stage}] {msg}", file=sys.stderr, flush=True)


# ── campaign ────────────────────────────────────────────────────────────────


def manifest_hash(manifest: dict[str, Any]) -> str:
    canon = json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return "sha256:" + hashlib.sha256(canon.encode()).hexdigest()


def _check_url(url: str) -> str:
    p = urlparse(url)
    if (p.scheme == "https" and p.netloc) or (p.scheme == "http" and p.hostname in ("localhost", "127.0.0.1", "::1")):
        return url.rstrip("/")
    raise ValueError(f"RADIANT_API_URL must be https (http only for localhost): {url}")


def resolve_api_url(api_url: str | None = None) -> str:
    """Resolve the validator API base URL: explicit arg > RADIANT_API_URL env > DEFAULT_API_URL."""
    raw = (api_url or "").strip() or os.environ.get("RADIANT_API_URL", "").strip() or DEFAULT_API_URL
    return _check_url(raw)


def _get_checked(
    url: str,
    *,
    timeout: float = 20,
    max_redirects: int = 5,
    headers: dict[str, str] | None = None,
):
    import requests

    _check_url(url)
    initial_scheme = urlparse(url).scheme
    current = url
    req_kwargs: dict[str, Any] = {"timeout": timeout, "allow_redirects": False}
    if headers is not None:
        req_kwargs["headers"] = headers
    for _ in range(max_redirects + 1):
        r = requests.get(current, **req_kwargs)
        if r.is_redirect or r.is_permanent_redirect:
            loc = r.headers.get("location")
            if not loc:
                return r
            next_url = urljoin(current, loc)
            _check_url(next_url)
            if initial_scheme == "https" and urlparse(next_url).scheme != "https":
                raise ValueError(f"refusing redirect from https to non-https destination: {next_url}")
            current = next_url
            continue
        return r
    raise ValueError(f"too many redirects fetching {url}")


def fetch_campaign(
    campaign_id: str,
    *,
    api_url: str | None = None,
    manifest_file: Path | None = None,
    fresh: bool = False,
) -> dict:
    """The campaign as /v1/campaigns/{id} returns it, with its hash checked."""
    if manifest_file is not None:
        body = json.loads(Path(manifest_file).read_text())
    else:
        url = f"{resolve_api_url(api_url)}/v1/campaigns/{campaign_id}"
        if fresh:
            url += "?fresh=1"
        r = _get_checked(url, timeout=20, headers={"Cache-Control": "no-cache"} if fresh else None)
        r.raise_for_status()
        body = r.json()
    if body.get("campaign_id") != campaign_id:
        raise ValueError(f"campaign {campaign_id!r} not in that response")
    if manifest_hash(body["manifest"]) != body["manifest_hash"]:
        raise ValueError("campaign manifest does not hash to its manifest_hash; refusing to trust it")
    return body


# ── Hugging Face (g5) ───────────────────────────────────────────────────────


_UNSAFE_HF_PERM_WORDS = ("write", "admin", "manage", "delete", "create", "billing")


def _is_hf_infra_error(exc: Exception) -> bool:
    resp = getattr(exc, "response", None)
    status = getattr(resp, "status_code", None)
    return status is None or status == 429 or status >= 500


def token_write_scopes(token: str) -> list[str]:
    """Non-read permissions a Hugging Face token carries ([] for a read-only or fine-grained read token)."""
    from huggingface_hub import HfApi

    auth = (HfApi().whoami(token=token).get("auth") or {}).get("accessToken") or {}
    role = auth.get("role")
    if role and role not in ("read", "fineGrained"):
        return [f"{role} (classic token)"]
    fine = auth.get("fineGrained") or {}
    all_perms = [p for scope in fine.get("scoped", []) for p in scope.get("permissions", [])] + list(fine.get("global", []))
    return sorted({p for p in all_perms if any(w in p.lower() for w in _UNSAFE_HF_PERM_WORDS)})


def check_weights_metadata(
    env: dict[str, str],
    max_weights_mb: int,
    formats: list[str] | None = None,
) -> dict[str, Any]:
    """Validate HF token scope, exact revision, file types, and declared size via metadata only.

    Downloads ZERO weight bytes to the calling host (used by the lightweight Hippius CVM
    gate worker so Modal serverless handles all weight downloads and verification).
    """
    from pathlib import PurePosixPath

    from huggingface_hub import HfApi
    from huggingface_hub.utils import HfHubHTTPError

    repo, revision, token = env["HF_REPO_ID"], env["HF_REVISION"], env["HF_TOKEN"] or False
    if token:
        try:
            writes = token_write_scopes(token)
        except HfHubHTTPError as exc:
            if _is_hf_infra_error(exc):
                raise R.InfraUnavailable(R.HF_INFRA_ERROR, f"Hugging Face unavailable: {str(exc).splitlines()[0]}") from None
            raise R.SolutionRejected(R.HF_UNREACHABLE, f"HF_TOKEN rejected: {str(exc).splitlines()[0]}") from None
        if writes:
            raise R.SolutionRejected(
                R.HF_TOKEN_WRITE_SCOPE,
                f"HF_TOKEN can {', '.join(writes)}; use a fine-grained read-only token "
                "scoped to this one repo (it is uploaded with your solution)",
            )
    try:
        info = HfApi().model_info(repo, revision=revision, files_metadata=True, token=token)
    except HfHubHTTPError as exc:
        if _is_hf_infra_error(exc):
            raise R.InfraUnavailable(R.HF_INFRA_ERROR, f"Hugging Face unavailable: {str(exc).splitlines()[0]}") from None
        raise R.SolutionRejected(R.HF_UNREACHABLE, f"{repo}@{revision}: {str(exc).splitlines()[0]}") from None
    if info.sha != revision:
        raise R.SolutionRejected(R.HF_REVISION_MISMATCH, f"{revision} resolved to {info.sha}")
    filenames = [s.rfilename for s in info.siblings]
    for name in filenames:
        p = PurePosixPath(name)
        if name.startswith("/") or "\\" in name or ".." in p.parts or not p.parts or any(part.startswith(".") for part in p.parts[:-1]):
            raise R.SolutionRejected(R.HF_WEIGHTS_FORMAT, f"unsafe path in weights repo: {name}")
    check_weight_files(filenames, formats or ["safetensors"])
    cap_bytes = max_weights_mb * 1_000_000
    total = sum(s.size or 0 for s in info.siblings)
    if total > cap_bytes:
        raise R.SolutionRejected(R.HF_WEIGHTS_TOO_LARGE, f"{total / 1e6:.0f} MB, over {max_weights_mb} MB")
    lfs_hashes = {s.rfilename: s.lfs.sha256 for s in info.siblings if s.lfs and s.lfs.sha256}
    return {
        "repo": repo,
        "revision": revision,
        "bytes": total,
        "files": len(info.siblings),
        "max_weights_mb": max_weights_mb,
        "expected_files": sorted(filenames),
        "lfs_hashes": lfs_hashes,
    }


def fetch_weights(env: dict[str, str], max_weights_mb: int, cache: Path,
                  formats: list[str] | None = None) -> tuple[Path, dict[str, Any]]:
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import HfHubHTTPError

    meta = check_weights_metadata(env, max_weights_mb, formats)
    repo, revision, token = meta["repo"], meta["revision"], env["HF_TOKEN"] or False
    cap_bytes = max_weights_mb * 1_000_000
    target = cache / repo.replace("/", "--") / revision
    try:
        snapshot_download(repo, revision=revision, token=token, local_dir=target)
    except HfHubHTTPError as exc:
        if _is_hf_infra_error(exc):
            raise R.InfraUnavailable(R.HF_INFRA_ERROR, f"Hugging Face download failed: {str(exc).splitlines()[0]}") from None
        raise R.SolutionRejected(R.HF_UNREACHABLE, f"{repo}@{revision}: {str(exc).splitlines()[0]}") from None
    shutil.rmtree(target / ".cache", ignore_errors=True)
    # Verify actual on-disk size, exact file set, and refuse symlinks (never trust HF metadata alone).
    expected_files = set(meta["expected_files"])
    found_files: set[str] = set()
    actual_bytes = 0
    for p in sorted(target.rglob("*")):
        if p.is_symlink():
            raise R.SolutionRejected(R.HF_WEIGHTS_FORMAT, f"symlink in weights repo: {p.relative_to(target)}")
        if p.is_file():
            found_files.add(p.relative_to(target).as_posix())
            actual_bytes += p.stat().st_size
    extra = sorted(found_files - expected_files)
    missing = sorted(expected_files - found_files)
    if extra or missing:
        parts = []
        if missing:
            parts.append(f"missing {missing[:5]}")
        if extra:
            parts.append(f"unexpected {extra[:5]}")
        raise R.SolutionRejected(R.HF_WEIGHTS_FORMAT, f"weights directory does not match pinned revision: {', '.join(parts)}")
    if actual_bytes > cap_bytes:
        raise R.SolutionRejected(R.HF_WEIGHTS_TOO_LARGE, f"{actual_bytes / 1e6:.0f} MB on disk, over {max_weights_mb} MB")
    bad = []
    for rfilename, expected_sha in meta["lfs_hashes"].items():
        h = hashlib.sha256()
        with (target / rfilename).open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != expected_sha:
            bad.append(rfilename)
    if bad:
        raise R.SolutionRejected(R.HF_HASH_MISMATCH, ", ".join(bad))
    return target, {"repo": repo, "revision": revision, "bytes": actual_bytes, "files": meta["files"]}


# ── Modal (g7, g8) ──────────────────────────────────────────────────────────


SYSTEM_PYTHON = "/usr/local/bin/python"
_NOBODY_EXEC_PY = "import os,sys;os.setgroups([]);os.setgid(65534);os.setuid(65534);os.execv(sys.argv[1],sys.argv[1:])"


def base_image(modal):
    """The SDK version's base image with separate hermetic harness and miner venvs.

    ``HARNESS_VENV`` (``/opt/radiant-venv``, root-owned ``0755``) holds only our
    hash-pinned NumPy for ``qualify`` synthetic warmup synthesis, while runtime
    round sandboxes run the pure-stdlib netns bridge directly under
    ``/usr/local/bin/python -S -P``. Base ML packages and miner wheels install
    exclusively into ``MINER_VENV`` (``/opt/miner-venv``) as unprivileged
    ``nobody`` (``65534:65534``) so untrusted wheels can never modify
    ``/usr/local``, ``/opt/radiant-venv``, ``/opt/radiant``, ``/weights``, or
    ``/solution``.
    """
    return (
        modal.Image.debian_slim(python_version="3.12")
        .add_local_file(str(BASE_REQUIREMENTS), "/tmp/base-requirements.txt", copy=True)
        .add_local_file(str(HARNESS_REQUIREMENTS), "/tmp/harness-requirements.txt", copy=True)
        .run_commands(
            f"{SYSTEM_PYTHON} -m venv {HARNESS_VENV} && "
            f"{HARNESS_PYTHON} -m pip install --no-deps --require-hashes --only-binary=:all: --no-cache-dir "
            "-r /tmp/harness-requirements.txt && "
            f"/bin/chown -R 0:0 {HARNESS_VENV} && /bin/chmod -R a+rX,go-w {HARNESS_VENV} && "
            f"{SYSTEM_PYTHON} -m venv {MINER_VENV} && "
            f"{WORKER_PYTHON} -m pip install --no-deps --require-hashes --only-binary=:all: --no-cache-dir "
            "-r /tmp/base-requirements.txt && "
            f"/bin/chown -R 0:0 {MINER_VENV} && /bin/chmod -R a+rX,go-w {MINER_VENV} && "
            "/bin/rm -f /tmp/base-requirements.txt /tmp/harness-requirements.txt"
        )
    )


# Refuse any non-wheel artifact, symlink, unsafe archive path, .data/scripts or
# non-share .data/data target, sitecustomize/usercustomize hook, radiant_sdk
# shadowing, or path-traversal/absolute console_scripts/gui_scripts in
# *.dist-info/entry_points.txt. Legitimate PyPI wheels such as coloredlogs
# (pulled in by onnxruntime) ship .pth hooks and sympy ships .data/data/share/man;
# those install ONLY into MINER_VENV (/opt/miner-venv) as unprivileged nobody
# (65534:65534), while all validator build steps and the runtime netns bridge run
# from root-owned /usr/local/bin/python -S -P (and HARNESS_VENV for qualify).
_WHEEL_SCAN_PY = (
    'import configparser, glob, posixpath, re, stat, sys, zipfile; '
    'd = sys.argv[1]; '
    'non_whl = [p for p in sorted(glob.glob(d + "/*")) if not p.endswith(".whl")]; '
    'sys.exit(f"refusing non-wheel artifacts: {non_whl}") if non_whl else None; '
    'FORB = {"radiant_sdk", "sitecustomize", "usercustomize"}; '
    'is_forb = lambda seg: seg.split(".", 1)[0].lower() in FORB; '
    'EP_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$"); '
    'RES_EP = re.compile(r"^(python|pip)([0-9.]|$)", re.I); '
    'ep_ok = lambda k: bool(EP_RE.fullmatch(k)) and not bool(RES_EP.match(k)); '
    'chk = lambda zi: (lambda n, parts: ('
    'stat.S_ISLNK(zi.external_attr >> 16) or n.startswith("/") or "\\\\" in n or ".." in n.split("/") '
    'or is_forb(parts[0]) '
    'or (parts[0].endswith(".data") and not (zi.is_dir() and len(parts) == 1) and ('
    'is_forb(parts[2]) if (len(parts) > 2 and parts[1] in ("purelib", "platlib")) '
    'else False if (len(parts) > 1 and parts[1] in ("purelib", "platlib", "headers")) '
    'else (not (zi.is_dir() and len(parts) == 2) and (len(parts) < 3 or parts[2] != "share")) if (len(parts) > 1 and parts[1] == "data") '
    'else True))'
    '))(zi.filename, posixpath.normpath(zi.filename).lstrip("/").split("/")); '
    'ep_bad = lambda zf, zi: (True if zi.file_size > 262144 else (lambda txt: (lambda cp: (setattr(cp, "optionxform", str), cp.read_string(txt), any(not ep_ok(k.strip()) for k in cp.defaults()) or any(not ep_ok(k.strip()) for s in cp.sections() if s.strip().lower() in ("console_scripts", "gui_scripts") for k in cp.options(s)))[2])(configparser.ConfigParser(interpolation=None, delimiters=("=",))))(zf.read(zi).decode("utf-8"))); '
    'is_ep = lambda parts: bool(parts) and parts[-1].lower() == "entry_points.txt"; '
    'bad = []; '
    '[bad.append(f"{w}:{zi.filename}") for w in sorted(glob.glob(d + "/*.whl")) for zf in (zipfile.ZipFile(w),) for zi in zf.infolist() if chk(zi) or (is_ep(posixpath.normpath(zi.filename).lstrip("/").split("/")) and ep_bad(zf, zi))]; '
    'sys.exit(f"refusing unsafe wheel entries: {bad}") if bad else None'
)

_PIP_INSTALL_CMD = (
    "/bin/rm -rf /tmp/wheels /tmp/pip-home && /bin/mkdir -p /tmp/wheels /tmp/pip-home && "
    f"/bin/chown -R 65534:65534 /tmp/wheels /tmp/pip-home {MINER_VENV} && "
    "/bin/chmod 0700 /tmp/wheels /tmp/pip-home && /bin/chmod 0444 /tmp/requirements.lock && "
    f"HOME=/tmp/pip-home TMPDIR=/tmp/pip-home {SYSTEM_PYTHON} -S -P -c '{_NOBODY_EXEC_PY}' "
    f"{WORKER_PYTHON} -m pip download --no-deps --require-hashes --only-binary=:all: --no-cache-dir -d /tmp/wheels -r /tmp/requirements.lock && "
    f"{SYSTEM_PYTHON} -S -P -c '{_WHEEL_SCAN_PY}' /tmp/wheels && "
    f"HOME=/tmp/pip-home TMPDIR=/tmp/pip-home {SYSTEM_PYTHON} -S -P -c '{_NOBODY_EXEC_PY}' "
    f"{WORKER_PYTHON} -m pip install --no-deps --require-hashes --only-binary=:all: --no-cache-dir --no-index --find-links /tmp/wheels -r /tmp/requirements.lock && "
    "/bin/rm -rf /tmp/wheels /tmp/pip-home /tmp/requirements.lock && "
    f"/bin/chown -R 0:0 {MINER_VENV} && /bin/chmod -R a+rX,go-w {MINER_VENV}"
)


# Streams Hugging Face weights directly into /weights inside Modal's remote image
# builder (using the hermetic harness Python), verifying total size cap and LFS
# SHA-256 hashes while streaming so zero weight bytes ever touch the validator CVM.
_HF_WEIGHTS_FETCH_PY = """\
import hashlib, json, os, pathlib, shutil, sys, urllib.error, urllib.parse, urllib.request
spec_path = pathlib.Path("/tmp/radiant_weights_spec.json")
spec = json.loads(spec_path.read_text())
spec_path.unlink(missing_ok=True)
repo = spec["repo"]
rev = spec["revision"]
cap = int(spec["max_weights_mb"]) * 1_000_000
expected = list(spec["expected_files"])
lfs = dict(spec.get("lfs_hashes") or {})
token = os.environ.get("HF_TOKEN", "")
infra_marker = os.environ.get("RADIANT_HF_INFRA_MARKER", "")

def _origin(u):
    p = urllib.parse.urlparse(u)
    scheme = (p.scheme or "").lower()
    port = p.port or (443 if scheme == "https" else 80 if scheme == "http" else None)
    return (scheme, (p.hostname or "").lower(), port)

class SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        nreq = super().redirect_request(req, fp, code, msg, headers, newurl)
        if nreq is not None and _origin(newurl) != _origin(req.full_url):
            nreq.remove_header("Authorization")
        return nreq

opener = urllib.request.build_opener(SafeRedirect)
root = pathlib.Path("/weights")
shutil.rmtree(root, ignore_errors=True)
root.mkdir(parents=True, exist_ok=True)
total = 0
for rel in expected:
    p = pathlib.PurePosixPath(rel)
    if rel.startswith("/") or "\\\\" in rel or ".." in p.parts or not p.parts or any(part.startswith(".") for part in p.parts[:-1]):
        sys.exit(f"unsafe weight path: {rel}")
    dest = root / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/{repo}/resolve/{rev}/{urllib.parse.quote(rel, safe='/')}"
    headers = {"User-Agent": "radiant-subnet/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    h = hashlib.sha256()
    try:
        with opener.open(req, timeout=120) as resp, dest.open("wb") as out:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                total += len(chunk)
                if total > cap:
                    sys.exit(f"weights exceeded {spec['max_weights_mb']} MB while streaming")
                out.write(chunk)
                if rel in lfs:
                    h.update(chunk)
    except urllib.error.HTTPError as exc:
        if exc.code in (408, 429, 500, 502, 503, 504):
            if infra_marker:
                print(f"{infra_marker} hf http {exc.code}: {exc.reason}", flush=True)
            sys.exit(75)
        sys.exit(f"hf http {exc.code} fetching {rel}: {exc.reason}")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        if infra_marker:
            print(f"{infra_marker} hf network error: {exc}", flush=True)
        sys.exit(75)
    if rel in lfs and h.hexdigest() != lfs[rel]:
        sys.exit(f"LFS sha256 mismatch for {rel}")
"""
_HF_WEIGHTS_FETCH_B64 = base64.b64encode(_HF_WEIGHTS_FETCH_PY.encode("utf-8")).decode("ascii")

# Unpacks the already-verified stripped .code.zip inside Modal's remote image
# builder (using the hermetic harness Python), verifying zero .env entries and
# exact code_sha256 before populating /solution so miner archives are never
# extracted on the validator host.
_CODE_UNPACK_PY = """\
import pathlib, shutil, sys
sys.path.insert(0, "/opt/radiant")
from radiant_sdk.checks import code_sha256, read_zip

expected = sys.argv[1]
max_zip_mb = int(sys.argv[2])
max_unzipped_mb = int(sys.argv[3])
zip_path = pathlib.Path("/tmp/radiant_code.zip")
try:
    raw = zip_path.read_bytes()
finally:
    zip_path.unlink(missing_ok=True)
files = read_zip(raw, max_zip_mb=max_zip_mb, max_unzipped_mb=max_unzipped_mb)
if any(name == ".env" or name.endswith("/.env") for name in files):
    sys.exit("refusing code archive containing .env")
actual = code_sha256(files)
if actual != expected:
    sys.exit(f"code_sha256 mismatch during image build: expected {expected}, got {actual}")
root = pathlib.Path("/solution")
shutil.rmtree(root, ignore_errors=True)
root.mkdir(parents=True, exist_ok=True)
for name, content in sorted(files.items()):
    dest = root / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(content)
"""
_CODE_UNPACK_B64 = base64.b64encode(_CODE_UNPACK_PY.encode("utf-8")).decode("ascii")
_CODE_SHA_RE = re.compile(r"^sha256:[0-9a-f]{64}$")


def solution_image(
    modal,
    code_dir: Path | None,
    weights_dir: Path | None,
    lock_text: str,
    *,
    weights_spec: dict[str, Any] | None = None,
    hf_token: str = "",
    hf_infra_marker: str = "",
    spec_dir: Path | None = None,
    code_zip: Path | None = None,
    expected_code_sha256: str = "",
    max_zip_mb: int = 64,
    max_unzipped_mb: int = 256,
):
    """Base, then hash-locked wheels, then weights (local or streamed on Modal), then SDK and code.

    Heavy layers first, so editing model.py or the SDK reuses cached dependency
    and weight layers. ``--only-binary=:all:`` prevents source distributions from
    executing arbitrary setup.py code with network access at build time.

    When ``weights_spec`` is given, Modal's remote cloud builder streams and
    verifies ``/weights`` directly from Hugging Face (using an ephemeral
    build-time Secret when ``hf_token`` is set), so zero weight bytes touch the
    validator host and ``HF_TOKEN`` is never baked into the built image.

    When ``code_zip`` is given (instead of ``code_dir``), Modal's remote cloud
    builder unpacks and verifies ``/solution`` directly from the stripped
    ``.code.zip`` archive so miner code is never extracted on the validator host.
    """
    if code_zip is None and code_dir is None:
        raise ValueError("solution_image requires either code_dir or code_zip")
    image = base_image(modal)
    # Fetch weights BEFORE installing untrusted miner wheels so build-time HF_TOKEN
    # never runs in an image layer that already contains miner-supplied packages.
    if weights_spec is not None:
        spec_payload = json.dumps(
            {
                "repo": weights_spec["repo"],
                "revision": weights_spec["revision"],
                "max_weights_mb": int(weights_spec["max_weights_mb"]),
                "expected_files": list(weights_spec["expected_files"]),
                "lfs_hashes": dict(weights_spec.get("lfs_hashes") or {}),
            },
            sort_keys=True,
        )
        if spec_dir is not None:
            spec_dir.mkdir(parents=True, exist_ok=True)
            spec_file = spec_dir / "radiant_weights_spec.json"
            spec_file.write_text(spec_payload)
        else:
            fd, tmp_name = tempfile.mkstemp(prefix="radiant-wspec-", suffix=".json")
            os.chmod(tmp_name, 0o600)
            with os.fdopen(fd, "w") as f:
                f.write(spec_payload)
            spec_file = Path(tmp_name)
            atexit.register(spec_file.unlink, missing_ok=True)
        secret_dict: dict[str, str] = {}
        if hf_token:
            secret_dict["HF_TOKEN"] = hf_token
        if hf_infra_marker:
            secret_dict["RADIANT_HF_INFRA_MARKER"] = hf_infra_marker
        build_secrets = [modal.Secret.from_dict(secret_dict)] if secret_dict else []
        image = (
            image.add_local_file(str(spec_file), "/tmp/radiant_weights_spec.json", copy=True)
            .run_commands(
                f"{SYSTEM_PYTHON} -S -P -c 'import base64; exec(base64.b64decode(\"{_HF_WEIGHTS_FETCH_B64}\"))' && "
                "/bin/chown -R 0:0 /weights && /bin/chmod -R a+rX,go-w /weights",
                secrets=build_secrets,
            )
        )
    else:
        if weights_dir is None:
            raise ValueError("solution_image requires either weights_dir or weights_spec")
    canonical_lock = canonicalize_lock(lock_text)
    if canonical_lock:
        if spec_dir is not None:
            spec_dir.mkdir(parents=True, exist_ok=True)
            lock_file = spec_dir / "requirements.lock"
            lock_file.write_text(canonical_lock)
        else:
            fd, tmp_lock = tempfile.mkstemp(prefix="radiant-lock-", suffix=".txt")
            os.chmod(tmp_lock, 0o600)
            with os.fdopen(fd, "w") as f:
                f.write(canonical_lock)
            lock_file = Path(tmp_lock)
            atexit.register(lock_file.unlink, missing_ok=True)
        image = image.add_local_file(str(lock_file), "/tmp/requirements.lock", copy=True) \
            .run_commands(_PIP_INSTALL_CMD)
    image = (
        image.env({"PYTHONPATH": "/opt/radiant", "PYTHONDONTWRITEBYTECODE": "1"})
        .add_local_dir(str(SDK_DIR), "/opt/radiant/radiant_sdk", copy=True,
                       ignore=["**/__pycache__", "reference_miner", "docs", "**/*.pyc", "**/*.md"])
    )
    if code_zip is not None:
        if not _CODE_SHA_RE.fullmatch(expected_code_sha256 or ""):
            raise ValueError("solution_image(code_zip=...) requires a valid expected_code_sha256")
        image = (
            image.add_local_file(str(code_zip), "/tmp/radiant_code.zip", copy=True)
            .run_commands(
                f"{SYSTEM_PYTHON} -S -P -c 'import base64; exec(base64.b64decode(\"{_CODE_UNPACK_B64}\"))' "
                f"{expected_code_sha256} {int(max_zip_mb)} {int(max_unzipped_mb)} && "
                "/bin/chown -R 0:0 /solution /opt/radiant && /bin/chmod -R a+rX,go-w /solution /opt/radiant"
            )
        )
    else:
        assert code_dir is not None
        image = image.add_local_dir(str(code_dir), "/solution", copy=True)
    if weights_spec is None:
        image = image.add_local_dir(str(weights_dir), "/weights", copy=True)
    if code_zip is None or weights_spec is None:
        lock_paths = ["/opt/radiant"]
        if code_zip is None:
            lock_paths.append("/solution")
        if weights_spec is None:
            lock_paths.append("/weights")
        joined = " ".join(lock_paths)
        image = image.run_commands(f"/bin/chown -R 0:0 {joined} && /bin/chmod -R a+rX,go-w {joined}")
    return image


MODAL_SETUP_HINT = (
    "Modal isn't set up on this machine. Run `modal setup` (opens a browser to log in), or set "
    "MODAL_TOKEN_ID and MODAL_TOKEN_SECRET from https://modal.com/settings/tokens. validate runs one short "
    "sandbox on your own Modal account, usually a few cents. If you cannot use Modal, run "
    "`--local` (local qualification) or `--static-only`, then submit with "
    "`radiant-sdk submit ... --skip-modal-validate` (the validator will run all gates after intake).")


def require_modal_credentials() -> None:
    from modal.config import config

    if not (config.get("token_id") and config.get("token_secret")):
        raise ValueError(MODAL_SETUP_HINT)


_BUILD_IMAGE_PREFIX = "RADIANT_IMAGE_ID "
_BUILD_ERROR_PREFIX = "RADIANT_BUILD_ERROR "
LOAD_MARKER_SKEW_GRACE_S = 2.0
QUAL_POST_EOF_WAIT_S = 30.0
MAX_QUAL_LOG_BYTES = 200_000
MAX_QUAL_STDERR_LINES = 200
MAX_QUAL_LINE_CHARS = 4096
MAX_QUAL_RESULT_LINES = 16
MAX_QUAL_RESULT_BYTES = 512_000
MAX_PRE_START_BYTES = 64_000


def _bounded_wait_qual(sb, timeout_s: float = QUAL_POST_EOF_WAIT_S) -> tuple[bool, BaseException | None]:
    """Wait for ``sb.wait(raise_on_termination=False)`` up to ``timeout_s`` seconds.

    Returns ``(completed, error)`` so RPC errors are never masked as clean completion.
    """
    err_box: list[BaseException] = []

    def _run() -> None:
        try:
            sb.wait(raise_on_termination=False)
        except BaseException as exc:
            err_box.append(exc)

    th = threading.Thread(target=_run, daemon=True)
    th.start()
    th.join(max(0.0, timeout_s))
    if th.is_alive():
        return False, None
    return True, (err_box[0] if err_box else None)


def _read_stderr_bounded(
    stream,
    *,
    max_bytes: int = MAX_QUAL_LOG_BYTES,
    max_lines: int = MAX_QUAL_STDERR_LINES,
    max_line_chars: int = MAX_QUAL_LINE_CHARS,
) -> list[str]:
    """Stream stderr with hard byte, line-count, and line-length caps before allocation."""
    from collections import deque

    tail: deque[str] = deque(maxlen=max_lines)
    total = 0
    truncated = False
    pending = ""

    def _push_line(line: str) -> None:
        if len(line) > max_line_chars:
            line = line[:max_line_chars] + "... [line truncated]"
        tail.append(line)

    def _feed(text: str) -> bool:
        nonlocal total, truncated, pending
        if not text:
            return True
        remaining = max_bytes - total
        if remaining <= 0:
            truncated = True
            return False
        if len(text) > remaining:
            text = text[:remaining]
            truncated = True
        total += len(text)
        parts = text.split("\n")
        if len(parts) == 1:
            if len(pending) < max_line_chars:
                pending += parts[0][: max_line_chars - len(pending)]
        else:
            first = pending + parts[0][: max(0, max_line_chars - len(pending))]
            _push_line(first.rstrip("\r"))
            for mid in parts[1:-1]:
                _push_line(mid.rstrip("\r"))
            pending = parts[-1][:max_line_chars]
        return not truncated

    try:
        iterator = iter(stream)
    except TypeError:
        iterator = None

    if iterator is not None:
        for chunk in iterator:
            text = chunk if isinstance(chunk, str) else chunk.decode("utf-8", "replace")
            if not _feed(text):
                break
    elif hasattr(stream, "read"):
        raw = stream.read()
        text = raw if isinstance(raw, str) else raw.decode("utf-8", "replace")
        _feed(text)

    if pending:
        _push_line(pending.rstrip("\r"))
    if truncated:
        tail.append(f"... [stderr truncated after {max_bytes} chars]")
    return list(tail)


def _build_image_child(spec_path: str) -> int:
    import modal

    spec = json.loads(Path(spec_path).read_text())
    code_dir, weights_dir = Path(spec["code_dir"]), Path(spec["weights_dir"])
    lock_text = (code_dir / "requirements.lock").read_text()
    try:
        app = modal.App.lookup(spec["app_name"], create_if_missing=True, environment_name=spec["environment"])
        image = solution_image(modal, code_dir, weights_dir, lock_text)
        # Modal's build log goes to stdout; send it to stderr so stdout only carries our marker line.
        with contextlib.redirect_stdout(sys.stderr), modal.enable_output():
            built = image.build(app)
    except Exception as exc:
        print(f"{_BUILD_ERROR_PREFIX}{type(exc).__name__}: {exc}", flush=True)
        return 1
    print(f"{_BUILD_IMAGE_PREFIX}{built.object_id}", flush=True)
    return 0


def _build_with_deadline(code_dir: Path, weights_dir: Path, *, app_name: str, environment: str | None,
                         seconds: float) -> str:
    """Build a solution image in a killable subprocess; waits for cleanup before returning or raising."""
    spec = {
        "code_dir": str(code_dir),
        "weights_dir": str(weights_dir),
        "app_name": app_name,
        "environment": environment or None,
    }
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(spec, f)
        spec_path = f.name
    proc = subprocess.Popen(
        [sys.executable, "-m", "radiant_sdk.validate", "--_build-image", spec_path],
        stdout=subprocess.PIPE,
        stderr=sys.stderr,
        text=True,
        start_new_session=True,
    )
    try:
        out, _ = proc.communicate(timeout=seconds)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.communicate()
        raise R.SolutionRejected(R.BUILD_TIMEOUT, f"image build exceeded modal_build_timeout_s={seconds:.0f}") from None
    except BaseException:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.communicate()
        raise
    finally:
        try:
            os.unlink(spec_path)
        except OSError:
            pass
    lines = (out or "").splitlines()
    ids = [ln[len(_BUILD_IMAGE_PREFIX):].strip() for ln in lines if ln.startswith(_BUILD_IMAGE_PREFIX)]
    if proc.returncode != 0 or not ids:
        errs = [ln[len(_BUILD_ERROR_PREFIX):].strip() for ln in lines if ln.startswith(_BUILD_ERROR_PREFIX)]
        detail = errs[-1] if errs else f"exit {proc.returncode}"
        raise R.SolutionRejected(R.BUILD_FAILED, detail)
    return ids[-1]


def parse_result(output: str, prefix: str = "") -> dict[str, Any]:
    want = prefix + RESULT_PREFIX
    for line in reversed(output.splitlines()):
        if line.startswith(want):
            try:
                parsed = json.loads(line[len(want):])
            except json.JSONDecodeError as exc:
                raise R.SolutionRejected(R.SANDBOX_FAILED, f"malformed harness result: {exc}") from None
            if not isinstance(parsed, dict) or not isinstance(parsed.get("status"), str):
                raise R.SolutionRejected(R.SANDBOX_FAILED, "malformed harness result object")
            return parsed
    raise R.SolutionRejected(R.SANDBOX_FAILED, "the sandbox ended without a harness result")


def eval_timeout_for(limits: dict, megapixels: float) -> float:
    """The manifest's eval deadline: a minimum plus a per-megapixel allowance."""
    return max(float(limits["eval_timeout_min_s"]), limits["eval_timeout_per_megapixel_s"] * megapixels)


def run_qualification(modal, app, image, descriptor: dict, manifest: dict, *, eval_timeout_s: float | None = None,
                      gpu_wait_s: float = 900, sink: list[str] | None = None, echo: bool = True,
                      restart_after_s: float = 120, token: str = "", check_isolation: bool = False,
                      tags: dict[str, str] | None = None) -> dict:
    """Qualify in an offline sandbox. ``sink`` collects the sandbox's log (shown to the miner).

    Timing of ``load_model`` and evaluation is enforced externally from the
    host using monotonic wall time between protocol markers, so miner code
    cannot bypass ``model_load_timeout_s`` or forge its own load time.
    """
    limits, harness = manifest["limits"], manifest["harness"]
    if eval_timeout_s is None:
        from .harness import WARMUP_SHAPES

        warmup_mp = sum(h * w for h, w in WARMUP_SHAPES) / 1e6
        invariance_mp = 9 * (896 * 896) / 1e6
        eval_timeout_s = eval_timeout_for(limits, warmup_mp + invariance_mp)
    prefix = f"{token} " if token else ""
    started_marker = prefix + STARTED_MARKER
    loaded_marker = prefix + LOADED_MARKER
    result_prefix = prefix + RESULT_PREFIX
    cmd = [HARNESS_PYTHON, "-P", "-m", "radiant_sdk.harness", "qualify",
           "--worker-python", WORKER_PYTHON,
           "--labels", ",".join(manifest["labels"]),
           "--decimals", str(harness["prediction_decimals"]),
           "--load-timeout", str(limits["model_load_timeout_s"]), "--eval-timeout", str(eval_timeout_s)]
    if check_isolation:
        cmd += ["--check-isolation"]
    # Omit --device on GPU sandboxes (defaults to 'auto', which probes NVML/nvidia-smi
    # in the parent harness before STARTED_MARKER without importing torch).
    if descriptor.get("gpu") is None:
        cmd += ["--device", "cpu"]
    max_mem_mib = int(manifest["hardware"]["max_memory_mib"])
    mem_mib = int(descriptor.get("memory_mib") or min(4096, max_mem_mib))
    sandbox_tags = {"purpose": "radiant-qualification"}
    if tags:
        sandbox_tags.update(tags)
    kwargs = dict(
        app=app, image=image, gpu=descriptor["gpu"],
        cpu=(float(descriptor["cpus"]), float(descriptor["cpus"])),
        memory=(mem_mib, mem_mib),
        block_network=True,
        timeout=int(limits["model_load_timeout_s"] + eval_timeout_s + 120),
        secrets=[], include_oidc_identity_token=False, workdir="/solution",
        tags=sandbox_tags,
    )
    if token:
        # Pass via env (never argv) so /proc/<ppid>/cmdline is never readable by the unprivileged worker.
        kwargs["env"] = {"RADIANT_PROTO_TOKEN": token}
    t0 = time.monotonic()
    sb, q, started = start_sandbox(modal, cmd, kwargs, gpu=descriptor["gpu"], wait_s=gpu_wait_s,
                                   restart_after_s=restart_after_s, started_marker=started_marker)
    result_lines: list[str] = []
    result_bytes = 0
    sink_bytes = 0
    sink_truncated = False
    loaded_at: float | None = None
    exit_code: int | None = None
    load_limit = float(limits["model_load_timeout_s"])
    load_deadline = started + load_limit + LOAD_MARKER_SKEW_GRACE_S  # 2s grace for watchdog & marker transport skew
    total_deadline = started + load_limit + float(eval_timeout_s) + 30.0
    eval_deadline = total_deadline
    pending_line = ""
    discard_log_line = False
    max_non_result_line = max(MAX_QUAL_LINE_CHARS + 1, len(started_marker) + 16, len(loaded_marker) + 16, len(result_prefix) + 16)

    def _handle_qual_line(text: str) -> None:
        nonlocal loaded_at, eval_deadline, result_bytes, sink_bytes, sink_truncated
        stripped = text.strip()
        if stripped == started_marker:
            return
        if stripped == loaded_marker:
            if loaded_at is None:
                loaded_at = time.monotonic()
                eval_deadline = min(total_deadline, loaded_at + float(eval_timeout_s) + 30.0)
            return
        if text.startswith(result_prefix):
            if len(result_lines) < MAX_QUAL_RESULT_LINES and (result_bytes + len(text)) <= MAX_QUAL_RESULT_BYTES:
                result_lines.append(text)
                result_bytes += len(text)
                return
            raise R.SolutionRejected(R.BAD_OUTPUT, "harness emitted oversized or excessive result lines")
        clean_line = text.rstrip("\r\n")
        if len(clean_line) > MAX_QUAL_LINE_CHARS:
            clean_line = clean_line[:MAX_QUAL_LINE_CHARS] + "... [line truncated]"
        if sink is not None and not sink_truncated:
            if sink_bytes + len(clean_line) + 1 <= MAX_QUAL_LOG_BYTES:
                sink.append(clean_line)
                sink_bytes += len(clean_line) + 1
            else:
                sink.append(f"... [stdout truncated after {MAX_QUAL_LOG_BYTES} chars]")
                sink_truncated = True
        if echo and not sink_truncated:
            print(f"  | {clean_line}", file=sys.stderr, flush=True)

    try:
        while True:
            now = time.monotonic()
            active_deadline = eval_deadline if loaded_at is not None else load_deadline
            left = active_deadline - now
            if left <= 0:
                if loaded_at is None:
                    raise R.SolutionRejected(R.LOAD_TIMEOUT, f"import + load_model exceeded {load_limit:.0f}s (host clock)")
                raise R.SolutionRejected(R.EVAL_TIMEOUT, f"evaluation exceeded {eval_timeout_s:.0f}s (host clock)")
            try:
                chunk = q.get(timeout=left)
            except queue.Empty:
                if loaded_at is None:
                    raise R.SolutionRejected(R.LOAD_TIMEOUT, f"import + load_model exceeded {load_limit:.0f}s (host clock)")
                raise R.SolutionRejected(R.EVAL_TIMEOUT, f"evaluation exceeded {eval_timeout_s:.0f}s (host clock)")
            if isinstance(chunk, BaseException):
                raise R.InfraUnavailable(
                    R.SANDBOX_START_FAILED,
                    f"sandbox stdout stream interrupted: {type(chunk).__name__}: {chunk}",
                )
            if chunk is None:
                if pending_line:
                    _handle_qual_line(pending_line)
                    pending_line = ""
                break
            pos = 0
            while pos < len(chunk):
                nl = chunk.find("\n", pos)
                if discard_log_line:
                    if nl == -1:
                        break
                    discard_log_line = False
                    pos = nl + 1
                    continue
                if nl != -1:
                    line = pending_line + chunk[pos : nl + 1]
                    pending_line = ""
                    pos = nl + 1
                    _handle_qual_line(line)
                else:
                    tail = chunk[pos:]
                    if pending_line.startswith(result_prefix) or (
                        len(pending_line) < len(result_prefix)
                        and (pending_line + tail).startswith(result_prefix[: min(len(result_prefix), len(pending_line) + len(tail))])
                    ):
                        if (result_bytes + len(pending_line) + len(tail)) > MAX_QUAL_RESULT_BYTES:
                            raise R.SolutionRejected(R.BAD_OUTPUT, "harness emitted oversized or excessive result lines")
                        pending_line += tail
                    else:
                        if len(pending_line) + len(tail) > max_non_result_line:
                            full = pending_line + tail[: max(0, max_non_result_line - len(pending_line))]
                            pending_line = ""
                            discard_log_line = True
                            _handle_qual_line(full + "\n")
                        else:
                            pending_line += tail
                    break
        completed, wait_exc = _bounded_wait_qual(sb, QUAL_POST_EOF_WAIT_S)
        if not completed:
            raise R.InfraUnavailable(R.SANDBOX_START_FAILED, "sandbox wait timed out after stdout EOF")
        if wait_exc is not None:
            raise R.InfraUnavailable(R.SANDBOX_START_FAILED, f"sandbox wait failed: {type(wait_exc).__name__}: {wait_exc}")
        raw_rc = getattr(sb, "returncode", None)
        if isinstance(raw_rc, int) and not isinstance(raw_rc, bool):
            exit_code = raw_rc
        for text in _read_stderr_bounded(sb.stderr):
            if sink is not None:
                sink.append("! " + text)
            if echo:
                print(f"  ! {text}", file=sys.stderr)
    finally:
        try:
            sb.terminate()
        except Exception:
            pass
    try:
        result = parse_result("".join(result_lines), prefix=prefix)
    except R.SolutionRejected as exc:
        if exc.code == R.SANDBOX_FAILED and not result_lines:
            phase = "after load_model (during warmup/eval)" if loaded_at is not None else "during import/load_model"
            if exit_code in (137, -9):
                detail = (
                    f"sandbox was killed with exit code {exit_code} (SIGKILL / likely out of memory at "
                    f"memory_mib={mem_mib}) {phase} — increase memory_mib in radiant_solution.json"
                )
            elif exit_code is not None and exit_code != 0:
                detail = f"sandbox exited with status {exit_code} without a harness result ({phase})"
            else:
                detail = f"{exc.detail} ({phase})"
            if sink is not None:
                sink.append(f"[radiant] {detail}")
            if echo:
                print(f"  ! [radiant] {detail}", file=sys.stderr)
            raise R.SolutionRejected(R.SANDBOX_FAILED, detail) from None
        raise
    wall = time.monotonic() - started
    host_load_s = round(loaded_at - started, 3) if loaded_at is not None else None
    result["cpus"] = int(descriptor["cpus"])
    result["memory_mib"] = mem_mib
    result["sandbox_wall_s"] = round(wall, 1)
    result["gpu_wait_s"] = round(started - t0, 1)
    if host_load_s is not None:
        result["host_load_s"] = host_load_s
    result["approx_cost_usd"] = round(
        approx_sandbox_cost_usd(descriptor["gpu"], wall, cpus=descriptor["cpus"], memory_mib=mem_mib),
        6,
    )
    if result.get("status") != "passed":
        code = R.sanitize_sandbox_reason(result.get("reason_code"), default=R.SANDBOX_FAILED)
        detail = str(result.get("detail", ""))[:2000]
        if sink is not None and not sink and detail:
            sink.append(f"[radiant] {code}: {detail}")
        raise R.SolutionRejected(code, detail)
    if token and loaded_at is None:
        raise R.SolutionRejected(R.SANDBOX_FAILED, "sandbox ended without completing model load")
    reported_load = result.get("load_total_s")
    if (isinstance(reported_load, bool) or not isinstance(reported_load, (int, float))
            or not math.isfinite(reported_load) or reported_load < 0):
        raise R.SolutionRejected(R.SANDBOX_FAILED, "harness result missing valid load_total_s")
    # Allow up to LOAD_MARKER_SKEW_GRACE_S (capped at 5% of load_limit) for
    # host-side marker observation skew when the in-sandbox harness reports an
    # in-budget load, while still rejecting overruns and mismatched claims.
    skew_grace = min(LOAD_MARKER_SKEW_GRACE_S, load_limit * 0.05)
    if reported_load > load_limit or (
        host_load_s is not None
        and (host_load_s > load_limit + skew_grace
             or (host_load_s > load_limit and host_load_s - float(reported_load) > skew_grace))
    ):
        actual = max(float(reported_load), host_load_s or 0.0)
        raise R.SolutionRejected(R.LOAD_TIMEOUT, f"load took {actual:.1f}s (limit {load_limit:.0f}s)")
    return result


def _is_capacity_error(exc: Exception) -> bool:
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return "resourceexhausted" in name or "capacity" in msg or "insufficient" in msg


def start_sandbox(modal, cmd: list[str], kwargs: dict, *, gpu: str | None, wait_s: float, restart_after_s: float = 120,
                  started_marker: str = STARTED_MARKER):
    """Create a sandbox and wait for the harness's start marker; (sandbox, output queue, started_at).

    Seen on Modal (27 Nov): one sandbox can sit unscheduled for 15+ minutes
    while a fresh request with the same spec starts in seconds, and
    ``Sandbox.create`` itself can block while it waits. So create runs in a
    thread, and a request that hasn't started within ``restart_after_s`` is
    cancelled and made again, until ``wait_s`` is used up. Then it is
    ``GPU_UNAVAILABLE`` (or ``SANDBOX_START_FAILED`` for CPU-only): infrastructure,
    never the miner's fault, and nothing was billed for the wait. The queue carries
    everything the sandbox prints, from the start marker on, then None when it exits.
    """
    t0 = time.monotonic()
    deadline = t0 + wait_s
    attempt = 0
    hw_label = gpu or "CPU-only"
    while True:
        now = time.monotonic()
        if now >= deadline:
            if gpu is None:
                raise R.InfraUnavailable(
                    R.SANDBOX_START_FAILED,
                    f"Modal didn't start a CPU-only sandbox within {wait_s:.0f}s ({attempt} requests); nothing was "
                    "billed for the wait. Retry later or raise --gpu-wait",
                )
            raise R.InfraUnavailable(
                R.GPU_UNAVAILABLE,
                f"Modal didn't start a {gpu} sandbox within {wait_s:.0f}s ({attempt} requests); nothing was billed "
                "for the wait. Retry later, raise --gpu-wait, or pick another allowed GPU in radiant_solution.json")
        attempt += 1
        attempt_end = min(deadline, now + restart_after_s)
        box: dict = {}
        box_lock = threading.Lock()

        def create(box=box, box_lock=box_lock) -> None:
            sb_created = None
            err = None
            try:
                sb_created = modal.Sandbox.create(*cmd, **kwargs)
            except Exception as exc:  # surfaced below
                err = exc
            terminate_now = False
            with box_lock:
                if err is not None:
                    box["error"] = err
                elif box.get("abandoned"):
                    terminate_now = True
                else:
                    box["sb"] = sb_created
            if terminate_now and sb_created is not None:
                try:
                    sb_created.terminate()  # a request we gave up on landed after all
                except Exception:
                    pass

        th = threading.Thread(target=create, daemon=True)
        th.start()
        th.join(max(0.0, attempt_end - time.monotonic()))
        with box_lock:
            if "sb" not in box and "error" not in box:
                box["abandoned"] = True
                abandoned = True
            else:
                abandoned = False
            err = box.get("error")
            sb = box.get("sb")
        if abandoned:
            log("qualify", f"no {hw_label} scheduled after {time.monotonic() - t0:.0f}s; making a fresh request")
            continue
        if err is not None:
            if _is_capacity_error(err):
                rem = deadline - time.monotonic()
                if rem > 0:
                    log("qualify", f"{hw_label} capacity refused ({type(err).__name__}); retrying")
                    time.sleep(min(2.0, rem))
                continue
            raise R.InfraUnavailable(R.SANDBOX_START_FAILED, f"{type(err).__name__}: {err}")
        raw: queue.Queue = queue.Queue()

        def pump(sb=sb, raw=raw) -> None:
            try:
                for chunk in sb.stdout:
                    raw.put(chunk if isinstance(chunk, str) else chunk.decode("utf-8", "replace"))
            except Exception as exc:
                raw.put(exc)
            finally:
                raw.put(None)

        threading.Thread(target=pump, daemon=True).start()
        seen: list[str] = []
        seen_bytes = 0
        pre_line = ""
        pre_line_dropped = False
        max_pre_line = max(MAX_PRE_START_BYTES, len(started_marker) + 64)
        while True:
            left = attempt_end - time.monotonic()
            if left <= 0:
                break
            try:
                chunk = raw.get(timeout=left)
            except queue.Empty:
                break
            if isinstance(chunk, BaseException):
                try:
                    sb.terminate()
                except Exception:
                    pass
                raise R.InfraUnavailable(
                    R.SANDBOX_START_FAILED,
                    f"sandbox stdout stream failed before start: {type(chunk).__name__}: {chunk}",
                )
            if chunk is None:
                # Container exited before the harness ever printed STARTED_MARKER:
                # image pull failure, OOM at boot, or failed isolation probe -> infra, never miner fault.
                try:
                    sb.terminate()
                except Exception:
                    pass
                raise R.InfraUnavailable(R.SANDBOX_START_FAILED,
                                         "sandbox exited before the harness started (no start marker)")
            if pre_line_dropped:
                nl = chunk.find("\n")
                if nl == -1:
                    continue
                pre_line_dropped = False
                chunk = chunk[nl + 1:]
                if not chunk:
                    continue
            combined = pre_line + chunk
            parts = combined.split("\n")
            has_marker = any(line.strip() == started_marker for line in parts[:-1])
            if has_marker:
                seen.append(combined)
                pre_line = ""
            else:
                for completed_line in parts[:-1]:
                    if seen_bytes < MAX_PRE_START_BYTES:
                        line_with_nl = completed_line + "\n"
                        keep = line_with_nl[: MAX_PRE_START_BYTES - seen_bytes]
                        seen.append(keep)
                        seen_bytes += len(keep)
                tail = parts[-1]
                if len(tail) > max_pre_line:
                    if seen_bytes < MAX_PRE_START_BYTES:
                        keep = tail[: MAX_PRE_START_BYTES - seen_bytes]
                        seen.append(keep)
                        seen_bytes += len(keep)
                    pre_line = ""
                    pre_line_dropped = True
                else:
                    pre_line = tail
                continue
            out: queue.Queue = queue.Queue()
            for c in seen:
                out.put(c)

            def relay(src=raw, dst=out) -> None:
                while True:
                    item = src.get()
                    dst.put(item)
                    if item is None:
                        return

            threading.Thread(target=relay, daemon=True).start()
            started_at = time.monotonic()
            log("qualify", f"container started after {started_at - t0:.0f}s (request {attempt})")
            return sb, out, started_at
        try:
            sb.terminate()
        except Exception:
            pass
        log("qualify", f"{hw_label} sandbox not started after {time.monotonic() - t0:.0f}s; making a fresh request")


# ── receipt ─────────────────────────────────────────────────────────────────


def receipt_path(zip_path: Path) -> Path:
    return zip_path.with_name("receipt.json")


def write_receipt(zip_path: Path, report: StaticReport, campaign: dict, weights: dict, qual: dict) -> Path:
    receipt = {
        "schema_version": RECEIPT_SCHEMA,
        "status": "passed",
        "validated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sdk_version": SDK_VERSION,
        "campaign_id": campaign["campaign_id"],
        "manifest_hash": campaign["manifest_hash"],
        "sha256": report.sha256,
        "code_sha256": report.code_sha256,
        "descriptor": report.descriptor,
        "weights": weights,
        "qualification": qual,
    }
    path = receipt_path(zip_path)
    path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    return path


def check_receipt(zip_path: Path, campaign_id: str, manifest_hash_now: str | None,
                  now: datetime | None = None) -> dict:
    """The receipt if it matches this exact zip, campaign and SDK and is under 24 h old; else raise."""
    path = receipt_path(zip_path)
    if not path.is_file():
        raise ValueError("no validation receipt next to the zip; run `radiant-sdk validate` first")
    r = json.loads(path.read_text())
    sha = "sha256:" + hashlib.sha256(zip_path.read_bytes()).hexdigest()
    now = now or datetime.now(timezone.utc)
    checks = [
        (r.get("schema_version") == RECEIPT_SCHEMA and r.get("status") == "passed", "receipt is not a pass"),
        (r.get("sha256") == sha, "the zip changed since it was validated"),
        (r.get("campaign_id") == campaign_id, f"receipt is for campaign {r.get('campaign_id')!r}"),
        (manifest_hash_now is None or r.get("manifest_hash") == manifest_hash_now,
         "the campaign manifest changed since validation"),
        (r.get("sdk_version") == SDK_VERSION, f"receipt was made by SDK {r.get('sdk_version')}"),
    ]
    for ok, why in checks:
        if not ok:
            raise ValueError(why + "; run `radiant-sdk validate` again")
    age = now - datetime.fromisoformat(r["validated_at"])
    if age < timedelta(0) or age > RECEIPT_MAX_AGE:
        raise ValueError("validation receipt is older than 24 hours; run `radiant-sdk validate` again")
    return r


# ── local non-Modal qualification ───────────────────────────────────────────


def check_local_weights_dir(
    weights_dir: Path,
    max_weights_mb: int,
    formats: list[str] | None = None,
) -> dict[str, Any]:
    """Validate a local weights directory against format, symlink, and size rules (no HF network access)."""
    root = Path(weights_dir).resolve()
    if not root.is_dir():
        raise ValueError(f"weights directory does not exist: {weights_dir}")
    cap_bytes = max_weights_mb * 1_000_000
    filenames: list[str] = []
    actual_bytes = 0
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if p.is_symlink():
            raise R.SolutionRejected(R.HF_WEIGHTS_FORMAT, f"symlink in weights dir: {rel.as_posix()}")
        if ".cache" in rel.parts:
            continue
        if p.is_file():
            filenames.append(rel.as_posix())
            actual_bytes += p.stat().st_size
    check_weight_files(filenames, formats or ["safetensors"])
    if actual_bytes > cap_bytes:
        raise R.SolutionRejected(R.HF_WEIGHTS_TOO_LARGE, f"{actual_bytes / 1e6:.0f} MB on disk, over {max_weights_mb} MB")
    return {
        "repo": str(root),
        "revision": "local",
        "bytes": actual_bytes,
        "files": len(filenames),
    }


def run_local_qualification(
    code_dir: Path,
    weights_dir: Path,
    descriptor: dict,
    manifest: dict,
    *,
    eval_timeout_s: float | None = None,
    sink: list[str] | None = None,
    echo: bool = True,
) -> dict[str, Any]:
    """Run the harness's ``qualify`` mode locally in a subprocess (no Modal account required).

    Enforces the same load/eval timeouts, output validation, and stateless invariance
    checks as Modal qualification, using the local Python environment and hardware.
    """
    limits, harness = manifest["limits"], manifest["harness"]
    if eval_timeout_s is None:
        from .harness import WARMUP_SHAPES

        warmup_mp = sum(h * w for h, w in WARMUP_SHAPES) / 1e6
        invariance_mp = 9 * (896 * 896) / 1e6
        eval_timeout_s = eval_timeout_for(limits, warmup_mp + invariance_mp)

    token = secrets.token_hex(16)
    prefix = f"{token} "
    started_marker = prefix + STARTED_MARKER
    loaded_marker = prefix + LOADED_MARKER
    result_prefix = prefix + RESULT_PREFIX

    cmd = [
        sys.executable, "-P", "-m", "radiant_sdk.harness", "qualify",
        "--solution", str(code_dir),
        "--weights", str(weights_dir),
        "--worker-python", sys.executable,
        "--labels", ",".join(manifest["labels"]),
        "--decimals", str(harness["prediction_decimals"]),
        "--load-timeout", str(limits["model_load_timeout_s"]),
        "--eval-timeout", str(eval_timeout_s),
        "--no-drop-privileges",
    ]
    if descriptor.get("gpu") is None:
        cmd += ["--device", "cpu"]

    env = dict(os.environ)
    env["RADIANT_PROTO_TOKEN"] = token
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    sdk_root = str(SDK_DIR.parent)
    existing_pp = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    if sdk_root not in existing_pp:
        existing_pp.insert(0, sdk_root)
    env["PYTHONPATH"] = os.pathsep.join(existing_pp)

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
        env=env,
        cwd=str(code_dir),
    )

    q: queue.Queue[str | None] = queue.Queue()
    stderr_lines: list[str] = []

    def _pump_stdout() -> None:
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                q.put(line)
        finally:
            q.put(None)

    def _pump_stderr() -> None:
        assert proc.stderr is not None
        for line in _read_stderr_bounded(proc.stderr):
            stderr_lines.append(line)
            if sink is not None:
                sink.append("! " + line)
            if echo:
                print(f"  ! {line}", file=sys.stderr, flush=True)

    out_th = threading.Thread(target=_pump_stdout, daemon=True)
    err_th = threading.Thread(target=_pump_stderr, daemon=True)
    out_th.start()
    err_th.start()

    load_limit = float(limits["model_load_timeout_s"])
    t0 = time.monotonic()
    start_deadline = t0 + max(30.0, load_limit)
    started_at: float | None = None
    loaded_at: float | None = None
    load_deadline = start_deadline
    total_deadline = start_deadline + float(eval_timeout_s) + 30.0
    eval_deadline = total_deadline
    result_lines: list[str] = []
    result_bytes = 0
    exit_code: int | None = None

    prev_sigterm = None
    in_main_thread = threading.current_thread() is threading.main_thread()
    if in_main_thread:
        def _on_sigterm(_signum, _frame) -> None:
            raise KeyboardInterrupt("terminated by SIGTERM")

        prev_sigterm = signal.signal(signal.SIGTERM, _on_sigterm)

    try:
        while True:
            now = time.monotonic()
            if started_at is None:
                active_deadline = start_deadline
            elif loaded_at is None:
                active_deadline = load_deadline
            else:
                active_deadline = eval_deadline
            left = active_deadline - now
            if left <= 0:
                if started_at is None:
                    raise R.SolutionRejected(R.SANDBOX_FAILED, "local harness did not start in time")
                if loaded_at is None:
                    raise R.SolutionRejected(R.LOAD_TIMEOUT, f"import + load_model exceeded {load_limit:.0f}s (host clock)")
                raise R.SolutionRejected(R.EVAL_TIMEOUT, f"evaluation exceeded {eval_timeout_s:.0f}s (host clock)")
            try:
                line = q.get(timeout=left)
            except queue.Empty:
                if started_at is None:
                    raise R.SolutionRejected(R.SANDBOX_FAILED, "local harness did not start in time")
                if loaded_at is None:
                    raise R.SolutionRejected(R.LOAD_TIMEOUT, f"import + load_model exceeded {load_limit:.0f}s (host clock)")
                raise R.SolutionRejected(R.EVAL_TIMEOUT, f"evaluation exceeded {eval_timeout_s:.0f}s (host clock)")
            if line is None:
                break
            stripped = line.strip()
            if stripped == started_marker:
                if started_at is None:
                    started_at = time.monotonic()
                    load_deadline = started_at + load_limit + LOAD_MARKER_SKEW_GRACE_S
                    total_deadline = started_at + load_limit + float(eval_timeout_s) + 30.0
                    eval_deadline = total_deadline
                continue
            if stripped == loaded_marker:
                if loaded_at is None:
                    loaded_at = time.monotonic()
                    eval_deadline = min(total_deadline, loaded_at + float(eval_timeout_s) + 30.0)
                continue
            if line.startswith(result_prefix):
                if len(result_lines) < MAX_QUAL_RESULT_LINES and (result_bytes + len(line)) <= MAX_QUAL_RESULT_BYTES:
                    result_lines.append(line)
                    result_bytes += len(line)
                    continue
                raise R.SolutionRejected(R.BAD_OUTPUT, "harness emitted oversized or excessive result lines")
            clean = line.rstrip("\r\n")
            if sink is not None:
                sink.append(clean)
            if echo:
                print(f"  | {clean}", file=sys.stderr, flush=True)
        exit_code = proc.wait(timeout=10.0)
    except subprocess.TimeoutExpired:
        exit_code = None
    finally:
        if proc.poll() is None:
            # Signal SIGTERM first so the parent harness terminates and reaps its
            # separate-session worker cleanly (even if stopped/frozen) before SIGKILL.
            try:
                proc.terminate()
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    pass
        err_th.join(timeout=2.0)
        if in_main_thread and prev_sigterm is not None:
            signal.signal(signal.SIGTERM, prev_sigterm)

    if not result_lines:
        phase = "after load_model (during warmup/eval)" if loaded_at is not None else "during import/load_model"
        detail = (
            f"local harness exited with status {exit_code} without a harness result ({phase})"
            if exit_code is not None and exit_code != 0
            else f"local harness ended without a harness result ({phase})"
        )
        raise R.SolutionRejected(R.SANDBOX_FAILED, detail)

    result = parse_result("".join(result_lines), prefix=prefix)
    wall = time.monotonic() - (started_at if started_at is not None else t0)
    host_load_s = round(loaded_at - started_at, 3) if (loaded_at is not None and started_at is not None) else None
    result["cpus"] = int(descriptor["cpus"])
    result["memory_mib"] = int(descriptor.get("memory_mib") or min(4096, int(manifest["hardware"]["max_memory_mib"])))
    result["sandbox_wall_s"] = round(wall, 1)
    if host_load_s is not None:
        result["host_load_s"] = host_load_s
    if result.get("status") != "passed":
        code = R.sanitize_sandbox_reason(result.get("reason_code"), default=R.SANDBOX_FAILED)
        detail = str(result.get("detail", ""))[:2000]
        raise R.SolutionRejected(code, detail)
    if loaded_at is None:
        raise R.SolutionRejected(R.SANDBOX_FAILED, "local harness ended without completing model load")
    reported_load = result.get("load_total_s")
    if (isinstance(reported_load, bool) or not isinstance(reported_load, (int, float))
            or not math.isfinite(reported_load) or reported_load < 0):
        raise R.SolutionRejected(R.SANDBOX_FAILED, "harness result missing valid load_total_s")
    skew_grace = min(LOAD_MARKER_SKEW_GRACE_S, load_limit * 0.05)
    if reported_load > load_limit or (
        host_load_s is not None
        and (host_load_s > load_limit + skew_grace
             or (host_load_s > load_limit and host_load_s - float(reported_load) > skew_grace))
    ):
        actual = max(float(reported_load), host_load_s or 0.0)
        raise R.SolutionRejected(R.LOAD_TIMEOUT, f"load took {actual:.1f}s (limit {load_limit:.0f}s)")
    return result


# ── the whole thing ─────────────────────────────────────────────────────────


@dataclass
class ValidateOptions:
    campaign_id: str
    api_url: str | None = None
    manifest_file: Path | None = None
    modal_environment: str | None = None
    cache_dir: Path = Path.home() / ".cache" / "radiant-sdk"
    static_only: bool = False
    local: bool = False
    weights_dir: Path | None = None
    gpu_wait_s: float = 900.0


def validate(zip_path: Path, opts: ValidateOptions) -> dict[str, Any]:
    if opts.static_only and opts.local:
        raise ValueError("--static-only and --local cannot be used together")
    if opts.weights_dir is not None and not opts.local:
        raise ValueError("--weights-dir can only be used with --local")

    campaign = fetch_campaign(opts.campaign_id, api_url=opts.api_url, manifest_file=opts.manifest_file)
    manifest = campaign["manifest"]
    log("campaign", f"{campaign['campaign_id']} ({campaign.get('status')}) {campaign['manifest_hash']}")
    if campaign.get("status") not in (None, "open", "fixture") or campaign.get("accepting_submissions") is False:
        log("warning", f"campaign {campaign['campaign_id']} is not currently accepting new submissions "
                       f"(status={campaign.get('status')!r})")
    data = zip_path.read_bytes()
    report = run_static_checks(data, manifest)
    descriptor = dict(report.descriptor)
    log("static", f"passed: {len(report.files)} files, {report.sha256}, code {report.code_sha256}")
    if opts.static_only:
        return {"status": "static_passed", "sha256": report.sha256, "code_sha256": report.code_sha256}

    formats = manifest["gates"].get("weights_formats", ["safetensors"])
    if opts.local and opts.weights_dir is not None:
        weights_dir = Path(opts.weights_dir).resolve()
        weights = check_local_weights_dir(weights_dir, manifest["limits"]["max_weights_mb"], formats)
        log("weights", f"local dir {weights_dir}: {weights['files']} files, "
                       f"{weights['bytes'] / 1e6:.1f} MB (HF check skipped locally)")
    else:
        hf_cache = opts.cache_dir / "hf"
        cached_target = hf_cache / report.env["HF_REPO_ID"].replace("/", "--") / report.env["HF_REVISION"]
        had_cached_target = cached_target.exists()
        try:
            weights_dir, weights = fetch_weights(report.env, manifest["limits"]["max_weights_mb"], hf_cache, formats)
        except R.SolutionRejected as exc:
            if had_cached_target and exc.code == R.HF_WEIGHTS_FORMAT and "does not match pinned revision" in exc.detail:
                shutil.rmtree(cached_target, ignore_errors=True)
                weights_dir, weights = fetch_weights(report.env, manifest["limits"]["max_weights_mb"], hf_cache, formats)
            else:
                raise
        log("weights", f"{weights['repo']}@{weights['revision'][:12]}: {weights['files']} files, "
                       f"{weights['bytes'] / 1e6:.1f} MB, hashes match")

    files = read_zip(data, max_zip_mb=manifest["limits"]["max_solution_zip_mb"],
                     max_unzipped_mb=manifest["limits"]["max_solution_unzipped_mb"])
    if opts.local:
        with tempfile.TemporaryDirectory(prefix="radiant-sdk-") as tmp:
            code_dir = Path(tmp) / "solution"
            for name, content in files.items():
                if name == ".env":
                    continue
                p = code_dir / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(content)
            log(
                "qualify",
                "running local qualification without Modal (runs with your OS account permissions — "
                "use only on trusted code/weights or in an isolated container; Modal image build, "
                "wheel install, and cgroup memory limits are NOT tested)",
            )
            qual = run_local_qualification(code_dir, weights_dir, descriptor, manifest, echo=True)
        inv_msg = (
            f", invariance max_diff {qual['invariance_max_diff']:.4f} (limit {BATCH_INVARIANCE_TOL:.2f})"
            if isinstance(qual.get("invariance_max_diff"), (int, float))
            else ""
        )
        eval_time = qual.get("eval_s", qual.get("batch_s"))
        log("qualify", f"local passed (device={qual.get('device')}): load {qual['load_total_s']}s "
                       f"(limit {manifest['limits']['model_load_timeout_s']}s), single {qual['single_s']}s, "
                       f"{qual['images']} images in {eval_time}s{inv_msg}")
        log("receipt", f"no Modal receipt written; submit with `radiant-sdk submit {zip_path} "
                       f"--campaign {opts.campaign_id} --skip-modal-validate`")
        return {
            "status": "local_passed",
            "sha256": report.sha256,
            "code_sha256": report.code_sha256,
            "weights": weights,
            "qualification": qual,
        }

    import modal

    require_modal_credentials()
    with tempfile.TemporaryDirectory(prefix="radiant-sdk-") as tmp:
        code_dir = Path(tmp) / "solution"
        for name, content in files.items():
            if name == ".env":
                continue  # the token never reaches the image
            p = code_dir / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(content)
        try:
            app = modal.App.lookup("radiant-sdk-validate", create_if_missing=True,
                                   environment_name=opts.modal_environment)
        except modal.exception.AuthError:
            raise ValueError("Modal rejected your token. " + MODAL_SETUP_HINT) from None
        log("build", f"building the image (limit {manifest['limits']['modal_build_timeout_s']}s); "
                     "cached layers are reused")
        t0 = time.monotonic()
        image_id = _build_with_deadline(
            code_dir, weights_dir,
            app_name="radiant-sdk-validate",
            environment=opts.modal_environment,
            seconds=manifest["limits"]["modal_build_timeout_s"],
        )
        image = modal.Image.from_id(image_id)
        log("build", f"done in {time.monotonic() - t0:.0f}s")
        log(
            "qualify",
            f"offline sandbox on {descriptor['gpu'] or 'CPU-only'}, {descriptor['cpus']} CPUs, "
            f"{descriptor['memory_mib']} MiB RAM; harness log follows",
        )
        qual = run_qualification(modal, app, image, descriptor, manifest, gpu_wait_s=opts.gpu_wait_s,
                                 token=secrets.token_hex(16), check_isolation=True)
    inv_msg = (
        f", invariance max_diff {qual['invariance_max_diff']:.4f} (limit {BATCH_INVARIANCE_TOL:.2f})"
        if isinstance(qual.get("invariance_max_diff"), (int, float))
        else ""
    )
    eval_time = qual.get("eval_s", qual.get("batch_s"))
    log("qualify", f"passed: load {qual['load_total_s']}s (limit {manifest['limits']['model_load_timeout_s']}s), "
                   f"single {qual['single_s']}s, {qual['images']} images in {eval_time}s{inv_msg}; "
                   f"about ${qual['approx_cost_usd']}")
    path = write_receipt(zip_path, report, campaign, weights, qual)
    log("receipt", f"wrote {path} (valid 24 h for this exact zip and campaign)")
    return {"status": "passed", "receipt": str(path), "sha256": report.sha256, "qualification": qual}


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--_build-image":
        sys.exit(_build_image_child(sys.argv[2]))
    sys.exit(2)
