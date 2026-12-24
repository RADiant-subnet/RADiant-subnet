"""Gate g9: pin a submission's weights into a private repo in the validator's HF org.

The last gate, so only submissions that pass everything are pinned. The
files are the ones g5 downloaded and hash-checked; no token can both read the
miner's private repo and write ours, so this is an upload, not a server-side
copy. Pins are named rad-<campaign_id>-<hotkey>-s<submission_id>, stay
private until reveal (R7), and rebuild an image if Modal ever loses one.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

HF_REPO_NAME_MAX = 96
_NAME_OK = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*[A-Za-z0-9]$")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def local_file_hashes(weights_dir: Path) -> dict[str, str]:
    """{relative posix path: sha256 hex} for every file in weights_dir (excluding .cache)."""
    return {
        p.relative_to(weights_dir).as_posix(): _sha256_file(p)
        for p in sorted(x for x in weights_dir.rglob("*") if x.is_file() and ".cache" not in x.parts)
    }


def pin_repo_name(campaign_id: str, hotkey: str, submission_id: int, *, attempt: str | None = None) -> str:
    if isinstance(submission_id, bool) or not isinstance(submission_id, int) or submission_id < 0:
        raise ValueError("submission_id must be a non-negative int")
    if len(campaign_id) > 24:
        raise ValueError("campaign_id is capped at 24 characters")
    suffix = f"-{attempt}" if attempt else ""
    name = f"rad-{campaign_id}-{hotkey}-s{submission_id}{suffix}"
    if len(name) > HF_REPO_NAME_MAX:
        raise ValueError(f"pin name is {len(name)} characters, over {HF_REPO_NAME_MAX}")
    if "--" in name or ".." in name or not _NAME_OK.match(name):
        raise ValueError(f"pin name {name!r} breaks Hugging Face naming rules")
    return name


@dataclass(frozen=True)
class Pinned:
    repo: str
    revision: str
    files: dict[str, str]  # path -> sha256 (LFS) or "" for small files


def pin(
    weights_dir: Path,
    *,
    org: str,
    token: str,
    campaign_id: str,
    hotkey: str,
    submission_id: int,
    attempt: str | None = None,
) -> Pinned:
    from huggingface_hub import HfApi

    if not (org and token):
        raise RuntimeError("HF_PIN_ORG and HF_PIN_TOKEN must be set for gate g9")
    local_hashes = local_file_hashes(weights_dir)
    if not any(rel.lower().endswith(".safetensors") for rel in local_hashes):
        raise RuntimeError("no .safetensors weight files found to pin")
    api = HfApi(token=token)
    repo = f"{org}/{pin_repo_name(campaign_id, hotkey, submission_id, attempt=attempt)}"
    existed = bool(api.repo_exists(repo, repo_type="model")) if hasattr(api, "repo_exists") else False
    api.create_repo(repo, repo_type="model", private=True, exist_ok=(attempt is None))
    try:
        commit = api.upload_folder(repo_id=repo, folder_path=str(weights_dir),
                                   commit_message=f"pin submission {submission_id}",
                                   ignore_patterns=[".cache/*", ".cache/**"])
        info = api.model_info(repo, revision=commit.oid, files_metadata=True)
        if not info.private:
            raise RuntimeError(f"{repo} is not private")
        mismatched = [
            s.rfilename for s in info.siblings
            if s.lfs and s.rfilename in local_hashes and s.lfs.sha256 != local_hashes[s.rfilename]
        ]
        if mismatched:
            raise RuntimeError(f"pinned LFS hash mismatch for {', '.join(mismatched)}")
        files = {
            s.rfilename: local_hashes.get(s.rfilename, s.lfs.sha256 if s.lfs else "")
            for s in info.siblings
        }
        return Pinned(repo, commit.oid, files)
    except Exception:
        if not existed:
            try:
                api.delete_repo(repo, repo_type="model")
            except Exception:
                pass
        raise


_PIN_PREFIX = "RADIANT_PINNED "
_PIN_STAGE_PY = """\
import os, pathlib, shutil, sys

src_root = pathlib.Path("/weights")
dst_root = pathlib.Path("/pin_stage")
if src_root.is_symlink() or not src_root.is_dir():
    sys.exit("missing or symlinked /weights directory in built image")
dst_root.mkdir(parents=True, exist_ok=True)
copied = 0
has_weights = False
for p in sorted(src_root.rglob("*")):
    rel = p.relative_to(src_root)
    if any(part.startswith(".") for part in rel.parts[:-1]):
        sys.exit(f"refusing hidden dot-directory in /weights: {rel}")
    if p.is_symlink():
        sys.exit(f"refusing symlink in /weights: {p}")
    if p.is_file():
        dest = dst_root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dest)
        copied += 1
        if rel.as_posix().lower().endswith(".safetensors"):
            has_weights = True
if copied == 0:
    sys.exit("no weight files found in /weights")
if not has_weights:
    sys.exit("no .safetensors weight files found in /weights")
os.sync()
print(f"RADIANT_PIN_STAGED {copied}", flush=True)
"""
_PIN_SANDBOX_PY = """\
import hashlib, json, os, pathlib, sys
from huggingface_hub import HfApi

weights_dir = pathlib.Path("/weights")
org = os.environ["RADIANT_PIN_ORG"]
repo_name = os.environ["RADIANT_PIN_REPO_NAME"]
submission_id = int(os.environ["RADIANT_PIN_SUB_ID"])
token = os.environ["HF_PIN_TOKEN"]

def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

local_hashes = {}
for x in sorted(weights_dir.rglob("*")):
    rel = x.relative_to(weights_dir)
    if any(part.startswith(".") for part in rel.parts[:-1]):
        sys.exit(f"refusing hidden dot-directory in staged weights: {rel}")
    if x.is_symlink():
        sys.exit(f"refusing symlink in staged weights: {x}")
    if x.is_file():
        local_hashes[rel.as_posix()] = sha256_file(x)
if not local_hashes:
    sys.exit("no weight files found in staged /weights volume")
if not any(rel.lower().endswith(".safetensors") for rel in local_hashes):
    sys.exit("no .safetensors weight files found in staged /weights volume")
api = HfApi(token=token)
repo = f"{org}/{repo_name}"
existed = bool(api.repo_exists(repo, repo_type="model"))
api.create_repo(repo, repo_type="model", private=True, exist_ok=(os.environ.get("RADIANT_PIN_UNIQUE") != "1"))
try:
    commit = api.upload_folder(
        repo_id=repo,
        folder_path=str(weights_dir),
        commit_message=f"pin submission {submission_id}",
        ignore_patterns=[".cache/*", ".cache/**"],
    )
    info = api.model_info(repo, revision=commit.oid, files_metadata=True)
    if not info.private:
        raise RuntimeError(f"{repo} is not private")
    mismatched = [
        s.rfilename for s in info.siblings
        if s.lfs and s.rfilename in local_hashes and s.lfs.sha256 != local_hashes[s.rfilename]
    ]
    if mismatched:
        raise RuntimeError(f"pinned LFS hash mismatch for {', '.join(mismatched)}")
    files = {
        s.rfilename: local_hashes.get(s.rfilename, s.lfs.sha256 if s.lfs else "")
        for s in info.siblings
    }
    print("RADIANT_PINNED " + json.dumps({"repo": repo, "revision": commit.oid, "files": files}, sort_keys=True), flush=True)
except Exception:
    if not existed:
        try:
            api.delete_repo(repo, repo_type="model")
        except Exception:
            pass
    raise
"""


def _clean_pin_uploader_image(modal_mod):
    """Validator-only clean image for uploading staged weights to Hugging Face (zero miner layers)."""
    return (
        modal_mod.Image.debian_slim(python_version="3.12")
        .pip_install("huggingface-hub==2.5.0", extra_options="--only-binary=:all: --no-cache-dir")
    )


def pin_from_image(
    image_id: str,
    *,
    org: str,
    token: str,
    campaign_id: str,
    hotkey: str,
    submission_id: int,
    environment: str | None = None,
    timeout_s: int = 600,
    attempt: str | None = None,
    app_name: str | None = None,
) -> Pinned:
    """Pin ``/weights`` directly from a built Modal image to the validator's private HF org.

    Runs in two strictly isolated Modal CPU sandboxes so ``HF_PIN_TOKEN`` NEVER shares a
    container or image with miner-built layers:
      1. Stage 1 (offline ``block_network=True``, ``secrets=[]``, miner ``image_id``):
         copies regular non-symlink files from ``/weights`` onto an ephemeral Modal Volume v2.
      2. Stage 2 (clean validator-only ``debian_slim`` + ``huggingface-hub`` image, read-only
         staging Volume, ``HF_PIN_TOKEN`` secret): verifies files and uploads to the private
         validator HF org. The ephemeral staging Volume is always deleted in ``finally:``.
    """
    import secrets

    import modal

    from radiant_sdk.validate import SYSTEM_PYTHON
    from sandbox import submission_app_name

    if not (org and token):
        raise RuntimeError("HF_PIN_ORG and HF_PIN_TOKEN must be set for gate g9")
    repo_name = pin_repo_name(campaign_id, hotkey, submission_id, attempt=attempt)
    resolved_app_name = app_name or submission_app_name(campaign_id, submission_id, "build")
    env_name = environment or None
    app = modal.App.lookup(resolved_app_name, create_if_missing=True, environment_name=env_name)
    tags = {"purpose": "radiant-hf-pin", "submission_id": str(submission_id)}
    if re.fullmatch(r"[a-zA-Z0-9._-]{1,63}", campaign_id):
        tags["campaign_id"] = campaign_id

    stage_vol_name = f"rad-pin-{submission_id}-{secrets.token_hex(8)}"
    stage_vol = modal.Volume.from_name(
        stage_vol_name,
        create_if_missing=True,
        version=2,
        environment_name=env_name,
    )

    try:
        # Stage 1: extract /weights from miner image strictly offline with zero secrets,
        # running root-owned /usr/local/bin/python -S -P (zero site-packages/.pth, immune to MINER_VENV).
        stage_sb = modal.Sandbox.create(
            SYSTEM_PYTHON, "-S", "-P", "-c", _PIN_STAGE_PY,
            app=app,
            image=modal.Image.from_id(image_id),
            cpu=2.0,
            memory=2048,
            timeout=min(timeout_s, 300),
            block_network=True,
            secrets=[],
            volumes={"/pin_stage": stage_vol},
            include_oidc_identity_token=False,
            tags={**tags, "phase": "stage"},
        )
        try:
            stage_out = stage_sb.stdout.read()
            stage_err = stage_sb.stderr.read()
            stage_sb.wait(raise_on_termination=False)
            stage_rc = stage_sb.returncode
        finally:
            try:
                stage_sb.terminate()
            except Exception:
                pass
        if stage_rc != 0:
            tail = "\n".join((stage_err or stage_out or "").splitlines()[-15:])
            raise RuntimeError(f"Modal HF pin weight staging failed (exit {stage_rc}): {tail[-1000:]}")

        # Stage 2: upload from a 100% validator-owned clean image mounting staged /weights read-only.
        pin_img = _clean_pin_uploader_image(modal)
        sb = modal.Sandbox.create(
            "python", "-P", "-c", _PIN_SANDBOX_PY,
            app=app,
            image=pin_img,
            cpu=2.0,
            memory=2048,
            timeout=timeout_s,
            secrets=[modal.Secret.from_dict({"HF_PIN_TOKEN": token})],
            volumes={"/weights": stage_vol.read_only()},
            env={
                "RADIANT_PIN_ORG": org,
                "RADIANT_PIN_REPO_NAME": repo_name,
                "RADIANT_PIN_SUB_ID": str(submission_id),
                "RADIANT_PIN_UNIQUE": "1" if attempt else "0",
            },
            include_oidc_identity_token=False,
            tags=tags,
        )
        try:
            stdout = sb.stdout.read()
            stderr = sb.stderr.read()
            sb.wait(raise_on_termination=False)
            rc = sb.returncode
        finally:
            try:
                sb.terminate()
            except Exception:
                pass
    finally:
        try:
            modal.Volume.objects.delete(stage_vol_name, allow_missing=True, environment_name=env_name)
        except Exception as exc:
            import logging

            logging.getLogger("radiant.hf_pin").warning(
                "failed to delete ephemeral HF pin staging volume %s (env=%s): %s",
                stage_vol_name,
                env_name,
                exc,
            )

    if rc != 0:
        tail = "\n".join((stderr or stdout or "").splitlines()[-15:])
        raise RuntimeError(f"Modal HF pin failed (exit {rc}): {tail[-1000:]}")
    for line in reversed((stdout or "").splitlines()):
        if line.startswith(_PIN_PREFIX):
            data = json.loads(line[len(_PIN_PREFIX):])
            return Pinned(data["repo"], data["revision"], data["files"])
    raise RuntimeError("Modal HF pin sandbox exited without RADIANT_PINNED result")


def verify_pin_refs(api, repo: str, expected_revision: str) -> None:
    """Verify the entire repo exposes only ``expected_revision`` on ``main`` (no moved HEAD, extra branches, or tags)."""
    # Query default branch HEAD (no revision= arg!) so a new commit pushed to main is caught.
    info = api.model_info(repo)
    if info.sha != expected_revision:
        raise RuntimeError(
            f"{repo} default branch revision mismatch: expected {expected_revision}, got {info.sha}"
        )
    if hasattr(api, "list_repo_refs"):
        refs = api.list_repo_refs(repo, repo_type="model")
        branches = list(getattr(refs, "branches", None) or [])
        tags = list(getattr(refs, "tags", None) or [])
        converts = list(getattr(refs, "converts", None) or [])
        if tags:
            tag_names = [getattr(t, "name", str(t)) for t in tags]
            raise RuntimeError(f"{repo} has unexpected tags before/after reveal: {tag_names}")
        if converts:
            raise RuntimeError(f"{repo} has unexpected convert refs before/after reveal")
        if len(branches) != 1 or getattr(branches[0], "name", None) != "main":
            branch_names = [getattr(b, "name", str(b)) for b in branches]
            raise RuntimeError(f"{repo} must have only the 'main' branch, found: {branch_names}")
        main_commit = getattr(branches[0], "target_commit", None)
        if main_commit != expected_revision:
            raise RuntimeError(
                f"{repo} main branch revision mismatch: expected {expected_revision}, got {main_commit}"
            )


def make_public(repo: str, *, token: str, expected_revision: str | None = None) -> dict[str, str | bool]:
    """Switch a pinned model repo from private to public and verify its visibility + refs (R7)."""
    from huggingface_hub import HfApi

    if not token:
        raise RuntimeError("HF_PIN_TOKEN must be set to publish a pinned repo")
    api = HfApi(token=token)
    if expected_revision:
        verify_pin_refs(api, repo, expected_revision)
    api.update_repo_settings(repo_id=repo, private=False, repo_type="model")
    info = api.model_info(repo)
    if info.private:
        raise RuntimeError(f"{repo} remained private after update_repo_settings")
    if expected_revision:
        verify_pin_refs(api, repo, expected_revision)
    return {"repo": repo, "private": False, "sha": str(info.sha or "")}
