"""Private Hugging Face download with a miner token, pin upload, org quota.

Mirrors gates g5 and g9 (see the build plan's Weight pinning section):

hf_private_download  the miner's private repo is unreadable anonymously, and
                     the miner's token downloads it at a pinned revision with
                     every LFS file matching its recorded sha256
hf_token_scope       the miner token is fine-grained and has no write scope
hf_pin_upload        the validator's write token creates a private repo in
                     HF_PIN_ORG named by the pin rule, uploads the same files,
                     and the repo is unreadable anonymously; deleted afterwards
hf_org_quota         the pin org's private storage use and limit

Environment:
    HF_MINER_REPO       a private model repo, e.g. someuser/rad-r0-miner
    HF_MINER_REVISION   optional commit sha (default: resolve main)
    HF_MINER_TOKEN      fine-grained read token scoped to that repo
    HF_PIN_ORG          validator org that holds pins
    HF_PIN_TOKEN        write token for HF_PIN_ORG (only the pin gate uses it)
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any

from .report import GateResult, GateStatus

HF_REPO_NAME_MAX = 96
_NAME_OK = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*[A-Za-z0-9]$")


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--keep", action="store_true", help="keep the probe pin repo")


def pin_repo_name(campaign_id: str, hotkey: str, submission_id: int) -> str:
    """rad-<campaign_id>-<hotkey>-s<submission_id>, within Hugging Face's rules."""
    if not isinstance(submission_id, int) or submission_id < 0:
        raise ValueError("submission_id must be a non-negative int")
    if len(campaign_id) > 24:
        raise ValueError("campaign_id is capped at 24 characters")
    name = f"rad-{campaign_id}-{hotkey}-s{submission_id}"
    if len(name) > HF_REPO_NAME_MAX:
        raise ValueError(f"pin name is {len(name)} characters, over {HF_REPO_NAME_MAX}")
    if "--" in name or ".." in name or not _NAME_OK.match(name):
        raise ValueError(f"pin name {name!r} breaks Hugging Face naming rules")
    return name


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_blob_sha1(path: Path) -> str:
    size = path.stat().st_size
    h = hashlib.sha1()
    h.update(f"blob {size}\0".encode("ascii"))
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _format_hf_error(exc: Exception) -> str:
    if isinstance(exc, ValueError):
        return f"ValueError: {str(exc)[:300]}"
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status is not None:
        return f"{type(exc).__name__} (HTTP {status})"
    return type(exc).__name__


def anonymous_can_read(api, repo_id: str) -> bool:
    from huggingface_hub.utils import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError

    try:
        api.model_info(repo_id, token=False)
        return True
    except (RepositoryNotFoundError, GatedRepoError):
        return False
    except HfHubHTTPError as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status in (401, 403, 404):
            return False
        raise


def token_scope(api, token: str) -> dict[str, Any]:
    who = api.whoami(token=token)
    auth = (who.get("auth") or {}).get("accessToken") or {}
    fine = auth.get("fineGrained") or {}
    scoped = fine.get("scoped") or []
    global_perms = sorted(set(fine.get("global") or []))
    perms = sorted({p for s in scoped for p in (s.get("permissions") or [])} | set(global_perms))
    grants = [
        {
            "name": (s.get("entity") or {}).get("name"),
            "type": (s.get("entity") or {}).get("type"),
            "permissions": sorted(set(s.get("permissions") or [])),
        }
        for s in scoped
    ]
    return {
        "role": auth.get("role"),
        "permissions": perms,
        "global_permissions": global_perms,
        "scoped_entities": [g["name"] for g in grants],
        "scoped_grants": grants,
    }


def _scope_restricted_to_repo(scope: dict[str, Any], repo: str) -> tuple[bool, list[str]]:
    """Return (True, []) only if effective grants are restricted strictly to `repo`."""
    unexpected: list[str] = []
    for perm in scope.get("global_permissions") or []:
        if "repo" in perm.lower() or "org" in perm.lower():
            unexpected.append(f"global:{perm}")

    grants = scope.get("scoped_grants")
    if grants is None:
        entities = scope.get("scoped_entities") or []
        grants = [{"name": e, "type": None, "permissions": scope.get("permissions") or []} for e in entities]
    active = [g for g in grants if g.get("permissions", True)]
    if not active:
        return False, unexpected

    matched_target = False
    for g in active:
        name = g.get("name")
        etype = g.get("type")
        if etype in ("org", "user") or not name or "/" not in name:
            unexpected.append(f"{etype or 'scope'}:{name}")
        elif etype not in (None, "model"):
            unexpected.append(f"{etype}:{name}")
        elif name != repo:
            unexpected.append(name)
        else:
            matched_target = True
    return matched_target and not unexpected, unexpected


def run(args: argparse.Namespace) -> list[GateResult]:
    try:
        from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    except ImportError:
        return [GateResult("hf", GateStatus.BLOCKED, "huggingface_hub not installed (uv sync --extra r0)")]

    repo = os.getenv("HF_MINER_REPO", "")
    miner_token = os.getenv("HF_MINER_TOKEN", "")
    org = os.getenv("HF_PIN_ORG", "")
    pin_token = os.getenv("HF_PIN_TOKEN", "")
    api = HfApi()
    results: list[GateResult] = []

    # g5: private download with the miner token
    files: dict[str, str] = {}
    local: Path | None = None
    download_ok = False
    if not (repo and miner_token):
        results.append(GateResult("hf_private_download", GateStatus.BLOCKED, "HF_MINER_REPO / HF_MINER_TOKEN not set"))
        results.append(GateResult("hf_token_scope", GateStatus.BLOCKED, "HF_MINER_TOKEN not set"))
    else:
        try:
            public = anonymous_can_read(api, repo)
            info = api.model_info(repo, revision=os.getenv("HF_MINER_REVISION") or None,
                                  files_metadata=True, token=miner_token)
            is_private = bool(getattr(info, "private", False))
            expected = {s.rfilename: s.lfs.sha256 for s in info.siblings if getattr(s, "lfs", None)}
            local = Path(tempfile.mkdtemp(prefix="r0-hf-"))
            snapshot_download(repo, revision=info.sha, token=miner_token, local_dir=local)
            for path in sorted(p for p in local.rglob("*") if p.is_file() and ".cache" not in p.parts):
                files[path.relative_to(local).as_posix()] = sha256_file(path)
            mismatched = [f for f, h in expected.items() if files.get(f) != h]
            ok = is_private and not public and bool(files) and not mismatched
            download_ok = ok
            results.append(GateResult(
                "hf_private_download", GateStatus.PASSED if ok else GateStatus.FAILED,
                f"{len(files)} files at {info.sha[:12]}; private={is_private}; "
                f"anonymous read {'allowed' if public else 'refused'}; "
                f"{len(mismatched)} LFS hash mismatches",
                {"repo": repo, "revision": info.sha, "private": is_private, "files": len(files),
                 "bytes": sum(p.stat().st_size for p in local.rglob('*') if p.is_file() and ".cache" not in p.parts),
                 "anonymous_read": public, "lfs_mismatches": mismatched}))
        except Exception as exc:
            results.append(GateResult("hf_private_download", GateStatus.FAILED, _format_hf_error(exc)))
        try:
            scope = token_scope(api, miner_token)
            writes = [p for p in scope["permissions"] if "write" in p.lower()]
            repo_restricted, unexpected_grants = _scope_restricted_to_repo(scope, repo)
            ok = scope["role"] == "fineGrained" and not writes and repo_restricted
            results.append(GateResult(
                "hf_token_scope", GateStatus.PASSED if ok else GateStatus.FAILED,
                f"role {scope['role']}, write permissions: {writes or 'none'}, "
                f"repo-scoped to {repo}: {repo_restricted}"
                + (f" (unexpected: {', '.join(unexpected_grants)})" if unexpected_grants else ""),
                {**scope, "target_repo": repo, "repo_restricted": repo_restricted,
                 "unexpected_grants": unexpected_grants}))
        except Exception as exc:
            results.append(GateResult("hf_token_scope", GateStatus.FAILED, _format_hf_error(exc)))

    # g9: pin into the validator org
    if not (org and pin_token):
        results.append(GateResult("hf_pin_upload", GateStatus.BLOCKED, "HF_PIN_ORG / HF_PIN_TOKEN not set"))
        results.append(GateResult("hf_org_quota", GateStatus.BLOCKED, "HF_PIN_ORG / HF_PIN_TOKEN not set"))
    elif not download_ok or local is None or not files:
        reason = "nothing downloaded to pin" if (local is None or not files) else "download verification did not pass"
        results.append(GateResult("hf_pin_upload", GateStatus.BLOCKED, reason))
    else:
        name = pin_repo_name("r0probe", uuid.uuid4().hex, 0)
        pin_id = f"{org}/{name}"
        created = False
        pin_result: GateResult | None = None
        cleanup_error: str | None = None
        try:
            api.create_repo(pin_id, private=True, repo_type="model", token=pin_token)
            created = True
            api.upload_folder(repo_id=pin_id, folder_path=str(local), token=pin_token,
                              ignore_patterns=[".cache/*", "**/.cache/*"], commit_message="R0 pin probe")
            info = api.model_info(pin_id, files_metadata=True, token=pin_token)
            siblings = {s.rfilename: s for s in (info.siblings or [])}
            missing: list[str] = []
            mismatched: list[str] = []
            for relpath, expected_sha256 in files.items():
                sib = siblings.get(relpath)
                if sib is None:
                    missing.append(relpath)
                    continue
                lfs = getattr(sib, "lfs", None)
                if lfs is not None and getattr(lfs, "sha256", None):
                    if lfs.sha256 != expected_sha256:
                        mismatched.append(relpath)
                else:
                    blob_id = getattr(sib, "blob_id", None)
                    if blob_id:
                        if git_blob_sha1(local / relpath) != blob_id:
                            mismatched.append(relpath)
                    else:
                        with tempfile.TemporaryDirectory(prefix="r0-hf-verify-") as tmpdir:
                            dl_path = Path(hf_hub_download(
                                pin_id, filename=relpath, revision=info.sha,
                                token=pin_token, local_dir=tmpdir,
                            ))
                            if sha256_file(dl_path) != expected_sha256:
                                mismatched.append(relpath)
            public = anonymous_can_read(api, pin_id)
            ok = bool(info.private) and not public and not missing and not mismatched
            pin_result = GateResult(
                "hf_pin_upload", GateStatus.PASSED if ok else GateStatus.FAILED,
                f"pinned {len(files) - len(missing)}/{len(files)} source files to a private repo; anonymous read "
                f"{'allowed' if public else 'refused'}; {len(missing)} missing, {len(mismatched)} hash mismatches",
                {"pin_repo": pin_id, "name_length": len(name), "private": info.private,
                 "anonymous_read": public, "revision": info.sha,
                 "verified_files": len(files) - len(missing) - len(mismatched),
                 "missing_files": missing, "mismatched_files": mismatched})
        except Exception as exc:
            pin_result = GateResult("hf_pin_upload", GateStatus.FAILED, _format_hf_error(exc), {"pin_repo": pin_id})
        finally:
            if created and not args.keep:
                try:
                    api.delete_repo(pin_id, token=pin_token)
                except Exception as exc:
                    cleanup_error = _format_hf_error(exc)
                    print(f"WARNING: failed to delete probe pin repo {pin_id} ({cleanup_error})", file=sys.stderr)
        if pin_result is not None:
            if cleanup_error is not None:
                pin_result = GateResult(
                    pin_result.gate,
                    pin_result.status,
                    f"{pin_result.summary}; cleanup failed for {pin_id} ({cleanup_error})",
                    {**pin_result.details, "cleanup_failed": True, "cleanup_error": cleanup_error,
                     "leftover_pin_repo": pin_id},
                )
            results.append(pin_result)

    if org and pin_token:
        results.append(_quota(org, pin_token))
    if local is not None:
        shutil.rmtree(local, ignore_errors=True)
    return results


def _quota(org: str, token: str) -> GateResult:
    """Hugging Face has no documented quota endpoint; try the known candidates."""
    import requests

    tried = {}
    for path in (f"/api/organizations/{org}/storage", f"/api/organizations/{org}/overview"):
        try:
            r = requests.get(f"https://huggingface.co{path}", headers={"Authorization": f"Bearer {token}"}, timeout=20)
            tried[path] = r.status_code
            if r.ok:
                body = r.json()
                used = next(
                    (body[k] for k in ("usedStorage", "storageUsed", "privateStorageUsed") if body.get(k) is not None),
                    None,
                )
                limit = next(
                    (body[k] for k in ("storageLimit", "privateStorageLimit") if body.get(k) is not None),
                    None,
                )
                if used is not None and limit is not None and limit > 0:
                    return GateResult("hf_org_quota", GateStatus.PASSED,
                                      f"{used / 1e9:.1f} GB of {limit / 1e9:.0f} GB private storage used",
                                      {"org": org, "used_bytes": used, "limit_bytes": limit})
        except Exception as exc:
            tried[path] = type(exc).__name__
    return GateResult("hf_org_quota", GateStatus.PENDING,
                      f"no quota API answered; read it at https://huggingface.co/organizations/{org}/settings/billing",
                      {"org": org, "tried": tried})
