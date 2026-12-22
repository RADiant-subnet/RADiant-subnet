"""The gate pipeline: g0 to g9, fail-fast, with a persisted state and event per step.

    pending -> gating -> [g0 .. g9] -> queued          (ready for rounds, R6)
                      -> rejected (reason_code)        (the miner's fault; final)
                      -> rejected_duplicate (g6)
                      -> infra_failed                  (not the miner's fault)

An infrastructure failure (no GPU within SANDBOX_GPU_WAIT_S, a Modal or
storage error, a validator bug) is never scored or rejected. The submission
goes back to pending once; a second infrastructure failure is terminal until
an operator requeues it.

Every external effect goes through ``Deps``, so the pipeline runs the same
in tests (fakes) and in the worker (Modal, Hugging Face, the bucket).

After g5 the stored zip is replaced by a copy without .env (checked against
code_sha256), so the miner's HF token leaves the bucket as soon as it has
been used. A submission rejected after its zip was fetched gets the same
treatment; a zip that can't be read at all is deleted.
"""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import AbstractContextManager
import hashlib
import inspect
import logging
import re
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from psycopg.types.json import Jsonb

import config
from campaign import store
from radiant_sdk import reasons as R
from radiant_sdk.checks import StaticReport, code_sha256, read_zip, run_static_checks_on_files
from radiant_sdk.redact import redact_text
from sandbox import submission_app_name

logger = logging.getLogger("radiant.pipeline")

LEASE = "2 hours"
TERMINAL = ("queued", "rejected", "rejected_duplicate", "infra_failed")


class Infra(Exception):
    def __init__(self, code: str, detail: str) -> None:
        self.code, self.detail = code, detail
        super().__init__(f"{code}: {detail}")


class Duplicate(Exception):
    pass


class LeaseLost(Exception):
    """Raised when another worker reclaimed this submission's lease."""


class _WorkerConnectError(Exception):
    """Raised when a worker thread fails to open its DB connection before process() starts."""


@dataclass(frozen=True)
class CodeArchive:
    """Opaque, sandbox-verified stripped code archive passed directly to Modal g7 build."""

    zip_bytes: bytes
    lock_text: str
    code_sha256: str
    max_zip_mb: int
    max_unzipped_mb: int


@dataclass
class Deps:
    """External effects. The worker wires the real ones (see ``real_deps``)."""

    head_size: Callable[[str], int | None]
    fetch: Callable[[str, int], bytes]
    put: Callable[[str, bytes], None]
    delete: Callable[[str], None]
    fetch_weights: Callable[[dict, int, Path, list], tuple[Path | None, dict]]
    build: Callable[[Any, Any, float], Any]               # (Path | CodeArchive, weights, timeout) -> image_id, log
    qualify: Callable[[str, dict, dict, list], dict]      # (image_id, descriptor, manifest, sink) -> result
    pin: Callable[[Any, str, str, int], Any]              # (weights_dir_or_image_id, campaign, hotkey, id) -> repo, revision, files
    inspect_zip: Callable[..., Any] | None = None         # Modal static gate sandbox; None falls back to local (unit tests)


@dataclass
class Run:
    sub: dict
    campaign: dict
    scratch: Path
    lease_until: Any = None
    data: bytes | None = None
    files: dict[str, bytes] | None = None
    stripped_bytes: bytes | None = None
    gate_result: Any = None
    events: list[str] = field(default_factory=list)


# ── helpers ─────────────────────────────────────────────────────────────────

def _assert_lease(conn, sub_id: int, expected_lease: Any) -> None:
    row = conn.execute(
        "SELECT 1 FROM submissions WHERE id = %s AND state = 'gating' AND lease_until = %s FOR SHARE",
        (sub_id, expected_lease),
    ).fetchone()
    if row is None:
        raise LeaseLost(f"submission {sub_id} lease lost")


def event(conn, run: Run, state: str, **detail: Any) -> None:
    conn.execute("INSERT INTO submission_events (submission_id, state, detail) VALUES (%s, %s, %s)",
                 (run.sub["id"], state, Jsonb(detail)))
    run.events.append(state)


def update(conn, sub_id: int, *, expected_lease: Any, **cols: Any) -> None:
    sets = ", ".join(f"{k} = %s" for k in cols) + ", updated_at = now()"
    vals = [Jsonb(v) if isinstance(v, (dict, list)) else v for v in cols.values()]
    cur = conn.execute(
        f"UPDATE submissions SET {sets} WHERE id = %s AND state = 'gating' AND lease_until = %s",
        (*vals, sub_id, expected_lease),
    )
    if cur.rowcount == 0:
        raise LeaseLost(f"submission {sub_id} lease lost")


def save_log(conn, sub_id: int, kind: str, body: str, *, expected_lease: Any = None) -> None:
    if expected_lease is not None:
        with conn.transaction():
            _assert_lease(conn, sub_id, expected_lease)
            conn.execute("""INSERT INTO submission_logs (submission_id, kind, body) VALUES (%s, %s, %s)
                            ON CONFLICT (submission_id, kind) DO UPDATE SET body = EXCLUDED.body, created_at = now()""",
                         (sub_id, kind, redact_text(body)[-200_000:]))
        return
    conn.execute("""INSERT INTO submission_logs (submission_id, kind, body) VALUES (%s, %s, %s)
                    ON CONFLICT (submission_id, kind) DO UPDATE SET body = EXCLUDED.body, created_at = now()""",
                 (sub_id, kind, redact_text(body)[-200_000:]))


def stripped_zip(files: dict[str, bytes]) -> bytes:
    from radiant_sdk.packaging import deterministic_zip

    return deterministic_zip({k: v for k, v in files.items() if k != ".env"})


def _cached_weights_dir(scratch: Path, weights_repo: str | None, weights_revision: str | None) -> Path | None:
    """Return the existing g5 weights dir on scratch without reading or hashing weight files."""
    if not (weights_repo and weights_revision):
        return None
    hf_root = scratch / "hf"
    if not hf_root.is_dir():
        return None
    expected = hf_root / weights_repo.replace("/", "--") / weights_revision
    if expected.is_dir() and any(p.is_file() for p in expected.rglob("*")):
        return expected
    marker = scratch / ".weights_path"
    if marker.is_file():
        rel = marker.read_text().strip()
        if rel:
            hf_resolved = hf_root.resolve()
            cand = (hf_resolved / rel).resolve()
            if cand.is_relative_to(hf_resolved) and cand.is_dir() and any(p.is_file() for p in cand.rglob("*")):
                return cand
    return None


# ── claiming ────────────────────────────────────────────────────────────────

def claim(conn) -> dict | None:
    """Take the earliest claimable submission without racing an earlier same-code commit
    or exceeding one active gating slot per hotkey."""
    with conn.transaction():
        skipped_hotkeys: list[str] = []
        while True:
            cand = conn.execute(
                """
                SELECT s.id, s.hotkey FROM submissions s
                WHERE (
                    (s.state = 'pending' AND (s.next_attempt_at IS NULL OR s.next_attempt_at <= now()))
                    OR (s.state = 'gating' AND s.lease_until < now())
                )
                  AND NOT (s.hotkey = ANY(%s::text[]))
                  AND NOT EXISTS (
                      SELECT 1 FROM submissions active
                      WHERE active.hotkey = s.hotkey
                        AND active.id <> s.id
                        AND active.state = 'gating'
                        AND active.lease_until >= now()
                  )
                  AND NOT EXISTS (
                      SELECT 1 FROM submissions earlier
                      WHERE earlier.campaign_id = s.campaign_id
                        AND earlier.code_sha256 = s.code_sha256
                        AND (earlier.commit_block, earlier.id) < (s.commit_block, s.id)
                        AND earlier.state IN ('pending', 'gating')
                  )
                ORDER BY s.commit_block, s.id
                LIMIT 1
                """,
                (list(skipped_hotkeys),),
            ).fetchone()
            if cand is None:
                return None
            hotkey = str(cand["hotkey"])
            # Serialize claims per hotkey across concurrent connections under READ COMMITTED:
            # SKIP LOCKED skips only the locked row (not sibling rows for the same hotkey), so
            # acquire a non-blocking transaction-scoped advisory lock per hotkey and recheck
            # eligibility with a fresh statement snapshot before updating. Distinct hotkeys
            # stay completely independent and never block on each other.
            lock_row = conn.execute(
                "SELECT pg_try_advisory_xact_lock(hashtextextended('radiant_claim_hotkey:' || %s, 0::bigint)) AS ok",
                (hotkey,),
            ).fetchone()
            if not lock_row or not lock_row["ok"]:
                skipped_hotkeys.append(hotkey)
                continue
            row = conn.execute(
                f"""
                UPDATE submissions SET state = 'gating', lease_until = now() + interval '{LEASE}', updated_at = now()
                WHERE id = (
                    SELECT s.id FROM submissions s
                    WHERE s.hotkey = %s
                      AND (
                          (s.state = 'pending' AND (s.next_attempt_at IS NULL OR s.next_attempt_at <= now()))
                          OR (s.state = 'gating' AND s.lease_until < now())
                      )
                      AND NOT EXISTS (
                          SELECT 1 FROM submissions active
                          WHERE active.hotkey = s.hotkey
                            AND active.id <> s.id
                            AND active.state = 'gating'
                            AND active.lease_until >= now()
                      )
                      AND NOT EXISTS (
                          SELECT 1 FROM submissions earlier
                          WHERE earlier.campaign_id = s.campaign_id
                            AND earlier.code_sha256 = s.code_sha256
                            AND (earlier.commit_block, earlier.id) < (s.commit_block, s.id)
                            AND earlier.state IN ('pending', 'gating')
                      )
                    ORDER BY s.commit_block, s.id
                    FOR UPDATE OF s SKIP LOCKED
                    LIMIT 1
                )
                RETURNING *
                """,
                (hotkey,),
            ).fetchone()
            if row is not None:
                return row
            skipped_hotkeys.append(hotkey)


def _release_unstarted_claim(conn, sub: dict) -> bool:
    """Return a claimed submission to 'pending' when a worker never started process().

    Guards on the exact ``lease_until`` from ``claim()`` so a row already
    reclaimed by another worker is never modified.
    """
    lease_until = sub.get("lease_until")
    if lease_until is None:
        return False
    with conn.transaction():
        cur = conn.execute(
            """UPDATE submissions
               SET state = 'pending', lease_until = NULL, updated_at = now()
               WHERE id = %s AND state = 'gating' AND lease_until = %s""",
            (sub["id"], lease_until),
        )
    return cur.rowcount == 1


# ── the gates ───────────────────────────────────────────────────────────────

def g0_identity(conn, run: Run) -> None:
    sub, campaign = run.sub, run.campaign
    synced, registered = store.registration(conn, sub["hotkey"])
    if not synced:
        raise Infra("METAGRAPH_UNSYNCED", "the watcher has not synced the metagraph yet")
    if not registered:
        raise R.SolutionRejected(R.NOT_REGISTERED, "hotkey is no longer registered on the subnet")
    if campaign["status"] not in store.ACTIVE_CAMPAIGN_STATUSES:
        raise R.SolutionRejected(R.CAMPAIGN_NOT_OPEN, f"campaign is {campaign['status']}")
    dq = conn.execute("SELECT reason FROM campaign_disqualifications WHERE campaign_id = %s AND hotkey = %s",
                      (sub["campaign_id"], sub["hotkey"])).fetchone()
    if dq:
        raise R.SolutionRejected(R.DISQUALIFIED, dq["reason"])
    with conn.transaction():
        _assert_lease(conn, run.sub["id"], run.lease_until)
        event(conn, run, "identity_ok")


def g1_integrity(conn, run: Run, deps: Deps) -> None:
    limits = run.campaign["manifest"]["limits"]
    cap = limits["max_solution_zip_mb"] * 1_000_000
    kept = run.scratch / "solution.zip"
    stripped_key = run.sub.get("stripped_object_key")
    if stripped_key:
        # Retry/requeue after g7 already stripped .env: reload the verified code zip from S3.
        size = deps.head_size(stripped_key)
        if size is None:
            raise Infra(R.STORAGE_UNAVAILABLE, "stripped code zip missing from bucket during retry")
        if size > cap:
            raise R.SolutionRejected(R.ZIP_TOO_LARGE, f"{size} bytes, over {cap}")
        data = deps.fetch(stripped_key, cap)
        run.data = data
        if deps.inspect_zip is not None:
            inspect_kw: dict[str, Any] = {
                "manifest": run.campaign["manifest"],
                "expected_sha256": run.sub["sha256"],
                "expected_code_sha256": run.sub["code_sha256"],
                "resumed": True,
            }
            unzip_app = _submission_modal_app(run, "unzip")
            if unzip_app and _accepts_named_kwarg(deps.inspect_zip, "app_name"):
                inspect_kw["app_name"] = unzip_app
            sub_id = run.sub.get("id")
            if isinstance(sub_id, int) and not isinstance(sub_id, bool) and _accepts_named_kwarg(deps.inspect_zip, "submission_id"):
                inspect_kw["submission_id"] = sub_id
            try:
                res = deps.inspect_zip(data, **inspect_kw)
            except R.InfraUnavailable as exc:
                raise Infra(exc.code, exc.detail) from None
            if not res.ok:
                raise R.SolutionRejected(res.error_code or R.ZIP_INVALID, res.error_detail or "stripped archive invalid")
            run.stripped_bytes = data
            run.gate_result = res
        else:
            run.files = read_zip(data, max_zip_mb=limits["max_solution_zip_mb"],
                                 max_unzipped_mb=limits["max_solution_unzipped_mb"])
            if code_sha256(run.files) != run.sub["code_sha256"]:
                raise R.SolutionRejected(R.CODE_SHA256_MISMATCH, "stripped code_sha256 does not match the commitment")
        with conn.transaction():
            _assert_lease(conn, run.sub["id"], run.lease_until)
            event(conn, run, "fetched", bytes=len(data), resumed=True)
        return
    if deps.inspect_zip is not None:
        # Remote Modal static-gate path: never write or decompress untrusted miner zips on the validator host.
        size = deps.head_size(run.sub["object_key"])
        if size is None:
            raise R.SolutionRejected(R.ZIP_MISSING, "the committed object is not in the bucket")
        if size > cap:
            raise R.SolutionRejected(R.ZIP_TOO_LARGE, f"{size} bytes, over {cap}")
        data = deps.fetch(run.sub["object_key"], cap)
        if "sha256:" + hashlib.sha256(data).hexdigest() != run.sub["sha256"]:
            raise R.SolutionRejected(R.SHA256_MISMATCH, "the stored zip does not hash to the commitment")
        run.data = data
        inspect_kw = {
            "manifest": run.campaign["manifest"],
            "expected_sha256": run.sub["sha256"],
            "expected_code_sha256": run.sub["code_sha256"],
            "resumed": False,
        }
        unzip_app = _submission_modal_app(run, "unzip")
        if unzip_app and _accepts_named_kwarg(deps.inspect_zip, "app_name"):
            inspect_kw["app_name"] = unzip_app
        sub_id = run.sub.get("id")
        if isinstance(sub_id, int) and not isinstance(sub_id, bool) and _accepts_named_kwarg(deps.inspect_zip, "submission_id"):
            inspect_kw["submission_id"] = sub_id
        try:
            res = deps.inspect_zip(data, **inspect_kw)
        except R.InfraUnavailable as exc:
            raise Infra(exc.code, exc.detail) from None
        if not res.ok and res.stage == "g1":
            raise R.SolutionRejected(res.error_code or R.ZIP_INVALID, res.error_detail or "archive invalid")
        run.stripped_bytes = res.stripped_bytes
        run.gate_result = res
        with conn.transaction():
            _assert_lease(conn, run.sub["id"], run.lease_until)
            event(conn, run, "fetched", bytes=len(data))
        return
    if kept.is_file():
        data = kept.read_bytes()
    else:
        size = deps.head_size(run.sub["object_key"])
        if size is None:
            raise R.SolutionRejected(R.ZIP_MISSING, "the committed object is not in the bucket")
        if size > cap:
            raise R.SolutionRejected(R.ZIP_TOO_LARGE, f"{size} bytes, over {cap}")
        data = deps.fetch(run.sub["object_key"], cap)
    if "sha256:" + hashlib.sha256(data).hexdigest() != run.sub["sha256"]:
        raise R.SolutionRejected(R.SHA256_MISMATCH, "the stored zip does not hash to the commitment")
    run.data = data
    kept.write_bytes(data)  # deleted as soon as g7 strips .env or the submission settles
    run.files = read_zip(data, max_zip_mb=limits["max_solution_zip_mb"],
                         max_unzipped_mb=limits["max_solution_unzipped_mb"])
    if code_sha256(run.files) != run.sub["code_sha256"]:
        raise R.SolutionRejected(R.CODE_SHA256_MISMATCH, "code_sha256 does not match the commitment")
    with conn.transaction():
        _assert_lease(conn, run.sub["id"], run.lease_until)
        event(conn, run, "fetched", bytes=len(data))


def g2_to_g4(conn, run: Run):
    """Archive safety, descriptor, .env and lockfile, contract, obfuscation: the SDK's own checks."""
    if run.gate_result is not None:
        res = run.gate_result
        if run.sub.get("stripped_object_key"):
            return StaticReport(
                sha256=run.sub["sha256"],
                code_sha256=run.sub["code_sha256"],
                files=dict(res.files),
                descriptor=dict(res.descriptor),
                env={},
            )
        if not res.ok:
            raise R.SolutionRejected(res.error_code or R.ZIP_INVALID, res.error_detail or "static gate check failed")
        report = StaticReport(
            sha256=run.sub["sha256"],
            code_sha256=run.sub["code_sha256"],
            files=dict(res.files),
            descriptor=dict(res.descriptor),
            env=dict(res.env),
        )
        with conn.transaction():
            update(
                conn,
                run.sub["id"],
                expected_lease=run.lease_until,
                gpu=report.descriptor["gpu"],
                cpus=int(report.descriptor["cpus"]),
                memory_mib=int(report.descriptor["memory_mib"]),
            )
            event(conn, run, "static_ok", files=len(report.files))
        return report
    if run.sub.get("stripped_object_key"):
        # Resuming after g7: .env is already stripped; validate descriptor only.
        from radiant_sdk.checks import check_descriptor

        descriptor = check_descriptor(run.files["radiant_solution.json"].decode(), run.campaign["manifest"])
        return StaticReport(
            sha256=run.sub["sha256"],
            code_sha256=run.sub["code_sha256"],
            files={p: len(c) for p, c in sorted(run.files.items())},
            descriptor=descriptor,
            env={},
        )
    report = run_static_checks_on_files(run.files, run.campaign["manifest"], sha256=run.sub["sha256"])
    with conn.transaction():
        update(
            conn,
            run.sub["id"],
            expected_lease=run.lease_until,
            gpu=report.descriptor["gpu"],
            cpus=int(report.descriptor["cpus"]),
            memory_mib=int(report.descriptor["memory_mib"]),
        )
        event(conn, run, "static_ok", files=len(report.files))
    return report


def g5_weights(conn, run: Run, deps: Deps, env: dict) -> Path | dict[str, Any] | None:
    if run.sub.get("image_id"):
        # Resuming g8/g9 after g7 already built the Modal image with verified /weights.
        return _cached_weights_dir(run.scratch, run.sub.get("weights_repo"), run.sub.get("weights_revision"))
    cached = _cached_weights_dir(run.scratch, run.sub.get("weights_repo"), run.sub.get("weights_revision"))
    if cached is not None:
        return cached
    if run.sub.get("stripped_object_key"):
        raise Infra(R.STORAGE_UNAVAILABLE, "weights missing from worker scratch after .env was stripped; "
                    "cannot re-download without miner HF_TOKEN")
    manifest = run.campaign["manifest"]
    try:
        weights_dir, info = deps.fetch_weights(env, manifest["limits"]["max_weights_mb"], run.scratch / "hf",
                                               manifest["gates"]["weights_formats"])
    except R.InfraUnavailable as exc:
        raise Infra(exc.code, exc.detail) from None
    if weights_dir is not None:
        hf_root = (run.scratch / "hf").resolve()
        try:
            rel = weights_dir.resolve().relative_to(hf_root)
        except ValueError:
            rel = None
        if rel is not None:
            (run.scratch / ".weights_path").write_text(rel.as_posix())
    with conn.transaction():
        update(conn, run.sub["id"], expected_lease=run.lease_until,
               weights_repo=info["repo"], weights_revision=info["revision"])
        event(conn, run, "weights_ok", repo=info["repo"], revision=info["revision"], bytes=info["bytes"])
    run.sub["weights_repo"] = info["repo"]
    run.sub["weights_revision"] = info["revision"]
    if weights_dir is not None:
        return weights_dir
    return {**info, "_hf_token": env.get("HF_TOKEN", "")}


def _delete_original_zip(run: Run, deps: Deps) -> None:
    """Remove the original uploaded zip (holding .env) from local scratch and the bucket."""
    original_key = run.sub["object_key"]
    kept = run.scratch / "solution.zip"
    if kept.exists():
        kept.unlink()
    try:
        if deps.head_size(original_key) is not None:
            deps.delete(original_key)
    except (LeaseLost, Infra, R.SolutionRejected):
        raise
    except Exception as exc:
        raise Infra(R.STORAGE_UNAVAILABLE, f"could not delete original zip {original_key}: {exc}") from None


def strip_stored_zip(conn, run: Run, deps: Deps, *, terminal_state: str | None = None) -> None:
    """Replace the stored zip with one without .env, verified against code_sha256, and scrub local .env zip."""
    if run.sub.get("stripped_object_key"):
        # Retry/requeue after stripped_object_key was saved: ensure the original zip
        # (with .env) is actually gone before scoring proceeds.
        if terminal_state is None:
            _assert_lease(conn, run.sub["id"], run.lease_until)
        _delete_original_zip(run, deps)
        return
    if run.stripped_bytes is not None:
        # Already stripped and code_sha256-verified inside the isolated Modal static-gate sandbox.
        data = run.stripped_bytes
    elif run.files is not None:
        data = stripped_zip(run.files)
        files = read_zip(data, max_zip_mb=1024, max_unzipped_mb=4096)
        if code_sha256(files) != run.sub["code_sha256"]:
            raise Infra(R.WORKER_ERROR, "stripped zip does not match code_sha256")
    else:
        return
    key = run.sub["object_key"][:-len(".zip")] + ".code.zip"
    if terminal_state is None:
        _assert_lease(conn, run.sub["id"], run.lease_until)
    deps.put(key, data)
    with conn.transaction():
        if terminal_state is None:
            update(conn, run.sub["id"], expected_lease=run.lease_until, stripped_object_key=key)
        else:
            conn.execute(
                "UPDATE submissions SET stripped_object_key = %s, updated_at = now() WHERE id = %s AND state = %s",
                (key, run.sub["id"], terminal_state),
            )
        event(conn, run, "stripped", key=key)
    run.sub["stripped_object_key"] = key
    _delete_original_zip(run, deps)


def g6_duplicate(conn, run: Run) -> None:
    sub = conn.execute(
        "SELECT commit_block, weights_repo, weights_revision FROM submissions WHERE id = %s",
        (run.sub["id"],),
    ).fetchone()
    with conn.transaction():
        # Serialise concurrent workers checking the same (campaign, code, weights_repo, weights_revision) tuple.
        lock_key = (
            f"radiant_dedupe:{run.sub['campaign_id']}:{run.sub['code_sha256']}"
            f":{sub['weights_repo']}:{sub['weights_revision']}"
        )
        conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (lock_key,))
        earlier = conn.execute(
            """SELECT id FROM submissions
               WHERE campaign_id = %s
                 AND (commit_block, id) < (%s, %s)
                 AND code_sha256 = %s
                 AND weights_repo = %s
                 AND weights_revision = %s
                 AND state NOT IN ('rejected', 'rejected_duplicate')
               ORDER BY commit_block, id LIMIT 1""",
            (run.sub["campaign_id"], sub["commit_block"], run.sub["id"],
             run.sub["code_sha256"], sub["weights_repo"], sub["weights_revision"])).fetchone()
        if earlier:
            raise Duplicate(f"same code and weights revision as submission {earlier['id']}")
        _assert_lease(conn, run.sub["id"], run.lease_until)
        event(conn, run, "unique")


def _accepts_named_kwarg(fn: Callable[..., Any], name: str) -> bool:
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _submission_modal_app(run: Run, phase: str) -> str | None:
    campaign_id = run.sub.get("campaign_id") or (run.campaign.get("manifest") or {}).get("campaign_id")
    sub_id = run.sub.get("id")
    if campaign_id and isinstance(sub_id, int) and not isinstance(sub_id, bool):
        return submission_app_name(str(campaign_id), sub_id, phase)
    return None


def g7_build(conn, run: Run, deps: Deps, weights_ref: Path | dict[str, Any] | None) -> str:
    if run.sub.get("image_id"):
        return run.sub["image_id"]
    _assert_lease(conn, run.sub["id"], run.lease_until)
    limits = run.campaign["manifest"]["limits"]
    if run.stripped_bytes is not None and run.gate_result is not None:
        # Remote Modal path: pass opaque stripped .code.zip directly so Modal unpacks it remotely.
        code_target: Path | CodeArchive = CodeArchive(
            zip_bytes=run.stripped_bytes,
            lock_text=str(run.gate_result.lock_text),
            code_sha256=run.sub["code_sha256"],
            max_zip_mb=int(limits["max_solution_zip_mb"]),
            max_unzipped_mb=int(limits["max_solution_unzipped_mb"]),
        )
    else:
        code_dir = run.scratch / "code"
        shutil.rmtree(code_dir, ignore_errors=True)
        for name, content in run.files.items():
            if name == ".env":
                continue  # no token reaches the build
            p = code_dir / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(content)
        code_target = code_dir
    timeout = limits["modal_build_timeout_s"]
    app_name = _submission_modal_app(run, "build")
    try:
        if app_name and _accepts_named_kwarg(deps.build, "app_name"):
            built = deps.build(code_target, weights_ref, timeout, app_name=app_name)
        else:
            built = deps.build(code_target, weights_ref, timeout)
    except R.InfraUnavailable as exc:
        raise Infra(exc.code, exc.detail) from None
    except R.SolutionRejected as exc:
        save_log(conn, run.sub["id"], "build", exc.log or exc.detail, expected_lease=run.lease_until)
        raise
    with conn.transaction():
        update(conn, run.sub["id"], expected_lease=run.lease_until, image_id=built.image_id)
        save_log(conn, run.sub["id"], "build", built.log)
        event(conn, run, "built", image_id=built.image_id)
    run.sub["image_id"] = built.image_id
    return built.image_id


def g8_qualify(conn, run: Run, deps: Deps, image_id: str, descriptor: dict) -> None:
    host_meta: dict[str, int] = {}
    if "cpus" in descriptor:
        host_meta["cpus"] = int(descriptor["cpus"])
    if "memory_mib" in descriptor:
        host_meta["memory_mib"] = int(descriptor["memory_mib"])
    if "batch_size" in descriptor:
        host_meta["batch_size"] = int(descriptor["batch_size"])
    existing = run.sub.get("qualification")
    if isinstance(existing, dict) and existing:
        if host_meta and any(existing.get(k) != v for k, v in host_meta.items()):
            patched = {**existing, **host_meta}
            with conn.transaction():
                update(conn, run.sub["id"], expected_lease=run.lease_until, qualification=patched)
            run.sub["qualification"] = patched
        return
    sink: list[str] = []
    app_name = _submission_modal_app(run, "eval")
    qual_kw: dict[str, Any] = {}
    if app_name and _accepts_named_kwarg(deps.qualify, "app_name"):
        qual_kw["app_name"] = app_name
    sub_id = run.sub.get("id")
    if isinstance(sub_id, int) and not isinstance(sub_id, bool) and _accepts_named_kwarg(deps.qualify, "submission_id"):
        qual_kw["submission_id"] = sub_id
    try:
        result = deps.qualify(image_id, descriptor, run.campaign["manifest"], sink, **qual_kw)
    except R.InfraUnavailable as exc:
        raise Infra(exc.code, exc.detail) from None
    finally:
        save_log(conn, run.sub["id"], "qualification", "\n".join(sink), expected_lease=run.lease_until)
    qual_record = {**result, **host_meta}
    with conn.transaction():
        update(conn, run.sub["id"], expected_lease=run.lease_until, qualification=qual_record)
        event(
            conn,
            run,
            "qualified",
            load_s=qual_record.get("load_total_s"),
            gpu=descriptor["gpu"],
            cpus=descriptor.get("cpus"),
            memory_mib=descriptor.get("memory_mib"),
        )
    run.sub["qualification"] = qual_record


def g9_pin(conn, run: Run, deps: Deps, weights_or_image: Path | str) -> None:
    _assert_lease(conn, run.sub["id"], run.lease_until)
    pinned = deps.pin(weights_or_image, run.sub["campaign_id"], run.sub["hotkey"], run.sub["id"])
    with conn.transaction():
        update(conn, run.sub["id"], expected_lease=run.lease_until,
               pin_repo=pinned.repo, pin_revision=pinned.revision, pin_files=pinned.files)
        event(conn, run, "pinned", repo=pinned.repo, revision=pinned.revision)


# ── one submission ──────────────────────────────────────────────────────────

def process(conn, sub: dict, deps: Deps, s: config.Settings) -> str:
    """Run every gate on one claimed submission; return its final state."""
    campaign = store.get_campaign(conn, sub["campaign_id"])
    # Extend the lease to cover this campaign's build + GPU wait + load + eval budget.
    limits = campaign["manifest"]["limits"]
    lease_s = max(7200, int(limits["modal_build_timeout_s"] + s.sandbox_gpu_wait_s
                            + limits["model_load_timeout_s"] + limits["eval_timeout_min_s"] + 1800))
    with conn.transaction():
        hotkey = sub.get("hotkey")
        if hotkey:
            conn.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended('radiant_claim_hotkey:' || %s, 0::bigint))",
                (hotkey,),
            )
        if sub.get("lease_until") is not None:
            lease_row = conn.execute(
                """UPDATE submissions
                   SET lease_until = now() + make_interval(secs => %s), updated_at = now()
                   WHERE id = %s AND state = 'gating' AND lease_until = %s
                     AND NOT EXISTS (
                         SELECT 1 FROM submissions active
                         WHERE active.hotkey = submissions.hotkey
                           AND active.id <> submissions.id
                           AND active.state = 'gating'
                           AND active.lease_until >= now()
                     )
                   RETURNING lease_until""",
                (lease_s, sub["id"], sub["lease_until"]),
            ).fetchone()
        else:
            lease_row = conn.execute(
                """UPDATE submissions
                   SET state = 'gating', lease_until = now() + make_interval(secs => %s), updated_at = now()
                   WHERE id = %s AND state = %s AND lease_until IS NULL
                     AND NOT EXISTS (
                         SELECT 1 FROM submissions active
                         WHERE active.hotkey = submissions.hotkey
                           AND active.id <> submissions.id
                           AND active.state = 'gating'
                           AND active.lease_until >= now()
                     )
                   RETURNING lease_until""",
                (lease_s, sub["id"], sub["state"]),
            ).fetchone()
    if lease_row is None:
        logger.warning("submission %s: lease lost before processing started", sub["id"])
        return "lease_lost"
    lease_until = lease_row["lease_until"]
    # One scratch directory per submission, kept across an infra retry / operator
    # Persistent per-submission scratch directory; kept across infra_failed retries
    # so the cached code zip stays available until g7 builds and strips .env.
    scratch = Path(_scratch_root(s)) / f"sub-{sub['id']}"
    scratch.mkdir(parents=True, exist_ok=True)
    sub_copy = dict(sub)
    sub_copy["state"] = "gating"
    sub_copy["lease_until"] = lease_until
    run = Run(sub=sub_copy, campaign=campaign, scratch=scratch, lease_until=lease_until)
    final = "pending"
    lease_lost = False
    try:
        g0_identity(conn, run)
        g1_integrity(conn, run, deps)
        report = g2_to_g4(conn, run)
        weights_ref = g5_weights(conn, run, deps, report.env)
        g6_duplicate(conn, run)
        image_id = g7_build(conn, run, deps, weights_ref)
        strip_stored_zip(conn, run, deps)
        g8_qualify(conn, run, deps, image_id, report.descriptor)
        g9_pin(conn, run, deps, weights_ref if isinstance(weights_ref, Path) else image_id)
        with conn.transaction():
            update(conn, sub["id"], expected_lease=run.lease_until, state="queued", lease_until=None,
                   next_attempt_at=None, reason_code=None, reason_detail=None)
            event(conn, run, "queued")
        final = "queued"
    except LeaseLost:
        lease_lost = True
        logger.warning("submission %s: lease lost; aborting stale attempt", sub["id"])
        final = "lease_lost"
    except R.SolutionRejected as exc:
        try:
            _settle_rejection(conn, run, deps, "rejected", exc.code, exc.detail)
            final = "rejected"
        except LeaseLost:
            lease_lost = True
            logger.warning("submission %s: lease lost during rejection settle", sub["id"])
            final = "lease_lost"
    except Duplicate as exc:
        try:
            _settle_rejection(conn, run, deps, "rejected_duplicate", R.DUPLICATE, str(exc))
            final = "rejected_duplicate"
        except LeaseLost:
            lease_lost = True
            logger.warning("submission %s: lease lost during duplicate settle", sub["id"])
            final = "lease_lost"
    except Infra as exc:
        try:
            final = _settle_infra(conn, run, exc.code, exc.detail, s)
        except LeaseLost:
            lease_lost = True
            logger.warning("submission %s: lease lost during infra settle", sub["id"])
            final = "lease_lost"
    except Exception as exc:  # a validator-side failure is never the miner's
        logger.exception("submission %s: unexpected error", sub["id"])
        try:
            final = _settle_infra(conn, run, R.WORKER_ERROR, f"{type(exc).__name__}: {str(exc)[:300]}", s)
        except LeaseLost:
            lease_lost = True
            logger.warning("submission %s: lease lost during error settle", sub["id"])
            final = "lease_lost"
    finally:
        # Clean up scratch on terminal non-requeueable states, never when the lease was lost
        # (a replacement attempt may now own the same sub-<id> scratch directory).
        if not lease_lost and final in ("queued", "rejected", "rejected_duplicate"):
            shutil.rmtree(scratch, ignore_errors=True)
    return final


def _settle_rejection(conn, run: Run, deps: Deps, state: str, code: str, detail: str) -> None:
    clean = redact_text(detail)
    with conn.transaction():
        update(conn, run.sub["id"], expected_lease=run.lease_until, state=state,
               reason_code=code, reason_detail=clean[:2000], lease_until=None, next_attempt_at=None)
        event(conn, run, state, reason_code=code, detail=clean[:500])
    try:  # the miner's HF token must not stay in the bucket
        # A zip whose code does not hash to its commitment cannot be stripped and
        # verified (intake no longer inflates zips, so this lands here): delete it.
        if (run.stripped_bytes is not None or run.files is not None) and code != R.CODE_SHA256_MISMATCH:
            strip_stored_zip(conn, run, deps, terminal_state=state)
        elif deps.head_size(run.sub["object_key"]) is not None:
            deps.delete(run.sub["object_key"])
    except Exception:
        logger.exception("submission %s: could not strip the stored zip", run.sub["id"])


def _settle_infra(conn, run: Run, code: str, detail: str, s: config.Settings | None = None) -> str:
    clean = redact_text(detail)
    retry_after = s.infra_retry_after_s if s is not None else s_retry_after()
    if code == "METAGRAPH_UNSYNCED":  # not a failure of this submission at all: just put it back with backoff
        with conn.transaction():
            cur = conn.execute(
                """UPDATE submissions
                   SET state = 'pending',
                       lease_until = NULL,
                       next_attempt_at = now() + make_interval(secs => %s),
                       updated_at = now()
                   WHERE id = %s AND state = 'gating' AND lease_until = %s""",
                (retry_after, run.sub["id"], run.lease_until),
            )
            if cur.rowcount == 0:
                raise LeaseLost(f"submission {run.sub['id']} lease lost")
        return "pending"
    failures = run.sub["infra_failures"] + 1
    with conn.transaction():
        if failures <= 1:
            cur = conn.execute(
                """UPDATE submissions
                   SET state = 'pending',
                       infra_failures = %s,
                       lease_until = NULL,
                       next_attempt_at = now() + make_interval(secs => %s),
                       reason_code = %s,
                       reason_detail = %s,
                       updated_at = now()
                   WHERE id = %s AND state = 'gating' AND lease_until = %s""",
                (failures, retry_after, code, clean[:2000], run.sub["id"], run.lease_until),
            )
            if cur.rowcount == 0:
                raise LeaseLost(f"submission {run.sub['id']} lease lost")
            event(conn, run, "infra_failed", reason_code=code, detail=clean[:500], requeued=True)
            return "pending"
        update(conn, run.sub["id"], expected_lease=run.lease_until, state="infra_failed",
               infra_failures=failures, lease_until=None, next_attempt_at=None,
               reason_code=code, reason_detail=clean[:2000])
        event(conn, run, "infra_failed", reason_code=code, detail=clean[:500], requeued=False)
    return "infra_failed"


def s_retry_after() -> int:
    return config.settings().infra_retry_after_s


def _scratch_root(s: config.Settings) -> str:
    Path(s.worker_scratch).mkdir(parents=True, exist_ok=True)
    return s.worker_scratch


# ── the real dependencies ───────────────────────────────────────────────────

def real_deps(s: config.Settings) -> Deps:
    from build.hf_pin import pin, pin_from_image
    from build.modal_gate import inspect_zip_in_modal
    from build.modal_image import build_image
    from radiant_sdk.validate import check_weights_metadata
    from storage import s3

    def _inspect_zip(
        zip_bytes: bytes,
        *,
        manifest: dict,
        expected_sha256: str,
        expected_code_sha256: str,
        resumed: bool = False,
        app_name: str | None = None,
        submission_id: int | None = None,
    ):
        return inspect_zip_in_modal(
            zip_bytes,
            manifest=manifest,
            expected_sha256=expected_sha256,
            expected_code_sha256=expected_code_sha256,
            resumed=resumed,
            app_name=app_name,
            submission_id=submission_id,
            environment=s.modal_environment or None,
        )

    def qualify(
        image_id: str,
        descriptor: dict,
        manifest: dict,
        sink: list,
        *,
        app_name: str | None = None,
        submission_id: int | None = None,
    ) -> dict:
        import modal

        from radiant_sdk.validate import run_qualification

        import secrets

        app = modal.App.lookup(app_name or "radiant-validator", create_if_missing=True,
                               environment_name=s.modal_environment or None)
        extra_tags: dict[str, str] = {}
        if isinstance(submission_id, int) and not isinstance(submission_id, bool):
            campaign_id = manifest.get("campaign_id")
            if campaign_id and re.fullmatch(r"[a-zA-Z0-9._-]{1,63}", str(campaign_id)):
                extra_tags["campaign_id"] = str(campaign_id)
            extra_tags["submission_id"] = str(submission_id)
        return run_qualification(modal, app, modal.Image.from_id(image_id), descriptor, manifest,
                                 gpu_wait_s=s.sandbox_gpu_wait_s, sink=sink, echo=False,
                                 token=secrets.token_hex(16), check_isolation=True,
                                 tags=extra_tags or None)

    def _build(
        code: Path | CodeArchive,
        weights_ref: Path | dict[str, Any] | None,
        timeout: float,
        *,
        app_name: str | None = None,
    ):
        resolved_app = app_name or "radiant-validator"
        code_dir: Path | None = None
        code_kwargs: dict[str, Any] = {}
        if isinstance(code, CodeArchive):
            code_kwargs = {
                "code_zip_bytes": code.zip_bytes,
                "lock_text": code.lock_text,
                "expected_code_sha256": code.code_sha256,
                "max_zip_mb": code.max_zip_mb,
                "max_unzipped_mb": code.max_unzipped_mb,
            }
        else:
            code_dir = code
        if isinstance(weights_ref, dict):
            hf_token = str(weights_ref.get("_hf_token") or "")
            spec = {k: v for k, v in weights_ref.items() if k != "_hf_token"}
            return build_image(
                code_dir, None, timeout,
                app_name=resolved_app,
                environment=s.modal_environment or None,
                weights_spec=spec,
                hf_token=hf_token,
                **code_kwargs,
            )
        return build_image(
            code_dir, weights_ref, timeout,
            app_name=resolved_app,
            environment=s.modal_environment or None,
            **code_kwargs,
        )

    def _pin(weights_or_image: Path | str, campaign: str, hotkey: str, sid: int):
        import secrets

        attempt = secrets.token_hex(3)
        if isinstance(weights_or_image, str):
            return pin_from_image(
                weights_or_image,
                org=s.hf_pin_org,
                token=s.hf_pin_token,
                campaign_id=campaign,
                hotkey=hotkey,
                submission_id=sid,
                environment=s.modal_environment or None,
                attempt=attempt,
                app_name=submission_app_name(campaign, sid, "build"),
            )
        return pin(
            weights_or_image,
            org=s.hf_pin_org,
            token=s.hf_pin_token,
            campaign_id=campaign,
            hotkey=hotkey,
            submission_id=sid,
            attempt=attempt,
        )

    return Deps(
        head_size=lambda key: s3.head_size(s, key),
        fetch=lambda key, n: s3.fetch_bounded(s, key, n),
        put=lambda key, data: s3.put_object(s, key, data),
        delete=lambda key: s3.delete_object(s, key),
        # Metadata-only at g5: zero weight bytes downloaded onto the validator CVM.
        fetch_weights=lambda env, max_mb, _cache, formats: (None, check_weights_metadata(env, max_mb, formats)),
        build=_build,
        qualify=qualify,
        pin=_pin,
        inspect_zip=_inspect_zip,
    )


def drain(
    conn,
    deps: Deps,
    s: config.Settings,
    limit: int | None = None,
    *,
    should_stop: Callable[[], bool] | None = None,
    connect_fn: Callable[[], AbstractContextManager[Any]] | None = None,
) -> list[tuple[int, str]]:
    """Process pending submissions until none are left (or ``limit``); [(id, final state)].

    When ``connect_fn`` is provided and ``s.max_modal_builds_parallel > 1``,
    submissions are claimed sequentially on ``conn`` and processed concurrently
    in a thread pool (one DB connection per worker thread) up to
    ``s.max_modal_builds_parallel``.
    """
    if limit is not None and limit <= 0:
        return []
    max_workers = max(1, int(getattr(s, "max_modal_builds_parallel", 5)))
    if limit is not None:
        max_workers = min(max_workers, limit)
    if max_workers <= 1 or connect_fn is None:
        done: list[tuple[int, str]] = []
        while limit is None or len(done) < limit:
            if should_stop is not None and should_stop():
                break
            sub = claim(conn)
            if sub is None:
                break
            done.append((sub["id"], process(conn, sub, deps, s)))
        return done

    def _run_one(sub: dict) -> tuple[int, str]:
        try:
            cm = connect_fn()
            thread_conn = cm.__enter__()
        except Exception as exc:
            raise _WorkerConnectError(f"worker connect failed: {type(exc).__name__}: {exc}") from exc
        exc_info: tuple[Any, Any, Any] = (None, None, None)
        try:
            return sub["id"], process(thread_conn, sub, deps, s)
        except BaseException:
            exc_info = sys.exc_info()
            raise
        finally:
            try:
                cm.__exit__(*exc_info)
            except Exception:
                if exc_info[0] is None:
                    logger.warning(
                        "submission %s: worker connection close failed after process()",
                        sub["id"],
                        exc_info=True,
                    )

    done = []
    in_flight: dict[Future[tuple[int, str]], dict] = {}
    claimed = 0
    connect_failed = False
    with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="radiant-gate") as pool:
        while True:
            while (
                not connect_failed
                and len(in_flight) < max_workers
                and (limit is None or claimed < limit)
                and not (should_stop is not None and should_stop())
            ):
                sub = claim(conn)
                if sub is None:
                    break
                claimed += 1
                try:
                    fut = pool.submit(_run_one, sub)
                except Exception:
                    try:
                        _release_unstarted_claim(conn, sub)
                    except Exception:
                        logger.exception("submission %s: failed to release claim after submit error", sub["id"])
                    raise
                in_flight[fut] = sub
            if not in_flight:
                break
            finished, _ = wait(in_flight, return_when=FIRST_COMPLETED)
            for fut in finished:
                sub = in_flight.pop(fut)
                sub_id = sub["id"]
                try:
                    done.append(fut.result())
                except _WorkerConnectError:
                    connect_failed = True
                    logger.exception(
                        "submission %s: worker DB connection failed before process(); releasing claim",
                        sub_id,
                    )
                    try:
                        released = _release_unstarted_claim(conn, sub)
                    except Exception:
                        logger.exception("submission %s: failed to release unstarted claim", sub_id)
                        released = False
                    done.append((sub_id, "pending" if released else "worker_error"))
                except Exception:
                    logger.exception("submission %s: worker thread failed unexpectedly", sub_id)
                    done.append((sub_id, "worker_error"))
    return done

