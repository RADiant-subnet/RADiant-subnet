"""R8.1 Exit Gate: Live DataHive staging cutover & 100-study end-to-end round verification.

Runs all five R8.1 verification stages against DataHive staging (``DATAHIVE_API_MODE=spec``),
a dedicated temporary Postgres database, an ephemeral Modal Volume v2, and an offline Modal
GPU sandbox (or deterministic in-process evaluator with ``--dry-sandbox``):

  1. R0 DataHive probe (reachability, 100-study projected fetch time, rate limits, reset)
  2. Campaign Pre-Launch Draw UAC (``balanced-v2`` across 3 consecutive disjoint rounds)
  3. Full 100-study stratified round end-to-end (fetch -> strip uint16 -> Modal Volume v2 ->
     offline sandbox -> outside-sandbox scoring -> POST /feedback -> Volume teardown ->
     bit-for-bit draw & score replay from Postgres evidence)
  4. Live DataHive ``/usage`` breach audit over the Stage 3 round window (expects 0 findings)
  5. Staging cleanup (``POST /reset`` + temporary Postgres DB drop)

Examples:
    export DATAHIVE_API_BASE="https://api-stg.example.invalid/api"
    export DATAHIVE_API_KEY="..."
    export RADIANT_DATABASE_URL="postgresql://..."
    export RADIANT_VALIDATOR_EGRESS_IP="203.0.113.10"
    uv run --extra validator --extra sdk --extra r0 python -m scripts.r8_1_gate \\
        --out /tmp/r8_1-report.md --json-out /tmp/r8_1-report.json
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
import secrets
import shutil
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import psycopg
from psycopg import sql

import config
from campaign import store as campaign_store
from campaign.manifest import load_manifest_file
from data import draw as draw_mod
from data import round_volume, usage_audit
from data.datahive_client import DataHiveClient
from db import migrate as db_migrate
from db.connection import connect
from round.create import trigger_round
from round.quality import compute_entry_quality
from round.runner import EvalEntryFn, execute_round
from sandbox.modal_runner import SandboxEvalOutcome, run_round_entry
from scripts import campaign_draw_uac
from scripts.r0 import datahive as r0_datahive
from scripts.r0.report import GateStatus

DEFAULT_MANIFEST = "campaign/fixtures/testnet-cxr-001.json"
DEFAULT_FEE_RECIPIENT = "5GYfPfFRQPaLytjCyT78X769ZU9xm5tL43dN11sknTiZx34a"


@dataclass(frozen=True)
class StageOutcome:
    stage: str
    title: str
    status: str  # PASS | FAIL | SKIP
    detail: str
    metrics: dict[str, Any]


def _provision_dedicated_db(admin_owner_url: str, dbname: str) -> str:
    """Create and migrate a dedicated temporary DB so R8.1 never touches live campaign tables."""
    with connect(admin_owner_url, autocommit=True) as conn:
        conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(dbname)))
    ded_url = psycopg.conninfo.make_conninfo(admin_owner_url, dbname=dbname)
    try:
        db_migrate.migrate(ded_url)
    except BaseException:
        try:
            with connect(admin_owner_url, autocommit=True) as conn:
                conn.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(dbname)))
        except Exception:
            pass
        raise
    return ded_url


def _drop_dedicated_db(admin_owner_url: str, dbname: str) -> None:
    with connect(admin_owner_url, autocommit=True) as conn:
        conn.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(dbname)))


def _build_reference_image(modal_env: str) -> str:
    """Build (or reuse cached layers for) the DenseNet-121 reference miner Modal image."""
    import modal

    from radiant_sdk.packaging import prepare as sdk_prepare
    from radiant_sdk.validate import fetch_weights, read_zip, solution_image

    tmp = Path(tempfile.mkdtemp(prefix="radiant-r81build-"))
    try:
        miner_dir = tmp / "miner"
        shutil.copytree("radiant_sdk/reference_miner", miner_dir)
        shutil.copy2(miner_dir / ".env.template", miner_dir / ".env")
        prep = sdk_prepare(miner_dir, tmp / "build")
        raw_zip = Path(prep.zip_path).read_bytes()
        files = read_zip(raw_zip, max_zip_mb=10, max_unzipped_mb=50)
        env_lines = [l.strip() for l in files[".env"].decode().splitlines() if l.strip() and not l.startswith("#")]
        env_map = dict(l.split("=", 1) for l in env_lines)
        weights_dir, _ = fetch_weights(env_map, 2048, tmp / "hf", ["safetensors"])
        code_dir = tmp / "solution"
        for name, content in files.items():
            if name == ".env":
                continue
            p = code_dir / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(content)
        app = modal.App.lookup("radiant-round-eval", create_if_missing=True, environment_name=modal_env or None)
        img = solution_image(modal, code_dir, weights_dir, files["requirements.lock"].decode()).build(app)
        return str(img.object_id)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _make_dry_eval_fn(backend: round_volume.VolumeBackend) -> EvalEntryFn:
    """Deterministic in-process evaluator for --dry-sandbox testing (no Modal GPU needed)."""

    def _eval(**kw: Any) -> SandboxEvalOutcome:
        volume_name = str(kw["volume_name"])
        manifest = kw["manifest"]
        labels = list(manifest["labels"])
        remote_files = backend.list_files(volume_name)
        preds: dict[str, dict[str, float]] = {}
        for fname in remote_files:
            tok = fname[:-4] if fname.endswith(".npy") else fname
            h = hashlib.sha256(tok.encode("utf-8")).digest()
            preds[tok] = {
                lbl: round(0.15 + 0.70 * (h[idx % len(h)] / 255.0), 3)
                for idx, lbl in enumerate(labels)
            }
        gpu = str(kw.get("gpu", "T4"))
        return SandboxEvalOutcome(
            status="scored",
            reason_code=None,
            gpu_requested=gpu,
            gpu_observed=gpu,
            host_load_s=0.1,
            host_eval_s=0.2,
            sandbox_wall_s=0.3,
            cost_usd=0.0001,
            predictions=preds,
            failed_items=0,
        )

    return _eval


def _reference_descriptor() -> dict[str, Any]:
    return json.loads(Path("radiant_sdk/reference_miner/radiant_solution.json").read_text(encoding="utf-8"))


def _insert_queued_submission(
    conn,
    campaign_id: str,
    hotkey: str,
    image_id: str,
    *,
    gpu: str | None = None,
    cpus: int | None = None,
    memory_mib: int | None = None,
    commit_block: int = 1000,
) -> int:
    desc = _reference_descriptor()
    eff_gpu = desc.get("gpu") if gpu is None else gpu
    eff_cpus = int(desc["cpus"]) if cpus is None else int(cpus)
    eff_mem = int(desc["memory_mib"]) if memory_mib is None else int(memory_mib)
    sha = "sha256:" + hashlib.sha256(f"r81-zip-{secrets.token_hex(8)}".encode()).hexdigest()
    csha = "sha256:" + hashlib.sha256(f"r81-code-{secrets.token_hex(8)}".encode()).hexdigest()
    qual_json = json.dumps({"cpus": eff_cpus, "memory_mib": eff_mem})
    row = conn.execute(
        """
        INSERT INTO submissions
          (campaign_id, hotkey, coldkey, sha256, code_sha256, object_key, size_bytes,
           commit_block, fee_exempt, state, gpu, cpus, memory_mib, image_id, qualification)
        VALUES (%s, %s, '', %s, %s, %s, 1024, %s, true, 'queued', %s, %s, %s, %s, %s::jsonb)
        RETURNING id
        """,
        (campaign_id, hotkey, sha, csha, "r81/ref.code.zip", commit_block, eff_gpu, eff_cpus, eff_mem, image_id, qual_json),
    ).fetchone()
    return int(row["id"])


def run_r8_1_gate(
    *,
    base_url: str,
    api_key: str,
    manifest_path: Path,
    conn: Any,
    scratch_root: Path,
    egress_ip: str = "",
    sample_size: int = 100,
    min_positives: int = 15,
    min_negatives: int = 20,
    probe_serve: int = 10,
    rounds_per_day: int = 3,
    simulate_rounds: int = 3,
    fetch_concurrency: int = 8,
    max_rpm: int = 0,
    gpu: str | None = None,
    modal_environment: str = "",
    image_id: str | None = None,
    skip_probe: bool = False,
    no_reset: bool = False,
    dry_sandbox: bool = False,
    allow_production: bool = False,
    volume_backend: round_volume.VolumeBackend | None = None,
    eval_entry_fn: EvalEntryFn | None = None,
    r0_runner: Callable[..., list[Any]] = r0_datahive.run,
    build_image_fn: Callable[[str], str] = _build_reference_image,
) -> dict[str, Any]:
    """Execute all R8.1 staging cutover verification stages and return a structured report."""
    stages: list[StageOutcome] = []
    ran_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    client = DataHiveClient(base_url, api_key, mode="spec", max_rpm=max_rpm)
    raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # ── Stage 1: R0 DataHive probe ───────────────────────────────────────────
    if skip_probe:
        stages.append(StageOutcome("1", "R0 DataHive probe", "SKIP", "Skipped via --skip-probe", {}))
    else:
        p = argparse.ArgumentParser()
        r0_datahive.add_arguments(p)
        probe_argv = [
            "--base",
            base_url,
            "--mode",
            "spec",
            "--serve",
            str(probe_serve),
            "--round-size",
            str(sample_size),
            "--rounds-per-day",
            str(rounds_per_day),
            "--concurrency",
            str(fetch_concurrency),
            "--reset-after",
        ]
        if allow_production:
            probe_argv.append("--i-know-this-is-production")
        probe_args = p.parse_args(probe_argv)
        old_key = os.environ.get("DATAHIVE_API_KEY")
        os.environ["DATAHIVE_API_KEY"] = api_key
        try:
            probe_results = r0_runner(probe_args)
        finally:
            if old_key is None:
                os.environ.pop("DATAHIVE_API_KEY", None)
            else:
                os.environ["DATAHIVE_API_KEY"] = old_key
        all_ok = all(g.status is GateStatus.PASSED for g in probe_results)
        metrics = {g.gate: {"status": g.status.value, "summary": g.summary, "details": g.details} for g in probe_results}
        summary = "; ".join(f"{g.gate}={g.status.value}" for g in probe_results)
        stages.append(StageOutcome("1", "R0 DataHive probe", "PASS" if all_ok else "FAIL", summary, metrics))
        if not all_ok:
            return _finalize_report(ran_at, stages)

    # ── Stage 2: Campaign Pre-Launch Draw UAC (balanced-v2) ──────────────────
    listing = client.list_all_files(page_size=1000)

    def _override_rounds(rounds_cfg: dict[str, Any], **extra: Any) -> dict[str, Any]:
        orig_sample = int(rounds_cfg.get("round_sample_size", sample_size) or sample_size)
        updated = {
            **rounds_cfg,
            **extra,
            "round_sample_size": sample_size,
            "min_positives_per_label": min_positives,
            "min_negatives_per_label": min_negatives,
        }
        sampling = updated.get("sampling")
        if isinstance(sampling, dict) and int(sampling.get("min_normal_studies", 0)) > 0:
            orig_min_norm = int(sampling["min_normal_studies"])
            scaled = round(orig_min_norm * sample_size / orig_sample) if orig_sample > 0 else orig_min_norm
            scaled = min(scaled, max(0, sample_size - min_positives))
            updated["sampling"] = {**sampling, "min_normal_studies": scaled}
        return updated

    uac_manifest = dict(raw_manifest)
    uac_manifest["rounds"] = _override_rounds(dict(uac_manifest.get("rounds") or {}))
    uac_report = campaign_draw_uac.run_campaign_draw_uac(
        uac_manifest,
        listing,
        simulate_rounds=simulate_rounds,
        source_label="spec:staging",
    )
    uac_gate_summary = "; ".join(f"{g['gate_id']}={g['status']}" for g in uac_report["gates"])
    stages.append(
        StageOutcome(
            "2",
            "Campaign Draw UAC (balanced-v2)",
            "PASS" if uac_report["passed"] else "FAIL",
            uac_gate_summary,
            {
                "usable_entries": uac_report["pool"]["usable_entries"],
                "composition": uac_report["pool"]["composition"],
                "simulated_rounds": len(uac_report["simulated_rounds"]),
                "gates": uac_report["gates"],
            },
        )
    )
    if not uac_report["passed"]:
        return _finalize_report(ran_at, stages)

    # ── Stage 3: Full stratified round end-to-end ────────────────────────────
    # Wait past the current UTC second boundary so Stage 1 & Stage 2 events cannot fall
    # inside Stage 4's [stage3_start, stage3_end] /usage audit window.
    time.sleep(1.5)
    stage3_start = datetime.now(timezone.utc)

    run_hex = secrets.token_hex(3)
    campaign_id = f"r81-gate-{run_hex}"
    loaded_mf = load_manifest_file(
        manifest_path,
        submission_fee={
            "amount_tao": "0.01",
            "recipient": os.environ.get("RADIANT_FEE_RECIPIENT", DEFAULT_FEE_RECIPIENT),
        },
    )
    pinned = dict(loaded_mf.pinned)
    pinned["campaign_id"] = campaign_id
    pinned["rounds"] = _override_rounds(pinned["rounds"], round_size=1, round_max_size=1)
    with tempfile.TemporaryDirectory(prefix="radiant-r81mf-") as mf_dir:
        tmp_mf = Path(mf_dir) / "manifest.json"
        tmp_mf.write_text(
            json.dumps(
                {
                    **pinned,
                    "title": f"R8.1 staging gate {campaign_id}",
                    "submission_fee": loaded_mf.submission_fee,
                    "visibility": loaded_mf.visibility,
                }
            ),
            encoding="utf-8",
        )
        gate_mf = load_manifest_file(tmp_mf)

    campaign_store.insert_campaign(conn, gate_mf, status="open")

    resolved_backend = volume_backend
    resolved_eval = eval_entry_fn
    if dry_sandbox:
        if resolved_backend is None:
            resolved_backend = round_volume.LocalDirVolumeBackend(scratch_root / "dry-vols")
        if resolved_eval is None:
            resolved_eval = _make_dry_eval_fn(resolved_backend)
        resolved_image_id = image_id or "im-r81-dry-sandbox"
    else:
        resolved_backend = resolved_backend or round_volume.ModalVolumeBackend(environment_name=modal_environment)
        resolved_eval = resolved_eval or run_round_entry
        resolved_image_id = image_id or build_image_fn(modal_environment)

    sub_id = _insert_queued_submission(conn, campaign_id, "5R81ReferenceMinerHotkey", resolved_image_id, gpu=gpu)
    seed_hash = "0x" + hashlib.sha256(f"r81-seed-{campaign_id}".encode()).hexdigest()
    with conn.transaction():
        created = trigger_round(conn, campaign_id, max_rounds_per_24h=10, seed_block=1001, seed_block_hash=seed_hash)
    if created is None:
        stages.append(StageOutcome("3", "Full staging round E2E", "FAIL", "trigger_round returned None", {}))
        return _finalize_report(ran_at, stages)

    hmac_secret = os.environ.get("RADIANT_AUDIT_HMAC_SECRET", "") or secrets.token_hex(32)
    shuffle_secret = os.environ.get("RADIANT_SHUFFLE_SECRET", "") or secrets.token_hex(32)

    round_ok = False
    stage3_metrics: dict[str, Any] = {}
    reset_ok = False
    reset_detail = ""
    try:
        settlement = execute_round(
            conn,
            created,
            client,
            scratch_root=scratch_root,
            hmac_secret=hmac_secret,
            shuffle_secret=shuffle_secret,
            fetch_concurrency=fetch_concurrency,
            modal_environment=modal_environment,
            volume_backend=resolved_backend,
            eval_entry_fn=resolved_eval,
        )

        # Verify draw & feedback state in Postgres
        draw_row = conn.execute(
            """
            SELECT id, draw_seed, listing_json, listing_sha256, volume_name, volume_state,
                   eligible_labels, skipped_labels, draw_policy, draw_policy_params,
                   draw_inputs_json, feedback_status, feedback_sent_at
            FROM round_data_draws
            WHERE id = %s
            """,
            (settlement.draw_id,),
        ).fetchone()
        item_rows = conn.execute(
            """
            SELECT item_index, filename, opaque_item_id, labels_json
            FROM round_data_items
            WHERE draw_id = %s
            ORDER BY item_index
            """,
            (settlement.draw_id,),
        ).fetchall()
        entry_row = conn.execute(
            """
            SELECT submission_id, status, reason_code, quality_score, per_label_metrics, predictions_json,
                   host_load_s, host_eval_s, sandbox_wall_s, cost_usd, gpu_observed
            FROM round_entries
            WHERE round_id = %s AND submission_id = %s
            """,
            (settlement.round_id, sub_id),
        ).fetchone()

        # 1) Replay draw bit-for-bit from stored listing_json
        replayed_draw = draw_mod.select_round_studies(
            draw_row["listing_json"],
            draw_seed=draw_row["draw_seed"],
            policy=draw_row["draw_policy"],
            **draw_row["draw_policy_params"],
            **draw_row["draw_inputs_json"],
        )
        draw_replay_ok = [c.entry["filename"] for c in replayed_draw.candidates] == [r["filename"] for r in item_rows]

        # 2) Replay quality score bit-for-bit from stored opaque_item_id evidence
        entry_scored = (
            entry_row is not None
            and entry_row["status"] == "scored"
            and isinstance(entry_row["predictions_json"], dict)
            and entry_row["quality_score"] is not None
        )
        if entry_scored:
            replayed_q = compute_entry_quality(
                items=item_rows,
                predictions_by_key=entry_row["predictions_json"],
                key_field="opaque_item_id",
                manifest=gate_mf.pinned,
                eligible_labels=list(draw_row["eligible_labels"]),
            )
            score_replay_ok = (
                abs(replayed_q.quality - float(entry_row["quality_score"])) <= 1e-9
                and replayed_q.per_label == entry_row["per_label_metrics"]
            )
            baseline_q = float(entry_row["quality_score"])
        else:
            score_replay_ok = False
            baseline_q = 0.0

        # 3) Verify volume deleted & feedback acknowledged
        vol_deleted = draw_row["volume_state"] == "deleted" and not resolved_backend.volume_exists(
            str(draw_row["volume_name"])
        )
        fb_ok = (
            settlement.feedback_status == "used"
            and settlement.feedback_accepted == len(item_rows)
            and draw_row["feedback_sent_at"] is not None
        )
        all_labels_eligible = list(draw_row["skipped_labels"]) == [] and len(draw_row["eligible_labels"]) == len(
            gate_mf.pinned["labels"]
        )
        round_ok = (
            settlement.status == "completed"
            and entry_scored
            and len(item_rows) == sample_size
            and all_labels_eligible
            and vol_deleted
            and fb_ok
            and draw_replay_ok
            and score_replay_ok
        )
        entry_status = entry_row["status"] if entry_row is not None else "missing"
        entry_reason = entry_row["reason_code"] if entry_row is not None else "ENTRY_MISSING"
        stage3_metrics = {
            "round_status": settlement.status,
            "entry_status": entry_status,
            "entry_reason_code": entry_reason,
            "item_count": len(item_rows),
            "eligible_labels": list(draw_row["eligible_labels"]),
            "skipped_labels": list(draw_row["skipped_labels"]),
            "feedback_status": settlement.feedback_status,
            "feedback_accepted": settlement.feedback_accepted,
            "volume_deleted": vol_deleted,
            "draw_replay_exact": draw_replay_ok,
            "score_replay_exact": score_replay_ok,
            "baseline_quality": baseline_q,
            "baseline_per_label": entry_row["per_label_metrics"] if entry_row is not None else {},
            "gpu_observed": entry_row["gpu_observed"] if entry_row is not None else None,
            "host_load_s": entry_row["host_load_s"] if entry_row is not None else None,
            "host_eval_s": entry_row["host_eval_s"] if entry_row is not None else None,
            "sandbox_wall_s": entry_row["sandbox_wall_s"] if entry_row is not None else None,
            "cost_usd": entry_row["cost_usd"] if entry_row is not None else None,
            "dry_sandbox": dry_sandbox,
        }
        entry_note = f"Q={baseline_q:.4f}" if entry_scored else f"entry={entry_status}({entry_reason})"
        stages.append(
            StageOutcome(
                "3",
                f"Full {sample_size}-study staging round E2E",
                "PASS" if round_ok else "FAIL",
                f"status={settlement.status}, items={len(item_rows)}/{sample_size}, "
                f"skipped={draw_row['skipped_labels'] or 'none'}, feedback={settlement.feedback_accepted}, "
                f"vol_deleted={vol_deleted}, draw_replay={draw_replay_ok}, score_replay={score_replay_ok}, "
                f"{entry_note}",
                stage3_metrics,
            )
        )

        # ── Stage 4: Live /usage breach audit over Stage 3 window ────────────
        stage3_end = datetime.now(timezone.utc) + timedelta(seconds=5)
        audit_findings = usage_audit.run_usage_audit(
            conn,
            client,
            window_from=stage3_start,
            window_to=stage3_end,
            expected_ip=egress_ip,
        )
        stages.append(
            StageOutcome(
                "4",
                "DataHive /usage breach audit",
                "PASS" if not audit_findings else "FAIL",
                f"{len(audit_findings)} breach finding(s) for window "
                f"{stage3_start.strftime('%H:%M:%SZ')}..{stage3_end.strftime('%H:%M:%SZ')}",
                {"findings": [f.to_dict() for f in audit_findings]},
            )
        )
    finally:
        # ── Stage 5: Staging reset ───────────────────────────────────────────
        if no_reset:
            reset_ok = True
            reset_detail = "Skipped via --no-reset"
            stages.append(StageOutcome("5", "Staging POST /reset", "SKIP", reset_detail, {}))
        else:
            try:
                resp = client.reset()
                reset_ok = bool(resp.get("reset") is True)
                reset_detail = f"reset={resp.get('reset')}"
            except Exception as exc:
                reset_ok = False
                reset_detail = f"reset failed: {exc}"
            stages.append(
                StageOutcome(
                    "5",
                    "Staging POST /reset",
                    "PASS" if reset_ok else "FAIL",
                    reset_detail,
                    {"reset": reset_ok},
                )
            )

    return _finalize_report(ran_at, stages)


def _finalize_report(ran_at: str, stages: list[StageOutcome]) -> dict[str, Any]:
    return {
        "gate": "R8.1",
        "ran_at": ran_at,
        "passed": all(s.status != "FAIL" for s in stages),
        "stages": [asdict(s) for s in stages],
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# R8.1 Live DataHive Staging Exit Gate Report",
        "",
        f"- **Ran at (UTC):** `{report['ran_at']}`",
        f"- **Verdict:** **{'PASSED' if report['passed'] else 'FAILED'}**",
        "",
        "| Stage | Check | Status | Details |",
        "| --- | --- | --- | --- |",
    ]
    for st in report["stages"]:
        detail = str(st["detail"]).replace("|", "\\|")
        lines.append(f"| {st['stage']} | {st['title']} | **{st['status']}** | {detail} |")

    for st in report["stages"]:
        if st["stage"] == "3" and st["metrics"].get("baseline_per_label"):
            m = st["metrics"]
            lines.extend(
                [
                    "",
                    "## Stage 3 Reference Miner Baseline on Staging",
                    "",
                    f"- **Composite Quality `Q`:** `{m['baseline_quality']:.4f}` "
                    f"(GPU `{m.get('gpu_observed')}`, load `{m.get('host_load_s')}s`, "
                    f"eval `{m.get('host_eval_s')}s`, wall `{m.get('sandbox_wall_s')}s`, "
                    f"cost `${m.get('cost_usd')}`)",
                    "",
                    "| Label | Pos | Neg | AUROC | q(AUROC) | F-beta | Adj F-beta | q(F-beta) | Label Q |",
                    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for lbl, d in sorted(m["baseline_per_label"].items()):
                if not d.get("included"):
                    lines.append(f"| `{lbl}` | {d.get('positives')} | {d.get('negatives')} | — | — | — | — | — | skipped |")
                    continue
                lines.append(
                    f"| `{lbl}` | {d.get('positives')} | {d.get('negatives')} | "
                    f"{d.get('auroc', d.get('raw_metric'))} | {d.get('q_auroc', '—')} | "
                    f"{d.get('fbeta', '—')} | {d.get('adjusted_fbeta', '—')} | "
                    f"{d.get('q_fbeta', '—')} | **{d.get('q')}** |"
                )
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m scripts.r8_1_gate",
        description="Run the R8.1 live DataHive staging cutover exit gate.",
    )
    p.add_argument("--base", default=os.getenv("DATAHIVE_API_BASE", ""), help="DataHive staging /api URL")
    p.add_argument("--api-key-env", default="DATAHIVE_API_KEY", help="Env var holding DataHive API key")
    p.add_argument("--manifest", default=DEFAULT_MANIFEST, help=f"Manifest JSON (default: {DEFAULT_MANIFEST})")
    p.add_argument("--sample-size", type=int, default=100, help="Studies per round (default: 100)")
    p.add_argument("--min-positives", type=int, default=15, help="min_positives_per_label (default: 15)")
    p.add_argument("--min-negatives", type=int, default=20, help="min_negatives_per_label (default: 20)")
    p.add_argument("--probe-serve", type=int, default=10, help="Images to serve during Stage 1 R0 probe (default: 10)")
    p.add_argument("--rounds-per-day", type=int, default=3, help="Daily rounds sized in Stage 1 rate-limit gate (default: 3)")
    p.add_argument("--simulate-rounds", type=int, default=3, help="Consecutive disjoint rounds in Stage 2 UAC (default: 3)")
    p.add_argument("--concurrency", type=int, default=int(os.getenv("DATAHIVE_FETCH_CONCURRENCY", "8")))
    p.add_argument("--max-rpm", type=int, default=int(os.getenv("DATAHIVE_MAX_RPM", "0")))
    p.add_argument(
        "--gpu",
        default=None,
        help="Modal GPU for Stage 3 sandbox (defaults to radiant_sdk/reference_miner/radiant_solution.json)",
    )
    p.add_argument("--image-id", default=None, help="Reuse an existing Modal image ID instead of building reference miner")
    p.add_argument("--skip-probe", action="store_true", help="Skip Stage 1 R0 probe")
    p.add_argument("--no-reset", action="store_true", help="Skip Stage 5 POST /reset")
    p.add_argument("--dry-sandbox", action="store_true", help="Use local Volume double + deterministic evaluator (no Modal)")
    p.add_argument("--use-current-db", action="store_true", help="Run directly on RADIANT_DATABASE_URL without creating a temp DB")
    p.add_argument("--i-know-this-is-production", action="store_true", help="Allow running against a production-looking host")
    p.add_argument("--out", default=None, metavar="PATH", help="Write Markdown report to PATH")
    p.add_argument("--json-out", default=None, metavar="PATH", help="Write JSON report to PATH")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    base = (args.base or "").strip()
    if not base:
        print("error: set --base or DATAHIVE_API_BASE", file=sys.stderr)
        return 2
    if r0_datahive.looks_like_production(base) and not args.i_know_this_is_production:
        print(
            "error: r8_1_gate serves 100+ images and calls POST /reset; refusing production-looking host "
            "(pass --i-know-this-is-production only if truly intended)",
            file=sys.stderr,
        )
        return 2

    api_key = os.getenv(args.api_key_env, "").strip()
    if not api_key:
        if sys.stdin.isatty():
            api_key = getpass.getpass(f"{args.api_key_env}: ").strip()
        if not api_key:
            print(f"error: {args.api_key_env} is not set", file=sys.stderr)
            return 2

    s = config.settings()
    admin_owner_url = s.require_database()
    egress_ip = s.validator_egress_ip
    modal_env = s.modal_environment

    run_hex = secrets.token_hex(4)
    dedicated_dbname = f"radiant_r81gate_{run_hex}"
    db_url = admin_owner_url if args.use_current_db else _provision_dedicated_db(admin_owner_url, dedicated_dbname)
    scratch_root = Path(tempfile.mkdtemp(prefix="radiant-r81scratch-"))

    report: dict[str, Any] | None = None
    db_drop_error: str | None = None
    try:
        with connect(db_url, autocommit=True) as conn:
            report = run_r8_1_gate(
                base_url=base,
                api_key=api_key,
                manifest_path=Path(args.manifest),
                conn=conn,
                scratch_root=scratch_root,
                egress_ip=egress_ip,
                sample_size=args.sample_size,
                min_positives=args.min_positives,
                min_negatives=args.min_negatives,
                probe_serve=args.probe_serve,
                rounds_per_day=args.rounds_per_day,
                simulate_rounds=args.simulate_rounds,
                fetch_concurrency=args.concurrency,
                max_rpm=args.max_rpm,
                gpu=args.gpu,
                modal_environment=modal_env,
                image_id=args.image_id,
                skip_probe=args.skip_probe,
                no_reset=args.no_reset,
                dry_sandbox=args.dry_sandbox,
                allow_production=args.i_know_this_is_production,
            )
    finally:
        shutil.rmtree(scratch_root, ignore_errors=True)
        if not args.use_current_db:
            try:
                _drop_dedicated_db(admin_owner_url, dedicated_dbname)
            except Exception as exc:
                db_drop_error = f"failed to drop temporary DB {dedicated_dbname}: {exc}"
                print(f"[r8_1_gate] error: {db_drop_error}", file=sys.stderr)

    if db_drop_error is not None and report is not None:
        stage5 = next((st for st in report["stages"] if st["stage"] == "5"), None)
        if stage5 is not None:
            stage5["status"] = "FAIL"
            stage5["detail"] = f"{stage5['detail']}; {db_drop_error}"
            stage5.setdefault("metrics", {})["temp_db_dropped"] = False
            stage5["metrics"]["remaining_dbname"] = dedicated_dbname
        else:
            report["stages"].append(
                asdict(
                    StageOutcome(
                        "5",
                        "Staging POST /reset & temp DB cleanup",
                        "FAIL",
                        db_drop_error,
                        {"temp_db_dropped": False, "remaining_dbname": dedicated_dbname},
                    )
                )
            )
        report["passed"] = False

    md = render_markdown_report(report)
    print(md, end="")
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(md, encoding="utf-8")
        print(f"Wrote Markdown report: {out_p}", file=sys.stderr)
    if args.json_out:
        json_p = Path(args.json_out)
        json_p.parent.mkdir(parents=True, exist_ok=True)
        json_p.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
        print(f"Wrote JSON report: {json_p}", file=sys.stderr)

    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
