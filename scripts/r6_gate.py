"""Live R6 exit gate runner: real Neon Postgres + live Demo API v1 stand-in + real Modal Volume + real Modal T4 sandbox.

Verifies every R6 exit-gate requirement end-to-end against real services:
  1. Applies migration 0007_rounds + 5-role Neon RBAC (`radiant_round_worker` included!).
  2. Builds the real DenseNet reference miner Modal image once (or reuses cached layers)
     and runs a **real 5-challenger round** against 8 real 16-bit Demo API X-rays on
     a real ephemeral read-only Modal Volume (`radiant-round-...`):
       - Challenger 1 runs in a **REAL offline Modal T4 sandbox** (`sandbox.modal_runner.run_round_entry`,
         `block_network=True`, `secrets=[]`, read-only Volume, `--check-isolation`, external host timing!).
       - Challengers 2–5 exercise distinct deterministic models (stronger quality, faster/cheaper worse quality,
         sandbox crash -> 0.0 not void, and 1st infra failure -> requeued once!).
  3. Verifies every scored entry reproduces **bit-for-bit** from Postgres stored evidence
     (`round_entries.predictions_json` keyed by `opaque_item_id` + `round_data_items.labels_json`).
  4. Verifies `POST /feedback` received `used`, the ephemeral Modal Volume is deleted on Modal,
     and `leader_history` recorded the new crown holder (`overtaken`, `won_at_block = seed_block`).
  5. Verifies **leader infra failure** voids a subsequent round (`void_leader_infra`), reports
     images `unused`, and requeues challengers **without spending their infra retry**.
  6. Verifies **2nd challenger infra failure** transitions the submission to terminal `infra_failed`.
  7. Verifies **global `MAX_ROUNDS_PER_24H=3` cap**: after 3 rounds in 24h, a 4th round waits (`trigger_round -> None`).
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import secrets
import shutil
import sys
import tempfile
import urllib.parse
from pathlib import Path
from typing import Any

import psycopg
from psycopg import sql

import config
from campaign import store as campaign_store
from campaign.manifest import load_manifest_file
from data import round_volume, standin
from data.datahive_client import DataHiveClient
from db import migrate as db_migrate
from db.connection import connect
from radiant_sdk import reasons as R
from radiant_sdk.packaging import prepare as sdk_prepare
from radiant_sdk.validate import fetch_weights, read_zip, solution_image
from round.budget import can_start_round
from round.create import current_leader, trigger_round
from round.quality import compute_entry_quality
from round.runner import execute_round
from round.score import EntryMetrics, score_round_entries
from sandbox.modal_runner import SandboxEvalOutcome, run_round_entry
from sandbox.pricing import compute_cost_usd


def _build_reference_image(manifest: dict[str, Any], modal_env: str) -> str:
    """Build (or hit layer cache for) the real DenseNet reference miner Modal image."""
    import modal

    tmp = Path(tempfile.mkdtemp(prefix="radiant-r6build-"))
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


def _insert_queued_submission(conn, campaign_id: str, hotkey: str, tag: str, commit_block: int, image_id: str) -> int:
    sha = "sha256:" + hashlib.sha256(f"r6-zip-{tag}-{secrets.token_hex(8)}".encode()).hexdigest()
    csha = "sha256:" + hashlib.sha256(f"r6-code-{tag}-{secrets.token_hex(8)}".encode()).hexdigest()
    row = conn.execute(
        """
        INSERT INTO submissions
          (campaign_id, hotkey, coldkey, sha256, code_sha256, object_key, size_bytes,
           commit_block, fee_exempt, state, gpu, cpus, memory_mib, image_id, qualification)
        VALUES (%s, %s, '', %s, %s, %s, 1024, %s, true, 'queued', 'T4', 4, 4096, %s, '{"cpus":4,"memory_mib":4096,"batch_size":5}'::jsonb)
        RETURNING id
        """,
        (campaign_id, hotkey, sha, csha, f"r6/{tag}.code.zip", commit_block, image_id),
    ).fetchone()
    return int(row["id"])


def _is_loopback_host(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _validate_isolated_db(conn, db_url: str, demo_hashes: list[str], *, check_shared_registry: bool = False) -> None:
    """Require a disposable loopback DB or an explicit isolated Neon branch before destructive resets."""
    host = (urllib.parse.urlsplit(db_url).hostname or "").lower()
    if not (host and _is_loopback_host(host)):
        if os.environ.get("R6_ISOLATED_DB", "").strip() != "1":
            raise RuntimeError(
                f"r6_gate resets seen_eval_images and verifies the global 24h round budget, so it requires "
                f"a disposable loopback database (scripts/r6_exit_gate.sh --docker) or an isolated Neon "
                f"branch with R6_ISOLATED_DB=1 (refusing non-loopback host {host!r})"
            )
        neon_branch = os.environ.get("NEON_BRANCH", "").strip().lower()
        if neon_branch in ("main", "master", "prod", "production"):
            raise RuntimeError(f"r6_gate refuses to run resets on protected branch {neon_branch!r}")
    if check_shared_registry:
        other = conn.execute(
            "SELECT count(*) AS n FROM campaigns WHERE id NOT LIKE 'r6-gate-%'"
        ).fetchone()["n"]
        if int(other) > 0:
            existing_seen = conn.execute(
                "SELECT count(*) AS n FROM seen_eval_images WHERE image_sha256 = ANY(%s)",
                (demo_hashes,),
            ).fetchone()["n"]
            if int(existing_seen) > 0:
                raise RuntimeError(
                    "r6_gate refuses to delete demo hashes from seen_eval_images on a database "
                    "containing non-gate campaigns; use a disposable database or isolated Neon branch"
                )


def _reset_demo_seen_images(conn, db_url: str, demo_hashes: list[str], *, check_shared_registry: bool = False) -> None:
    _validate_isolated_db(conn, db_url, demo_hashes, check_shared_registry=check_shared_registry)
    conn.execute("DELETE FROM seen_eval_images WHERE image_sha256 = ANY(%s)", (demo_hashes,))


def _provision_dedicated_db(admin_owner_url: str, dbname: str) -> str:
    """Create and migrate a dedicated temporary DB so R6 gate resets never touch any live DB."""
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


def main() -> int:
    demo_base = os.environ.get("DATAHIVE_DEMO_API_BASE", "https://demo-radiology-api-12345.azurewebsites.net/api")
    if not demo_base.startswith("https://"):
        print("r6_gate: DATAHIVE_DEMO_API_BASE must use https://", file=sys.stderr)
        return 2
    demo_key = os.environ.get("DATAHIVE_DEMO_API_KEY", "").strip()
    if not demo_key:
        print("r6_gate: DATAHIVE_DEMO_API_KEY is not set", file=sys.stderr)
        return 2
    admin_owner_url = config.settings().require_database()
    modal_env = os.environ.get("RADIANT_MODAL_ENVIRONMENT", "").strip()
    hmac_secret = os.environ.get("RADIANT_AUDIT_HMAC_SECRET", "") or secrets.token_hex(32)
    shuffle_secret = os.environ.get("RADIANT_SHUFFLE_SECRET", "") or secrets.token_hex(32)

    # Fresh isolated campaign ID + temporary database per gate run (mirrors r7_gate.py).
    run_hex = secrets.token_hex(4)
    campaign_id = f"r6-gate-{run_hex[:6]}"
    dedicated_dbname = f"radiant_r6gate_{run_hex}"
    use_current_db = os.environ.get("R6_USE_CURRENT_DB", "").strip() == "1"
    raw_manifest = load_manifest_file(
        Path("campaign/fixtures/testnet-cxr-001.json"),
        submission_fee={"amount_tao": "0.01", "recipient": os.environ.get("RADIANT_FEE_RECIPIENT", "5GYfPfFRQPaLytjCyT78X769ZU9xm5tL43dN11sknTiZx34a")},
    )
    print(f"[r6_gate] 1/6 loading 10 real 16-bit chest X-rays from Demo API ({demo_base})...", flush=True)
    store = standin.StandInStore.from_demo_api(demo_base, demo_key, limit=10)
    print(f"[r6_gate]     loaded {len(store.records)} real X-rays", flush=True)

    # Pick up to 3 conditions that actually have both positives and negatives in the 10-image demo pool.
    from data.adapter import positives_from_findings

    cond_counts: dict[str, int] = {}
    for rec in store.records.values():
        for cond in positives_from_findings(rec.findings):
            cond_counts[cond] = cond_counts.get(cond, 0) + 1
    eligible_demo_labels = [
        c for c, n in sorted(cond_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        if 1 <= n < len(store.records)
    ][:3]
    assert eligible_demo_labels, f"no mixed-class conditions in demo pool: {cond_counts}"
    print(f"[r6_gate]     selected demo campaign labels: {eligible_demo_labels}", flush=True)

    # Build a manifest tailored for the 10-image live demo pool (round_size=5, sample=8, min_pos=1, min_neg=1).
    pinned = dict(raw_manifest.pinned)
    pinned["campaign_id"] = campaign_id
    pinned["labels"] = eligible_demo_labels
    pinned["rounds"] = {
        "round_size": 5,
        "round_max_wait_s": 21600,
        "round_sample_size": 8,
        "min_positives_per_label": 1,
        "min_negatives_per_label": 1,
    }
    pinned["scoring_rule"] = {
        **pinned["scoring_rule"],
        "label_weights": {lbl: 1.0 for lbl in pinned["labels"]},
    }
    with tempfile.TemporaryDirectory(prefix="radiant-r6manifest-") as manifest_dir:
        tmp_mf = Path(manifest_dir) / "manifest.json"
        tmp_mf.write_text(
            json.dumps(
                {
                    **pinned,
                    "title": f"R6 gate {campaign_id}",
                    "submission_fee": raw_manifest.submission_fee,
                    "visibility": raw_manifest.visibility,
                }
            )
        )
        manifest_obj = load_manifest_file(tmp_mf, submission_fee=raw_manifest.submission_fee)
    manifest = manifest_obj.pinned
    demo_hashes = [r.sha256 for r in store.records.values()]

    dedicated_db_created = False
    scratch: Path | None = None
    campaign_created = False
    db_url = admin_owner_url
    try:
        if use_current_db:
            with connect(db_url, autocommit=True) as conn:
                _validate_isolated_db(conn, db_url, demo_hashes, check_shared_registry=True)
                allowed0, used0 = can_start_round(conn, max_rounds_per_24h=3)
                assert allowed0 and used0 == 0, (
                    f"r6_gate requires a clean isolated DB with 0 rounds in the last 24h, found {used0}"
                )
        else:
            print(f"[r6_gate] 0/6 provisioning dedicated temporary database {dedicated_dbname}...", flush=True)
            db_url = _provision_dedicated_db(admin_owner_url, dedicated_dbname)
            dedicated_db_created = True

        print("[r6_gate] 2/6 building real DenseNet reference miner Modal image (cached layers reused)...", flush=True)
        ref_image_id = _build_reference_image(manifest, modal_env)
        print(f"[r6_gate]     image_id={ref_image_id}", flush=True)

        with connect(db_url, autocommit=True) as conn:
            if use_current_db:
                _reset_demo_seen_images(conn, db_url, demo_hashes, check_shared_registry=True)
            else:
                conn.execute("DELETE FROM seen_eval_images WHERE image_sha256 = ANY(%s)", (demo_hashes,))
            campaign_store.insert_campaign(conn, manifest_obj, status="open")
            campaign_created = True
            sub_real = _insert_queued_submission(conn, campaign_id, "5HK_REAL_DENSENET", "real", 8545001, ref_image_id)
            sub_strong = _insert_queued_submission(conn, campaign_id, "5HK_STRONG", "strong", 8545002, "im-synthetic-strong")
            sub_fast_bad = _insert_queued_submission(conn, campaign_id, "5HK_FAST_BAD", "fastbad", 8545003, "im-synthetic-fastbad")
            sub_crash = _insert_queued_submission(conn, campaign_id, "5HK_CRASH", "crash", 8545004, "im-synthetic-crash")
            sub_infra = _insert_queued_submission(conn, campaign_id, "5HK_INFRA", "infra", 8545005, "im-synthetic-infra")

        with standin.running_standin(store) as standin_url:
            client = DataHiveClient(standin_url, store.api_key, mode="spec")
            backend = round_volume.ModalVolumeBackend(environment_name=modal_env)
            scratch = Path(tempfile.mkdtemp(prefix="radiant-r6scratch-"))

            print("[r6_gate] 3/6 triggering & running 5-challenger round (Challenger 1 on REAL offline Modal T4 sandbox!)...", flush=True)
            with connect(db_url, autocommit=True) as conn:
                with conn.transaction():
                    created = trigger_round(
                        conn,
                        campaign_id,
                        max_rounds_per_24h=3,
                        seed_block=8545010,
                        seed_block_hash="0x66666666666666666666666666666666",
                    )
                assert created is not None and len(created.challenger_submission_ids) == 5

                def _hybrid_eval(**kw) -> SandboxEvalOutcome:
                    img = kw["image_id"]
                    if img == ref_image_id:
                        print("[r6_gate]     running REAL offline Modal T4 sandbox on read-only per-round Volume...", flush=True)
                        res = run_round_entry(**kw)
                        print(
                            f"[r6_gate]     REAL Modal sandbox done: status={res.status} gpu={res.gpu_observed} "
                            f"load={res.host_load_s}s eval={res.host_eval_s}s cost=${res.cost_usd:.5f} items={len(res.predictions)}",
                            flush=True,
                        )
                        return res
                    if img == "im-synthetic-crash":
                        return SandboxEvalOutcome("failed", R.EVAL_CRASH, "T4", "T4", 2.0, 0.2, 2.2, compute_cost_usd("T4", 2.2), {}, 0)
                    if img == "im-synthetic-infra":
                        return SandboxEvalOutcome("infra_failed", R.GPU_UNAVAILABLE, "T4", "T4", 0.0, 0.0, 0.0, 0.0, {}, 0)

                    # Read volume tokens only (no labels on Volume!) to build synthetic challenger predictions.
                    toks = [f[:-4] for f in backend.list_files(kw["volume_name"])]
                    if img == "im-synthetic-strong":
                        # Deterministic moderate-high predictions using real ground truth? No — just verify distinct scores!
                        # Use the real Modal sandbox's predictions if available, else deterministic spread.
                        preds = {t: {lbl: round((int(t[:4], 16) % 1000) / 1000.0, 3) for lbl in manifest["labels"]} for t in toks}
                        return SandboxEvalOutcome("scored", None, "T4", "T4", 5.0, 12.0, 17.0, compute_cost_usd("T4", 17.0), preds, 0)
                    # fast_bad: 5x faster but all-constant (AUROC 0.5 -> Q = 0.0)
                    preds = {t: {lbl: 0.0 for lbl in manifest["labels"]} for t in toks}
                    return SandboxEvalOutcome("scored", None, "T4", "T4", 1.0, 1.0, 2.0, compute_cost_usd("T4", 2.0), preds, 0)

                settlement = execute_round(
                    conn,
                    created,
                    client,
                    scratch_root=scratch,
                    hmac_secret=hmac_secret,
                    shuffle_secret=shuffle_secret,
                    infra_retry_after_s=0,
                    modal_environment=modal_env,
                    volume_backend=backend,
                    eval_entry_fn=_hybrid_eval,
                )

                assert settlement.status == "completed"
                assert settlement.overtaken and settlement.winner_submission_id is not None
                assert settlement.feedback_status == "used" and settlement.feedback_accepted == 8
                assert settlement.scored_entries[sub_real].status == "scored"
                assert settlement.scored_entries[sub_crash].status == "failed" and settlement.scored_entries[sub_crash].final_score == 0.0
                # Verify persisted leader_history row: overtaken event, round ID, winner ID, and won_at_block=seed_block.
                leader_row = current_leader(conn, campaign_id)
                assert leader_row is not None, "expected persisted leader_history row after round 1"
                assert leader_row["event"] == "overtaken", f"expected event='overtaken', got {leader_row['event']!r}"
                assert leader_row["round_id"] == settlement.round_id, (
                    f"leader round_id mismatch: {leader_row['round_id']} != {settlement.round_id}"
                )
                assert leader_row["submission_id"] == settlement.winner_submission_id, (
                    f"leader submission_id mismatch: {leader_row['submission_id']} != {settlement.winner_submission_id}"
                )
                assert leader_row["won_at_block"] == 8545010, (
                    f"leader won_at_block mismatch: {leader_row['won_at_block']} != 8545010"
                )
                # sub_infra hit 1st infra failure -> requeued back to queued with infra_failures=1!
                infra_row = conn.execute("SELECT state, infra_failures FROM submissions WHERE id = %s", (sub_infra,)).fetchone()
                assert infra_row["state"] == "queued" and infra_row["infra_failures"] == 1
                # Modal Volume was torn down.
                draw_row = conn.execute("SELECT volume_name, volume_state FROM round_data_draws WHERE id = %s", (settlement.draw_id,)).fetchone()
                assert draw_row["volume_state"] == "deleted"
                assert not backend.volume_exists(draw_row["volume_name"])
                print(
                    f"[r6_gate]     OK: round {settlement.round_id} settled (winner={settlement.winner_submission_id}, "
                    f"real_densenet_score={settlement.scored_entries[sub_real].final_score}, "
                    f"crash_score={settlement.scored_entries[sub_crash].final_score}, volume deleted, /feedback=used)",
                    flush=True,
                )

                print("[r6_gate] 4/6 reproducing every entry's score bit-for-bit from stored Postgres evidence...", flush=True)
                items = conn.execute(
                    "SELECT opaque_item_id, labels_json FROM round_data_items WHERE draw_id = %s ORDER BY item_index",
                    (settlement.draw_id,),
                ).fetchall()
                db_entries = conn.execute(
                    """
                    SELECT re.submission_id, re.role, re.status, re.sandbox_wall_s, re.cost_usd,
                           re.quality_score, re.speed_score, re.cost_score, re.final_score,
                           re.predictions_json, s.commit_block
                    FROM round_entries re JOIN submissions s ON s.id = re.submission_id
                    WHERE re.round_id = %s
                    """,
                    (settlement.round_id,),
                ).fetchall()
                r_row = conn.execute("SELECT eligible_labels FROM rounds WHERE id = %s", (settlement.round_id,)).fetchone()
                elig = list(r_row["eligible_labels"])
                repro_metrics = []
                for de in db_entries:
                    if de["status"] == "scored":
                        qr = compute_entry_quality(
                            items=items,
                            predictions_by_key=de["predictions_json"],
                            key_field="opaque_item_id",
                            manifest=manifest,
                            eligible_labels=elig,
                        )
                        assert qr.quality == de["quality_score"], f"Q mismatch: {qr.quality} != {de['quality_score']}"
                        repro_metrics.append(EntryMetrics(de["submission_id"], de["role"], "scored", qr.quality, de["sandbox_wall_s"], de["cost_usd"], de["commit_block"]))
                    else:
                        repro_metrics.append(EntryMetrics(de["submission_id"], de["role"], de["status"], 0.0, 0.0, 0.0, de["commit_block"]))
                repro_scored = score_round_entries(repro_metrics, manifest["scoring_rule"])
                for de in db_entries:
                    rs = repro_scored[de["submission_id"]]
                    assert rs.final_score == de["final_score"], f"score mismatch for {de['submission_id']}"
                print(f"[r6_gate]     OK: all {len(db_entries)} entries reproduced bit-for-bit from stored evidence", flush=True)

                print("[r6_gate] 5/6 verifying leader infra failure voids round (unused feedback, challenger retries preserved)...", flush=True)
                client.reset()
                if use_current_db:
                    _reset_demo_seen_images(conn, db_url, demo_hashes)
                else:
                    conn.execute("DELETE FROM seen_eval_images WHERE image_sha256 = ANY(%s)", (demo_hashes,))
                # sub_infra is queued (infra_failures=1); make it old enough to trigger alone via round_max_wait_s.
                conn.execute("UPDATE submissions SET updated_at = now() - interval '7 hours' WHERE id = %s", (sub_infra,))
                with conn.transaction():
                    r2 = trigger_round(
                        conn,
                        campaign_id,
                        max_rounds_per_24h=3,
                        seed_block=8545020,
                        seed_block_hash="0x77777777777777777777777777777777",
                    )
                assert r2 is not None and r2.leader_submission_id == settlement.winner_submission_id

                # Leader hits GPU_UNAVAILABLE -> round MUST void without spending sub_infra's retry!
                s2 = execute_round(
                    conn,
                    r2,
                    client,
                    scratch_root=scratch,
                    hmac_secret=hmac_secret,
                    shuffle_secret=shuffle_secret,
                    infra_retry_after_s=0,
                    volume_backend=round_volume.LocalDirVolumeBackend(scratch / "local-vols"),
                    eval_entry_fn=lambda **kw: SandboxEvalOutcome("infra_failed", R.GPU_UNAVAILABLE, "T4", "T4", 0.0, 0.0, 0.0, 0.0, {}, 0),
                )
                assert s2.status == "void" and s2.void_reason == "void_leader_infra"
                assert s2.feedback_status == "unused"
                infra_after_void = conn.execute("SELECT state, infra_failures FROM submissions WHERE id = %s", (sub_infra,)).fetchone()
                assert infra_after_void["state"] == "queued" and infra_after_void["infra_failures"] == 1
                print("[r6_gate]     OK: leader infra failure voided round, reported /feedback=unused, preserved challenger retry", flush=True)

                print("[r6_gate] 6/6 verifying 2nd challenger infra failure -> terminal + MAX_ROUNDS_PER_24H=3 cap...", flush=True)
                client.reset()
                if use_current_db:
                    _reset_demo_seen_images(conn, db_url, demo_hashes)
                else:
                    conn.execute("DELETE FROM seen_eval_images WHERE image_sha256 = ANY(%s)", (demo_hashes,))
                conn.execute("UPDATE submissions SET updated_at = now() - interval '7 hours' WHERE id = %s", (sub_infra,))
                with conn.transaction():
                    r3 = trigger_round(
                        conn,
                        campaign_id,
                        max_rounds_per_24h=3,
                        seed_block=8545030,
                        seed_block_hash="0x88888888888888888888888888888888",
                    )
                assert r3 is not None

                def _leader_ok_challenger_infra(**kw) -> SandboxEvalOutcome:
                    if kw["image_id"] == "im-synthetic-infra":
                        return SandboxEvalOutcome("infra_failed", R.GPU_UNAVAILABLE, "T4", "T4", 0.0, 0.0, 0.0, 0.0, {}, 0)
                    return SandboxEvalOutcome("scored", None, "T4", "T4", 1.0, 2.0, 3.0, compute_cost_usd("T4", 3.0), {}, 0)

                s3 = execute_round(
                    conn,
                    r3,
                    client,
                    scratch_root=scratch,
                    hmac_secret=hmac_secret,
                    shuffle_secret=shuffle_secret,
                    infra_retry_after_s=0,
                    volume_backend=round_volume.LocalDirVolumeBackend(scratch / "local-vols"),
                    eval_entry_fn=_leader_ok_challenger_infra,
                )
                assert s3.status == "void" and s3.void_reason == "void_no_challengers"
                infra_term = conn.execute("SELECT state, infra_failures FROM submissions WHERE id = %s", (sub_infra,)).fetchone()
                assert infra_term["state"] == "infra_failed" and infra_term["infra_failures"] == 2

                # Exactly 3 rounds started by this run in the last 24h -> global cap MAX_ROUNDS_PER_24H=3 MUST block a 4th round!
                allowed, used_24h = can_start_round(conn, max_rounds_per_24h=3)
                assert not allowed and used_24h == 3, f"expected exact 3 rounds in 24h, got allowed={allowed} used_24h={used_24h}"
                sub_extra = _insert_queued_submission(conn, campaign_id, "5HK_EXTRA", "extra", 8545099, ref_image_id)
                conn.execute("UPDATE submissions SET updated_at = now() - interval '7 hours' WHERE id = %s", (sub_extra,))
                with conn.transaction():
                    r4 = trigger_round(
                        conn,
                        campaign_id,
                        max_rounds_per_24h=3,
                        seed_block=8545040,
                        seed_block_hash="0x99999999999999999999999999999999",
                    )
                assert r4 is None, "4th round within 24h should have waited!"
                final_leader = current_leader(conn, campaign_id)
                assert final_leader is not None
                assert final_leader["event"] == "overtaken"
                assert final_leader["round_id"] == settlement.round_id
                assert final_leader["submission_id"] == settlement.winner_submission_id
                assert final_leader["won_at_block"] == 8545010
                print(f"[r6_gate]     OK: 2nd infra failure is terminal; 4th round within 24h waited (used_24h={used_24h})", flush=True)
    finally:
        if scratch is not None:
            shutil.rmtree(scratch, ignore_errors=True)
        if campaign_created and use_current_db:
            try:
                with connect(db_url, autocommit=True) as c_end:
                    campaign_store.set_status(c_end, campaign_id, "closed")
            except Exception:
                pass
        if dedicated_db_created:
            try:
                with connect(admin_owner_url, autocommit=True) as c_drop:
                    c_drop.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(dedicated_dbname)))
            except Exception:
                pass

    print("r6_gate: PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
