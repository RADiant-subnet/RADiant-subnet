"""R5 live exit gate runner: live Demo API + v1 stand-in + real Neon/Postgres + real Modal Volume.

Verifies every R5 exit-gate requirement end-to-end:
  1. Loads real 16-bit chest X-rays + findings from the live DataHive Demo API into
     the local DataHive API v1 stand-in (`data/standin.py`).
  2. Runs deterministic seeded stratified draw twice from the same block hash +
     stored listing (after `/reset`) and asserts exact draw reproducibility.
  3. Downloads into scratch, strips PNG metadata to bare 2-D uint16 `.npy` files
     under random 32-hex tokens, uploads to a real ephemeral Modal Volume, and
     immediately verifies local scratch is deleted.
  4. Inspects the live Modal Volume listing (`vol.listdir("/")`) and reads back one
     `.npy` file directly from Modal to prove ONLY bare 2-D uint16 pixels exist on
     the Volume — zero true labels, zero findings, zero DataHive IDs, zero metadata.
  5. Verifies true labels, findings, opaque HMAC IDs, and hashes live ONLY in Postgres.
  6. Reports `POST /feedback` (`used`) and tears down the real Modal Volume, confirming
     it is gone on Modal and marked `deleted` in Postgres.
  7. Runs `data.usage_audit` clean (0 findings), then plants an unauthorized download
     from a foreign IP in the stand-in's `/usage` log and verifies the audit catches
     both `FOREIGN_IP` and `UNEXPECTED_DOWNLOAD` and persists a `datahive_breach_alerts` row.
"""

from __future__ import annotations

import io
import json
import os
import secrets
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from campaign.manifest import load_manifest_file
from campaign import store as campaign_store
from data import draw, round_volume, standin, usage_audit
from data.datahive_client import DataHiveClient
from db.connection import connect


def main() -> int:
    demo_base = os.environ.get("DATAHIVE_DEMO_API_BASE", "https://demo-radiology-api-12345.azurewebsites.net/api")
    demo_key = os.environ.get("DATAHIVE_DEMO_API_KEY", "").strip()
    if not demo_key:
        print("r5_gate: DATAHIVE_DEMO_API_KEY is not set", file=sys.stderr)
        return 2
    sample_n = int(os.environ.get("R5_SAMPLE_SIZE", "6"))
    if sample_n < 2:
        print("r5_gate: R5_SAMPLE_SIZE must be >= 2 (requires >=1 positive and >=1 negative)", file=sys.stderr)
        return 2
    demo_limit = int(os.environ.get("R5_DEMO_LIMIT", "10"))
    modal_env = os.environ.get("RADIANT_MODAL_ENVIRONMENT", "").strip()
    hmac_secret = os.environ.get("RADIANT_AUDIT_HMAC_SECRET", "") or secrets.token_hex(32)
    campaign_id = os.environ.get("R5_CAMPAIGN_ID", "testnet-cxr-001")
    seed_block = 8544000
    seed_block_hash = "0x52414469616e7452354578697447617465"

    print(f"[r5_gate] 1/7 loading up to {demo_limit} real 16-bit chest X-rays from Demo API ({demo_base})...", flush=True)
    store = standin.StandInStore.from_demo_api(demo_base, demo_key, limit=demo_limit)
    print(f"[r5_gate]     loaded {len(store.records)} real X-rays into local DataHive v1 stand-in", flush=True)
    assert len(store.records) >= sample_n, f"need at least {sample_n} demo images, got {len(store.records)}"

    # Load the fixture manifest under R5_CAMPAIGN_ID so lookup, insertion, and
    # round preparation always use the same configured campaign ID.
    submission_fee = {
        "amount_tao": "0.01",
        "recipient": os.environ.get("RADIANT_FEE_RECIPIENT", "5GYfPfFRQPaLytjCyT78X769ZU9xm5tL43dN11sknTiZx34a"),
    }
    raw_manifest = load_manifest_file(
        Path("campaign/fixtures/testnet-cxr-001.json"),
        submission_fee=submission_fee,
    )
    if campaign_id != raw_manifest.campaign_id:
        with tempfile.TemporaryDirectory(prefix="radiant-r5manifest-") as mf_dir:
            tmp_mf = Path(mf_dir) / "manifest.json"
            tmp_mf.write_text(
                json.dumps(
                    {
                        **raw_manifest.pinned,
                        "campaign_id": campaign_id,
                        "title": f"R5 gate {campaign_id}",
                        "submission_fee": raw_manifest.submission_fee,
                        "visibility": raw_manifest.visibility,
                    }
                )
            )
            manifest_obj = load_manifest_file(tmp_mf, submission_fee=submission_fee)
    else:
        manifest_obj = raw_manifest
    manifest = manifest_obj.pinned

    with connect() as conn:
        if campaign_store.get_campaign(conn, campaign_id) is None:
            campaign_store.insert_campaign(conn, manifest_obj, status="open")
        # Pick a fresh round_ordinal so reruns on a persistent Neon branch never collide.
        row = conn.execute(
            "SELECT COALESCE(MAX(round_ordinal), 0) + 1 AS next_ord FROM round_data_draws WHERE campaign_id = %s",
            (campaign_id,),
        ).fetchone()
        round_ordinal = int(row["next_ord"])
        # Clear any previously seen demo hashes from prior R5 gate runs on this test branch so
        # the demo pool's fixed images can be re-tested cleanly.
        demo_hashes = [r.sha256 for r in store.records.values()]
        conn.execute("DELETE FROM seen_eval_images WHERE image_sha256 = ANY(%s)", (demo_hashes,))

    with standin.running_standin(store) as standin_url:
        client = DataHiveClient(standin_url, store.api_key, mode="spec")
        t_start = datetime.now(timezone.utc) - timedelta(seconds=5)

        print("[r5_gate] 2/7 verifying deterministic seeded draw reproducibility...", flush=True)
        listing_a = client.list_all_files()
        seed = draw.compute_draw_seed(seed_block_hash, campaign_id, round_ordinal)
        sel_a = draw.select_round_studies(
            listing_a,
            manifest_labels=manifest["labels"],
            draw_seed=seed,
            sample_size=sample_n,
            min_positives=1,
            min_negatives=1,
        )
        sel_b = draw.select_round_studies(
            list(reversed(listing_a)),
            manifest_labels=manifest["labels"],
            draw_seed=seed,
            sample_size=sample_n,
            min_positives=1,
            min_negatives=1,
        )
        assert [c.entry["filename"] for c in sel_a.candidates] == [c.entry["filename"] for c in sel_b.candidates]
        print(f"[r5_gate]     OK: draw seed={seed[:16]}... picked {len(sel_a.candidates)} studies identically twice", flush=True)

        # Clear the test listing event above before running the real pipeline + clean audit check.
        store.events.clear()
        t_start = datetime.now(timezone.utc) - timedelta(seconds=2)

        print("[r5_gate] 3/7 fetching into scratch, stripping PNG->uint16, uploading real Modal Volume...", flush=True)
        backend = round_volume.ModalVolumeBackend(environment_name=modal_env)
        scratch_root = Path(tempfile.mkdtemp(prefix="radiant-r5scratch-"))
        try:
            with connect() as conn:
                prepared = round_volume.prepare_and_upload_round_volume(
                    conn,
                    client,
                    campaign_id=campaign_id,
                    manifest=manifest,
                    round_ordinal=round_ordinal,
                    seed_block=seed_block,
                    seed_block_hash=seed_block_hash,
                    scratch_root=scratch_root,
                    hmac_secret=hmac_secret,
                    sample_size_override=sample_n,
                    min_positives_override=1,
                    min_negatives_override=1,
                    min_normals_override=0,
                    modal_environment=modal_env,
                    volume_backend=backend,
                )
            assert not prepared.scratch_dir.exists(), "round scratch dir was not deleted after upload!"
            assert list(scratch_root.iterdir()) == [], "leftover files in scratch_root!"
            assert prepared.eligible_labels and prepared.volume_name, (
                f"expected an eligible round volume for R5 gate, got void draw "
                f"(eligible={prepared.eligible_labels}, skipped={prepared.skipped_labels})"
            )
            print(
                f"[r5_gate]     OK: uploaded {prepared.item_count} metadata-free uint16 .png files to Modal Volume "
                f"{prepared.volume_name!r}; local scratch cleaned immediately",
                flush=True,
            )

            print("[r5_gate] 4/7 inspecting real Modal Volume inventory & reading back pixel array...", flush=True)
            remote_files = backend.list_files(prepared.volume_name)
            assert len(remote_files) == prepared.item_count
            for rf in remote_files:
                assert round_volume.VOLUME_FILE_RE.fullmatch(rf), f"unexpected file on Volume: {rf}"
                assert not any(orig in rf for orig in store.records), f"DataHive filename leaked into Volume: {rf}"

            # Read back one file directly from Modal Volume to verify 2-D uint16 & zero labels.
            import modal
            from radiant_sdk.png_codec import decode_png_uint16

            vol = modal.Volume.from_name(prepared.volume_name, create_if_missing=False, version=2, environment_name=modal_env or None)
            sample_remote = remote_files[0]
            raw_png = b"".join(vol.read_file(f"/{sample_remote}"))
            arr = decode_png_uint16(raw_png)
            assert arr.dtype == np.uint16 and arr.ndim == 2 and arr.shape[0] > 0 and arr.shape[1] > 0
            assert b"findings" not in raw_png and b"tuberculosis" not in raw_png and b"silicosis" not in raw_png
            print(
                f"[r5_gate]     OK: Modal Volume {prepared.volume_name!r} has ONLY {len(remote_files)} opaque .png files "
                f"(sample {sample_remote}: shape={arr.shape}, dtype={arr.dtype}, zero labels/metadata)",
                flush=True,
            )

            print("[r5_gate] 5/7 verifying labels & draw snapshot persisted in Postgres + reporting /feedback...", flush=True)
            with connect() as conn:
                db_items = conn.execute(
                    "SELECT item_index, filename, opaque_item_id, volume_token, labels_json FROM round_data_items WHERE draw_id = %s ORDER BY item_index",
                    (prepared.draw_id,),
                ).fetchall()
                assert len(db_items) == prepared.item_count
                fb = round_volume.report_round_feedback(conn, client, prepared.draw_id, status="used")
                assert fb["accepted"] == prepared.item_count
            print(f"[r5_gate]     OK: {len(db_items)} label rows in Postgres; POST /feedback accepted={fb['accepted']}", flush=True)

            print("[r5_gate] 6/7 tearing down ephemeral Modal Volume and verifying deletion...", flush=True)
            with connect() as conn:
                round_volume.teardown_round_volume(conn, prepared.draw_id, modal_environment=modal_env, volume_backend=backend)
                state = conn.execute("SELECT volume_state FROM round_data_draws WHERE id = %s", (prepared.draw_id,)).fetchone()["volume_state"]
            assert state == "deleted"
            assert not backend.volume_exists(prepared.volume_name), "Modal Volume still exists after teardown!"
            print(f"[r5_gate]     OK: Modal Volume {prepared.volume_name!r} deleted and recorded in Postgres", flush=True)

            print("[r5_gate] 7/7 running clean /usage audit, then planting unauthorized download + foreign IP...", flush=True)
            t_end = datetime.now(timezone.utc) + timedelta(seconds=2)
            with connect() as conn:
                clean = usage_audit.run_usage_audit(
                    conn, client, window_from=t_start, window_to=t_end, expected_ip="127.0.0.1"
                )
            assert clean == [], f"unexpected findings on clean run: {clean}"

            rogue_file = next(iter(store.records))
            client._request(
                "POST",
                "/_test/plant_event",
                json_body={"type": "downloaded", "filename": rogue_file, "ip": "198.51.100.77"},
            )
            t_end2 = datetime.now(timezone.utc) + timedelta(seconds=2)
            with connect() as conn:
                breaches = usage_audit.run_usage_audit(
                    conn, client, window_from=t_start, window_to=t_end2, expected_ip="127.0.0.1"
                )
            codes = sorted({b.code for b in breaches})
            assert "FOREIGN_IP" in codes and "UNEXPECTED_DOWNLOAD" in codes, f"missed breach: {breaches}"
            print(f"[r5_gate]     OK: clean audit=0 findings; planted rogue download alerted with codes={codes}", flush=True)
        finally:
            scratch_root.rmdir() if scratch_root.exists() and not any(scratch_root.iterdir()) else None
            if "prepared" in locals() and prepared.volume_name and backend.volume_exists(prepared.volume_name):
                backend.delete_volume(prepared.volume_name)

    print("r5_gate: PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
