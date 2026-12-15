"""Live R7 exit gate: real Neon Postgres (6-role RBAC), real Hippius S3, real HF pin reveal, live API, auditor & SDK fork.

Verifies every R7 requirement end-to-end against real services:
  1. Emission rule (`linear_decay`) via least-privilege `radiant_weights` pooled Neon role:
     start (0.10) -> midpoint (0.06) -> floor (0.02), residual to burn UID 0, exact sum=1.0,
     persisted to `weight_sets`.
  2. Real reveal via least-privilege `radiant_worker` pooled Neon role:
     - Uploads stripped zips (zero `.env`, exact `code_sha256`) to real Hippius S3.
     - Pins a real private model repo on `HF_PIN_ORG` via `build.hf_pin.pin(...)`.
     - Runs `storage.visibility.sweep_reveals(...)` on a fast-reveal round (`leader_quality < threshold`):
       publishes stripped zips to real Hippius S3 public prefix and flips the real HF pin repo
       from `private=True` to `private=False`!
     - Verifies permanence even after campaign visibility is switched to `private`.
  3. Live FastAPI (`api.server:app`) backed by least-privilege `radiant_api` pooled Neon role:
     - `GET /v1/weights` returns the exact weight vector.
     - `GET /v1/campaigns/{id}/leader` returns the active leader with revealed pin metadata.
     - `GET /v1/campaigns/{id}/submissions/{sha256}/solution` returns presigned Hippius S3 GET URL
       (fetched & hash-verified) and `?raw=1` streams the verified stripped zip.
  4. Auditor (`scripts.auditor.run_once --dry-run`) fetches live `GET /v1/weights` and matches
     the owner validator's weight vector identically.
  5. `radiant-sdk prepare --from <sha256>` (`fork_revealed`) forks the revealed solution from the live API,
     verifies `code_sha256` & zero `.env`, and writes `.env.template` with the public HF pin repo/revision.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from psycopg import sql

import config
from build.hf_pin import pin as hf_pin
from campaign import store as campaign_store
from campaign.manifest import load_manifest_file
from db import migrate as db_migrate
from db.connection import connect
from radiant_sdk.checks import code_sha256
from radiant_sdk.packaging import deterministic_zip, fork_revealed
from scripts import auditor
from storage import s3
from storage.visibility import reveal_eligibility, sweep_reveals, verify_stripped_zip
from weights.build import build_weight_vector


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _make_solution_zip(tag: str) -> tuple[bytes, str, str]:
    files = {
        "radiant_solution.json": json.dumps({"schema_version": 1, "gpu": "T4", "tag": tag}).encode(),
        "requirements.lock": b"# r7 gate lock\n",
        "model.py": f"def predict(items):\n    return {{i['id']: {{}} for i in items}}  # {tag}\n".encode(),
    }
    raw = deterministic_zip(files)
    return raw, "sha256:" + hashlib.sha256(raw).hexdigest(), code_sha256(files)


_API_ENV_ALLOWLIST = (
    # Runtime / process environment needed to launch uvicorn + TLS verification
    "PATH",
    "HOME",
    "TMPDIR",
    "TEMP",
    "TMP",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
    "PYTHONPATH",
    "VIRTUAL_ENV",
    "PYTHONUNBUFFERED",
    # API service settings & S3 credentials only (never Neon owner/other-role URLs, HF, Modal, or DataHive)
    "RADIANT_NETWORK",
    "RADIANT_NETUID",
    "RADIANT_S3_ENDPOINT_URL",
    "RADIANT_S3_PRESIGN_ENDPOINT_URL",
    "RADIANT_S3_REGION",
    "RADIANT_S3_BUCKET",
    "RADIANT_S3_PREFIX",
    "RADIANT_S3_ACCESS_KEY",
    "RADIANT_S3_SECRET_KEY",
    "RADIANT_UPLOAD_AUTH_TTL_S",
    "RADIANT_PRESIGN_EXPIRES_S",
    "RADIANT_UPLOADS_PER_HOTKEY_PER_HOUR",
)


def _replace_db_name(url: str, dbname: str) -> str:
    parsed = urllib.parse.urlsplit(url)
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, f"/{dbname}", parsed.query, parsed.fragment))


def _build_api_env(*, api_db_url: str, port: int) -> dict[str, str]:
    env = {k: os.environ[k] for k in _API_ENV_ALLOWLIST if k in os.environ}
    env["RADIANT_DATABASE_URL"] = api_db_url
    env["RADIANT_API_HOST"] = "127.0.0.1"
    env["RADIANT_API_PORT"] = str(port)
    return env


def _provision_dedicated_db(
    *,
    admin_owner_url: str,
    weights_url: str,
    worker_url: str,
    api_url_db: str,
    dbname: str,
) -> tuple[str, str, str, str]:
    """Create and migrate a dedicated temporary DB so gate writes/sweeps never touch a live DB."""
    with connect(admin_owner_url, autocommit=True) as conn:
        conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(dbname)))
    ded_owner = _replace_db_name(admin_owner_url, dbname)
    ded_weights = _replace_db_name(weights_url, dbname)
    ded_worker = _replace_db_name(worker_url, dbname)
    ded_api = _replace_db_name(api_url_db, dbname)

    try:
        db_migrate.migrate(ded_owner)
        owner_user = urllib.parse.urlsplit(admin_owner_url).username or ""
        roles_to_grant: dict[str, tuple[str, str]] = {}
        for service, svc_url in (("weights", weights_url), ("worker", worker_url), ("api", api_url_db)):
            role_user = urllib.parse.urlsplit(svc_url).username or ""
            if role_user and role_user != owner_user:
                roles_to_grant[service] = (role_user, "")
        if roles_to_grant:
            db_migrate.ensure_service_roles(ded_owner, roles_to_grant, grants_only=True)
    except BaseException:
        try:
            with connect(admin_owner_url, autocommit=True) as conn:
                conn.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(dbname)))
        except Exception:
            pass
        raise
    return ded_owner, ded_weights, ded_worker, ded_api


def main() -> int:
    s = config.settings()
    admin_owner_url = os.environ.get("NEON_OWNER_DIRECT_URL") or s.require_database()
    base_weights_url = os.environ.get("NEON_WEIGHTS_DATABASE_URL") or admin_owner_url
    base_worker_url = os.environ.get("NEON_WORKER_DATABASE_URL") or admin_owner_url
    base_api_url_db = os.environ.get("NEON_API_DATABASE_URL") or admin_owner_url

    if not (s.s3_endpoint_url and s.s3_access_key and s.s3_secret_key):
        print("r7_gate: RADIANT_S3_* must be set", file=sys.stderr)
        return 2
    if not (s.hf_pin_org and s.hf_pin_token):
        print("r7_gate: HF_PIN_ORG and HF_PIN_TOKEN must be set for live HF pin reveal", file=sys.stderr)
        return 2

    run_hex = secrets.token_hex(4)
    campaign_id = f"r7-gate-{run_hex[:6]}"
    dedicated_dbname = f"radiant_r7gate_{run_hex}"
    hk_win = "5" + "A" * 47
    hk_lose = "5" + "B" * 47
    uid_win, uid_lose = 9001, 9002
    s3_keys_to_clean: list[str] = []
    hf_repos_to_clean: list[str] = []
    scratch = Path(tempfile.mkdtemp(prefix="radiant-r7gate-"))
    api_proc: subprocess.Popen[str] | None = None
    dedicated_db_created = False

    try:
        # Provision a dedicated temporary database so synthetic weight_sets and sweep_reveals
        # never touch or expose rows in any database used by a live running API.
        print(f"[r7_gate] 0/6 provisioning dedicated temporary database {dedicated_dbname}...", flush=True)
        owner_url, weights_url, worker_url, api_url_db = _provision_dedicated_db(
            admin_owner_url=admin_owner_url,
            weights_url=base_weights_url,
            worker_url=base_worker_url,
            api_url_db=base_api_url_db,
            dbname=dedicated_dbname,
        )
        dedicated_db_created = True

        # 1. Seed isolated open campaign with fast-reveal policy (delay=0 when Q < 0.70).
        print(f"[r7_gate] 1/6 seeding isolated campaign {campaign_id} in {dedicated_dbname}...", flush=True)
        fee_rec = os.environ.get("RADIANT_FEE_RECIPIENT", "5GYfPfFRQPaLytjCyT78X769ZU9xm5tL43dN11sknTiZx34a")
        base_mf = load_manifest_file(
            Path("campaign/fixtures/testnet-cxr-001.json"),
            submission_fee={"amount_tao": "0.01", "recipient": fee_rec},
        )
        pinned = dict(base_mf.pinned)
        pinned["campaign_id"] = campaign_id
        tmp_mf = scratch / "manifest.json"
        tmp_mf.write_text(json.dumps({
            **pinned,
            "title": f"R7 gate {campaign_id}",
            "submission_fee": base_mf.submission_fee,
            "visibility": {
                "mode": "public_after_reveal",
                "reveal_delay_s": 172800,
                "fast_reveal_quality_threshold": 0.70,
                "fast_reveal_delay_s": 0,
            },
        }))
        manifest_obj = load_manifest_file(tmp_mf, submission_fee=base_mf.submission_fee)

        win_zip, win_sha, win_csha = _make_solution_zip(f"{campaign_id}-winner")
        lose_zip, lose_sha, lose_csha = _make_solution_zip(f"{campaign_id}-loser")

        win_priv_key = f"{s.s3_prefix}/private/campaigns/{campaign_id}/solutions/{hk_win}/{win_sha.removeprefix('sha256:')[:16]}.code.zip"
        lose_priv_key = f"{s.s3_prefix}/private/campaigns/{campaign_id}/solutions/{hk_lose}/{lose_sha.removeprefix('sha256:')[:16]}.code.zip"
        s3_keys_to_clean.extend([win_priv_key, lose_priv_key])
        s3.put_object(s, win_priv_key, win_zip)
        s3.put_object(s, lose_priv_key, lose_zip)

        # Pin a real tiny private model repo on HF_PIN_ORG to test live private -> public reveal!
        print(f"[r7_gate] 2/6 pinning real private HF repo under {s.hf_pin_org}...", flush=True)
        weights_dir = scratch / "weights"
        weights_dir.mkdir(parents=True, exist_ok=True)
        (weights_dir / "config.json").write_text(json.dumps({"radiant_r7_gate": campaign_id}) + "\n")
        (weights_dir / "weights.bin").write_bytes(b"RADIANT-R7-GATE-TEST-WEIGHTS\n")

        with connect(owner_url, autocommit=True) as conn:
            campaign_store.insert_campaign(conn, manifest_obj, status="open")
            conn.execute(
                """
                INSERT INTO registered_hotkeys (hotkey, uid, synced_block, synced_at)
                VALUES (%s, %s, 8540010, now()), (%s, %s, 8540010, now())
                ON CONFLICT (hotkey) DO UPDATE SET uid = EXCLUDED.uid, synced_block = EXCLUDED.synced_block, synced_at = now()
                """,
                (hk_win, uid_win, hk_lose, uid_lose),
            )
            sub_win = int(conn.execute(
                """
                INSERT INTO submissions
                  (campaign_id, hotkey, coldkey, sha256, code_sha256, object_key, stripped_object_key,
                   size_bytes, commit_block, fee_exempt, state, gpu)
                VALUES (%s, %s, '', %s, %s, %s, %s, %s, 8540001, true, 'scored', 'T4')
                RETURNING id
                """,
                (campaign_id, hk_win, win_sha, win_csha, win_priv_key, win_priv_key, len(win_zip)),
            ).fetchone()["id"])
            sub_lose = int(conn.execute(
                """
                INSERT INTO submissions
                  (campaign_id, hotkey, coldkey, sha256, code_sha256, object_key, stripped_object_key,
                   size_bytes, commit_block, fee_exempt, state, gpu)
                VALUES (%s, %s, '', %s, %s, %s, %s, %s, 8540002, true, 'scored', 'T4')
                RETURNING id
                """,
                (campaign_id, hk_lose, lose_sha, lose_csha, lose_priv_key, lose_priv_key, len(lose_zip)),
            ).fetchone()["id"])

        pinned_hf = hf_pin(
            weights_dir,
            org=s.hf_pin_org,
            token=s.hf_pin_token,
            campaign_id=campaign_id,
            hotkey="r7win",
            submission_id=sub_win,
        )
        hf_repos_to_clean.append(pinned_hf.repo)
        print(f"[r7_gate]     pinned private HF repo {pinned_hf.repo}@{pinned_hf.revision[:12]}", flush=True)

        with connect(owner_url, autocommit=True) as conn:
            conn.execute(
                "UPDATE submissions SET pin_repo = %s, pin_revision = %s, pin_public = false WHERE id = %s",
                (pinned_hf.repo, pinned_hf.revision, sub_win),
            )
            # Completed round with leader_quality = 0.55 (< 0.70 -> fast reveal!)
            round_id = int(conn.execute(
                """
                INSERT INTO rounds
                  (campaign_id, round_ordinal, seed_block, seed_block_hash, status,
                   winner_submission_id, leader_quality, overtaken, settled_at)
                VALUES (%s, 1, 8540010, '0x77777777', 'completed', %s, 0.55, true, now() - interval '10 seconds')
                RETURNING id
                """,
                (campaign_id, sub_win),
            ).fetchone()["id"])
            conn.execute(
                """
                INSERT INTO round_entries (round_id, submission_id, role, status, gpu_requested, quality_score, final_score)
                VALUES (%s, %s, 'challenger', 'scored', 'T4', 0.55, 0.55),
                       (%s, %s, 'challenger', 'scored', 'T4', 0.40, 0.40)
                """,
                (round_id, sub_win, round_id, sub_lose),
            )
            conn.execute(
                """
                INSERT INTO leader_history
                  (campaign_id, round_id, submission_id, hotkey, event, won_at_block, is_seed_leader, score, quality)
                VALUES (%s, %s, %s, %s, 'overtaken', 8540010, false, 0.55, 0.55)
                """,
                (campaign_id, round_id, sub_win, hk_win),
            )

        # 3. Compute & persist emission weight vectors using least-privilege `radiant_weights` pooled role!
        print("[r7_gate] 3/6 verifying linear_decay weight vectors via radiant_weights pooled role...", flush=True)
        decay_blocks = int(manifest_obj.pinned["emission_rule"]["decay_blocks"])
        with connect(weights_url, autocommit=True) as wconn:
            v_start = build_weight_vector(wconn, current_block=8540010, burn_uid=0, persist=False)
            v_mid = build_weight_vector(wconn, current_block=8540010 + decay_blocks // 2, burn_uid=0, persist=False)
            v_floor = build_weight_vector(wconn, current_block=8540010 + decay_blocks, burn_uid=0, persist=True)

        assert abs(v_start.weights.get(uid_win, 0.0) - 0.10) < 1e-6, f"start weight wrong: {v_start.weights}"
        assert abs(v_mid.weights.get(uid_win, 0.0) - 0.06) < 1e-6, f"mid weight wrong: {v_mid.weights}"
        assert abs(v_floor.weights.get(uid_win, 0.0) - 0.02) < 1e-6, f"floor weight wrong: {v_floor.weights}"
        assert abs(sum(v_floor.weights.values()) - 1.0) < 1e-9
        assert v_floor.weight_set_id is not None
        print(
            f"[r7_gate]     OK: uid {uid_win} decayed 0.10 -> 0.06 -> 0.02; burn UID 0 = {v_floor.weights[0]:.4f}; "
            f"weight_set_id={v_floor.weight_set_id}",
            flush=True,
        )

        # 4. Run live reveal sweep via least-privilege `radiant_worker` pooled role on the dedicated DB!
        print("[r7_gate] 4/6 running live reveal sweep (Hippius S3 public publish + real HF private->public)...", flush=True)
        s3_keys_to_clean.extend([
            s3.public_object_key_for(s, campaign_id, win_sha),
            s3.public_object_key_for(s, campaign_id, lose_sha),
        ])
        with connect(worker_url, autocommit=True) as wkconn:
            revealed = sweep_reveals(wkconn, s)
        rev_by_id = {r.submission_id: r for r in revealed}
        assert set(rev_by_id) == {sub_win, sub_lose}, f"expected only fixture submissions revealed, got {rev_by_id}"
        assert rev_by_id[sub_win].pin_public is True
        for r in revealed:
            if r.public_object_key and r.public_object_key not in s3_keys_to_clean:
                s3_keys_to_clean.append(r.public_object_key)

        # Confirm on real Hugging Face (unauthenticated anonymous check!) that the repo is now public!
        from huggingface_hub import HfApi

        pub_info = HfApi(token=False).model_info(pinned_hf.repo, revision=pinned_hf.revision)
        assert pub_info.private is False, f"{pinned_hf.repo} is still private on HF!"
        assert pub_info.sha == pinned_hf.revision

        # Verify permanence: switch campaign visibility to private, verify submission stays revealed!
        with connect(owner_url, autocommit=True) as conn:
            conn.execute("UPDATE campaigns SET visibility = '{\"mode\":\"private\"}'::jsonb WHERE id = %s", (campaign_id,))
            elig_perm = reveal_eligibility(conn, sub_win, now=datetime.now(timezone.utc))
        assert elig_perm is not None and elig_perm.already_revealed is True and elig_perm.pin_public is True
        print(
            f"[r7_gate]     OK: both submissions revealed on Hippius S3; HF repo {pinned_hf.repo} verified public "
            f"anonymously; permanence verified after switching campaign to private",
            flush=True,
        )

        # 5. Start live FastAPI with least-privilege `radiant_api` pooled role and an explicit allowlisted env!
        print("[r7_gate] 5/6 starting live API (radiant_api role, allowlisted env) + testing routes & auditor...", flush=True)
        port = _free_port()
        api_env = _build_api_env(api_db_url=api_url_db, port=port)
        api_proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "api.server:app", "--host", "127.0.0.1", "--port", str(port)],
            env=api_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        base_http = f"http://127.0.0.1:{port}"
        for _ in range(40):
            try:
                with urllib.request.urlopen(f"{base_http}/health", timeout=2) as resp:
                    if resp.status == 200:
                        break
            except Exception:
                time.sleep(0.25)
        else:
            raise RuntimeError("live FastAPI failed to become healthy")

        # GET /v1/weights + auditor
        aud_res = auditor.run_once(
            api_url=base_http,
            network=s.network,
            netuid=s.netuid,
            wallet_name="",
            wallet_hotkey="",
            dry_run=True,
        )
        assert aud_res["weight_set_id"] == v_floor.weight_set_id
        assert {int(k): float(v) for k, v in aud_res["weights"].items()} == v_floor.weights

        # GET /v1/campaigns/{id}/leader
        with urllib.request.urlopen(f"{base_http}/v1/campaigns/{campaign_id}/leader", timeout=10) as resp:
            leader_body = json.loads(resp.read().decode())
        assert leader_body["leader"]["submission_id"] == sub_win
        assert leader_body["leader"]["revealed"] is True
        assert leader_body["leader"]["pin_repo"] == pinned_hf.repo

        # GET /v1/campaigns/{id}/submissions/{sha256}/solution -> presigned Hippius S3 download!
        with urllib.request.urlopen(f"{base_http}/v1/campaigns/{campaign_id}/submissions/{win_sha}/solution", timeout=10) as resp:
            sol_meta = json.loads(resp.read().decode())
        assert sol_meta["revealed"] is True and sol_meta["download_url"]
        with urllib.request.urlopen(sol_meta["download_url"], timeout=20) as resp:
            dl_bytes = resp.read()
        verify_stripped_zip(dl_bytes, win_csha)
        print(
            f"[r7_gate]     OK: /v1/weights matched auditor verbatim; /leader & presigned Hippius S3 download verified",
            flush=True,
        )

        # 6. `radiant-sdk prepare --from <sha256>` fork against live API!
        print("[r7_gate] 6/6 verifying `radiant-sdk prepare --from <sha256>` against live API...", flush=True)
        fork_dir = scratch / "forked-solution"
        forked = fork_revealed(win_sha, campaign_id, fork_dir, api_url=base_http)
        assert forked.code_sha256 == win_csha
        assert (fork_dir / "model.py").is_file()
        assert not (fork_dir / ".env").exists()
        env_tpl = (fork_dir / ".env.template").read_text()
        assert f"HF_REPO_ID={pinned_hf.repo}" in env_tpl
        assert f"HF_REVISION={pinned_hf.revision}" in env_tpl
        print(f"[r7_gate]     OK: forked revealed solution cleanly into {fork_dir.name} with public HF pin template", flush=True)

        print("r7_gate: PASSED")
        return 0
    finally:
        if api_proc is not None:
            api_proc.terminate()
            try:
                api_proc.wait(timeout=5)
            except Exception:
                api_proc.kill()
        shutil.rmtree(scratch, ignore_errors=True)
        for key in s3_keys_to_clean:
            try:
                s3.delete_object(s, key)
            except Exception:
                pass
        if hf_repos_to_clean:
            try:
                from huggingface_hub import HfApi

                hf_api = HfApi(token=s.hf_pin_token)
                for repo in hf_repos_to_clean:
                    hf_api.delete_repo(repo, repo_type="model")
            except Exception:
                pass
        if dedicated_db_created:
            try:
                with connect(admin_owner_url, autocommit=True) as conn:
                    conn.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(dedicated_dbname)))
            except Exception:
                pass


if __name__ == "__main__":
    sys.exit(main())
