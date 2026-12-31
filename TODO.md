# Launch checklist

Every phase keeps this current. Anything deferred to launch goes here.

## Before mainnet launch

- [ ] **CRITICAL — Set `RADIANT_BURN_UID` and `RADIANT_BURN_HOTKEY` to the actual owner validator UID/hotkey:** `RADIANT_BURN_UID` currently defaults to `0` as a placeholder and `scripts/preflight.py` requires `RADIANT_BURN_HOTKEY` on `finney` so `weights.loop` verifies burn UID ownership. Once the mainnet subnet slot is registered and the owner validator's actual UID is known, set both `RADIANT_BURN_UID=<owner_uid>` and `RADIANT_BURN_HOTKEY=<owner_hotkey>` in `/etc/radiant/weights.env` (and verify on `/v1/weights` before starting live emissions).
- [ ] **Payment address, mainnet netuid & SDK release:** once the mainnet subnet slot is registered, set `RADIANT_NETWORK=finney`, `RADIANT_NETUID=<mainnet_netuid>`, and `RADIANT_FEE_RECIPIENT=<mainnet_owner_coldkey>` in the mainnet validator's `.env` and propagate them to all `/etc/radiant/*.env` service files (including `/etc/radiant/admin.env` before running `campaign.seed`, since `campaign/seed.py` overrides the manifest recipient with `RADIANT_FEE_RECIPIENT` from `admin.env`), restart the validator services, and verify `GET /v1/info` reports `finney` and `<mainnet_netuid>`. In parallel, add that exact address to `TRUSTED_FEE_RECIPIENTS["finney"]` in `radiant_sdk/submit.py` (empty today, so `submit` refuses to pay on finney), update `RADIANT_NETWORK=finney` / `RADIANT_NETUID=<mainnet_netuid>` defaults in `radiant_sdk/reference_miner/miner.env.template`, `radiant_sdk/cli.py`, `docs/miners.md`, and `docs/validators.md`, and release the SDK before the first mainnet campaign opens.
- [ ] **Create & pin the mainnet campaign manifest:** finalize `campaign/fixtures/mainnet-cxr-001.json` (draft authored & schema-validated at `sha256:9e7c5ea7...` with `weighted_quality_speed_cost_v2`, `min_crown_quality=0.25`, `decay_blocks=28800`, `pricing_version=modal-sandbox-v2`) and run read-only `scripts/campaign_draw_uac.py` (via `scripts/r8_3_exit_gate.sh`) against the production DataHive pool before seeding.
- [ ] Point `DATAHIVE_API_BASE` (and `DATAHIVE_API_KEY`) from DataHive's staging API to its production API.
- [x] Make the production API domain the SDK's default `RADIANT_API_URL` (`DEFAULT_API_URL = "https://api.joinradiant.app"` in `radiant_sdk`, mirrored in `miner.env.template`).
- [x] The fee recipient is the owner coldkey in `.env` (`RADIANT_FEE_RECIPIENT`); seeding refuses without it.
- [x] Set `RADIANT_API_SITE` in `/etc/radiant/caddy.env` to the API domain and expose ports 80/443 on the validator host (see `ops/README.md`). *(Live at `https://api.joinradiant.app` behind Caddy.)*
- [x] **Set up API and subnet dashboard on Vercel (`joinradiant.app`):** after the `joinradiant.app` domain is set up on Vercel, configure the validator API (direct DNS `A` record for `api.joinradiant.app` + Caddy `RADIANT_API_SITE=api.joinradiant.app`, or the optional `308` permanent redirect in `docs/validators.md`) and deploy the subnet dashboard (`radiant-frontend`) on Vercel with production env vars (`RADIANT_API_URL`, `RADIANT_PUBLIC_API_URL=https://api.joinradiant.app`, `NEXT_PUBLIC_SITE_URL`, `RADIANT_ARTIFACT_ALLOWED_HOSTS=s3.hippius.com`; keep `RADIANT_USE_MOCKS` unset and never attach direct Neon DB credentials). *(Live on Vercel at `https://www.joinradiant.app` serving `testnet-cxr-01` from `https://api.joinradiant.app`.)*
- [ ] **Switch Neon to `production` branch, verify PITR & run production R8.2 exit gate:** set `NEON_BRANCH=production` and clear or update any staging `NEON_OWNER_DIRECT_URL`/`NEON_OWNER_POOLED_URL` overrides (`scripts/bootstrap_systemd_env.py` prefers those URLs over `NEON_BRANCH`), regenerate or update all `/etc/radiant/*.env` files (preserving `--api-site`) with production direct & pooled URLs, verify `/etc/radiant/admin.env` and runtime env files target the `production` Neon branch, run `db.migrate` against `production`, **restart all affected validator services** (`sudo systemctl restart radiant-api radiant-watcher radiant-worker radiant-round-worker radiant-weights`) so live daemons switch off staging before testing, verify Neon PITR retention, and pass `scripts/r8_2_exit_gate.sh --api-url https://api.joinradiant.app` (with `--cvm-id` on the Hippius CVM; operator webhook alerting via `--test-alert` is optional).
- [ ] **Validator host swap-off & hotkey-only wallet hardening (testnet & mainnet):** disable swap (`sudo swapoff -a` and remove swap entries from `/etc/fstab`) alongside RAM-only `tmpfs` mounts on `/var/lib/radiant/scratch` and `/var/lib/radiant/round-scratch`, and verify `radiant-weights` holds ONLY `coldkeypub.txt` + `hotkey` (never the private coldkey; see `docs/validators.md`).
- [ ] **Merge & roll out transport TLS hardening (PR #19):** address review items and merge PR #19, migrate existing `/etc/radiant/*.env` files (`admin.env`, runtime daemons, `backup.env`) from `sslmode=require` to `sslmode=verify-full` (with `sslrootcert` as needed for libpq/Neon), and pin `DATAHIVE_ALLOWED_BLOB_HOSTS` in `/etc/radiant/round-worker.env` once DataHive's production presigned blob hostnames are confirmed.
- [x] **Refresh locked Modal GPU/CPU pricing:** verified and updated `LOCKED_GPU_USD_PER_S` / `LOCKED_CPU_USD_PER_S` in `sandbox/pricing.py`, `APPROX_USD_PER_S` in `radiant_sdk/validate.py`, and `scripts/r0/modal_sandbox.py` against `https://modal.com/pricing` (Dec 2026).
- [ ] **Upgrade to Modal Team plan (before testnet & mainnet campaign launch):** upgrade the Modal workspace to the **Modal Team plan** before launching the testnet and mainnet campaigns.
- [ ] **Modal medical-data privacy / compliance sign-off:** code now enforces **Modal Volumes v2 (`version=2`)** (HIPAA-scoped with guaranteed purge-on-delete), zero medical data in Images/Snapshots/User code, and bare metadata-stripped `uint16` arrays under random tokens. Before running real clinical DataHive studies on Modal, confirm with DataHive & legal whether Modal's **Enterprise plan + signed HIPAA BAA** (`security@modal.com`) and/or GDPR DPA is required for the de-identified study tier (and do the same check for Neon Postgres).
- [ ] **Vacate crown on leader disqualification (`C9`, blue-team review 2):** disqualifying an active leader currently burns its emissions without vacating its crown slot (`docs/security/blueteam-2026-12-15.md`); vacate the crown on disqualification or add `worker.admin vacate` so a disqualified leader cannot retain the free per-round re-evaluation slot.
- [ ] **Set up monitoring & log aggregation on Axiom (later):** ship validator `systemd` service logs (API, watcher, worker, round-worker, weights, usage-audit, backups, deploy) and configure dashboards/monitors on Axiom (including watcher scan failures, intake rejection spikes, round failures, and backup/audit health).
- [ ] Re-pin the Chainguard MinIO digest (`docker-compose.yml`, local dev only) as needed.

## Future phases (post-R8)

- [ ] **Compliance-backed static-IP Docker GPU sandbox backend (optional alternative to Modal):** if GPU selection or pricing ever requires moving beyond Modal (`radiant-subnet` org + Volumes v2), add a pluggable offline Docker GPU sandbox runner on a **first-party, compliance-backed / hardware-attested GPU host** (e.g. GCP/AWS Confidential GPU VM, SOC 2 / BAA-capable bare-metal GPU host, or attested Confidential GPU CVM) — **never** an untrusted P2P GPU marketplace (such as Lium) where third-party operators hold host root access over sensitive medical data.
- [ ] **Post-mainnet VLM / MedGemma 2 campaigns (SDK `2.0.0`):** see `radiant_sdk/docs/medgemma2-and-vlm-campaigns.md` for MedGemma 2 E4B benchmarks vs. TorchXRayVision, current SDK 1.0.0 / manifest blockers (2 GB weight cap, `torch==2.5.1`, T4 BF16, HAI-DEF gated reveal), adapter-only/LoRA reveal design, and the SDK 2.0.0 roadmap.

## DataHive checks (R8.1 & R8.2 testnet complete; R8.3 production pending)

- [x] Provision validator host and share its static IPv4 with DataHive for `x-api-key` and presigned-link allowlisting.
- [x] Run DataHive reachability, fetch-time, and 3×100/day rate-limit probes + automated UAT + `balanced-v2` Campaign Draw UAC + full 100-study stratified round on staging (`scripts/r8_1_exit_gate.sh` passed 10 Dec 2026 — see `docs/implementation/R8.1.md`).
- [x] Run `scripts/r8_2_exit_gate.sh` on the live `systemd` + Neon + Caddy validator host (preflight, live off-Neon backup + restore drill, auditor dry-run; optional webhook alert test) and complete testnet-706 campaign rollout (`scripts/r8_2_exit_gate.sh` passed 12 Dec 2026 on `https://api.joinradiant.app` — see `docs/implementation/R8.2.md`).
- [ ] Before mainnet launch, run the R8.3 production exit gate (`sudo -E ./scripts/r8_3_exit_gate.sh --api-url https://api.joinradiant.app --manifest /opt/radiant/campaign/fixtures/mainnet-cxr-001.json`; see `docs/implementation/R8.3.md`), which runs the read-only production DataHive verification suite (`python -m scripts.datahive_uat --read-only` for passing reachability/auth/listing/`/usage` checks with 0 studies served, plus paced `python -m scripts.campaign_draw_uac --manifest <mainnet-manifest> --simulate-rounds 3 --max-rpm 55`; fetch-time benchmarking is satisfied separately by the staging R8.1 `--serve 10` probe so zero production studies are consumed pre-launch, since `scripts.r0 datahive --serve 0` leaves `datahive_fetch_time` `PENDING` and exits non-zero), **reconcile the verified operator read-only UAT/UAC calls before enabling `radiant-usage-audit.timer`** via `python -m data.usage_audit --reconcile-operator-report <dir>/datahive-uat.json --reconcile-operator-report <dir>/campaign-draw-uac.json --hours 25` (confirming 0 findings so the 25-hour lookback neither raises false positives nor masks unrelated access), set `DATAHIVE_MAX_RPM=55` directly in `/etc/radiant/round-worker.env` for production's 60 req/min limit, and run `sudo systemctl restart radiant-round-worker` (gracefully drains any in-flight round on `SIGTERM`).

## R5 Live data fetch (Demo API + v1 stand-in)

- [x] `scripts/r5_exit_gate.sh` passed on 29 Nov against live Demo API + v1 OpenAPI stand-in + real Neon Postgres (`0006_round_data`) + real ephemeral Modal Volume (verified label-free `uint16` `.npy` inventory & read-back, immediate scratch wipe, Volume teardown, `/feedback`, and `/usage` breach alert on planted rogue download/foreign IP).
- [x] R6: install `radiant-usage-audit.service` / `radiant-usage-audit.timer` alongside `radiant-round-worker.service` in `ops/install_systemd.sh` and wire `round-worker.env` with `DATAHIVE_API_*`, `RADIANT_AUDIT_HMAC_SECRET`, `RADIANT_SHUFFLE_SECRET`, and `RADIANT_VALIDATOR_EGRESS_IP`.

## R4.5 Production VM (Hippius CVM), Neon DB & systemd E2E

- [x] Provision a Hippius AMD SEV-SNP Confidential VM via the Hippius Compute API (`https://api.hippius.com/api`) and verify hardware attestation (`GET /api/compute/vms/{id}/attestation/` — `hipc-1580-314e1fd3`, `verdict: "attested"`), keeping `ops/install_systemd.sh` and `ops/systemd/` portable to regular VMs and bare-metal.
- [x] Create Neon Postgres SQL roles (`radiant_api`, `radiant_watcher`, `radiant_worker`, `radiant_readonly`) via `db.migrate` (avoiding Neon API `neon_superuser`) and pass real-credential Neon integration checks (pooled-URL rejection in `db.migrate`, `-pooler.` runtime queries & `pg_advisory_xact_lock`, and negative least-privilege RBAC checks).
- [x] Bootstrap the validator stack on the Hippius CVM with `ops/install_systemd.sh`, `4G` `tmpfs` on `/var/lib/radiant/scratch`, `/etc/radiant/*.env`, and Caddy; verify `radiant-{api,watcher,worker}` and `caddy` under `systemd`.
- [x] Run the DenseNet base miner end-to-end on/against the Hippius CVM using explicit `MODAL_TOKEN_ID`/`MODAL_TOKEN_SECRET` (clean `HOME`, no `~/.modal.toml`): `radiant-sdk validate` -> `submit` (`8543847-8`) -> `radiant-watcher.service` -> `radiant-worker.service` -> `queued` with private pin in `radiant-bittensor`, `/logs` served, `.env` stripped on Hippius S3, and clean VM `tmpfs` scratch.

## Storage checks (moved from R0 to R3)

- [x] Run `python -m scripts.r0 storage` against Hippius (passed on 27 Nov: checksum, `If-None-Match`, privacy and `Content-Length` all enforced).
- [ ] Optional backup provider: run `python -m scripts.r0 storage --providers backblaze` if Backblaze credentials are provisioned.

## Hugging Face checks (moved from R0 to R4)

- [ ] Run `python -m scripts.r0 hf` with a private test repo, a fine-grained read token scoped to it, the pin org and its write token.
- [x] Record the pin org's private storage quota. *(Recorded under "Found in R4": `radiant-bittensor` has 100 GB on the free plan.)*

## Carried from R1

- [x] R3: put MinIO's S3 API behind Caddy on its own domain so miners can PUT to presigned URLs, and give the API a scoped MinIO user instead of the root credentials. *(Superseded by Hippius S3.)*
- [x] R3/R4: per-service Postgres roles (`radiant_api`, `radiant_watcher`, `radiant_worker` provisioned by `db.migrate` and wired in `docker-compose.yml`).

## Carried from R2

- [x] R3: `radiant-sdk submit` presign, PUT, fee payment and commitment, and `status` against the intake API.
- [x] R4: g7 builds in a killable child process.
- [x] R6: time evaluation from outside the round sandbox (the harness's own timings are for reports only).
- [x] R4: a qualification sandbox that never starts is `infra_failed`, requeued once after a back-off; stuck requests are replaced every 2 min.
- [x] R6: the same rule for round sandboxes, and a leader infra failure voids the round.
- [ ] Before launch: decide whether to swap the synthetic warmup set for licensed public X-rays.

## Found in the 27 Nov review of R0 to R2

- [x] Safetensors reference weights published under the RADiant org at `radiant-bittensor/densenet121-res224-all-safetensors@22f17963` and pinned in the reference miner.
- [x] R3: a public API domain behind Caddy for miners on other machines. *(Live at `https://api.joinradiant.app`.)*
- [x] R3: point the app's `RADIANT_S3_*` at whichever store the storage probe passes (Hippius or MinIO); the R0 probe uses `R0_HIPPIUS_S3_*`. *(Wired to Hippius S3.)*
- [x] R7: `radiant-sdk prepare --from <hash>` to fork a revealed solution (`scripts/r7_exit_gate.sh` passed on 29 Nov against Neon 6-role RBAC, Hippius S3, real `radiant-bittensor` HF private→public reveal, live API, and `scripts/auditor.py`).
- [x] R8.2: scheduled off-Neon `pg_dump` backups (`radiant-db-backup.timer`, `scripts/backup_db.py`), isolated restore drill, `ops/alerts.py` + `radiant-alert@.service` `OnFailure` webhook hooks, and `scripts/bootstrap_systemd_env.py` documented in `ops/README.md` & `docs/implementation/R8.2.md`. (Live testnet-706 backup & restore drill passed via `scripts/r8_2_exit_gate.sh` on 12 Dec 2026; Neon PITR retention + production-branch exit gate tracked in "Before mainnet launch".)
- [x] Production deployment runbook (`ops/README.md`, `ops/systemd/`, `ops/install_systemd.sh`) using Neon Postgres + Hippius S3 + portable `systemd` units (regular VM, bare-metal, or Confidential CPU VM); keep `docker-compose.yml` for local dev/CI.
- [x] R8.2: extended `ops/README.md` and `docs/validators.md` with `.env`/Neon setup, DataHive, weights/wallet, off-Neon backups, and alerting sections.
- [x] GitHub Actions CI (`.github/workflows/ci.yml`) running green on `main` (Postgres 17 + full pytest suite).

## Carried from R3

- [x] `scripts/r3_exit_gate.sh` passed on testnet on 27 Nov (payment 8537891-6).
- [x] Hippius storage probe passed on 27 Nov (checksum and If-None-Match enforced).
- [x] The app's `RADIANT_S3_*` in the local `.env` point at the Hippius bucket.

## Found in the 27 Nov review of R0 to R3

- [x] Presigned PUTs sign Content-Length (a miner could otherwise PUT far more than it declared, at our storage cost).
- [x] Presigns only for hotkeys registered on the netuid, capped per hotkey per hour.
- [x] The storage probe checks the bucket refuses anonymous reads (Hippius: 403) and oversize bodies (403).
- [x] `submit` re-checks the fee at the payment's block before committing; `--wait` follows intake.
- [x] **Before outside miners join testnet:** a public API domain behind Caddy (`RADIANT_API_SITE`, ports 80/443 on the VPS) and that URL as `RADIANT_API_URL` in the reference `miner.env.template`. *(Live at `https://api.joinradiant.app` and configured as the default in `radiant_sdk/reference_miner/miner.env.template`.)*
- [x] R4: orphan reaper (worker/reaper.py): never-committed uploads after 48 h, and permanently refused ones, never another miner's.
- [x] R4: the stored zip is stripped of `.env` after g5 and on any rejection; zips refused at intake are reaped.
- [x] R4: per-campaign disqualified hotkeys (g0, `campaign_disqualifications`).
- [x] R4 follow-up: the upload API refuses disqualified hotkeys (`campaign_disqualifications`), and `worker.admin` provides operator CLIs to disqualify/undisqualify and requeue.
- [x] R7.5: per-IP API rate limiting (`api/server.py`, `RADIANT_API_RATE_LIMIT_*`) and stock-Caddy edge hardening (`Caddyfile` body-size limit + security headers + `X-Real-IP`).
- [ ] R8: alerts on watcher scan failures and spikes in intake rejections.

## Found in R4

- [ ] Later milestone (decided 27 Nov to defer): g6 only flags a copy when code and weights both match; copied weights with changed code pass. Not foolproof whatever we do; revisit with weights-only or similarity matching.
- [ ] Run the HF private-download path against a private test repo with a fine-grained read token (the reference weights are public).
- [x] `radiant-bittensor` has 100 GB of private storage on the free plan (0 used on 27 Nov). Pins move to public storage on reveal, so only unrevealed pins count. Watch it if campaigns allow large weights (cap 2 GB each).
- [x] `MODAL_TOKEN_ID`/`MODAL_TOKEN_SECRET` set in `.env` (token "radiant", workspace tripathiarpan20).

## Found in the 27 Nov review of the C1–C5 / H1–H7 hardening commits

- [x] A zip whose code does not hash to its commitment is deleted on rejection (intake no longer inflates zips, so these reach g1 with `.env` still inside).
- [x] R6: compute round scores on the validator from the raw predictions. The harness's protocol token is readable by in-process miner code (`/proc/self/cmdline`, module globals), so a verdict or marker printed inside the sandbox is a hint, never evidence. g8 qualification is a smoke test and accepts this.
- [x] R8: clean up worker scratch for submissions left in terminal `infra_failed` (kept so `worker.admin requeue` can resume without the miner's HF token; it can hold the original zip and weights) after a retention window. *(Implemented in `worker/reaper.py:reap_infra_failed_archives` and wired in `worker/__main__.py` with `scratch_root=Path(s.worker_scratch)` and `retention_s=s.infra_failed_retention_s`.)*
- [x] docs/miners.md says extras install from wheels only (`--only-binary=:all:`), so sdist-only dependencies are refused.
