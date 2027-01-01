# Campaign Launch Guide

This runbook covers the end-to-end procedure for validating, seeding, and launching a RADiant evaluation campaign (testnet or mainnet) against DataHive API v1 (`1.0.0-draft.3`) using the `balanced-v2` stratified draw policy.

---

## 1. Prerequisites & Pre-Launch Checklist

Before opening any new campaign, verify these four layers in order:

1. **Manifest pinned & validated** (`campaign/fixtures/<campaign-id>.json`)
2. **DataHive API UAT & R0 probe green** from the validator's allowlisted static IPv4 (`scripts/datahive_uat.py`, `scripts/r0/datahive.py`)
3. **Campaign Draw UAC (`balanced-v2`) green** on the target manifest + live unserved pool (`scripts/campaign_draw_uac.py`)
4. **Host, DB, Caddy, and chain preflight green** (`scripts/preflight.py`, burn UID/hotkey, fee recipient, rate pacing)

---

## 2. Manifest Design & Pinning

Create or review the campaign manifest (see [`campaign/fixtures/testnet-cxr-002.json`](../campaign/fixtures/testnet-cxr-002.json) for the clinical screening profile; [`campaign/fixtures/testnet-cxr-001.json`](../campaign/fixtures/testnet-cxr-001.json) remains frozen for existing seeded databases):

- **`labels`**: Exact lowercase condition names matching DataHive's agreed taxonomy (e.g. `["tuberculosis", "silicosis", "pneumonia", "fibrosis"]`). Matching is exact after `.strip().lower()`.
- **`data_pool`**:
  - `source: "datahive"`, `api_version: "v1"`
  - `countries`: `[]` for any country, or ISO 3166-1 alpha-2 codes (e.g. `["ZA"]`).
  - `positive_certainty`: `["definite", "probable", "possible"]` on `testnet-cxr-002` (all active findings count as positive `1.0` for pre-screening, while `normal` / `no finding` and inactive findings count as `0.0`; schema default remains `["definite", "probable"]` for historical manifests).
- **`solution` & `harness`**: Campaigns pin `"base_class": "radiant_sdk.models.v1:ChestXRayClassifier"` (single-image HTTP `/inference` evaluation without `max_batch_size`, driven across 3 independently shuffled passes by a separate CPU Coordinator Sandbox — miner sandboxes never mount `/inputs`).
- **`hardware`**:
  - `allowed_gpus`: Subset of Modal GPU tiers (default `["L40S", "T4"]`), or `null` for a CPU-only campaign. Miners can always submit `"gpu": null` (CPU-only) on any campaign; setting `allowed_gpus: null` disallows GPUs completely.
  - `max_cpus` / `max_memory_mib`: Upper bounds per submission (defaults `8` physical cores / `32768` MiB).
- **`rounds`**:
  - `round_sample_size`: Studies per round (default `100`).
  - `min_positives_per_label` / `min_negatives_per_label`: Hard per-label eligibility floors (default `15` / `20`). Any label falling short after download/decode is skipped for that round; if all labels skip, the round voids and reports served images `unused`.
  - `round_size` / `round_max_size` / `round_max_wait_s`: Challenger batch trigger thresholds (default `10` / `15` / `129600`s = 36 h).
- **`scoring_rule` & `emission_rule`**: Pinned inside `manifest_hash` (`sha256` of canonical JSON); `title`, `submission_fee`, and `visibility` sit outside the hash so fees and visibility can be managed operationally.

---

## 3. DataHive API UAT & R0 Probe

Run these from the validator host whose static IPv4 is allowlisted by DataHive:

```bash
export DATAHIVE_API_BASE="https://<datahive-host>/api"
# Leave DATAHIVE_API_KEY unset on an interactive TTY to be prompted securely
uv run python -m scripts.datahive_uat --verbose --out /tmp/datahive-uat.md
```

- On **staging**: run the full UAT (serves 1 synthetic image, downloads + checks SHA-256 & 16-bit grayscale PNG, tests `/feedback`, then runs `POST /reset`).
- On **production**: pass `--read-only` so zero clinical images are consumed during reachability verification.
- Run the R0 timing & rate-limit probe on staging (`--serve 10 --reset-after`) to confirm projected 100-study fetch time fits within budget and `daily_limit` covers `MAX_ROUNDS_PER_24H * round_sample_size`:

```bash
uv run python -m scripts.r0 datahive \
  --base "$DATAHIVE_API_BASE" \
  --serve 10 \
  --round-size 100 \
  --rounds-per-day 1 \
  --reset-after
```

### Manual Visual X-Ray Quality Audit (`scripts/datahive_cxr_audit.py`)

To manually inspect sample X-rays from every campaign category (`normal`, each manifest condition, and `multi_label`) alongside pixel/contrast/resolution/ancillary-chunk diagnostics, run `scripts.datahive_cxr_audit`:

```bash
# 100% read-only preview of what will be sampled (0 images served, 0 quota used)
uv run --extra validator python -m scripts.datahive_cxr_audit \
  --manifest campaign/fixtures/testnet-cxr-002.json \
  --per-category 2 \
  --dry-run

# RAM-only localhost gallery on the owner validator VM (zero images written to disk;
# tunnel from your laptop with: ssh -L 8765:127.0.0.1:8765 <validator-vm>)
sudo bash -c '
  set -euo pipefail
  set -a; source /etc/radiant/round-worker.env; set +a
  cd /opt/radiant
  .venv/bin/python -m scripts.datahive_cxr_audit \
    --manifest campaign/fixtures/testnet-cxr-002.json \
    --per-category 2 \
    --i-know-this-is-production \
    --log-to-db \
    --serve 8765
'
```

*(Pass `--dates YYYY-MM-DD[,YYYY-MM-DD...]` — or `--date` — to restrict sampling to specific UTC ingestion date(s) reported by `GET /dates`. Pass `--html-out /tmp/cxr-audit.html` to write a single `0600` self-contained HTML file instead, and delete it after review. On staging, pass `--reset-after` to clear served state afterward; `--reset-after` is blocked on production hosts.)*

---

## 4. Campaign Pre-Launch Draw UAC (`balanced-v2`)

RADiant's default `balanced-v2` selector ([`data/draw.py`](../data/draw.py)) stratifies every round across three study subpopulations so miners cannot game co-occurrence correlations or over-predict prevalence:

| Subpopulation | Default Policy Parameter | Meaning (100-study round, `min_positives=15`) |
| --- | --- | --- |
| **(i) Normal / campaign-negative X-rays** | `normal_reserve_share` (`0.15` legacy; **`0.40`** on new campaigns) + `min_normal_studies` (`0` legacy; **`35`** on new campaigns) | Soft reserve of `~40` all-zero studies prioritizing explicitly finding-free `normal` scans, backed by a **hard floor of `35` all-zero studies** (when breached at draw time, the round voids cleanly before downloading any images, uploading any Modal Volume, or blacklisting unseen DataHive studies; if breached post-decode, Modal Volume upload and `seen_eval_images` are skipped and valid downloaded files are reported `unused`). |
| **(ii) Single-condition X-rays** | `single_label_share = 0.50` | Isolated single-label floor of `floor(0.50 * 15) = 7` studies per condition (`cardinality == 1`). |
| **(iii) Multi-condition co-occurring X-rays** | `multi_label_share = 0.20` | Bounded uniform co-occurrence slice of `floor(0.20 * 15) = 3` studies per condition (`cardinality >= 2`). |
| **(iv) Residual slot fill** | `fill_mode` (`"uniform"` legacy; **`"normal_first"`** on new campaigns) | When `"normal_first"`, negative quota shortfalls and residual slots draw explicitly normal healthy lungs before extra diseased scans, lifting healthy share to `~45–52%` on 100-study rounds (paired with `healthy_negative_weight = 0.55` — a `55/45` healthy/other-disease negative weighting split — `fbeta.target_prevalence = 0.05`, and geometric `metric_aggregation` / `label_aggregation` so 100-study rounds enforce high-specificity ranking and calibrated `5%`-prior `F₂ @ 0.20` triage on every label without increasing per-round data spend). |

Configure these directly inside `manifest.rounds.sampling` (`policy`, `normal_reserve_share`, `single_label_share`, `multi_label_share`, `fill_mode`, `min_normal_studies`); omitting `sampling` preserves legacy defaults and historical manifest hashes.

For the exact **DataHive-side unserved pool minimums, multi-round provisioning table, label/normal extraction rules, and anti-shortcut diversity requirements** for 100-study rounds, see [`docs/datahive-pool-requirements.md`](datahive-pool-requirements.md).

### Running the Draw UAC

`scripts/campaign_draw_uac.py` is **100% read-only** — it fetches `GET /files` (paginated at `page_size=1000`), never calls `/files/{filename}/url`, serves **0 images**, and uses **0 daily quota**:

```bash
export DATAHIVE_API_BASE="https://<datahive-host>/api"
# Prompts securely for DATAHIVE_API_KEY if unset on a TTY
uv run python -m scripts.campaign_draw_uac \
  --manifest campaign/fixtures/testnet-cxr-002.json \
  --simulate-rounds 3 \
  --out /tmp/testnet-cxr-002-draw-uac.md \
  --json-out /tmp/testnet-cxr-002-draw-uac.json
```

Useful flags:
- `--date YYYY-MM-DD`: Scope the check to a single UTC day's listing batch.
- `--save-listing-json /tmp/listing.json` / `--listing-json /tmp/listing.json`: Save a listing snapshot and rerun offline without hitting the API again.
- `--simulate-rounds N`: Number of consecutive **disjoint** rounds to simulate without replacement (default `3`, verifying a full day's headroom at 300 images/day).
- `--require-multi-label`: Upgrade multi-label scarcity in `C4`/`C6` from `WARN` to `FAIL` when co-occurring studies are a hard launch requirement for the campaign.

### Reading the 7 UAC Gates (`C1`–`C7`)

| Gate | What It Checks | Action on `FAIL` / `WARN` |
| --- | --- | --- |
| **C1** | Manifest validates via `normalise_pins()` and prints canonical `manifest_hash` + warnings. | Fix manifest schema or review warnings before seeding. |
| **C2** | Usable unserved studies (after country filter & `sha256` dedup) `>= round_sample_size`. | Wait for DataHive pool ingestion or widen `data_pool.countries`. |
| **C3** | Pool has `>= min_positives_per_label` and `>= min_negatives_per_label` for every manifest label. | Lower `min_positives_per_label` or confirm DataHive condition volume/naming. |
| **C4** | Pool has enough explicitly `normal`, all-zero (`>= min_normal_studies`), isolated single-condition, and multi-condition studies for `balanced-v2` targets. | `FAIL` if normals, hard normal floor, or isolated singles are short; `WARN` (or `FAIL` with `--require-multi-label`) if multi-label co-occurrences are scarce. |
| **C5** | Order-invariance & determinism: reversed listing yields bit-for-bit identical Round 1 selection and `listing_sha256`. | Must always be `PASS`; investigate any regression in `data/draw.py`. |
| **C6** | Round 1 `balanced-v2` draw hits 100% `eligible_labels` (0 `skipped_labels`), meets all hard quotas including `min_normal_studies`, and achieves normal / single / multi targets where pool supply allows. | Inspect Round 1 per-label table and adjust `round_sample_size` or quotas if tight. |
| **C7** | All `--simulate-rounds N` consecutive non-overlapping rounds achieve 0 `skipped_labels`. | Confirms the pool won't deplete a rare condition after round 1; coordinate daily replenishment with DataHive if short. |

Archive the generated Markdown & JSON reports as part of the campaign's launch sign-off record.

---

## 5. Infrastructure & Safety Preflight

Before seeding or opening a campaign on a live validator host, verify host and chain invariants:

```bash
uv run --extra validator python -m scripts.preflight \
  --cvm-id "$HIPPIUS_VM_ID" \
  --require-tmpfs-scratch \
  --check-db \
  --api-url https://<your-api-domain>
```

Confirm environment settings before starting `radiant-round-worker.service` and `radiant-weights.service`:

- **Production DataHive pacing:** Set `DATAHIVE_MAX_RPM=55` directly in `/etc/radiant/round-worker.env` when targeting production's `60 req/min` limit (`0` on staging's `600 req/min` limit). If `radiant-round-worker` is already running, run `sudo systemctl restart radiant-round-worker` (it exits immediately when idle and drains any in-flight round cleanly on `SIGTERM` before exiting, with `TimeoutStopSec=14400` covering a full 16-contender round — do **not** close campaigns just to restart it).
- **Egress IP audit:** Set `RADIANT_VALIDATOR_EGRESS_IP` to the allowlisted static IPv4 so `radiant-usage-audit.timer` reconciles DataHive `/usage` events accurately.
- **Mainnet (`finney`) safety pins:**
  - `RADIANT_BURN_UID` set to the actual owner validator UID (never placeholder `0`) and `RADIANT_BURN_HOTKEY` pinned in `/etc/radiant/weights.env`.
  - `RADIANT_FEE_RECIPIENT` set to the owner coldkey and mirrored in `TRUSTED_FEE_RECIPIENTS["finney"]` in `radiant_sdk/submit.py` before releasing the SDK.
  - Confirm Neon PITR + scheduled off-Neon `pg_dump` backups and a recent restore drill (see [`ops/README.md`](../ops/README.md)).

---

## 6. Seeding, Baseline Verification & Go-Live

1. **Seed the campaign** (using `/etc/radiant/admin.env` with `neondb_owner` on the direct Neon host):

   ```bash
   uv run --extra validator python -m campaign.seed \
     --manifest campaign/fixtures/testnet-cxr-002.json \
     --status open
   ```

   *(To seed privately for a dry-run before miners submit, omit `--status open`. If upgrading an existing deployment off legacy `testnet-cxr-001`, close the legacy campaign via `uv run --extra validator python -m campaign.set_status testnet-cxr-001 closed` so it stops accruing emissions.)*

2. **Verify API & manifest hash:**
   - Check `GET /v1/campaigns/<campaign-id>` matches the `manifest_hash` printed by `scripts/campaign_draw_uac.py`.
3. **Seed leader (optional):**
   - Submit a baseline miner from a fee-exempt hotkey (`RADIANT_FEE_EXEMPT_HOTKEYS`), verify it qualifies (`queued`), and confirm its baseline quality on a live round.
   - **Note for `testnet-cxr-002` (dual geometric aggregation):** The bundled `EmbeddingGemma-Biomed MAVL-lite` reference miner (`radiant_sdk/reference_miner/`) outputs calibrated scores across all 4 target labels (`tuberculosis`, `silicosis`, `pneumonia`, `fibrosis`) rather than `0.0` placeholders. Any custom seed leader intended to hold the crown must similarly output calibrated discriminative probabilities crossing `fbeta.threshold = 0.20` on all 4 labels.
4. **Post-first-round audit:**
   - Confirm `POST /feedback` succeeded (`round_data_draws.feedback_sent_at IS NOT NULL`) and the ephemeral Modal Volume v2 was deleted (`volume_state = 'deleted'`).
   - Run `uv run --extra validator python -m data.usage_audit --hours 24` and verify exit code `0` (0 breach findings).
   - Run `uv run python -m scripts.auditor --api-url https://<your-api-domain> --network <test|finney> --netuid <id> --once --dry-run` to confirm bit-for-bit score and weight recomputation from public evidence.

---

## 7. Operational Lifecycle Controls

- **Open / close submissions / close a campaign:** `uv run --extra validator python -m campaign.set_status <campaign-id> <open|submissions_closed|closed>` (or directly in SQL editor: `UPDATE campaigns SET status = 'submissions_closed' WHERE id = '<campaign-id>';`). Before first using `submissions_closed`, ensure the API, watcher, gate worker, round worker, weights loop, and independent auditors are upgraded past migration `0006` so older gate workers cannot reject draining submissions or older weight producers omit active emissions.
- **Adjust submission fee (effective at a future block):** `uv run --extra validator python -m campaign.set_fee <campaign-id> --amount-tao <tao> --effective-from-block <block>`
- **Disqualify or requeue a submission:** See `python -m worker.admin --help`.
