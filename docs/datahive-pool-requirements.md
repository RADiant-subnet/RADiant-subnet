# DataHive Pool Requirements & Minimum Distribution (100-Study Rounds)

This specification defines the **DataHive-side unserved study pool distribution** required to run RADiant evaluation rounds cleanly under the `balanced-v2` high-normal sampling policy (pinned in [`campaign/fixtures/testnet-cxr-002.json`](../campaign/fixtures/testnet-cxr-002.json)).

It is intended for both **DataHive data-supply operators** (provisioning daily/campaign study pools) and **RADiant campaign operators** (validating pools pre-launch with [`scripts/campaign_draw_uac.py`](../scripts/campaign_draw_uac.py)).

---

## 1. Pinned Reference Manifest Parameters (`testnet-cxr-002`)

A standard 4-label chest X-ray round (`tuberculosis`, `silicosis`, `pneumonia`, `fibrosis`) pins the following draw and scoring constraints:

| Parameter | Value | Role |
| --- | :---: | --- |
| `rounds.round_sample_size` | `100` | Studies drawn and billed per round |
| `rounds.min_positives_per_label` | `15` | Hard minimum active positives (`definite` / `probable`) per label |
| `rounds.min_negatives_per_label` | `50` | Hard minimum negatives (`y[label] == 0`) per label |
| `rounds.sampling.policy` | `"balanced-v2"` | Stratified multi-subpopulation selector ([`data/draw.py`](../data/draw.py)) |
| `rounds.sampling.min_normal_studies` | **`35`** | **Hard floor** of campaign-negative (all-zero) studies; rounds below `35` void cleanly |
| `rounds.sampling.normal_reserve_share` | **`0.40`** | Soft reserve target (`40` studies), prioritizing explicitly finding-free `normal` scans |
| `rounds.sampling.single_label_share` | `0.50` | Isolated single-condition floor (`floor(0.50 × 15) = 7` per label) |
| `rounds.sampling.multi_label_share` | `0.20` | Bounded co-occurrence slice (`floor(0.20 × 15) = 3` per label) |
| `rounds.sampling.fill_mode` | `"normal_first"` | Fills negative shortfalls and residual slots with explicitly `normal` scans before diseased scans |
| `scoring_rule.healthy_negative_weight` | `0.55` | Weights campaign-negative (healthy) scans at `55%` and other-disease negatives at `45%` (`1.5× max_fpr`) in both `pAUROC(0.30)` and `F₂` |
| `scoring_rule.fbeta.target_prevalence` | `0.05` | Evaluates `F₂ @ 0.20` at true `5%` clinic prevalence without inflating `round_sample_size` above `100` |
| `scoring_rule.metric_aggregation` / `label_aggregation` | `"geometric"` / `"geometric"` | Requires every eligible label to beat chance on **both** `pAUROC(0.30)` and `F₂(0.05) @ 0.20` (`Q = 0.0` if any label or metric factor is `0.0`) |

> **Why `100` studies works at `5%` clinical screening fidelity:** Shrinking positives to `5/100` breaks statistical reliability (`±16%` recall SE), while growing rounds to `300` studies triples data spend. Instead, RADiant draws `100` studies (`~50` healthy + `15` positives per label), enforces a hard `>= 35` normal floor, and applies importance weighting (`healthy_negative_weight = 0.55`, `target_prevalence = 0.05`) in [`round/quality.py`](../round/quality.py).

---

## 2. What One Drawn 100-Study Round Actually Consumes

On a healthy DataHive pool, `select_round_studies` draws **100 unique studies** with roughly the following composition:

| Study Bucket in Drawn Round | Expected Count (of 100) | Share of Round | Purpose |
| --- | :---: | :---: | --- |
| **(i) Explicitly `normal` / all-zero campaign-negative** | **`48 – 52`** *(pool-dependent)* | `~50%` | Anchors screening specificity (`55%` of negative weight in `pAUROC(0.30)` & `F₂` and the `>= 35` hard floor apply to the **all-zero campaign-negative** group, which can include non-campaign-pathology fallback scans if explicitly `normal` scans run short; UAC `C4` enforces `>= 40` explicitly `normal` scans before launch) |
| **(ii) Single-condition (`cardinality == 1`)** | **`32 – 38`** | `~35%` | Enforces isolated disease detection & cross-pathology specificity (`>= 7` isolated studies per condition) |
| **(iii) Multi-condition (`cardinality >= 2`)** | **`10 – 16`** | `~15%` | Prevents single-label-only shortcuts & reflects clinical co-occurrence (`>= 3` multi-label studies per condition when available) |

For each individual pathology (e.g. `tuberculosis`) inside that drawn 100-study round:
- **Positives:** `15 – 17` studies (`~15–17%` empirical rate; reweighted to `5%` target prevalence in `F₂`)
- **Campaign-negative (all-zero) negatives:** `48 – 52` studies (`55%` of negative weight when both negative strata are present)
- **Other-disease negatives:** `32 – 36` studies (`45%` of negative weight — `1.5× max_fpr = 0.30` so abnormal-only, single-head cardinality/severity, and weak-differential shortcuts cannot clear `min_crown_quality = 0.40` when other-disease negatives exist. *Note:* runtime quotas alone do not guarantee other-disease negatives — e.g., `85` normals + `15` all-4-positive studies satisfies runtime quotas and falls back to unweighted scoring; pre-launch UAC gate `C4` rejects such pools by requiring `>= 7` isolated single-condition scans per label.)

---

## 3. DataHive Unserved Pool Minimums & Recommended Provisioning

Because `fill_mode = "normal_first"` fills **all** leftover slots with healthy lungs (consuming **`~50` normals per round**, not just `35` or `40`), multi-round provisioning **must budget ~50–55 normals per round** plus attrition headroom.

### A. Single-Round Thresholds (Minimum vs. UAC-Green)

| Bucket | Hard Minimum to Settle 1 Round *(no voids, 0 skipped labels)* | Recommended 1-Round Pool *(passes all UAC gates `C1`–`C6` + ~5% decode buffer)* |
| --- | :---: | :---: |
| **Total unique unserved studies** | **`100`** | **`>= 135`** |
| **Explicitly `normal` (finding-free)** | **`>= 35`** *(hard floor; `40` if zero co-occurrence)* | **`>= 55`** *(UAC `C4` requires `>= 40`; `55` absorbs decode attrition and full `normal_first` fill)* |
| **Positives per label** *(each of the 4 labels)* | **`>= 15`** | **`>= 18`** |
| ↳ Isolated single-condition (`cardinality == 1`) per label | `0` *(strictly)*, `>= 7` *(recommended)* | **`>= 10` per label** *(UAC `C4` fails below `7`)* |
| ↳ Multi-condition (`cardinality >= 2`) per label | `0` *(allowed; UAC `C4` emits `WARN`)* | **`>= 4` per label** *(~8–12 paired studies across combos; avoids `C4` `WARN`)* |

> **Zero co-occurrence edge case:** If a pool has **0** multi-label studies, `4 × 15 = 60` single-label diseased studies plus `40` explicitly `normal` studies still fills `100` studies cleanly and passes all hard floors (`40 >= 35` normals, `15/label` positives, `85/label >= 50` negatives). Only UAC `C4` emits a non-blocking `WARN` for scarce multi-label co-occurrences (unless `--require-multi-label` is set).

### B. Multi-Round Provisioning Table (Without Replacement)

Every served study is permanently excluded from future rounds (`seen_eval_images` + DataHive served state). Use these unserved pool targets when provisioning consecutive rounds:

| Horizon | Studies Consumed | Recommended Explicitly `normal` | Recommended Positives per Label | ↳ Isolated Singles per Label | ↳ Multi-Label Studies (Total Paired/Combo) | Recommended Total Unserved Pool |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1 round** | `100` | **`>= 55`** | **`>= 18`** | `>= 10` | `>= 8` (`>= 4`/label) | **`~135 – 150`** |
| **3 rounds (1 day / UAC `C7` default)** | `300` | **`>= 165`** | **`>= 52`** | `>= 30` | `>= 24` (`>= 12`/label) | **`~360 – 400`** |
| **10 rounds (typical campaign)** | `1,000` | **`>= 550`** | **`>= 170`** | `>= 100` | `>= 80` (`>= 40`/label) | **`~1,150 – 1,250`** |

> **Critical trap on multi-round normal depletion:** Do **not** provision only `35 × N` normals for `N` rounds! Because Round 1 and Round 2 under `fill_mode = "normal_first"` each draw **`~50` normals** when available, a pool with `120` normals runs Round 1 (`50` drawn → `70` left), Round 2 (`52` drawn → `18` left), and **voids Round 3** (`18 < 35` hard floor). Always budget **`>= 55` normals per planned round**.

---

## 4. Label & Metadata Semantics (Exact Extraction Rules)

RADiant extracts ground-truth labels deterministically in [`data/adapter.py`](../data/adapter.py) and classifies `explicitly_normal` in [`data/draw.py`](../data/draw.py):

1. **Positive conditions (`y[label] = 1`):**
   - `condition` (case-insensitive, stripped) matches one of the campaign's `manifest.labels` verbatim (`tuberculosis`, `silicosis`, `pneumonia`, `fibrosis`).
   - `certainty` is in `data_pool.positive_certainty` (`["definite", "probable", "possible"]` on `testnet-cxr-002`, so all active findings count as `1`; legacy manifests default to `["definite", "probable"]` where `"possible"` maps to `0`).
   - `status` is **not** in `{"previous", "resolved"}`. Inactive/historical findings map to `0`.
2. **Explicitly `normal` vs. non-campaign all-zero studies:**
   - A study counts as **`explicitly_normal`** if and only if its `findings` contain at least one active entry with `condition` in `{"normal", "no finding", "no findings"}` **and zero active pathology findings of any certainty (including `"possible"`)**.
   - A study with only non-campaign findings (e.g. `cardiomegaly`) or `"possible tuberculosis"` has all 4 campaign labels equal to `0` (`label_cardinality == 0`), so it counts as a **fallback** campaign-negative study if explicitly `normal` scans run dry, **but does NOT satisfy UAC gate `C4`'s `explicitly_normal >= 40` check**.
   - **DataHive requirement:** Supply genuinely finding-free **`normal`** studies for the healthy bucket — do not backfill the normal quota with unlabelled or non-campaign-pathology studies.
3. **Country filter:** If `data_pool.countries` is non-empty (ISO 3166-1 alpha-2 codes), all counts above apply **after** country filtering.

---

## 5. Image Integrity, Deduplication & Anti-Shortcut Requirements

To prevent silent post-download quota breaches and miner shortcut exploits:

1. **Unique pixel payloads (`sha256`):**
   - Duplicate `sha256` entries in `/files` are deduplicated before drawing, and any duplicate downloaded PNG bytes (even under a new filename) are rejected as `invalid` in [`data/round_volume.py`](../data/round_volume.py).
2. **Valid PNG decodability & polarity:**
   - Every study must decode cleanly to a non-empty 2-D `uint16` grayscale array (`MONOCHROME2`: bones bright, air dark; upright PA/AP view; below Pillow decompression-bomb limits).
   - Post-decode rejections trigger **post-decode eligibility recomputation** (`data/round_volume.py`): if a draw starts with `36` normals and `2` PNGs fail to decode (`34 < 35`), the **entire round voids**. Provisioning `>= 50–55` normals/round adds headroom that reduces this risk, though a valid draw with zero co-occurrence (at most `40` normals) can still breach the `35` floor if `>= 6` drawn normals fail decoding.
3. **Site, scanner & resolution parity across classes (anti-shortcut invariant):**
   - **Never source `normal` scans from one hospital/scanner/country and pathology scans from another.** Autonomous AI miners will learn image resolution, border cropping, aspect ratio, or bit-depth shortcuts and achieve near-perfect `pAUROC` without learning lung pathology.
   - `normal`, single-condition, and multi-condition studies should overlap across the same clinical sites, scanner models, resolutions, and countries.

---

## 6. Failure Behavior When Pool Floors Are Breached

| Pool Condition | Draw / Validator Outcome | DataHive Billing / Feedback |
| --- | --- | --- |
| **Pre-download void:** draw-time pool has `< min_normal_studies` (`< 35`) all-zero studies OR all 4 labels fail `< 15` positives / `< 50` negatives | `eligible_labels = []` at draw time → fast-path **`void` (`void_no_eligible_labels`)**; **0** DataHive image downloads, **0** Modal Volume uploads, **0** `seen_eval_images` inserts; challengers re-queued without penalty | **Zero** images served and **zero** `POST /feedback` calls (`feedback_status = NULL`); entire unseen pool stays preserved |
| **Post-decode void:** draw initially passed quotas, but PNG decode/checksum rejections dropped valid all-zero studies `< 35` or left all 4 labels below `< 15` pos / `< 50` neg (with `>= 1` valid image decoded) | `eligible_labels = []` post-decode → Modal Volume upload and `seen_eval_images` are skipped; round settles as **`void` (`void_no_eligible_labels`)**; challengers re-queued without penalty | Valid downloaded images reported `status = "unused"` via `POST /feedback` (corrupt/duplicate files reported `status = "invalid"`) |
| **All** downloaded images in the draw are corrupt/duplicate (`0` valid items) | `prepare_and_upload_round_volume` raises `RuntimeError` before `runner.py` reaches `void_no_eligible_labels`; the draw is marked `volume_state = 'failed'` and the worker logs the exception (reaper/recovery re-queues the round) | `feedback_status = 'unused'` and `feedback_invalid_json` are persisted on `round_data_draws` for delivery/retry |
| One label has `< 15` valid positives (e.g. only `10` silicosis scans), others meet quotas + `>= 35` normals | That label is placed in `skipped_labels` and excluded from round `Q`; remaining `3` labels still score and settle | Served images reported `status = "used"` |

---

## 7. Pre-Launch Verification Command (100% Read-Only)

Before opening a campaign or confirming a daily DataHive replenishment batch, run the read-only UAC tool (`0` images served, `0` quota spent):

```bash
export DATAHIVE_API_BASE="https://<datahive-host>/api"
uv run python -m scripts.campaign_draw_uac \
  --manifest campaign/fixtures/testnet-cxr-002.json \
  --simulate-rounds 3 \
  --out /tmp/draw-uac-report.md \
  --json-out /tmp/draw-uac-report.json
```

A pool is ready when **all 7 gates (`C1`–`C7`) pass** (`READY FOR LAUNCH`), specifically:
- **`C2`:** Usable unique studies `>= 100`
- **`C3`:** Every label has `>= 15` positives and `>= 50` negatives
- **`C4`:** Explicitly `normal >= 40`, all-zero `>= 35`, isolated singles `>= 7`/label (and multi-label `>= 3`/label without `WARN`)
- **`C6`:** Round 1 draws `100` studies with `0` skipped labels and `>= 35` all-zero scans
- **`C7`:** All `3` consecutive disjoint rounds complete with `0` skipped labels
