# RADiant Incentive Mechanism & Scoring Specification

This document specifies how RADiant evaluates submissions inside each round, computes composite round scores, awards crowns, and distributes Bittensor emissions.

Every scoring parameter is **manifest-pinned** and hashed into each campaign's immutable `manifest_hash`. Always fetch the active campaign's `scoring_rule` and `rounds` configuration from `GET /v1/campaigns/<campaign_id>` (and the live pricing table from `GET /v1/pricing`) rather than assuming hardcoded constants.

---

## 1. Main Composite Scoring Function (`weighted_quality_speed_cost_v2`)

Under RADiant's default **`weighted_quality_speed_cost_v2`** scoring rule ([`round/score.py`](../round/score.py)), every surviving entry in a round receives a composite `final_score` combining diagnostic quality (`Q`), relative inference speed (`S`), and relative compute cost (`C`), with **speed and cost credit quality-gated by `Q`**:

```text
Final Score = Q * (0.70 + 0.15 * S + 0.15 * C)
            = 0.70 * Q + Q * (0.15 * S + 0.15 * C)
```

In general form, for manifest-pinned weights `w_q + w_s + w_c = 1` (default `w_q = 0.70`, `w_s = 0.15`, `w_c = 0.15`):

```text
final_i = w_q * Q_i + Q_i * (w_s * S_i + w_c * C_i)
        = Q_i * (w_q + w_s * S_i + w_c * C_i)
```

where `Q_i`, `S_i`, and `C_i` are each clamped to `[0, 1]` and rounded to 6 decimal places.

### Key properties of the `v2` formula

| Scenario | Resulting `Final Score` | Intuition |
| :--- | :--- | :--- |
| **Fastest & cheapest qualified model (`S = 1.0, C = 1.0`)** | `1.00 * Q` | Retains **100% of diagnostic quality `Q`** (`Final == Q`). |
| **Slower or pricier model (`S < 1.0` or `C < 1.0`)** | Between `0.70 * Q` and `1.00 * Q` | Discounted smoothly within a 30% efficiency band relative to the fastest/cheapest qualified contender. |
| **Zero-skill / constant / random predictor (`Q = 0.0`)** | `0.000000` | Earns **zero** speed or cost credit regardless of how fast or cheap it runs. |
| **Crashed / timed-out / invalid output / drifted (`status IN ("failed", "score_drift")`)** | `0.000000` (`Q = S = C = 0`) | Never enters the speed/cost anchor pool and never distorts surviving contenders. |

### Why quality-gated `v2` replaced additive `v1`

Historical `weighted_quality_speed_cost_v1` rounds used an additive formula (`0.70 * Q + 0.15 * S + 0.15 * C`) and remain supported for bit-for-bit R8 auditor replay. As documented in [Review 2 blue-team triage](security/blueteam-2026-12-15.md), additive `v1` had two structural exploits:

1. **Free `0.30` score for zero-AI models:** A CPU-only constant predictor (`Q = 0`) running in `~3s` for `~$0.0001` achieved `S = 1.0, C = 1.0 -> final = 0.30`, letting zero-intelligence submissions claim vacant crowns or weak early crowns and farm live emissions.
2. **The `min_t` / `min_c` spoiler effect:** Anchoring `min_t` and `min_c` on any survivor allowed a single `0.01 TAO` `Q = 0` CPU dummy to crush real GPU models' `S + C` credit down to `~0.01`, dethroning real T4 GPU leaders up to `Q ~ 0.40–0.42`.

Multiplying speed and cost credit by `Q`, pairing it with a manifest-pinned **`min_crown_quality`** floor, and restricting `min_t` / `min_c` anchors to survivors meeting `min_crown_quality` closes both vectors completely while preserving the full 30% efficiency competition among genuinely clinical models.

### Campaign scoring profile comparison

| Parameter | `testnet-cxr-002` (new clinical profile) | `testnet-cxr-001` (frozen `v2` profile) | Legacy `v1` (audit replay only) |
| :--- | :--- | :--- | :--- |
| `scoring_rule.name` | `weighted_quality_speed_cost_v2` | `weighted_quality_speed_cost_v2` | `weighted_quality_speed_cost_v1` |
| Composite formula | **`Q * (0.90 + 0.05*S + 0.05*C)`** | `Q * (0.70 + 0.15*S + 0.15*C)` | `0.70*Q + 0.15*S + 0.15*C` |
| `min_crown_quality` | **`0.40`** | `0.25` | `0.00` (none) |
| `anchor_quality_margin` | **`0.003`** (`Q >= max(0.40, ref_Q - 0.003)`) | Omitted (`Q >= min_crown_quality`) | N/A |
| `overtake_epsilon` | **`0.03`** (`+3%` relative) | `0.01` (`+1%`) | `0.01` (`+1%`) |
| `min_overtake_pauroc_gain` | **`0.05`** (`ΔpAUROC >= min(0.05, 0.70 × (1 - leader.pAUROC))`; `0.025` on campaigns seeded from the previous fixture) | Omitted (`0.0`) | Omitted (`0.0`) |
| `min_overtake_error_reduction` | **`0.70`** (caps Path-1 `ΔpAUROC` at 70% remaining `1 - pAUROC` error so leaders above `0.95` stay overtakable) | Omitted (`None`) | N/A |
| `clinical_overtake_quality_only` | **`true`** (Path 1 clears on `challenger.Q > leader.Q` without `overtake_epsilon` speed/cost handicap) | Omitted (`false`) | N/A |
| `require_non_regressing_quality` | **`true`** (Path 1 requires `Q >= leader.Q`) | Omitted (`false`) | N/A |
| `efficiency_overtake` (Path 2) | **`>= 2.0×` faster OR `>= 2.0×` cheaper**, `ΔQ >= -0.003`, `ΔpAUROC >= -0.003`, per-label `ΔpAUROC_l >= -0.005`, `Δq_l >= -0.015` | Omitted | N/A |
| Quality blend (`auroc_fbeta`) | **`60/40` geometric: `q_pAUROC(0.30)^0.60 × q_F2@0.20^0.40`** | `80/20` arithmetic: `0.80*q_AUROC + 0.20*q_F2@0.50` | `80/20` arithmetic: `0.80*q_AUROC + 0.20*q_F2@0.50` |
| `metric_aggregation` | **`geometric`** | `arithmetic` | `arithmetic` |
| `auroc.max_fpr` | **`0.30`** (`Spec >= 70%`) | `1.00` (full ROC) | `1.00` (full ROC) |
| `fbeta.target_prevalence` | **`0.05`** (`5%` clinic prior) | Empirical round prevalence | Empirical round prevalence |
| `healthy_negative_weight` | **`0.55`** (`55%` healthy / `45%` other-disease) | Unweighted | Unweighted |
| Lower curve shape (`lower_curvature`) | **`2.0`** (parabolic S-curve) | `1.0` (linear below knee) | `1.0` (linear below knee) |
| `label_aggregation` | **`geometric`** | `arithmetic` | `arithmetic` |
| `efficiency_scaling` | **`log_ratio`** (`1 / (1 + ln(x / min_x))`) | `linear` (`min_x / x`) | `linear` (`min_x / x`) |
| Round normal floor (`min_normal_studies`) | **`35`** (`normal_reserve_share = 0.40`, `normal_first`) | `0` (`normal_reserve_share = 0.15`, `uniform`) | `0` |

---

## 2. Speed (`S`) and Cost (`C`) Factors

### 2.1 External whole-wall-clock timing (`sandbox_wall_s`)

Speed and cost are computed strictly from **`sandbox_wall_s`**, measured externally by the **clean CPU Coordinator Sandbox** ([`radiant_sdk/coordinator.py`](../radiant_sdk/coordinator.py), [`sandbox/modal_runner.py`](../sandbox/modal_runner.py); see [Round Execution & Sandbox Isolation Architecture](round-execution-architecture.md)) — never from self-reported timestamps or stdout markers inside the miner's container.

```text
Container boot / GPU queue  |  Bridge NVML probe  |  POST /load -> GET /health 200  +  3 Fresh-Sandbox /inference Passes
      (NOT timed)           |     (NOT timed)     |   <--- host_load_s = median(pass_1..3) --->   <--- host_eval_s = max(pass_1..3 eval_s) --->
                                                  |   <==================== sandbox_wall_s = host_load_s + host_eval_s ====================>
                                                                           (USED FOR S_i AND cost_usd; 100% Coordinator-measured)
```

- **What IS included in `sandbox_wall_s` (the whole miner compute wall clock):**
  1. Spawning the netns-isolated miner Python worker subprocess (`--_serve-worker`) on `POST /load`.
  2. **Cold-start imports** (`import torch`, `import timm`, `import onnxruntime`, `import monai`, etc.).
  3. **Model & checkpoint loading** (`load_model` and `load_model_checkpoint`, reading `.safetensors` weights from `/weights` and transferring them to GPU/CPU).
  4. **All per-image preprocessing** (16-bit `uint16` normalization, resizing, augmentation/TTA) and **single-image `/inference` execution** (`predict(image)` across every study in the round, default `100` studies). Each of the three independently shuffled passes runs inside its own **fresh Miner Sandbox** (zero shared RAM between passes); the Coordinator measures each pass's external wall time from image #1 to image #N and combines **`host_eval_s = max(pass_1_eval_s, pass_2_eval_s, pass_3_eval_s)`** with external **`host_load_s = median(pass_1..3 load_s)`** so miner containers have zero ability to forge timing or discount Pass 1 via caching.
  5. **`map_to_labels` postprocessing** and `AF_UNIX` socketpair IPC serialization for every study (including HTTP `422` invalid outputs).
- **Why load time is included in scoring:** The Coordinator measures `host_load_s = median(pass_1..3 load_s)` (from `POST /load` to `GET /health` `200`, enforcing `limits.model_load_timeout_s = 60`) and immediately begins streaming image #1 upon `200 OK` (zero idle gap). Scoring **`S_i` and `cost_usd` from `sandbox_wall_s = host_load_s + host_eval_s`** prevents miners from gaming speed by deferring weight loads into background threads or shipping bloated multi-second cold-start dependencies.
- **What is EXCLUDED from `sandbox_wall_s`:**
  - Modal image build time (runs once at gate `g7`).
  - Modal container provisioning and GPU queue wait before the bridge binds `:8000` and emits `STARTED_MARKER`.
  - Bridge-side GPU metadata probing (`nvidia-smi`), which executes in the pure-stdlib root bridge *before* `STARTED_MARKER` without importing `torch` or `numpy`.
- **Torchless fast-start advantage:** The validator bridge never pre-imports `torch` or `numpy` before your `model.py` on either GPU or CPU sandboxes. Lean stacks (`safetensors.numpy` + `onnxruntime` / `onnxruntime-gpu` / `openvino` / `tensorrt` / `numpy`) skip PyTorch's multi-second import overhead and directly improve both `S_i` and `C_i`.

### 2.2 Locked compute pricing & live API (`GET /v1/pricing`)

Every scored entry's deterministic USD cost is computed from the **host-requested hardware** declared in `radiant_solution.json` (`gpu`, `cpus`, `memory_mib`) multiplied by external `sandbox_wall_s` ([`sandbox/pricing.py`](../sandbox/pricing.py)):

```text
cost_usd = sandbox_wall_s * (
    gpu_usd_per_s[gpu]
    + cpus * cpu_usd_per_core_s
    + (memory_mib / 1024) * memory_usd_per_gib_s
)
```

- **Versioned & publicly auditable via API:** Rates are locked in append-only schedules pinned in `scoring_rule.pricing_version` (currently **`modal-sandbox-v2`**, verified against `modal billing rates --json`) and disclosed live at:
  ```bash
  curl -s "https://api.joinradiant.app/v1/pricing"
  ```
  Miners and independent R8 auditors fetch this endpoint to inspect the exact active and historical schedules; billing strictly on host-requested hardware prevents untrusted sandbox code from spoofing a cheaper tier.
- **3x Modal Sandbox multiplier on CPU and RAM:** Modal Sandboxes bill **3x** regular Modal Function rates on physical CPU cores and RAM reservation/limit:
  - **CPU (`cpu_usd_per_core_s`):** `$0.00003942 / core-s` (`$0.1419 / core-hr` per physical core; 1 physical core = 2 vCPUs)
  - **RAM (`memory_usd_per_gib_s`):** `$0.00000667 / GiB-s` (`$0.0240 / GiB-hr`)
- **Locked GPU rates (`modal-sandbox-v2`):**

| GPU Tier (`radiant_solution.json`) | USD / second | USD / hour | Notes |
| :--- | :---: | :---: | :--- |
| `null` (CPU-only) | `$0.000000` | `$0.00` | Always allowed on every campaign; zero GPU queue wait |
| `T4` | `$0.000150` | `$0.54` | Sweet spot for compact FP16 CXR backbones |
| `L4` | `$0.000206` | `$0.74` | — |
| `A10G` | `$0.000275` | `$0.99` | — |
| `L40S` | `$0.000553` | `$1.99` | Higher throughput, ~3.7x T4 GPU rate |
| `A100-40GB` | `$0.000608` | `$2.19` | — |
| `A100-80GB` | `$0.000747` | `$2.69` | — |
| `H100` | `$0.001192` | `$4.29` | — |
| `H200` | `$0.001386` | `$4.99` | — |
| `B200` | `$0.002081` | `$7.49` | — |

> **Hardware right-sizing tip:** Because of the 3x Sandbox multiplier, `4` physical CPU cores (`$0.0001577/s`) cost slightly *more* per second than a `T4` GPU (`$0.0001500/s`), and `32 GiB` of idle RAM adds `$0.0002134/s` (more than an `L4` GPU). Right-sizing `cpus` (e.g., `1–4`) and `memory_mib` (e.g., `1024–4096`) directly boosts `C_i` without sacrificing accuracy.

### 2.3 Relative normalization & quality-qualified anchor pool

Within each settled round, `S_i` and `C_i` are normalized relative to the fastest and cheapest contender in the round's **anchor pool** `A` ([`round/score.py`](../round/score.py)):

1. Let `survivors = {j : status_j == "scored"}`.
2. Under `weighted_quality_speed_cost_v2` with `min_crown_quality > 0` (or `anchor_quality_margin` set):
   - `qualified = {j in survivors : Q_j >= min_crown_quality}`
   - When `scoring_rule.anchor_quality_margin` is configured (**`0.003`** on `testnet-cxr-002`, aligned with `efficiency_overtake.max_quality_drop`; omitted on legacy manifests), compute the dynamic competitive reference quality `ref_Q = leader.Q` if a surviving qualified leader is present, else `max(Q_j for j in qualified)`, and set `anchor_floor = max(min_crown_quality, ref_Q - anchor_quality_margin)`:
     `anchor_pool A = {j in qualified : Q_j >= anchor_floor}` (falling back to `qualified`, then all `survivors`, if empty). This prevents low-quality fast CPU decoys just above `min_crown_quality` (e.g., `Q = 0.405` against a `Q = 0.72` leader) from dragging `min_t`/`min_c` for clinically competitive models.
   - When `anchor_quality_margin` is omitted (e.g. `testnet-cxr-001`), `anchor_pool A = qualified` if `qualified` is non-empty, otherwise fallback to all `survivors`.
3. Compute `min_t = min(t_j for j in A if t_j > 0)` and `min_c = min(c_j for j in A if c_j > 0)` (falling back to positive `survivors` if `A` has none).
4. For each surviving entry `i`, controlled by `scoring_rule.efficiency_scaling` (default `"linear"`, omitted from canonical manifests when `"linear"`; **`"log_ratio"`** on `testnet-cxr-002`):
   ```text
   # linear (legacy default):
   S_i = clamp(min_t / t_i, 0.0, 1.0)
   C_i = clamp(min_c / c_i, 0.0, 1.0)

   # log_ratio (concave/log scaling on testnet-cxr-002):
   S_i = 1.0 if t_i <= min_t else 1.0 / (1.0 + ln(t_i / min_t))
   C_i = 1.0 if c_i <= min_c else 1.0 / (1.0 + ln(c_i / min_c))
   ```
   Clamping at `1.0` ensures a sub-floor entry (`Q_i < min_crown_quality`) that happens to be faster than every qualified entry never exceeds `S_i = 1.0` or `C_i = 1.0`, while `"log_ratio"` prevents a low-cost CPU anchor from crushing clinically superior GPU contenders down to near-zero `C_i` (e.g., an 80× cost gap retains `C = 0.186` instead of `0.012`).

---

## 3. Parabolic Quality Scoring (`Q`)

Diagnostic quality `Q` is computed outside the sandbox in [`round/quality.py`](../round/quality.py) and [`campaign/models.py`](../campaign/models.py) from each submission's rounded predictions (`harness.prediction_decimals = 3`, guaranteeing bit-for-bit R8 auditor reproducibility).

### 3.1 End-to-end quality pipeline

1. **Architectural single-image isolation & 3-fresh-sandbox shuffled drift check (`ChestXRayClassifier` + Netns Bridge + Coordinator Sandbox):** Miner sandboxes mount **no `/inputs` volume** at all, run the pure-stdlib root netns bridge (`radiant_sdk/bridge.py`) with deny-all outbound network (`outbound_cidr_allowlist=[]` + `nobody` worker `CLONE_NEWUSER|CLONE_NEWNET` empty Linux network namespace blocking IPv4, IPv6, metadata, and `172.21.0.1:53` DNS over an `AF_UNIX` `socketpair`), and run as **three fresh, independent Miner Sandboxes** (one per shuffled pass, zero shared RAM between passes). A single validator-owned lightweight CPU **Coordinator Sandbox** is the **only** sandbox with read-only access to `/inputs` (metadata-stripped 16-bit grayscale `<32hex>.png` images), triggers `POST /load`, pre-encodes payloads into RAM (up to a 1.5 GiB cap), and streams **three independently shuffled passes** concurrently over HTTP/1.1 Keep-Alive to the three fresh Miner Sandboxes (`outbound_cidr_allowlist=[]` + `outbound_domain_allowlist` pinned strictly to those tunnel hosts, 64 KiB response cap). Because each pass starts with empty RAM in an independent container, neither `/inputs` disk lookahead, batch-coupled normalization, pixel-hash caching, nor causal online stateful adaptation can survive across passes: any pairwise drift `> 0.01`, span-normalized drift, robust clustered micro-band drift, threshold-flip drift, or valid/error mismatch immediately halts all sandboxes and scores the entry **`0.0`** with dedicated status **`score_drift`** (`reason_code = "SCORE_DRIFT"`) on the API and dashboard. Gate `g8` (`radiant_sdk/harness.py:qualify`) enforces single-image invariance locally against dark/bright distractors. See [Round Execution & Sandbox Isolation Architecture](round-execution-architecture.md).
2. **Failed/missing item penalty:** If an entry omits a study or emits an invalid/non-finite/out-of-`[0, 1]` value, that study is **never skipped** — it is scored maximally wrong (`0.0` on positive labels, `1.0` on negative labels).
3. **Healthy-stratified negative weighting (`healthy_negative_weight`):**
   - When pinned in the manifest (`0.55` on `testnet-cxr-002`), every label's total negative mass `n_neg` is split so **`55%` sits on campaign-negative (all-zero / healthy) scans** and **`45%` sits on other-disease scans** (positive studies keep weight `1.0` each).
   - Applied consistently to **both** `pAUROC` and `F2` via `sample_weight`, this ensures screening specificity on healthy lungs retains majority negative weight even on compact 100-study rounds.
   - **Anti-plateau & differential margin invariant (`healthy_negative_weight + max_fpr <= 0.85` recommended, `<= 1.0` hard bound):** On `testnet-cxr-002`, `1 - 0.55 = 0.45 = 1.5 * max_fpr`. Because other-disease negatives occupy `45%` of the FPR axis (with a `+15%` safety margin above `max_fpr = 0.30`), both single-head "normal vs abnormal" / cardinality-severity detectors and weak-differential shortcuts are blocked from clearing `min_crown_quality = 0.40` without real differential diagnosis (see [Review 3](security/blueteam-2026-12-16.md) and [Review 4](security/blueteam-2026-12-17.md)).
   - Paired with `rounds.sampling.min_normal_studies = 35` (`normal_reserve_share = 0.40`, `fill_mode = "normal_first"`), rounds that cannot draw at least 35 all-zero healthy studies void cleanly rather than settling on disease-only draws.
4. **Per-label two-factor blend (`auroc_fbeta`, controlled by `metric_aggregation`):**
   For each eligible label `l` (meeting `min_positives_per_label` and `min_negatives_per_label`):
   - **Geometric intra-label blend (`metric_aggregation = "geometric"`, enabled on `testnet-cxr-002` with `w_auroc = 0.60`, `w_fbeta = 0.40`):**
     ```text
     if q_AUROC <= 0 or q_F2 <= 0:
         q_l = 0.0
     else:
         q_l = (q_AUROC ^ w_auroc) * (q_F2 ^ w_fbeta)
     ```
     Combining `q_AUROC` and `q_F2` geometrically guarantees that an uncalibrated model with **`0%` sensitivity** (e.g., every probability in `[0.001, 0.199]`, `F2 = 0.0`) or **`100%` FPR** (e.g., every probability in `[0.201, 0.999]`, `raw F2 = c_0`, `m_adj = 0.0`) scores **`q_l = 0.0` (`Q = 0.0`)** rather than clearing `min_crown_quality = 0.40` on ranking alone (under additive blending, a `0.95`–`1.00` pAUROC ranker with `F2 = 0.0` scored `Q = 0.58–0.60`, enabling unusable Tier-1 crowns and solo-miner threshold drip-feed resets). Genuine calibrated clinical models are nearly unaffected (`-0.003` to `-0.046` for solid-to-strong operating points).
   - **Arithmetic intra-label blend (`metric_aggregation = "arithmetic"`, legacy default on `testnet-cxr-001` with `w_auroc = 0.80`, `w_fbeta = 0.20`):**
     ```text
     q_l = w_auroc * q_AUROC(m_auroc,l) + w_fbeta * q_F2(m_adj_f2,l)
     ```
5. **Cross-label aggregation (`label_aggregation`):** Combines per-label `q_l` into overall `Q` (geometric mean on `testnet-cxr-002`; arithmetic mean on legacy campaigns — see [Section 3.5](#35-geometric-vs-arithmetic-aggregation)).

---

### 3.2 Parabolic S-curve formulation `q(m)`

Both the AUROC component and the chance-adjusted F2 component pass through a piecewise quality curve `q(m)` ([`campaign/models.py:quality_curve`](../campaign/models.py)) parameterized by `(chance = m_0, knee = k, knee_value = q_k, lower_curvature = alpha, curvature = p)`:

```text
           ⎧ 0                                                if m <= m_0
q(m)   =   ⎨ q_k * ((m - m_0) / (k - m_0)) ^ alpha            if m_0 < m <= k
           ⎩ q_k + (1 - q_k) * (1 - (1 - (m - k)/(1 - k))^p)  if k < m <= 1
```

Why **`lower_curvature = 2.0` + `curvature = 2.0`** (the **parabolic S-curve**):

- **Below the knee (`m_0 < m <= k`, convex quadratic climb when `alpha = 2.0`):** Marginal slope starts at **`0.0` at chance `m_0`** and rises linearly toward the knee. Noisy shallow heuristics (`0.50 -> 0.60`) receive almost no credit (`4.7x` lower than legacy linear `alpha = 1.0`), eliminating low-skill gaming.
- **Above the knee (`k < m <= 1.0`, concave diminishing returns when `p = 2.0`):** Marginal slope tapers smoothly to `0.0` at `1.0`, preventing overfitting to 0.001 tail noise while still leaving meaningful headroom (`30%` on `pAUROC(0.30)`, `20%` on `F2`) for genuine clinical gains.
- **`C1`-smooth peak at the knee:** Manifest validation enforces that the right-side slope above the knee never exceeds the left-side slope below it (`above <= below`). On `testnet-cxr-002`, both curves are chosen to be **`C1`-smooth** (`left slope == right slope` right at the knee), concentrating peak marginal incentive directly on clinical-grade discrimination!

---

### 3.3 Component 1: AUROC / McClish Partial AUROC (`pAUROC(0.30)`)

![AUROC / McClish pAUROC(0.30) Quality Component — Parabolic S-Curve vs Legacy Curve](images/quality_curve_auroc.png)

#### Raw metric: McClish-standardized partial AUROC (`max_fpr = 0.30`)

Standard full AUROC (`max_fpr = 1.0`) rewards ranking improvements even at clinically unusable operating points (`FPR = 0.50–0.90`, where half or more of healthy patients are falsely referred). On `testnet-cxr-002`, `scoring_rule.auroc.max_fpr = 0.30` restricts ROC integration to the **high-specificity clinical screening band `FPR in [0, 0.30]` (`Specificity >= 70%`, matching WHO CAD4TB screening targets)**:

1. Integrate the exact weighted ROC curve (with midpoint tie handling and linear interpolation at `FPR = max_fpr`) to obtain raw partial area `A_raw` in `[min_area, max_area]`, where:
   - `min_area = 0.5 * max_fpr^2 = 0.045` (chance diagonal over `[0, 0.30]`)
   - `max_area = max_fpr = 0.300` (perfect classifier achieving `TPR = 1.0` at `FPR = 0`)
2. Apply **McClish standardization** (exact parity with `sklearn.metrics.roc_auc_score(..., max_fpr=0.30, sample_weight=...)`):
   ```text
   pAUROC(0.30) = 0.5 * (1 + (A_raw - min_area) / (max_area - min_area))
   ```
   so any constant or random predictor maps to **`0.50`** and perfect separation maps to **`1.00`**.

#### Parabolic S-curve output (`testnet-cxr-002` vs `testnet-cxr-001`)

On `testnet-cxr-002`, `auroc.curve` pins `chance = 0.50`, `knee = 0.85`, `knee_value = 0.70`, `lower_curvature = 2.0`, `curvature = 2.0` (`C1`-smooth knee with peak slope **`4.00x`**: `+0.01 pAUROC` near `0.85` earns `+0.040 q_AUROC`):

| Raw `pAUROC(0.30)` (or full AUROC) | `q_AUROC` (`testnet-cxr-002`, parabolic `alpha=2.0`) | Local slope `dq/dm` (`002`) | `q_AUROC` (`testnet-cxr-001`, legacy `alpha=1.0`) | Interpretation |
| :---: | :---: | :---: | :---: | :--- |
| `<= 0.50` | `0.0000` | `0.00` | `0.0000` | Chance / constant predictor |
| `0.55` | `0.0143` | `0.57` | `0.1333` | Near-chance noise (`9.3x` suppressed vs legacy) |
| `0.60` | `0.0571` | `1.14` | `0.2667` | Weak heuristic (`4.7x` suppressed vs legacy) |
| `0.70` | `0.2286` | `2.29` | `0.5333` | Sub-clinical screening |
| `0.75` | `0.3571` | `2.86` | `0.6667` | Emerging signal |
| `0.80` | `0.5143` | `3.43` | `0.8000` | Solid baseline (still below `002` knee) |
| **`0.85`** | **`0.7000`** | **`4.00`** | `0.8875` | **`C1`-smooth clinical knee (`30%` headroom left)** |
| `0.90` | `0.8667` | `2.67` | `0.9500` | Strong clinical pre-screener |
| `0.95` | `0.9667` | `1.33` | `0.9875` | Near-ceiling performance |
| `1.00` | `1.0000` | `0.00` | `1.0000` | Perfect separation in `FPR in [0, 0.30]` |

---

### 3.4 Component 2: Prevalence- & Chance-Adjusted `F2 @ 0.20`

![F2 @ 0.20 Quality Component — Step 1: Chance Adjustment & Step 2: Parabolic S-Curve](images/quality_curve_fbeta.png)

While `pAUROC(0.30)` evaluates threshold-free ranking inside the high-specificity band, the `F_2` component (`beta = 2.0`, weighting recall **4x** as heavily as precision via `beta^2 = 4`) evaluates concrete **operating-point triage decisions** (`round(pred, 3) >= threshold`). It proceeds in three steps:

#### Step 1 — Prevalence-adjusted raw `F_2(pi*)` (`target_prevalence = 0.05`)

Balanced evaluation rounds must draw at least `15` positives per label (~15% empirical prevalence) for statistical stability, whereas real chest X-ray screening clinics typically see `1–5%` prevalence per pathology. Evaluating empirical `F_2` directly at `15%` prevalence lets a `30%`-FPR overflagger score raw `F_2 = 0.746` — far too generous for clinical triage.

When `scoring_rule.fbeta.target_prevalence` (`pi*`, set to **`0.05`** on `testnet-cxr-002`) is pinned, RADiant computes importance-weighted `F_beta(pi*)` from unbiased (healthy-stratified) `TPR` and `FPR` at the manifest `threshold` (`0.20`):

```text
F_beta(pi*) = (1 + beta^2) * pi* * TPR
              ----------------------------------------------------
              beta^2 * pi* + pi* * TPR + (1 - pi*) * FPR
```

For `beta = 2.0` and `pi* = 0.05`:
- False positives carry prior odds `(1 - 0.05) / 0.05 = 19x` (crushing `30%`-FPR overflaggers down from `0.746` to `0.4673`) without increasing per-round DataHive image spend.
- The Bayes-optimal decision cutoff for `F_2(0.05)` on 5%-clinic-calibrated probabilities is `t* = F_2* / (1 + beta^2) = F_2* / 5 ~ 0.15–0.18`, which aligns directly with **`fbeta.threshold = 0.20`** (eliminating the upward logit warping forced by legacy `threshold = 0.50`; see [docs/shipping-crown-models.md](shipping-crown-models.md)).

#### Step 2 — Chance adjustment against the exact all-positive baseline (`c_0 -> m_adj`)

Among all input-independent (blind) predictors predicting positive with rate `r in [0, 1]`, expected `F_beta` increases monotonically with `r` and peaks at `r = 1` (predicting positive on every study):

```text
c_0(pi*) = (1 + beta^2) * pi* / ((1 + beta^2) * pi* + (1 - pi*))   [prevalence-adjusted]
c_0      = (1 + beta^2) * P   / ((1 + beta^2) * P   + N)           [empirical, when pi* is unset]
```

On `testnet-cxr-002` (`beta = 2.0`, `pi* = 0.05`), **`c_0(0.05) = 0.25 / 1.20 = 0.208333`**. Raw `F_2` is skill-normalized above `c_0`:

```text
m_adj = clip((raw_F2 - c_0) / (1 - c_0), 0.0, 1.0)
```

Every constant predictor (all-`0.0`, all-`1.0`, all-`0.20`) and every blind random predictor achieves `raw_F2 <= c_0` and therefore scores **`m_adj = 0.0`**.

#### Step 3 — Parabolic S-curve `q_F2(m_adj)`

`m_adj` then passes through `fbeta.curve` (`chance = 0.0`, `knee = 0.80`, `knee_value = 0.80`, `lower_curvature = 2.0`, `curvature = 2.0` on `testnet-cxr-002`), which is **`C1`-smooth** at `m_adj = 0.80` (peak slope **`2.00x`**; corresponding to raw `F_2(0.05) = 0.8417`):

| Operating point (`TPR / Spec` at `threshold = 0.20`, `pi* = 0.05`) | Raw `F_2(0.05)` | Chance-adjusted `m_adj` | Curved `q_F2` (`testnet-cxr-002`) |
| :--- | :---: | :---: | :---: |
| All-negative (constant `0.0`) | `0.0000` | `0.0000` | **`0.0000`** |
| All-positive (constant `1.0`) | `0.2083` | `0.0000` | **`0.0000`** |
| `100%` Sens / `70%` Spec (`30%`-FPR overflagger) | `0.4673` | `0.3271` | **`0.1337`** |
| `80%` Sens / `85%` Spec | `0.5229` | `0.3973` | `0.1973` |
| `85%` Sens / `90%` Spec | `0.6296` | `0.5322` | `0.3540` |
| `90%` Sens / `95%` Spec | `0.7692` | `0.7085` | `0.6275` |
| `~93%` Sens / `97.5%` Spec (just past knee) | `0.8603` | `0.8236` | **`0.8443`** |
| `95%` Sens / `99%` Spec | `0.9241` | `0.9042` | `0.9541` |
| `100%` Sens / `100%` Spec (perfect) | `1.0000` | `1.0000` | `1.0000` |

---

### 3.5 Geometric vs arithmetic aggregation

`testnet-cxr-002` applies **weighted geometric aggregation at both levels** ([`round/quality.py:502-558`](../round/quality.py)):

1. **Intra-label metric aggregation (`scoring_rule.metric_aggregation`):**
   - **Geometric (`metric_aggregation = "geometric"`, enabled on `testnet-cxr-002`):**
     ```text
     if q_AUROC <= 0 or q_F2 <= 0:
         q_l = 0.0
     else:
         q_l = exp( (w_auroc * ln(q_AUROC) + w_fbeta * ln(q_F2)) / (w_auroc + w_fbeta) )
     ```
   - **Arithmetic (`metric_aggregation = "arithmetic"`, legacy default):**
     ```text
     q_l = w_auroc * q_AUROC + w_fbeta * q_F2
     ```

   | Per-label operating point (`threshold = 0.20`, `pi* = 0.05`) | `pAUROC(0.30)` | `q_AUROC` | `q_F2` | Arithmetic `q_l` | Geometric `q_l` (`002`) | Clears `0.40`? |
   | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
   | Dead threshold (`0%` sens, all `< 0.20`) | `1.00` | `1.0000` | `0.0000` | `0.6000` | **`0.0000`** | **No** (`Q = 0`) |
   | All-positive overflagger (`100%` FPR, all `>= 0.20`) | `0.95` | `0.9667` | `0.0000` | `0.5800` | **`0.0000`** | **No** (`Q = 0`) |
   | Very under-sensitive (`40%` sens / `99%` spec) | `0.90` | `0.8667` | `0.1031` | `0.5613` | **`0.3699`** | **No** (`< 0.40`) |
   | Baseline clinic (`80%` sens / `85%` spec) | `0.85` | `0.7000` | `0.1973` | `0.4989` | **`0.4218`** | Yes |
   | Solid clinic (`85%` sens / `90%` spec) | `0.88` | `0.8080` | `0.3540` | `0.6264` | **`0.5808`** | Yes |
   | Strong clinic (`90%` sens / `95%` spec) | `0.93` | `0.9347` | `0.6275` | `0.8118` | **`0.7969`** | Yes |
   | Very strong clinic (`93%` sens / `97%` spec) | `0.95` | `0.9667` | `0.8095` | `0.9038` | **`0.9004`** | Yes |

2. **Cross-label aggregation (`scoring_rule.label_aggregation`):**
   Once per-label quality `q_l` is computed for every eligible label `l`, overall `Q` aggregates across labels:

   - **Geometric aggregation (`label_aggregation = "geometric"`, enabled on `testnet-cxr-002`):**
     ```text
     if any q_l <= 0:
         Q = 0.0
     else:
         Q = exp( sum(w_l * ln(q_l)) / sum(w_l) )
     ```
   - **Arithmetic aggregation (`label_aggregation = "arithmetic"`, legacy default):**
     ```text
     Q = sum(w_l * q_l) / sum(w_l)
     ```

**Why dual geometric aggregation matters:** By Jensen's inequality, arithmetic cross-label averaging under convex lower curves rewards a partial-label specialist (acing Western labels like `pneumonia`/`fibrosis` while ignoring `tuberculosis`/`silicosis`), and arithmetic intra-label averaging lets an uncalibrated model (`0%` sensitivity or `100%` FPR on one or all labels) win the crown on ranking alone. Pairing `metric_aggregation = "geometric"` with `label_aggregation = "geometric"` requires **every eligible label** to demonstrate both high-specificity ranking (`pAUROC(0.30) > 0.50`) and an above-chance clinical operating point at `0.20` (`raw F2(0.05) > c_0 = 0.2083`):

| Model profile (`[TB, Silicosis, Pneumonia, Fibrosis]` per-label `q_l`) | Arithmetic `Q` | Geometric `Q` (`testnet-cxr-002`) | Clears `min_crown_quality = 0.40`? |
| :--- | :---: | :---: | :---: |
| Balanced 4-label clinical model `[0.65, 0.65, 0.65, 0.65]` | `0.6500` | **`0.6500`** | Yes |
| 2-label specialist `[0.15, 0.15, 0.95, 0.95]` | `0.5500` | **`0.3775`** | **No** (`< 0.40`) |
| 2-label reference-like model `[0.00, 0.00, 0.90, 0.90]` | `0.4500` | **`0.0000`** | **No** (`Q = 0`) |
| 3 calibrated labels + 1 dead-threshold (`< 0.20`) head | `0.7825` *(arith intra)* | **`0.0000`** *(geom intra + label)* | **No** (`Q = 0`) |

---

## 4. Crown Eligibility, Overtakes, Emissions & Reveals

### 4.1 Crown takeover and round void rules ([`round/rank.py`](../round/rank.py))

Every round evaluates queued challengers head-to-head alongside the incumbent crown holder on the exact same fresh DataHive draw:

1. **Infrastructure voids (never penalize miners):**
   - Leader `infra_failed` -> round voids (`void_leader_infra`); challengers return to the queue without consuming their infra retry, and DataHive studies are reported `unused`.
   - Zero evaluated challengers (all `infra_failed`) -> round voids (`void_no_challengers`).
   - Miner crashes (`status == "failed"`) score `0.0` and do **not** void the round.
2. **Qualifying challengers:** Only surviving challengers with **`Q >= min_crown_quality`** (`0.40` on `testnet-cxr-002`, `0.25` on `testnet-cxr-001`) are eligible for the crown. Ties in `final_score` break deterministically by earlier on-chain `commit_block`, then lower `submission_id`.
3. **Vacant crown (or crashed leader with `final_score = 0.0`):** The highest-scoring qualifying challenger (`Q >= min_crown_quality` and `final_score > 0`) takes the crown. If none qualify, a vacant crown stays vacant and a seated incumbent retains the crown without resetting its emission-decay clock.
4. **Seated leader overtake (two-path rule when `min_overtake_pauroc_gain > 0`):** A qualifying challenger overtakes a surviving leader by clearing at least one of two explicit paths (without letting a blocked or non-winning entry shadow a qualifying winner in the same round):
   - **Path 1 — Clinical Upgrade:** Non-regressing overall clinical quality (`challenger.Q >= leader.Q`, strictly `challenger.Q > leader.Q` when `clinical_overtake_quality_only = true`) **and** label-weighted mean AUROC/`pAUROC` across eligible labels improves over the surviving leader by at least `effective_pauroc_gain = min(min_overtake_pauroc_gain, min_overtake_error_reduction * (1 - leader.mean_pAUROC))` (strictly `> 0`; **`min(0.05, 0.70 × (1 - leader.mean_pAUROC))`** on campaigns seeded from the current `testnet-cxr-002` fixture, flat `0.025` on campaigns seeded from the previous fixture). When `clinical_overtake_quality_only = true`, Path 1 clears on `challenger.Q > leader.Q` without requiring `challenger.final_score > leader.final_score * (1 + overtake_epsilon)` so heavier clinical upgrades (e.g. L40S vs fast T4) and near-ceiling improvements are never blocked by speed/cost discount; when multiple Path-1 clinical upgrades qualify in the same round, higher `final_score` wins. When `clinical_overtake_quality_only` is unset/false, Path 1 also requires `challenger.final_score > leader.final_score * (1 + overtake_epsilon)`.
   - **Path 2 — Quantization / Inference Efficiency Upgrade (when `scoring_rule.efficiency_overtake` is configured):** Must beat `challenger.final_score > leader.final_score * (1 + overtake_epsilon)` (`overtake_epsilon = 0.03` on `testnet-cxr-002`, `+3%` relative; default `0.01`, `+1%`), preserve overall clinical quality within `max_quality_drop = 0.003` (`challenger.Q >= leader.Q - 0.003`), preserve mean `pAUROC` within `max_pauroc_drop = 0.003` (`ΔpAUROC >= -0.003`), preserve **every eligible pathology individually** within `max_label_pauroc_drop = 0.005` (`ΔpAUROC_l >= -0.005`) and `max_label_q_drop = 0.015` (`Δq_l >= -0.015`) — preventing noisy-clone floods or cross-label regression masking — **and** achieve either **`>= 2.0×` lower `sandbox_wall_s`** (`min_speedup_ratio = 2.0`) **or** **`>= 2.0×` lower `cost_usd`** (`min_cost_reduction_ratio = 2.0`).
   Vacant-crown and crashed-leader overtakes are unaffected.

### 4.2 Linear emission decay & burn residual ([`weights/build.py`](../weights/build.py))

On-chain Bittensor weights are recomputed every 360 blocks across all active campaigns (`open` and `submissions_closed`):

- Each non-seed, registered, non-disqualified crown holder earns a weight share decaying linearly from **`start_weight` (`0.10`)** down to **`floor_weight` (`0.02`)** over **`decay_blocks` (`28,800` blocks, ~4 days)**:
  ```text
  w_c(b) = max(w_floor, w_start - (w_start - w_floor) * (b - b_won) / decay_blocks)
  ```
- **Defending never resets `b_won`:** Only a genuine crown overtake resets the decay clock back to `start_weight`, keeping continuous economic pressure on improving clinical quality and efficiency.
- **Burn residual:** Any unallocated weight (`1.0 - sum(active_weights)`), including vacant crowns, owner seed leaders (`is_seed_leader = true`), deregistered hotkeys, and disqualified hotkeys, is routed to `RADIANT_BURN_UID`.

### 4.3 Delayed open-source reveal & zero-trust auditing

- Every evaluated submission (winner or loser) is revealed after its first settled round (`48 hours` standard, or `6 hours` fast reveal when `leader_quality < fast_reveal_quality_threshold`). Its `.env`-stripped code archive (verified against on-chain `code_sha256`) and validator-pinned `.safetensors` Hugging Face weights become permanently public so challengers can fork (`radiant-sdk prepare --from sha256:<hash>`) and compound frontier gains.
- Independent auditor validators (`scripts/auditor.py`) need **zero GPUs, Modal, or DataHive credentials**: they fetch settled label-only evidence (`GET /v1/campaigns/<id>/rounds/<ordinal>/evidence`) and `GET /v1/pricing`, recompute every round's `Q`, `S`, `C`, `final_score`, crown history, and decayed weight vector bit-for-bit, and set on-chain weights only on exact match.
