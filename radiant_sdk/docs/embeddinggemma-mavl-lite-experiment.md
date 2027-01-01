# EmbeddingGemma-Biomed MAVL-lite Reference Miner Experiment (`testnet-cxr-002`)

**Status:** Reference miner implementation (`radiant_sdk/reference_miner/`).
**Backbone:** [`google/embeddinggemma-biomed`](https://huggingface.co/google/embeddinggemma-biomed) (440M text+vision parameters after stripping the unused 300M audio encoder; BF16 on Modal `L40S`).
**Target campaign:** [`campaign/fixtures/testnet-cxr-002.json`](../../campaign/fixtures/testnet-cxr-002.json) (`tuberculosis`, `silicosis`, `pneumonia`, `fibrosis`).

---

## 1. Motivation & Architecture

The previous reference miner (`torchxrayvision` DenseNet-121) had no native output heads for `tuberculosis` or `silicosis`, scoring `0.0` on two of the four `testnet-cxr-002` labels. Because `testnet-cxr-002` aggregates across all 4 labels via a **geometric mean** (`label_aggregation: "geometric"`), any single weak or zero head collapses overall quality `Q -> 0`.

To provide a genuine 4-pathology starter model that fits cleanly within SDK `1.0.0` (`ChestXRayClassifier`, single-image stateless `/inference`, `<= 2,048 MB` `.safetensors` weights, `<= 10 GB` image, offline sandbox):

1. **Frozen multimodal backbone:** `google/embeddinggemma-biomed` loaded strictly offline with `audio_config=None` in `bfloat16` (`max_soft_tokens=280`), mapping each 16-bit grayscale CXR (windowed via `[0.5, 99.5]` percentile clipping to RGB) to a 768-D L2-normalized embedding.
2. **MAVL-lite Multi-Aspect Text Prototypes:** Pre-computed embeddings of clinically grounded radiographic descriptions per disease (positive findings, negative/normal findings, and cross-pathology contrast across `SearchQuery`, `Document`, and raw prompt prefixes), stored in `prototypes.safetensors`.
3. **Few-Shot Tip-Adapter Visual Prototypes:** Domain-matched visual class centroids and positive exemplar banks (`log-sum-exp` similarity with `beta=12.0`).
4. **Domain-Debiased Hybrid Fusion + 5%-Prior Calibration (Variant C):** Combines standardized multi-aspect text scores (`z_txt`), Tip-Adapter visual scores (`z_vis`), and a domain-debiased L2 linear head (`z_lin`) with temperature/bias calibration tuned for `testnet-cxr-002`'s operating threshold (`0.20` at `5%` clinic prevalence prior).

All inference scoring after the single vision forward pass runs in pure float32 NumPy (`< 1 ms`), strictly stateless and deterministic across RADiant's 3-pass anti-drift check.

---

## 2. Public Benchmark Dataset & Leakage Controls

Because public CXR datasets do not cover all four target pathologies in a single cohort, we assembled a **patient- and article-disjoint 798-study 16-bit CXR evaluation benchmark** (`320` calibration / `478` held-out eval) from three public sources:

| Source | Pathologies Covered | Cal Split | Eval Split | Disjointness Guarantee |
| :--- | :--- | :---: | :---: | :--- |
| [`Famatsu123/montgomery-shenzhen-tuberculosis-cxr`](https://huggingface.co/datasets/Famatsu123/montgomery-shenzhen-tuberculosis-cxr) | Tuberculosis + Normal | 140 | 180 | Patient-disjoint split (Montgomery + Shenzhen clinics) |
| [`timm/nih-chest-xray-14`](https://huggingface.co/datasets/timm/nih-chest-xray-14) | Pneumonia, Fibrosis, Co-occurring, Normal | 176 | 291 | Official patient-disjoint `train` (cal) vs. `test` (eval) |
| NLM Open-i PMC X-ray API + [`axiong/pmc_oa`](https://huggingface.co/datasets/axiong/pmc_oa) | Silicosis, Silicotuberculosis | 4 | 7 | PMC article-disjoint split + modality verification |
| **Total** | **All 4 target pathologies + 200 healthy eval studies** | **320** | **478** | **Zero patient or article overlap** |

### Modality Verification & Silicosis Caveat
- **Modality filter:** Raw PubMed Central silicosis figure scrapes frequently include CT slices, histopathology panels, and multi-panel case collages. We filtered all PMC candidates via caption sanity rules plus zero-shot modality-anchor cosine scores (frontal CXR vs. CT / pathology / multi-panel), rejecting 10 non-CXR images before evaluation.
- **Honest `n=7` silicosis caveat:** Only 7 clean, single-panel frontal CXR silicosis studies remained in the held-out public eval split (`4` in cal). While Variant C achieves `0.9587` `pAUROC(0.30)` and `100.0%` healthy specificity on those 7 cases, confidence intervals on `n=7` are wide. Miners targeting production rounds should expand silicosis coverage with dedicated pneumoconiosis cohorts (e.g., Silicodata / NIOSH B-reader collections) and verify cross-site generalization.
- **Domain-shift check:** Because TB comes primarily from Montgomery+Shenzhen and Pneumonia/Fibrosis come from NIH14, we trained the linear component with **domain-debiased negative weighting** (matching source cohorts) and explicitly audited **within-source zero-domain-shift `pAUROC(0.30)`** (Section 4.4).

---

## 3. Variant Progression (`A -> B -> C`)

We evaluated three progressive MAVL-lite variants on the identical 478-study held-out set using `round/score.py` (`Audit Match: Verified, Δ = 0.0`). Because `testnet-cxr-002` requires `min_positives_per_label = 15` and our public held-out set has only `7` clean silicosis positives, the **normal quota-aware validator round path** skips `silicosis` and scores the geometric mean of the remaining three labels (`tuberculosis`, `pneumonia`, `fibrosis`). Below we report both the **quota-aware 3-label validator score (`Q_3label`)** and the **4-label override / hypothetical benchmark (`Q_4label`)** with the per-label positive quota relaxed so silicosis is included:

| Variant | Description | Quota-Aware `Q_3label` (`min_pos>=15`) | 4-Label Override `Q_4label` (Hypothetical) | Crown Floor (`>= 0.40`) | Mean `pAUROC(0.30)` (3-lbl / 4-lbl) | Healthy False-Referral (`any >= 0.20`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **A. Zero-Shot Text** | Multi-aspect radiographic prompts only | `0.0666` | `0.1031` | FAIL | `0.6815` / `0.7296` | `90 / 200` (`45.0%`) |
| **B. Tip-Adapter** | Text aspects + few-shot visual prototypes | `0.2672` | `0.3479` | FAIL | `0.7846` / `0.8251` | `30 / 200` (`15.0%`) |
| **C. Hybrid MAVL-lite** | **Text + Tip-Adapter + domain-debiased Ridge + 5%-prior calibration** | **`0.5051`** | **`0.5834`** | **PASS (both)** | **`0.8661` / `0.8892`** | **`29 / 200` (`14.5%`)** |

![MAVL-lite Variant Progression & Head Independence Forensics](./images/embeddinggemma_variant_and_head_audit.png)

---

## 4. `testnet-cxr-002` Dashboard-Parity Audit Breakdown (Variant C)

All per-label metrics below match the public audit dashboard (`weighted_quality_speed_cost_v2`, `pAUROC(max_fpr=0.30)`, 55% healthy / 45% other-disease negative weights, `F2` at operating threshold `0.20` under `5%` clinic prevalence prior, geometric metric × geometric label aggregation). The overall headline numbers in the visual banners show the **4-label override benchmark (`Q_4label = 0.5834`)**, while the cross-label table reports both the **quota-aware 3-label validator score (`Q_3label = 0.5051`, skipping `n=7` silicosis)** and the **4-label override benchmark**:

### 4.1 Weighted ROC & `pAUROC(0.30)` Curves (All 4 Pathologies)

![Weighted ROC & pAUROC(0.30) Across All 4 Pathologies](./images/embeddinggemma_pauroc_roc_curves.png)

### 4.2 Cross-Label Breakdown

| Pathology | Pos / Neg | `pAUROC(0.30)` | Full AUC (wt) | `q(AUC)` | `F2 @ 0.20` (5% prior) | `Adj F2` | `q(F2)` | **Label `Q`** | Healthy Spec (55% wt) | Other-Dis Spec (45% wt) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tuberculosis** | 92 / 386 | `0.9021` | `0.9430` | `0.8722` | `0.6141` | `0.5126` | `0.3284` | **`0.5901`** | `94.0%` | `86.0%` |
| **Silicosis** *(below 15-pos quota)* | 7 / 471 | `0.9587` | `0.9789` | `0.9773` | `0.8388` | `0.7963` | `0.7927` | **`0.8988`** | `100.0%` | `97.0%` |
| **Pneumonia** | 91 / 387 | `0.8597` | `0.9172` | `0.7375` | `0.6078` | `0.5046` | `0.3183` | **`0.5270`** | `96.0%` | `90.4%` |
| **Fibrosis** | 94 / 384 | `0.8365` | `0.9031` | `0.6471` | `0.5347` | `0.4122` | `0.2124` | **`0.4144`** | `94.0%` | `78.3%` |
| **Quota-Aware Validator (`Q_3label`, `min_pos>=15`)** | **3 scored labels** | **`0.8661`** | **`0.9211`** | — | — | — | — | **`0.5051`** | **`85.5%` (all-neg)** | — |
| **4-Label Override Benchmark (`Q_4label`, hypothetical)** | **478 studies** | **`0.8892`** | **`0.9356`** | — | — | — | — | **`0.5834`** | **`85.5%` (all-neg)** | — |

> **Why is `q(F2)` lower than `q(AUC)`?** Under `testnet-cxr-002`'s `5%` clinic prevalence prior, a positive screening model with `78%` sensitivity and `87%` weighted specificity has `23.8%` clinic PPV (`19` negatives per true positive). After chance adjustment against the always-flag baseline (`F2_chance = 0.2083`) and the `curvature = 2.0` knee at `0.80`, moderate `F2` (`0.53–0.61`) maps to `q(F2) = 0.21–0.33`, whereas pushing `q(F2) > 0.70` requires `>= 85%` sensitivity at `>= 96%` specificity (especially on competing pathologies such as pneumonia vs. fibrosis).

### 4.3 Confusion Matrices & Negative Stratification (`@ 0.20`)

![Confusion Matrices & Negative Stratification (@ 0.20)](./images/embeddinggemma_confusion_matrices.png)

| Pathology | TP | FP | FN | TN | Sensitivity | Weighted Spec | Round Prec | Clinic PPV (5%) | Competing-Pathology FPs |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: | :--- |
| **Tuberculosis** | 75 | 38 | 17 | 348 | `81.5%` | `90.4%` | `66.4%` | `30.9%` | Silicosis: `4/5` (80%), Pneumonia: `11/91` (12%), Fibrosis: `14/93` (15%) |
| **Silicosis** | 6 | 8 | 1 | 463 | `85.7%` | `98.7%` | `42.9%` | `77.3%` | Tuberculosis: `7/90` (8%), Pneumonia: `0/91` (0%), Fibrosis: `1/91` (1%) |
| **Pneumonia** | 66 | 26 | 25 | 361 | `72.5%` | `93.5%` | `71.7%` | `36.9%` | Tuberculosis: `0/92` (0%), Silicosis: `0/7` (0%), Fibrosis: `18/93` (19%) |
| **Fibrosis** | 73 | 52 | 21 | 332 | `77.7%` | `86.9%` | `58.4%` | `23.8%` | Tuberculosis: `9/91` (10%), Silicosis: `3/4` (75%), Pneumonia: `29/90` (32%) |

Clinically expected differential confusions stand out cleanly:
- **Fibrosis ↔ Pneumonia** (`29/90` pneumonia studies flagged as fibrosis; `18/93` fibrosis studies flagged as pneumonia) — overlapping parenchymal opacities/reticulation on single frontal views.
- **TB ↔ Silicosis** (`4/5` non-co-occurring silicosis studies flagged as TB; `7/90` TB studies flagged as silicosis) — classic upper-lobe nodular overlap (silicotuberculosis).

### 4.4 Head Independence & Within-Source Zero-Domain-Shift Check

- **Head independence:** All 6 pathology pairs are strongly distinct (max `|Pearson r| = 0.555` between TB and Silicosis; max exact-match rate `2.5%`, well below the `>= 0.98` collapse flag).
- **Zero-domain-shift within-source `pAUROC(0.30)`:** Evaluating each pathology strictly against negatives from the **same dataset source** confirms real clinical signal rather than dataset-shortcut memorization:
  - **TB (within Montgomery + Shenzhen only):** `pAUROC(0.30) = 0.899`
  - **Pneumonia (within NIH14 only):** `pAUROC(0.30) = 0.800`
  - **Fibrosis (within NIH14 only):** `pAUROC(0.30) = 0.783`

---

## 5. Measured Modal `L40S` Latency, Cost & `v2` Scoring

Measured directly on a Modal `L40S` sandbox (`cpus=2`, `memory_mib=8192`, `bfloat16`, `max_soft_tokens=280`):

| Metric | Measured Value |
| :--- | :---: |
| Cold model load + CUDA warmup (`load_model`) | **`8.07 s`** (well under `60 s` `model_load_timeout_s`) |
| Single-image `/inference` latency (median / mean / p95) | **`168.18 ms`** / **`196.51 ms`** / **`416.24 ms`** |
| Estimated 100-study round inference time | **`19.65 s`** |
| Estimated 100-study sandbox wall time (`load + infer`) | **`27.72 s`** |
| Estimated 100-study sandbox cost (`modal-sandbox-v2`, `L40S` + 2 CPU + 8192 MiB) | **`$0.018994`** |

Under `weighted_quality_speed_cost_v2` (`0.70 Q + 0.15 S + 0.15 C` quality-gated as `Q * (0.70 + 0.15*S + 0.15*C)`):
- As the **sole / fastest & cheapest** model in a round (`S = 1.0`, `C = 1.0`), final score equals `Q` (**`0.5051`** quota-aware 3-label / **`0.5834`** 4-label override).
- Against a fast T4 CNN baseline (`~3s` infer, `~$0.002` cost), the `0.70` quality floor guarantees at least **`0.3536`** (quota-aware) / **`0.4084`** (4-label override) under linear `S/C` ratios (`min/x`), and **`~0.402`** / **`~0.464`** under concave `log_ratio` scaling (`1 / (1 + ln(x / min_x))`).

---

## 6. Gate `g5` Weight Stripping & HAI-DEF Licensing Notes

The upstream `google/embeddinggemma-biomed` repository (~1,526 MB) contains:
1. Unused **300M audio encoder weights** (`audio_tower.*`, `embed_audio.*`, ~600 MB).
2. Three files rejected by RADiant's `g5` safetensors-only allowlist (`canonical_genes.tsv`, `chat_template.jinja`, `tokenizer.model`).

Before pinning weights in `.env`, strip the audio tensors and non-g5 files (setting `"audio_config": null` in `config.json`) and add `prototypes.safetensors` + `mavl_config.json`. The resulting bundle is **~880 MB BF16** (less than half of `max_weights_mb: 2048`) and passes `radiant_sdk.checks.check_weight_files` cleanly.

> **HAI-DEF License Notice:** `google/embeddinggemma-biomed` is distributed under Google's [Health AI Developer Foundations (HAI-DEF) Terms of Use](https://developers.google.com/health-ai-developer-foundations/terms). Miners must accept those terms on Hugging Face before downloading weights and comply with HAI-DEF Section 3.1/3.2 redistribution requirements (including a full copy of the HAI-DEF Agreement, enforceable Section 3.2 use restrictions / Prohibited Use Policy notice, prominent modification notices, and the required `NOTICE.txt` statement) before submitting to `public_after_reveal` campaigns. Note that under HAI-DEF Section 1.1(h), student models distilled from HAI-DEF intermediate representations or synthetic outputs are also `Model Derivatives` subject to HAI-DEF Terms; miners requiring an unrestricted OSI-licensed (Apache-2.0/MIT) commercial stack should train from a non-HAI-DEF backbone on commercially permissive public datasets.
