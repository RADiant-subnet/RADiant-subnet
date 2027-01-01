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

## 2. Commercially Permissive Public Benchmark & Leakage Controls

To ensure the reference miner's `prototypes.safetensors` and `mavl_config.json` are trained strictly on **commercially permissive public datasets** (with zero Montgomery/Shenzhen, CheXpert, MIMIC-CXR, VinDr-CXR, PadChest, or Silicodata), we assembled a **within-source patient/article-disjoint 2,038-study 16-bit CXR benchmark** (`1,230` train / `808` held-out eval, after modality-filtering non-CXR PMC figures and removing 2 cross-source `NIH14`/`RSNA` image duplicates) from four commercially permissive public sources:

| Source | License / Terms | Pathologies Covered | Train Split | Eval Split | Disjointness & Hygiene Guarantee |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **TBX11K** *(core split only)* | **CC BY 4.0** | Tuberculosis + Healthy | 380 | 240 | Official `train` vs. `val` split; strictly excluded `7,102` non-core / bundled Montgomery & Shenzhen / test files |
| **NIH ChestX-ray14** (`timm/nih-chest-xray-14`) | **NIH Open Access** | Fibrosis, Pneumonia, Co-occurring, Healthy, + competing other-disease negatives | 464 | 330 | Official patient-disjoint `train` vs. `test` |
| **RSNA Pneumonia** (`Baldezo313/rsna-pneumonia-dataset`) | **RSNA Terms** (NIH base) | Radiologist-adjudicated Pneumonia (`Lung Opacity`), Healthy, + hard non-pneumonia negatives (`Not Normal`) | 380 | 228 | Deterministic within-RSNA `patientId`-disjoint split + cross-source image-level dedup against NIH14 (normalized 8/16-bit dhash + `cos >= 0.99` embedding filter, removing 2 exact `nih14_train`/`rsna_eval` duplicates); DICOM `MONOCHROME1` inverted to `MONOCHROME2` |
| **PMC Open Access Commercial Subset** (`axiong/pmc_oa` cross-matched w/ EuropePMC JATS XML) | **CC BY 2.0 / 3.0 / 4.0** (verified per article + per figure) | Silicosis, Silicotuberculosis | 6 | 10 | Strictly article-disjoint across 12 unique verified CC-BY PMCIDs (4 train / 8 eval; rejected `-NC`/`-ND` and third-party figure caveats) + zero-shot modality verification |
| **Total** | **100% commercially permissive sources** | **All 4 target pathologies + 300 pure healthy & 119 other-disease eval negatives** | **1,230** | **808** | **Within-source patient/article-disjoint + cross-source image-level dedup** *(see NIH14/RSNA crosswalk note below)* |

### Modality Verification, Cross-Source Scope, Hard Negatives & Silicosis Caveat
- **Cross-source NIH14 ↔ RSNA scope:** Because RSNA Pneumonia is derived from NIH ChestX-ray8/14 using anonymized UUID `patientId`s with no published `patient_id` crosswalk back to NIH14, we guarantee **within-source patient/article disjointness** across all four sources plus **cross-source image-level deduplication** (normalized 8/16-bit perceptual dhash plus a defense-in-depth `cos >= 0.99` embedding check across `nih14_train` ↔ `rsna_eval` and `rsna_train` ↔ `nih14_test`, which removed 2 exact duplicate radiographs from `rsna_eval`). However, without an NIH↔RSNA patient crosswalk, a *different* radiograph from the same patient appearing across NIH14 and RSNA cannot be ruled out.
- **Per-article + per-figure XML rights filter:** Every PMC-OA silicosis candidate was verified against official EuropePMC/NCBI JATS XML to require an explicit `CC BY` (no `-NC`/`-ND`) or `CC0` article license **and** zero figure-level `<permissions>`, `<copyright>`, or third-party reproduction caveats, followed by zero-shot modality verification (frontal CXR vs. CT / pathology / diagram).
- **Harder negative stratum (`other_disease_neg`):** Unlike the earlier 478-study benchmark (which only included pure `No Finding` negatives), this 808-study eval set includes **119 sick non-target studies** (NIH14 effusions/infiltrates/nodules + RSNA `No Lung Opacity / Not Normal`) in the campaign-negative stratum alongside 300 pure healthy lungs. Below we report metrics on **both** the full hard 808-study eval set and the 689-study pure-healthy-negative eval subset.
- **Honest `n=10` silicosis caveat:** Only 10 clean, single-panel, CC-BY-verified frontal CXR silicosis studies remained in the held-out eval split (`6` in train across 4 disjoint articles). To prevent overfitting small `silicosis` counts, Variant C keeps `silicosis` **70% zero-shot MAVL text-anchored** (`w_txt = 0.70, w_vis = 0.15, w_lin = 0.15`) and selects all L2 logistic regularization, fusion weights, and `5%`-prior calibration thresholds strictly via **5-fold patient/article-grouped out-of-fold CV on `train`**.

---

## 3. Variant Progression (`A -> B -> C`)

We evaluated three progressive MAVL-lite variants on the identical 808-study held-out commercial eval set using `round/score.py` (`Audit Match: Verified, Δ = 0.0`). Because `testnet-cxr-002` requires `min_positives_per_label = 15` and our held-out CC-BY silicosis subset has `10` positives, we report both the **quota-aware 3-label validator score (`Q_3label`)** and the **4-label override benchmark (`Q_4label`)**:

| Variant | Description | Quota-Aware `Q_3label` (`min_pos>=15`) | 4-Label Override `Q_4label` (Hypothetical) | Crown Floor (`>= 0.40`) | Mean `pAUROC(0.30)` (3-lbl / 4-lbl) | All-Zero False-Referral (`any >= 0.20`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **A. Zero-Shot Text** | Multi-aspect radiographic prompts only | `0.1769` | `0.2315` | FAIL | `0.7497` / `0.7792` | `125 / 419` (`29.8%`) |
| **B. Tip-Adapter** | Text aspects + few-shot visual prototypes (OOF calibrated) | `0.2298` | `0.2963` | FAIL | `0.7745` / `0.8234` | `148 / 419` (`35.3%`) |
| **C. Hybrid MAVL-lite (Full 808-study Eval)** | **Text + Tip-Adapter + domain-debiased L2 LogReg + OOF 5%-prior calibration** | **`0.4555`** | **`0.5514`** | **PASS (both)** | **`0.8646` / `0.8978`** | **`111 / 419` (`26.5%`)** |
| **C. Hybrid MAVL-lite (Pure-Healthy Neg Subset, `n=689`)** | Same Variant C checkpoint evaluated with pure `No Finding` / `Normal` negatives only | **`0.5298`** | **`0.6175`** | **PASS (both)** | **`0.8837` / `0.9122`** | **`47 / 300` (`15.7%`)** |

---

## 4. `testnet-cxr-002` Dashboard-Parity Audit Breakdown (Variant C, Full 808-Study Commercial Eval)

All per-label metrics below match the public audit dashboard (`weighted_quality_speed_cost_v2`, `pAUROC(max_fpr=0.30)`, 55% campaign-negative / 45% other-disease negative weights, `F2` at operating threshold `0.20` under `5%` clinic prevalence prior, geometric metric × geometric label aggregation):

### 4.1 Cross-Label Breakdown

| Pathology | Pos / Neg | `pAUROC(0.30)` | Full AUC (wt) | `q(AUC)` | `F2 @ 0.20` (5% prior) | `Adj F2` | `q(F2)` | **Label `Q`** | Camp-Neg Spec (55% wt) | Other-Dis Spec (45% wt) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tuberculosis** | 143 / 665 | `0.9768` | `0.9875` | `0.9929` | `0.8500` | `0.8106` | `0.8206` | **`0.9200`** | `99.8%` | `97.6%` |
| **Silicosis** *(below 15-pos quota)* | 10 / 798 | `0.9974` | `0.9987` | `0.9999` | `0.9172` | `0.8954` | `0.9453` | **`0.9777`** | `100.0%` | `94.7%` |
| **Pneumonia** | 151 / 657 | `0.8015` | `0.8750` | `0.5195` | `0.4866` | `0.3515` | `0.1544` | **`0.3197`** | `80.2%` | `94.1%` |
| **Fibrosis** | 91 / 717 | `0.8155` | `0.8855` | `0.5688` | `0.4699` | `0.3304` | `0.1364` | **`0.3213`** | `93.1%` | `93.3%` |
| **Quota-Aware Validator (`Q_3label`, `min_pos>=15`)** | **3 scored labels** | **`0.8646`** | **`0.9160`** | — | — | — | — | **`0.4555`** | — | — |
| **4-Label Override Benchmark (`Q_4label`, full 808)** | **808 studies** | **`0.8978`** | **`0.9367`** | — | — | — | — | **`0.5514`** | — | — |

- **All-label specificity (`1 - all-zero false-referral rate`, i.e., no label `>= 0.20`):** **`73.5%`** (`308 / 419`) across all campaign-negative studies (including `119` sick non-target lungs) and **`84.3%`** (`253 / 300`) on the `300` pure healthy lungs.

> **Why is `q(F2)` lower than `q(AUC)` on Pneumonia & Fibrosis?** Under `testnet-cxr-002`'s `5%` clinic prevalence prior, even `86.5%` weighted specificity produces many false positives per true positive at `5%` prevalence (`21.6%` clinic PPV), especially when the negative pool contains `119` sick non-target lungs (effusions, infiltrates, non-pneumonia opacities). On the pure-healthy-negative eval subset (`n=689`), Pneumonia Label `Q` rises to `0.4414` and Fibrosis Label `Q` rises to `0.3642` (`Q_4label = 0.6175`).

### 4.2 Confusion Matrices & Negative Stratification (`@ 0.20`)

| Pathology | TP | FP | FN | TN | Sensitivity | Weighted Spec | Round Prec | Clinic PPV (5%) | Competing-Pathology FPs |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: | :--- |
| **Tuberculosis** | 124 | 7 | 19 | 658 | `86.7%` | `98.8%` | `94.7%` | `78.8%` | Silicosis: `1/7` (14%), Pneumonia: `1/151` (1%), Fibrosis: `4/91` (4%) |
| **Silicosis** | 10 | 20 | 0 | 778 | `100.0%` | `97.6%` | `33.3%` | `68.9%` | Tuberculosis: `17/140` (12%), Pneumonia: `0/149` (0%), Fibrosis: `3/90` (3%) |
| **Pneumonia** | 107 | 97 | 44 | 560 | `70.9%` | `86.5%` | `52.5%` | `21.6%` | Tuberculosis: `0/143` (0%), Silicosis: `0/8` (0%), Fibrosis: `14/91` (15%) |
| **Fibrosis** | 50 | 49 | 41 | 668 | `54.9%` | `93.2%` | `50.5%` | `29.8%` | Tuberculosis: `15/143` (10%), Silicosis: `0/9` (0%), Pneumonia: `5/151` (3%) |

### 4.3 Head Independence & Within-Source Zero-Domain-Shift Check

- **Head independence:** All 6 pathology pairs are strongly distinct (max `|Pearson r| = 0.292` between TB and Silicosis; max exact-match rate `0.6%`, well below the `>= 0.98` collapse flag).
- **Zero-domain-shift within-source `pAUROC(0.30)`:** Evaluating each pathology strictly against negatives from the **same dataset source** confirms real clinical signal rather than dataset-shortcut memorization:
  - **TB (within TBX11K CC-BY-4.0 core only):** `pAUROC(0.30) = 0.991`
  - **Pneumonia (within RSNA Pneumonia only):** `pAUROC(0.30) = 0.791`
  - **Pneumonia (within NIH14 only):** `pAUROC(0.30) = 0.662`
  - **Fibrosis (within NIH14 only):** `pAUROC(0.30) = 0.799`

---

## 5. Measured Modal `L40S` Latency, Cost & `v2` Scoring

Measured directly on a Modal `L40S` sandbox (`cpus=4`, `memory_mib=16384`, `bfloat16`, `max_soft_tokens=280`, `torch 2.16.0`, `transformers 5.27.1`, `sentence-transformers 6.3.0`):

| Metric | Measured Value |
| :--- | :---: |
| Cold model load + CUDA warmup (`load_model`) | **`9.45 s`** (well under `60 s` `model_load_timeout_s`) |
| Single-image `/inference` latency (median / mean / p95) | **`105.20 ms`** / **`106.81 ms`** / **`121.17 ms`** |
| Estimated 100-study round inference time | **`10.68 s`** |
| Estimated 100-study sandbox wall time (`load + infer`) | **`20.13 s`** |
| Estimated 100-study sandbox cost (`modal-sandbox-v2`, measured `L40S` + 4 CPU + 16,384 MiB) | **`~$0.0165`** *(unmeasured estimate at default 2 CPU / 8,192 MiB assuming identical wall time: `~$0.0138`)* |

Under `testnet-cxr-002`'s `weighted_quality_speed_cost_v2` (`0.90 / 0.05 / 0.05` with concave `log_ratio` scaling, `Q * (0.90 + 0.05*S + 0.05*C)`):
- As the **sole / fastest & cheapest** model in a round (`S = 1.0`, `C = 1.0`), final score equals `Q` (**`0.4555`** quota-aware 3-label / **`0.5514`** 4-label on the hard 808-study eval; **`0.5298`** / **`0.6175`** on the pure-healthy-negative eval subset).
- Against a fast T4 CNN baseline (`~3s` infer, `~$0.002` cost), the `0.90` quality floor guarantees at least **`0.4100`** (3-label) / **`0.4963`** (4-label) even before speed/cost credit (`~0.422` / `~0.511` under `log_ratio` scaling).

---

## 6. Gate `g5` Weight Stripping & HAI-DEF Licensing Notes

The upstream `google/embeddinggemma-biomed` repository (~1,526 MB) contains:
1. Unused **300M audio encoder weights** (`audio_tower.*`, `embed_audio.*`, ~600 MB).
2. Three files rejected by RADiant's `g5` safetensors-only allowlist (`canonical_genes.tsv`, `chat_template.jinja`, `tokenizer.model`).

Before pinning weights in `.env`, strip the audio tensors and non-g5 files (setting `"audio_config": null` in `config.json`) and add `prototypes.safetensors` + `mavl_config.json`. The resulting bundle is **~880 MB BF16** (less than half of `max_weights_mb: 2048`) and passes `radiant_sdk.checks.check_weight_files` cleanly.

> **HAI-DEF License Notice:** `google/embeddinggemma-biomed` is distributed under Google's [Health AI Developer Foundations (HAI-DEF) Terms of Use](https://developers.google.com/health-ai-developer-foundations/terms). Miners must accept those terms on Hugging Face before downloading weights and comply with HAI-DEF Section 3.1/3.2 redistribution requirements (including a full copy of the HAI-DEF Agreement, enforceable Section 3.2 use restrictions / Prohibited Use Policy notice, prominent modification notices, and the required `NOTICE.txt` statement) before submitting to `public_after_reveal` campaigns. Note that under HAI-DEF Section 1.1(h), student models distilled from HAI-DEF intermediate representations or synthetic outputs are also `Model Derivatives` subject to HAI-DEF Terms; miners requiring an unrestricted OSI-licensed (Apache-2.0/MIT) commercial stack should train from a non-HAI-DEF backbone on commercially permissive public datasets.
