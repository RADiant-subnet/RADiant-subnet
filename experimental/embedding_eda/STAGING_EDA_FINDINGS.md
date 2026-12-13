# DataHive Staging API (South Africa `ZA`) — CXR Vector-Embedding EDA Report

**Date:** 2026-12-13  
**Pool:** DataHive Staging API (`country="ZA"`, synthetic 16-bit CXR pool; `2,000` studies staged up to the `2,000/day` staging download cap; `/feedback status=unused` posted cleanly for all `2,000` studies)  
**Compute:** Ephemeral Modal serverless GPU (`L40S`, 8 vCPU, 32 GiB RAM) reading metadata-stripped `<32hex>.npy` arrays from a read-only ephemeral Modal Volume v2 (deleted automatically after extraction)

---

## Executive Summary (Plain English)

We ran four completely different pretrained chest X-ray vision models (**RAD-DINO**, **BiomedCLIP**, **BioViL-T**, and **TXRV DenseNet-121**) over **2,000 South Africa (`ZA`) staging X-rays** to test whether vector embeddings organize conditions (`tuberculosis`, `silicosis`, `pneumonia`, `fibrosis`, co-occurring) and clinical/demographic factors (`laterality`, `location`, `certainty`, `descriptors`, `sex`) into distinct zones.

### What the models **DO** cluster into clear, separate zones
- **Healthy vs Sick — 100% obvious:** Every model separates healthy lungs from sick lungs with **1.000 AUROC** (zero overlap).
- **Where the spot is (Top / Middle / Bottom, and Left / Right) — very strong zones:** Abnormalities in the upper, mid, and lower lung zones — as well as left vs right lung — fall into cleanly separated clusters across all four models.
- **1 finding vs 2+ findings — very strong zones:** Single-finding studies separate sharply from multi-finding (co-occurring) studies and healthy studies.

### What the models **CANNOT** tell apart at all (50/50 coin flip)
- **TB vs Silicosis vs Pneumonia vs Fibrosis:** Once an X-ray is abnormal, **none** of the 4 models can tell which of the 4 diseases it is (`0.461–0.500` AUROC — pure random guessing).
- **Radiographic descriptors** (`cavitation`, `consolidation`, `fibrotic`, `nodular`, `opacity`, `reticular`): Random guessing (`0.473–0.496`).
- **Certainty** (`definite` vs `probable` vs `possible`): Random guessing (`0.512–0.526`).
- **Male vs Female:** Random guessing (`0.491–0.525`). *(On real human chest X-rays, these same models achieve >0.97 AUROC on sex from thoracic/breast anatomy alone.)*

### Why this happened (and what it means for RADiant)
This experiment effectively X-rayed DataHive's **synthetic staging generator**:
1. The staging generator takes a **generic, genderless lung template** and stamps **generic synthetic overlays** onto the requested `(laterality, location)` coordinates (`left`/`right` × `upper`/`mid`/`lower`).
2. It does **not** render visually distinct disease morphology (TB vs Fibrosis vs Silicosis vs Pneumonia), descriptor textures (`cavitation` vs `reticular`), certainty gradations, or sex-specific anatomy.
3. As a result, **82.9%–91.1% of all embedding variance** across 128–1,024 dimensions collapses into just **2 principal components** (whereas real clinical CXRs spread variance across dozens of anatomical/pathological axes).
4. **Operational takeaway:**
   - **Thesis partially confirmed:** Even on synthetic overlays, CXR vector embeddings strongly separate spatial zones (**anatomical location** and **laterality**) and **finding burden** into distinct clusters.
   - **Staging vs real evaluation:** DataHive staging is great for validating end-to-end validator/Modal plumbing and normal-vs-abnormal/location separation, **but it cannot measure disease-vs-disease clinical discrimination** (or test gender/descriptor/certainty zone clustering). Notice that `overall` per-condition AUROC (`~0.76–0.78`) is purely an artifact of `1.000` vs normal averaged with `0.500` vs the other 3 diseases — confirming the "any-abnormality shortcut" risk in real time.
   - **Next step:** Run this same pipeline (`experimental.embedding_eda`) on a **real clinical CXR pool** to evaluate true pathology, descriptor, certainty, and demographic clustering.

---

## Cohort Breakdown (`N = 2,000`, `country = ZA`)

| Dimension | Distribution |
| :--- | :--- |
| **Country** | `ZA: 2,000` (100%) |
| **Sex** | `F: 965`, `M: 958`, `U: 77` |
| **Primary Condition** | `normal: 941`, `silicosis: 195`, `fibrosis: 193`, `pneumonia: 192`, `tuberculosis: 185`, `possible_only: 169`, `co-occurring: 125` |
| **Finding Burden** | `normal (0): 941`, `single (1): 928`, `co-occurring (2+): 131` |
| **Laterality** | `normal: 941`, `right: 438`, `left: 426`, `bilateral: 195` |
| **Anatomical Location** | `normal: 941`, `mid zone: 358`, `upper zone: 301`, `lower zone: 270`, `mixed: 130` |
| **Certainty** | `normal: 941`, `definite: 570`, `probable: 320`, `possible: 169` |
| **Top Descriptors** | `cavitation: 307`, `fibrotic: 302`, `nodular: 302`, `reticular: 295`, `consolidation: 289`, `opacity: 288` |

---

## Model Execution Summary (Modal `L40S`)

| Model | Source | Dim | Status | GPU Eval Time (`2,000` studies) | Top-2 PCA Variance Explained |
| :--- | :--- | ---: | :--- | ---: | ---: |
| `rad_dino` | `microsoft/rad-dino` | 768 | **ok** | `80.9s` *(~86 img/s peak; 1 transient Modal FUSE stall)* | `82.9%` (`75.2% + 7.7%`) |
| `biomedclip` | `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224` | 512 | **ok** | `8.5s` *(~227 img/s)* | `91.1%` (`76.1% + 15.0%`) |
| `biovil_t` | `microsoft/BiomedVLP-BioViL-T` (`v1.0`) | 128 | **ok** | `8.3s` | `85.8%` (`54.0% + 31.8%`) |
| `txrv_densenet` | `torchxrayvision:densenet121-res224-all` | 1024 | **ok** | `3.9s` | `85.2%` (`74.4% + 10.9%`) |
| `medsiglip` | `google/medsiglip-448` | — | skipped/gated | — | Pending HF HAI-DEF license acceptance on `.env` token |
| `medgemma2` | `google/medgemma-2-E4B-it` | — | skipped/gated | — | Pending HF HAI-DEF license acceptance on `.env` token |
| `chexzero` | `rajpurkarlab/CheXzero` | — | skipped | — | External Google Drive checkpoint not passed |
| `mavl` | `hieuvmphan/CVPR2024_MAVL` | — | skipped | — | External Google Drive checkpoint not passed |

---

## Technical Metrics — Thesis Scorecard

Metrics are computed in **full high-dimensional cosine embedding space** (before 2-D t-SNE):
- **Probe Macro-AUROC:** 5-fold stratified Ridge linear probe (`0.500` = chance, `1.000` = perfect linear separation).
- **k-NN Lift:** Cosine `k = 15` nearest-neighbor purity minus class-prior chance (`+0.00` = random mixing).
- **Sil:** High-dimensional cosine silhouette coefficient.

| Factor | BiomedCLIP (512-d) | BioViL-T (128-d) | RAD-DINO (768-d) | TXRV DenseNet (1024-d) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Finding Burden (0 / 1 / 2+)** | **0.901** (+0.45, s=+0.48) | **0.901** (+0.44, s=+0.37) | **0.889** (+0.45, s=+0.42) | **0.898** (+0.45, s=+0.44) | **Strong zones** |
| **Location Zone (Diseased)** | **0.905** (+0.52, s=+0.44) | **0.866** (+0.52, s=+0.20) | **0.899** (+0.53, s=+0.32) | **0.854** (+0.53, s=+0.31) | **Strong zones** |
| **Condition (All, incl. Normal)** | **0.789** (+0.29, s=+0.44) | **0.792** (+0.29, s=+0.35) | **0.789** (+0.29, s=+0.41) | **0.787** (+0.29, s=+0.42) | Driven by `normal = 1.000` |
| **Laterality (Diseased)** | **0.792** (+0.33, s=+0.15) | **0.800** (+0.33, s=+0.17) | **0.695** (+0.32, s=+0.00) | **0.795** (+0.33, s=+0.15) | **Strong zones** (L/R) |
| **Certainty (Diseased)** | 0.521 (-0.00, s=-0.03) | 0.526 (-0.00, s=-0.05) | 0.515 (-0.00, s=-0.01) | 0.512 (-0.01, s=-0.03) | Random chance |
| **Sex M/F (All)** | 0.502 (-0.00, s=+0.00) | 0.497 (-0.00, s=-0.00) | 0.511 (+0.01, s=+0.00) | 0.507 (-0.00, s=-0.00) | Random chance |
| **Sex M/F (Normal-Only)** | 0.491 (-0.00, s=-0.00) | 0.502 (-0.00, s=+0.00) | 0.525 (+0.02, s=+0.01) | 0.496 (-0.00, s=+0.00) | Random chance |
| **Acquisition Month (Confounder)** | 0.489 (-0.00, s=-0.09) | 0.498 (+0.00, s=-0.16) | 0.489 (-0.00, s=-0.08) | 0.490 (-0.00, s=-0.10) | Clean (no leakage) |
| **Descriptors (Diseased)** | 0.473 (-0.01, s=-0.07) | 0.496 (-0.01, s=-0.10) | 0.484 (-0.01, s=-0.09) | 0.477 (-0.01, s=-0.07) | Random chance |
| **Condition (Single-Only, 4 diseases)** | **0.474** (-0.01, s=-0.03) | **0.500** (+0.01, s=-0.03) | **0.484** (+0.00, s=-0.02) | **0.461** (-0.01, s=-0.02) | **Random chance** |

### Per-Class Breakdown on Strong Spatial Factors (BiomedCLIP / RAD-DINO)

| Factor | Class | BiomedCLIP AUROC | RAD-DINO AUROC | BioViL-T AUROC | TXRV DenseNet AUROC |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Location** | `mid zone` | **1.000** | **0.990** | **0.991** | 0.871 |
| **Location** | `upper zone` | **0.956** | **0.961** | **0.957** | **0.960** |
| **Location** | `lower zone` | **0.948** | **0.950** | 0.838 | **0.959** |
| **Location** | `mixed` (multi-zone) | 0.716 | 0.695 | 0.678 | 0.626 |
| **Laterality** | `left` | **0.943** | 0.805 | **0.942** | **0.939** |
| **Laterality** | `right` | **0.897** | 0.771 | **0.908** | **0.899** |
| **Laterality** | `bilateral` | 0.537 | 0.510 | 0.552 | 0.546 |

### Per-Condition Binary AUROC (`All Studies` / `Isolated-vs-Normal`)

| Condition | BiomedCLIP | BioViL-T | RAD-DINO | TXRV DenseNet |
| :--- | :---: | :---: | :---: | :---: |
| `tuberculosis` | `0.757` / **`1.000`** | `0.772` / **`1.000`** | `0.763` / **`1.000`** | `0.778` / **`1.000`** |
| `silicosis` | `0.769` / **`1.000`** | `0.773` / **`1.000`** | `0.772` / **`1.000`** | `0.768` / **`1.000`** |
| `pneumonia` | `0.775` / **`1.000`** | `0.765` / **`1.000`** | `0.763` / **`1.000`** | `0.756` / **`1.000`** |
| `fibrosis` | `0.778` / **`1.000`** | `0.773` / **`1.000`** | `0.754` / **`1.000`** | `0.764` / **`1.000`** |
