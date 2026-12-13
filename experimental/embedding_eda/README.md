# Experimental CXR Vector-Embedding EDA (DataHive Staging `ZA` + Modal Serverless GPU)

Exploratory Data Analysis pipeline to test how pretrained chest X-ray vector embedding models organize **3,000 South Africa (`country="ZA"`) studies** from the DataHive staging API — both across target pathologies (`tuberculosis`, `silicosis`, `pneumonia`, `fibrosis`, `co-occurring`, `normal`) and across clinical/demographic metadata factors (**laterality**, **certainty**, **sex/gender**, **anatomical location**, **radiographic descriptors**, and **acquisition month**).

> **Staging Experiment Report:** See [`STAGING_EDA_FINDINGS.md`](./STAGING_EDA_FINDINGS.md) for the live results and analysis from our `2,000`-study South Africa staging run across RAD-DINO, BiomedCLIP, BioViL-T, and TXRV DenseNet-121.

---

## Quick Start (Recycling the Owner Validator `.env`)

Run directly from the allowlisted validator host using your existing `.env` file (recycles `DATAHIVE_API_BASE`, `DATAHIVE_API_KEY`, `DATAHIVE_API_MODE`, `DATAHIVE_FETCH_CONCURRENCY`, `DATAHIVE_MAX_RPM`, `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`, `RADIANT_MODAL_ENVIRONMENT`, and `HF_TOKEN`/`HF_PIN_TOKEN`):

```bash
uv run --with scikit-learn --with seaborn \
  python -m experimental.embedding_eda \
  --env-file .env \
  --country ZA \
  --limit 3000 \
  --gpu L40S \
  --out-dir /tmp/radiant-eda-za-3000 \
  --feedback unused
```

To also reset staging after fetching (`POST /reset`, staging hosts only):

```bash
uv run --with scikit-learn --with seaborn \
  python -m experimental.embedding_eda \
  --env-file .env \
  --country ZA \
  --limit 3000 \
  --gpu L40S \
  --out-dir /tmp/radiant-eda-za-3000 \
  --feedback unused \
  --reset-after
```

### Re-running Analysis / Plots Without Re-Fetching or Re-Embedding

Each stage caches its outputs under `--out-dir` (`cache/npy/`, `cache/metadata.jsonl`, `embeddings/<model>.npz`), so you can re-tune t-SNE perplexity, add UMAP, or add a checkpointed model without hitting DataHive again:

```bash
# Re-run plots/metrics locally with different t-SNE perplexity (+ optional UMAP)
uv run --with scikit-learn --with seaborn --with umap-learn \
  python -m experimental.embedding_eda \
  --stage analyze \
  --out-dir /tmp/radiant-eda-za-3000 \
  --perplexity 50 \
  --umap
```

---

## Supported Embedding Models

| Model Key | Model | Source | Access / Notes |
| :--- | :--- | :--- | :--- |
| `rad_dino` | **RAD-DINO** | `microsoft/rad-dino` | MIT, ungated — runs automatically (DINOv2 ViT-B/14 @ 518×518, 768-d) |
| `biomedclip` | **BiomedCLIP** | `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224` | MIT, ungated — runs automatically (OpenCLIP ViT-B/16, 512-d) |
| `biovil_t` | **BioViL-T** | `microsoft/BiomedVLP-BioViL-T` | MIT, ungated — runs automatically (MultiImageEncoder ResNet-50 + `backbone_to_vit` + `missing_previous_emb` + MLP projector, 128-d) |
| `txrv_densenet` | **TXRV DenseNet-121** | `torchxrayvision:densenet121-res224-all` | Apache-2.0, ungated — runs automatically (supervised CXR CNN baseline, 1024-d) |
| `medsiglip` | **MedSigLIP-448** | `google/medsiglip-448` | Gated HAI-DEF (`gated=auto`) — accept terms once on HF and ensure `HF_TOKEN` (or `HF_PIN_TOKEN`) is in `.env`; skips cleanly if unauthorized |
| `medgemma2` | **MedGemma 2 (E4B Vision)** | `google/medgemma-2-E4B-it` | Gated HAI-DEF (`gated=auto`, Gemma 4 architecture) — strips LLM/audio on CPU and runs `vision_tower` + `embed_vision` soft-token pooling on GPU (< 2 GB VRAM). Override repo via `--medgemma2-model` / `EDA_MEDGEMMA2_MODEL` (e.g. `google/medgemma-2-26B-A4B-it`); skips cleanly if unauthorized |
| `chexzero` | **CheXzero** | `rajpurkarlab/CheXzero` | Official weights live on Rajpurkar Lab Google Drive (ViT-B/32-QuickGELU, 512-d). Pass via `--chexzero-checkpoint` or `EDA_CHEXZERO_CHECKPOINT` (`https://drive.google.com/...`, `gdrive://<file_id>`, `https://`, or `hf://`); skips cleanly if unset |
| `mavl` | **MAVL** | `hieuvmphan/CVPR2024_MAVL` | Official weights (`checkpoint_full_46.pth`) live on Google Drive (ResNet-50 layer3 + AttentionPool2d, 256-d). Pass via `--mavl-checkpoint` or `EDA_MAVL_CHECKPOINT` (`https://drive.google.com/...`, `gdrive://<file_id>`, `https://`, or `hf://`); skips cleanly if unset |

---

## Privacy & Safety Guards

- **Staging-only guard:** Refuses to run against any `DATAHIVE_API_BASE` host that is not clearly staging/demo/localhost unless `--allow-non-staging` is passed explicitly.
- **Label-free Modal Volumes v2:** PNGs are downloaded on the validator host, decoded and stripped of all ancillary metadata into bare 2-D `uint16` `<32hex>.npy` files, and uploaded to an ephemeral **Modal Volume v2 (`version=2`)** mounted **read-only** at `/inputs`. Clinical metadata (`metadata.jsonl`) never leaves the validator host, and the ephemeral Modal Volume is deleted automatically in `finally` (unless `--keep-volume` is set).
- **16-bit radiographic windowing:** Raw `uint16` arrays undergo per-image `[p0.5, p99.5]` percentile normalization in `float32` so 12-bit and 16-bit dynamic ranges are preserved.

---

## Outputs (`--out-dir`)

- `eda_report.md` — Executive Markdown report with ZA cohort breakdown, model status table, high-D **Thesis Scorecard**, and per-condition binary AUROC tables.
- `metrics.json` — Full quantitative metrics: 5-fold stratified linear probe Macro-AUROC & balanced accuracy, cosine k-NN purity (`k=15`) & lift above class-prior chance, cosine silhouette scores, and centroid cosine similarity matrices.
- `plots/`:
  - `01_condition_overview_<model>.png` — Primary condition t-SNE + single-condition vs co-occurring combinations.
  - `02_thesis_factors_grid_<model>.png` — 2×3 t-SNE grid on identical coordinates colored by **Condition**, **Laterality**, **Certainty**, **Sex (M/F)**, **Anatomical Location**, and **Top Descriptors**.
  - `03_confounder_controlled_<model>.png` — Confounder-controlled subset t-SNEs: **Normal-only Sex (M vs F)** and **Diseased-only Laterality / Certainty / Location**.
  - `04_per_condition_subzones_<model>.png` — Isolated vs co-occurring sub-zone map per target pathology (`tuberculosis`, `silicosis`, `pneumonia`, `fibrosis`).
  - `05_centroid_similarity_<model>.png` — Condition-combo centroid cosine similarity heatmap.
  - `multi_model_condition_grid.png` — Side-by-side t-SNE comparison across all evaluated models.
  - `multi_model_factors_heatmap.png` — **Models × Thesis Factors** scorecard (High-D Linear Probe Macro-AUROC + k-NN Purity Lift).
  - `multi_model_condition_auroc.png` — Per-condition binary linear probe AUROC comparison across models.
