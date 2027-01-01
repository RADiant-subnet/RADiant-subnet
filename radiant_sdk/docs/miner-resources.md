# RADiant Miner Resources & Modeling Guide (SDK 1.0.0)

This guide collects architecture patterns, medical-imaging toolkits, foundation-model research, and practical tips for building competitive chest X-ray submissions under [`radiant_sdk.models.v1:ChestXRayClassifier`](../models/v1.py).

For submission mechanics, receipts, fees, and CLI commands, see [`docs/miners.md`](../../docs/miners.md). For future SDK `2.0.0` VLM / MedGemma 2 plans, see [`medgemma2-and-vlm-campaigns.md`](./medgemma2-and-vlm-campaigns.md).

---

## 1. What `ChestXRayClassifier` Supports Today (SDK 1.0.0)

The single-image HTTP `/inference` base class ([`radiant_sdk/models/v1.py`](../models/v1.py)) imposes **no restriction on model architecture**, only on the input/output contract and sandbox rules:

- **Input:** Raw 2-D `numpy.uint16` arrays (`MONOCHROME2`, upright, no windowing or resizing), delivered **one image at a time** to `predict(image: np.ndarray)` via the SDK-owned HTTP/1.1 Keep-Alive `/inference` server (the round CPU Coordinator Sandbox streams metadata-stripped base64 16-bit grayscale PNGs across 3 independently shuffled passes; miner sandboxes have **no `/inputs` volume**).
- **Output:** `map_to_labels(raw)` returns `{label: float}` with finite probabilities in `[0, 1]` for exactly `self.labels` (e.g. `tuberculosis`, `silicosis`, `pneumonia`, `fibrosis`), rounded to 3 decimals before scoring.
- **Scoring:** Always inspect the active campaign's `scoring_rule` via `GET /v1/campaigns` (full math & curve plots in [`docs/incentive_mechanism.md`](../../docs/incentive_mechanism.md)). Under the default `weighted_quality_speed_cost_v2` rule, speed and cost credit are **quality-gated by `Q`**: `final = Q * (w_q + w_s * S + w_c * C)` (`0.90 / 0.05 / 0.05` with `log_ratio` scaling on `testnet-cxr-002`, default `0.70 / 0.15 / 0.15`, with `final <= Q` and `final = 0` at `Q = 0`). Challengers must meet `min_crown_quality` (`0.40` on `testnet-cxr-002`, `0.25` on `testnet-cxr-001`) to take the crown; when `anchor_quality_margin` is set (`0.003` on `testnet-cxr-002`), `min(t)`/`min(c)` anchors are restricted to qualified survivors with `Q >= max(min_crown_quality, ref_Q - anchor_quality_margin)` (`S, C` clamped to `[0, 1]`). To overtake an active leader when `min_overtake_pauroc_gain` is pinned (`0.05` capped by `min_overtake_error_reduction = 0.7` with `clinical_overtake_quality_only = true` on campaigns seeded from the current `testnet-cxr-002` fixture, `0.025` on campaigns seeded from the previous fixture; read the exact values from the campaign's own `scoring_rule`), challengers must satisfy either **Path 1 (Clinical Upgrade):** `Q > leader.Q` (or `final_score > leader.final_score * (1 + overtake_epsilon)` with `Q >= leader.Q` when `clinical_overtake_quality_only` is unset) and strictly positive `Δmean_pAUROC > 0` meeting `Δmean_pAUROC >= min(min_overtake_pauroc_gain, min_overtake_error_reduction * (1 - leader.mean_pAUROC))`, or **Path 2 (Quantization / Efficiency Upgrade, when `efficiency_overtake` is configured):** `final_score > leader.final_score * (1 + overtake_epsilon)` (`+3%` on `testnet-cxr-002`), `ΔQ >= -0.003`, `Δmean_pAUROC >= -0.003`, per-label `ΔpAUROC_l >= -0.005` and `Δq_l >= -0.015` on every eligible label, and `>= 2×` faster OR `>= 2×` cheaper. Quality blends per-label AUROC / McClish `pAUROC(max_fpr)` and chance-adjusted (and optionally prevalence-adjusted `target_prevalence`) F2 parabolic S-curves (`lower_curvature`, `curvature`) with optional `healthy_negative_weight`, `metric_aggregation` (`geometric` on `testnet-cxr-002` — driving `q_l = 0` whenever `q_auroc = 0` (i.e., `pAUROC <= 0.50`) or `q_fbeta = 0` (chance-adjusted `F₂ @ threshold <= 0`) — vs `arithmetic` on legacy campaigns, where `pAUROC` alone can still score positive quality), and `label_aggregation` (`geometric` vs `arithmetic`, both omitted from canonical manifests when defaulting to `arithmetic`). Under dual geometric aggregation (`testnet-cxr-002`), smooth, well-calibrated probabilities crossing the campaign's `fbeta.threshold` (`0.20` at `5%` clinic prevalence) on **every** eligible label are mandatory for a positive score. *(Legacy `weighted_quality_speed_cost_v1` campaigns used additive `0.70 * Q + 0.15 * S + 0.15 * C`.)*

Under SDK `1.0.0`, miners can freely implement:
1. **Supervised multi-label vision backbones** (`timm` ConvNeXt / Swin / EVA-02 / EfficientNet, DenseNet, ResNet, ViT, multi-scale ensembles).
2. **Image-embedding + preset text/aspect similarity models** (vision-language pre-training such as MAVL, CheXzero, BioViL-T, MedKLIP, RAD-DINO, CXR Foundation, OpenCLIP) — **supported natively with zero platform changes** (see Section 2).
3. **Vision-tower extractions & distilled students** from larger medical foundation models (e.g., MedGemma 2 vision encoder or offline teacher distillation; see [`medgemma2-and-vlm-campaigns.md`](./medgemma2-and-vlm-campaigns.md)).
4. **GPU-less / CPU-only (`"gpu": null`) & torchless solutions (GPU or CPU):** Setting `"gpu": null` in `radiant_solution.json` is **always allowed** on every campaign (even when `hardware.allowed_gpus` lists GPUs like `["L40S", "T4"]`). CPU-only sandboxes incur `$0` GPU cost and have zero GPU queue wait or CUDA startup latency. Moreover, the pure-stdlib root bridge **never pre-imports `torch` or `numpy`** before `model.py` on **either GPU or CPU** sandboxes (GPU detection runs via `nvidia-smi` before `STARTED_MARKER`). Compact quantized or distilled models running without PyTorch (e.g., loading `.safetensors` via `safetensors.numpy.load_file` into `onnxruntime`/`onnxruntime-gpu`, `openvino`, `tensorrt`, `jax`, or `numpy`) avoid PyTorch cold-start overhead and can significantly cut both wall time and USD cost (lifting `Q * (w_s * S + w_c * C)` under `v2`). Note that gate `g5` still permits only `.safetensors` weight files (plus `.json`/`.yaml`/`.txt`/`.md`) in the HF repo — never commit `.onnx` binaries directly.

---

## 2. Vision-Language Embedding & Multi-Aspect Prompt Similarity (MAVL)

### Why this approach matters for RADiant
Standard public chest X-ray datasets (MIMIC-CXR, CheXpert, NIH ChestX-ray14) heavily represent Western hospital findings (`pneumonia`, `cardiomegaly`, `edema`, `effusion`, `fibrosis`), while **`tuberculosis`** and especially **`silicosis`** are rare or absent in common pre-training sets. Standard single-label or naive disease-name CLIP matching often misaligns rare/unseen findings with more common lung opacities.

### Key papers: MedKLIP (ICCV 2023) → MAVL ([arXiv:2403.07636](https://arxiv.org/pdf/2403.07636), CVPR 2024)
- **MedKLIP** (*Medical Knowledge Enhanced Language-Image Pre-Training for X-ray Diagnosis*, Wu et al., [ICCV 2023 PDF](https://openaccess.thecvf.com/content/ICCV2023/papers/Wu_MedKLIP_Medical_Knowledge_Enhanced_Language-Image_Pre-Training_for_X-ray_Diagnosis_ICCV_2023_paper.pdf), code: [`MediaBrain-SJTU/MedKLIP`](https://github.com/MediaBrain-SJTU/MedKLIP)):
  - Extracts `(entity, location, exist)` triplets from MIMIC-CXR reports via RadGraph, encodes clinical disease definitions from UMLS with a frozen ClinicalBERT text encoder, and uses a Transformer cross-attention decoder (`Query = disease text embeddings`, `Key/Value = spatial image features`) trained with a supervised multi-label + location loss.
  - Strong on **seen** base diseases (`pneumonia`, `fibrosis`, CheXpert, ChestX-ray14) and a clean lightweight ResNet-50 + Transformer architecture, but because it relies on a single UMLS clinical definition and drops contrastive alignment, its zero-shot accuracy drops on **unseen/rare** pathologies.
- **MAVL** (*Decomposing Disease Descriptions for Enhanced Pathology Detection: A Multi-Aspect Vision-Language Pre-training Framework*, Phan et al., [arXiv:2403.07636](https://arxiv.org/pdf/2403.07636), code: [`HieuPhan33/MAVL`](https://github.com/HieuPhan33/MAVL)) — **direct successor to MedKLIP:**
  - **Visual aspect decomposition:** Instead of a single clinical definition or raw disease name (e.g. `"silicosis"`), decomposes each pathology into **7–8 visual aspects** curated by radiologists + LLMs — **pattern, texture, opacity, border, typical location, shape, and fluid presence** (plus a UMLS definition) — and consolidates matches across all aspects.
  - **Dual-head architecture:** Pairs MedKLIP-style **supervised aspect-query cross-attention** (sharp discrimination on seen classes) with a **fine-grained contrastive head** (strong zero-shot transfer to unseen/rare classes — up to **+17.26% AUC** over MedKLIP on rare/unseen PadChest classes and **+14.67% AUC** over CheXzero on unseen COVID-19).

### How to run embedding-similarity models inside `ChestXRayClassifier`
RADiant's base class already supports this cleanly — and you can make it **fast, tiny, and 100% offline**:

1. **Pre-compute prompt/aspect & visual prototype embeddings offline (recommended):**
   - Because a campaign's target conditions (`self.labels`) are fixed in advance, you do **not** need to load a text encoder (`ClinicalBERT` / BERT / CLIP / SigLIP text tower) inside the evaluation sandbox.
   - Offline, encode your preset positive visual-aspect sentences (e.g., for `tuberculosis`: upper-lobe cavitary lesions, fibronodular opacities, miliary nodules; for `silicosis`: bilateral upper/mid-zone small rounded nodules, eggshell hilar lymphadenopathy, progressive massive fibrosis) **and** matched negative/normal contrast sentences using your VLP text encoder.
   - Optionally pair those text-aspect vectors with **pre-computed visual prototype vectors** (Tip-Adapter / $k$-means centroids of confirmed positive and hard-negative training embeddings). Visual prototypes capture real radiographic pixel/scanner texture on well-labeled classes (`pneumonia`, `fibrosis`, `tuberculosis`), while text-aspect vectors preserve zero-/few-shot generalization on scarce classes (`silicosis`).
   - Save all pre-computed tensors directly into a `.safetensors` file (e.g. `prototypes.safetensors`) alongside your visual encoder weights (`model.safetensors`).
2. **Load in `load_model(weights_dir, device)`:**
   - Load the visual encoder checkpoint via `safetensors.torch.load_file(weights_dir / "model.safetensors")` and your preset aspect/prototype tensors via `safetensors.torch.load_file(weights_dir / "prototypes.safetensors")`.
   - Keep any prompt metadata or aggregation hyperparameters in a `.json` or `.yaml` file in `/weights` or `src/`.
3. **Design for co-occurring (multi-label) conditions — key AUROC pitfalls to avoid:**
   - **Keep spatial patch tokens (don't collapse to one global vector too early):** Chest X-ray findings frequently co-occur (e.g. silicotuberculosis, post-TB `fibrosis`, or large lower-lobe `pneumonia` alongside subtle upper-lobe `silicosis` nodules). Comparing a single globally pooled image vector against class centroids lets the largest opacity dominate and washes out subtler co-occurring findings. Instead, preserve the vision encoder's spatial feature grid ($F \in \mathbb{R}^{N \times D}$) and let each disease's aspect/prototype queries attend to its **own anatomical region** via a lightweight MAVL cross-attention block (or patch-level `LogSumExp` / top-$k$ pooling).
   - **Score every disease independently (never cross-class softmax):** Applying `softmax` across `[tuberculosis, silicosis, pneumonia, fibrosis]` forces co-occurring conditions to compete. Use **independent per-disease sigmoids** (e.g. SigLIP's native pairwise sigmoid geometry or per-disease binary contrast `pos_aspect - neg_aspect` → sigmoid).
   - **Train with a dual objective for top AUROC:** Pure zero-shot cosine similarity is a strong starting point for rare labels, but fine-tuning the cross-attention/aggregation head (and optional LoRA adapters on upper vision blocks) with **multi-label BCE / Asymmetric Loss (ASL) + a pairwise AUROC surrogate loss** while keeping the contrastive aspect alignment loss active pushes AUROC highest on both common and scarce conditions.
   - **Keep `T4` FP16 numerics stable:** On `T4` GPUs (no native BF16), keep LayerNorm, cosine-similarity scaling, and cross-attention softmax in `float32` so logits never overflow to `NaN`.
4. **Why this works well under RADiant's gates:**
   - Dropping the text encoder at inference time cuts `model_load_timeout_s` usage, keeps total weights well below `max_weights_mb: 2048` (typically ~100–350 MB for ResNet-50 / ViT-B, or ~800 MB FP16 for a 400M ViT like MedSigLIP's vision tower + a few MB of prototype tensors), and keeps GPU wall time low for the quality-gated speed/cost terms (`Q * (w_s * S + w_c * C)` under `v2`).
   - Storing aspect/prototype tensors in `.safetensors` satisfies gate g5 (`weights_formats: ["safetensors"]` — never commit `.pt`, `.pth`, `.npy`, or `.pkl` files to your HF weights repo).

Other strong vision-language / embedding foundations compatible with this exact pattern:
- **MedSigLIP** (`google/medsiglip-448`, 400M vision @ 448×448 + 400M text dual-tower trained with pairwise **sigmoid** contrastive loss on 33M+ medical image–text pairs — natural fit for multi-label MAVL aspect queries once the text tower is run offline and dropped; note gated HAI-DEF license terms before R7 public reveal, and see [`medgemma2-and-vlm-campaigns.md`](./medgemma2-and-vlm-campaigns.md) for how it differs from MedGemma 2)
- **CheXzero** (CLIP-style CXR image-text contrastive model)
- **BioViL / BioViL-T** (Microsoft biomedical CXR VLP, MIT license; note that Microsoft's model card restricts intended use to research only and places all deployed/commercial uses out of scope)
- **RAD-DINO** (`microsoft/rad-dino`, DINOv2 self-supervised CXR vision encoder — ~170 MB FP16, strong spatial patch tokens for a lightweight fine-tuned MAVL cross-attention or attention-pooling head)
- **CXR Foundation** (`google/cxr-foundation`, note license/gated terms before public reveal)

---

## 3. Frameworks & 16-Bit Preprocessing: Project MONAI vs. `timm`

### Project MONAI ([`project-monai/monai`](https://github.com/project-monai/monai))
- **Best used for offline training (and future 3D campaigns):**
  - MONAI's transforms (`ScaleIntensityRangePercentiles`, `HistogramNormalize`, `RandAdjustContrast`, `RandGaussianNoise`, `RandAffine`, `RandCoarseDropout`) natively handle **16-bit (`uint16`) medical pixel ranges** without silently crushing dynamic range to 8-bit `uint8`.
  - Strong training ergonomics (`CacheDataset`, medical augmentation pipelines, Model Zoo chest X-ray bundles) and the standard PyTorch framework if RADiant later launches **3D CT/MRI** campaigns (`SwinUNETR`, `SegResNet`, `SlidingWindowInferer`).
- **Inference trade-off in v1 2D campaigns:**
  - Bare `monai` is a pure-Python wheel depending only on `torch` and `numpy` (both already in [`base_image/requirements.txt`](../base_image/requirements.txt)) and passes `BANNED_MODULES` ([`checks.py`](../checks.py)).
  - However, `import monai` imports a large module tree, adding cold-start overhead toward `model_load_timeout_s` and `sandbox_wall_s`. For 2D chest X-ray inference, **`timm` + lightweight PyTorch/NumPy 16-bit preprocessing** is usually faster and leaner.
  - **Recommended pattern:** Use MONAI during offline training if you like its 16-bit transforms/pipelines, convert weights to `.safetensors`, and keep `model.py` inference minimal.
- **MONAI gate gotchas:**
  1. **Never pin `monai[all]` in `requirements.lock`:** It drags in dozens of heavy 3D/pathology packages (`itk`, `nibabel`, `openslide`, `tensorboard`, etc.), bloating image build time and risking `modal_build_timeout_s`. Pin bare `monai==...` only if `model.py` actually imports it.
  2. **Convert checkpoints to `.safetensors`:** MONAI checkpoints and Model Zoo bundles ship `.pt`/`.pth`/`.ts` files, which gate g5 rejects.
  3. **Never pass `pretrained=True` in `model.py`:** Sandboxes run offline (`block_network=True` in `g8` qualification; `outbound_cidr_allowlist=[]` + worker `CLONE_NEWUSER|CLONE_NEWNET` empty Linux netns in live round serving); all weights must load strictly from `/weights`.

### Practical 16-bit (`uint16`) CXR preprocessing tips
- RADiant delivers raw 2-D `uint16` arrays (commonly 12-bit `[0, 4095]` or 16-bit `[0, 65535]`, variable non-square resolutions like `2500×2048` or `3000×2500`).
- Prefer **per-image percentile clipping / robust min-max normalization** (e.g. clipping `[p0.5, p99.5]` or `[p1, p99]` in `float32`, then normalizing to the range your backbone expects) over dividing blindly by `65535.0`, because 12-bit CR/DX images span `[0, 4095]` and dividing by `65535` compresses all contrast into `[0, 0.06]`.
- Keep preprocessing vectorized in PyTorch (on GPU once resized/batched) where possible — preprocessing time counts toward evaluation speed (`S`) and sandbox wall time (`C`).

---

## 4. Public Chest X-Ray Datasets for Offline Training

Miners never see validator evaluation images (which come fresh from DataHive on every round). **Miners are expected to train their models on public datasets — ideally with commercially permissive licenses**, because evaluated miner code and validator-pinned Hugging Face weights become **public** after the campaign's reveal delay and downstream clinical/commercial adoption depends on clean licensing.

*(Always verify each dataset's and upstream backbone's current license terms directly before publishing weights — the summaries below are technical guidance, not legal advice.)*

### Commercially Permissive Public Datasets (Recommended Core Stack for `testnet-cxr-002`)

| Dataset | Scale | `testnet-cxr-002` Labels Covered | License / Terms | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **NIH ChestX-ray14** | 112k frontal CXRs | **`pneumonia`**, **`fibrosis`**, healthy (`No Finding`), + 12 competing-pathology negatives | **NIH Open Access** (free for commercial & research use; attribution required) | Core commercial foundation for `fibrosis`, healthy specificity, and other-disease negatives (`atelectasis`, `effusion`, `infiltration`, `nodule`, etc.). |
| **RSNA Pneumonia Detection** | ~30k CXRs | **`pneumonia`** (radiologist-adjudicated), healthy, non-pneumonia lung opacity | **RSNA Terms** (commercial & non-commercial allowed w/ attribution; built on NIH images) | Cleaner radiologist-annotated `pneumonia` labels than NIH NLP labels; deduplicate patient IDs against NIH ChestX-ray14. |
| **TBX11K** *(core split)* | 11.2k CXRs | **`tuberculosis`** (1.2k), healthy (5k), sick-non-TB (5k) | **CC BY 4.0** (commercial use allowed w/ attribution) | Best commercially permissive TB + hard-negative corpus. Exclude the small bundled Montgomery/Shenzhen subsets for strict license hygiene. |
| **PMC Open Access Commercial Subset** (`PMC-OA` / `BIOMEDICA` **CC BY / CC0** filter) | Tens–low hundreds of clean frontal CXRs after filtering | **`silicosis`**, **silicotuberculosis**, long-tail findings | **CC BY / CC0** *(verify both article license and per-figure image rights)* | Only commercially permissive open source of real `silicosis` CXRs. Filter out `CC BY-NC` articles **and check image-level rights for every selected figure** (CC BY/CC0 articles can embed third-party figures that require separate permission; exclude any such image from commercial use). Also filter aggressively to drop CT slices, histopathology, and multi-panel figures; ideal for few-shot visual prototypes and threshold calibration (see [`embeddinggemma-mavl-lite-experiment.md`](./embeddinggemma-mavl-lite-experiment.md)). |

### Research-Only, Non-Commercial, or Per-Image-Restricted Datasets

These widely used academic benchmarks carry non-commercial, scientific-research-only, or per-image license restrictions — **avoid them if you need commercially clean weights** unless you verify individual image licenses or obtain explicit commercial permission from the custodians:

| Dataset | Scale & `testnet-cxr-002` Relevance | License / Restriction |
| :--- | :--- | :--- |
| **VinDr-CXR** | 18k multi-radiologist CXRs covering `tuberculosis`, `pneumonia`, `pulmonary fibrosis`, and normal from shared sites. | PhysioNet Credentialed Health Data License 1.5.0 (**scientific research only**). |
| **MIMIC-CXR v2** | 377k CXRs + free-text radiology reports (standard VLP / MAVL corpus; `pneumonia`, report-mined `fibrosis`). | PhysioNet Credentialed Health Data License 1.5.0 (**scientific research only**). |
| **CheXpert** | 224k CXRs with radiologist-validated test set (`pneumonia`, general cardiopulmonary pre-training). | Stanford Research License (**strictly non-commercial**). |
| **PadChest** | 160k CXRs across 150+ findings (`fibrosis`, `TB`, and a small rare tail of **`silicosis` / `pneumoconiosis`**). | BIMCV-PadChest Research Use Agreement (**research only**). |
| **Silicodata** ([`IAB-IITJ/Silicodata`](https://github.com/IAB-IITJ/Silicodata)) | ~3,044 labeled CXRs (Set A) + 445 annotated CXRs (Set B): **`silicosis`**, **silicotuberculosis**, `TB`, normal. | IIT Jodhpur IAB Lab signed DUA (**research / educational use only**). |
| **NLM Open-i (Indiana Univ. CXR)** | ~7.5k CXRs + ~4k reports (`pneumonia`, `fibrosis`, healthy, multi-finding reports). | **Per-image license check required** — NLM's Open-i FAQ notes reuse depends on each image's own license and requests that the Indiana University CXR dataset not be shared outside the research group. Avoiding `CC BY-NC-ND` mirrors does not establish commercial permission for NLM-hosted images. |
| **Shenzhen & Montgomery County CXR** | ~800 dedicated **`tuberculosis`** & normal CXRs. | NLM / partner hospital IRB terms (**research / educational focus**). |
| **NIAID TB Portals** | Multi-modal **`tuberculosis`** cohort (CXRs, CT, clinical metadata). | NIH / NIAID Data Use Agreement (registration required; verify commercial terms with NIAID). |

### Practical Blueprint for `silicosis` & Anti-Shortcut Training (`testnet-cxr-002`)
- **Why `silicosis` needs special handling:** Under `testnet-cxr-002`'s dual geometric aggregation (`label_aggregation: "geometric"`, `metric_aggregation: "geometric"`), if an eligible `silicosis` head scores `pAUROC <= 0.50` or a zero chance-adjusted `F₂` factor, that label's quality is `0.0` and collapses overall round quality to **`Q = 0.0`**. Yet standard Western hospital datasets lack a `silicosis` label, and dedicated cohorts like Silicodata carry research-only DUAs.
- **Recommended commercial-clean approach:**
  1. Train/adapt strong heads on **NIH ChestX-ray14** (`fibrosis` + normals + other-disease negatives) + **RSNA Pneumonia** (clean `pneumonia`, patient-deduped against NIH14) + **TBX11K CC BY 4.0 core** (`tuberculosis` + sick-non-TB + normals), using **domain-debiased negative sampling** so the classifier does not overfit dataset/scanner shortcuts across sources.
  2. Pair a commercially usable vision-language / foundation backbone — either an **OSI-permissive** Apache-2.0/MIT `timm` / OpenCLIP backbone (no viral model terms), or a **Google HAI-DEF** model such as `EmbeddingGemma-Biomed` / `MedSigLIP` (commercial clinician-in-the-loop use permitted under Google's conditional HAI-DEF Terms of Use, provided redistributions preserve the full HAI-DEF Agreement, enforceable Section 3.2 / Prohibited Use Policy notices, and `NOTICE.txt` — note that under Section 1.1(h), distilled students are also `Model Derivatives`; also note that **BioViL-T**, despite its MIT repo license, is limited by Microsoft's model card to research only with deployed/commercial uses out of scope) — with **MAVL multi-aspect visual descriptors** (Section 2: *bilateral upper/mid-zone small rounded opacities, hilar/eggshell calcification, progressive massive fibrosis*) or offline teacher distillation ([`medgemma2-and-vlm-campaigns.md`](./medgemma2-and-vlm-campaigns.md)).
  3. Anchor and calibrate the `silicosis` `0.20` operating threshold (`5%` clinic prevalence `F₂`) with few-shot visual prototypes from the **CC BY / CC0 PMC-OA Commercial Subset** (after verifying figure-level rights, and optionally referencing **ILO / NIOSH B-Reader** standard radiographs for visual sanity-checking).

---

## 5. Gate & Sandbox Quick-Reference

| Constraint | Current Rule (see `testnet-cxr-002.json` & `radiant_sdk/checks.py`) |
| :--- | :--- |
| **Hardware descriptor (`radiant_solution.json`)** | Must contain exactly `base_class`, `sdk_version`, `gpu`, `cpus`, and `memory_mib` (no `batch_size` — inference is strictly 1 image per `/inference` request). `gpu` must be `null` (CPU-only, always allowed) or a tier in `hardware.allowed_gpus` (`GPU_NOT_ALLOWED`; if `allowed_gpus` is `null`, only `null` is allowed), `cpus` integer `1..max_cpus` (`CPUS_OVER_LIMIT`), `memory_mib` integer `128..max_memory_mib` MiB (`MEMORY_INVALID`, pinned as both Modal request and hard cap). |
| **Sandbox cost formula (`Q * w_c * C` under `v2`)** | Priced on Coordinator-measured external `sandbox_wall_s = host_load_s + max(pass_1_eval_s, pass_2_eval_s, pass_3_eval_s)` at locked Modal Sandbox rates (including Modal's **3× Sandbox multiplier** on CPU and RAM): `wall_s * (gpu_rate + cpus * $0.00003942/core-s + (memory_mib / 1024) * $0.00000667/GiB-s)` (`null = $0/s`, `T4 = $0.000150/s`, `L40S = $0.000553/s`). The pure-stdlib bridge never pre-imports `torch` or `numpy` on either GPU or CPU sandboxes. Right-size `cpus` and `memory_mib` to avoid wasting cost score. |
| **Weight format (g5)** | `.safetensors` only (plus `.json`, `.txt`, `.md`, `.yaml`, `.yml`, `LICENSE`, `README`, `.gitattributes`). No `.pt`, `.pth`, `.bin`, `.ckpt`, `.pkl`, `.npy`, or hidden dot-directories (e.g. `.cache/`) in the HF weights repo. |
| **Weight cap (g5)** | `max_weights_mb: 2048` (measured on disk after download). |
| **Dependencies (`requirements.lock`)** | Default Python 3.12 environment ships `torch==2.6.0`, `torchvision==0.21.0`, `numpy==2.2.6`, `pillow==11.3.0`, `safetensors==0.8.0`. Miners may pin extra packages or override `torch`/`numpy` with newer or custom binary wheels (`--only-binary=:all:` + `--require-hashes`, installed as unprivileged `nobody` into `/opt/miner-venv`); quoted pip options, unsafe wheel paths, `entry_points.txt` traversal, and `radiant_sdk` shadowing are refused. The runtime netns bridge runs from root-owned `/usr/local/bin/python -S -P`, injected after wheel installation. |
| **Network, `/inputs` & process bans (g3/g8/R6)** | Offline miner sandboxes (`outbound_cidr_allowlist=[]` + `nobody` worker `CLONE_NEWUSER\|CLONE_NEWNET` empty Linux netns over `AF_UNIX` `socketpair`, **no `/inputs` volume**; the pure-stdlib root bridge owns the `/inference` HTTP server). `BANNED_MODULES` blocks `socket`, `http`, `requests`, `urllib`, `httpx`, `subprocess`, `multiprocessing`, `asyncio`, `ctypes`, `cffi`, `huggingface_hub`, `boto3`, `modal`, etc. in miner `model.py`. |
| **Load, eval timing & 3-pass invariance (g8/R6)** | `model_load_timeout_s: 60` (measured externally by the Coordinator from `POST /load` to `GET /health` `200`). Gate `g8` and live Coordinator **3 fresh, independent Miner Sandboxes (3 shuffled passes)** enforce stateless single-image invariance (raw `diff <= 0.01`, span-normalized, clustered micro-band, and threshold-flip checks; drift scores `0.0` with status `score_drift` / `SCORE_DRIFT`). Round speed and cost use Coordinator-measured `host_load_s + max(pass_1_eval_s, pass_2_eval_s, pass_3_eval_s)`. |
| **Reveals & licenses (R7)** | Every evaluated submission's code (`.env` stripped) and validator-pinned HF weights repo become **public** after the reveal delay. Verify upstream model licenses (e.g., gated HAI-DEF or non-commercial weights) before submitting weights you cannot redistribute publicly. |
