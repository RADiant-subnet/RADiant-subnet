# Post-Mainnet Exploration: MedGemma 2 & VLM-Capable Campaigns

**Status:** Future design note (post-mainnet launch / SDK 2.0.0+).
**Context:** Evaluates Google's [MedGemma 2](https://blog.google/innovation-and-ai/technology/health/medgemma-2/) (Gemma 4 architecture) for RADiant chest X-ray campaigns (`tuberculosis`, `silicosis`, `pneumonia`, `fibrosis`) and documents what works today under SDK `1.0.0` vs. what would need to change to support full 4B+ VLMs and vLLM/SGLang inference engines in future campaigns.

---

## 1. MedGemma 2 Overview & Benchmarks vs. TorchXRayVision

### Model variants (Gemma 4 architecture)
- **MedGemma 2 4B (E4B):** ~4B effective dense multimodal backbone (~150M native Gemma 4 vision encoder, 128K context, also audio encoder; ~15–16 GB BF16 on disk including per-layer embeddings, ~4–6 GB quantized).
- **MedGemma 2 26B MoE (A4B):** 26B total / ~4B active parameters per token (8 active / 128 total + 1 shared expert, ~550M native Gemma 4 vision encoder, 256K context).
- **Encoder shift vs. MedGemma 1 / 1.5:** Earlier MedGemma versions used a **MedSigLIP**-derived vision encoder, whereas **MedGemma 2 decoupled MedSigLIP** and uses Gemma 4's native vision encoders aligned directly into the causal LLM decoder (without standalone medical contrastive pre-training or a joint contrastive text encoder). For standalone image–text embedding classification, Google offers **MedSigLIP** (`google/medsiglip-448`, 400M vision + 400M text dual-tower) separately.
- **Access & license:** Distributed via gated Hugging Face repositories under Google's **Health AI Developer Foundations (HAI-DEF)** Terms of Use.

### Published chest X-ray benchmarks (metric caveat)
- **Metric difference:** Google reports **Macro-F1** on MIMIC-CXR top-5 conditions (atelectasis, cardiomegaly, consolidation, edema, pleural effusion), while RADiant's SDK v1 campaigns (e.g. [campaign/fixtures/testnet-cxr-002.json](../../campaign/fixtures/testnet-cxr-002.json) and [campaign/fixtures/testnet-cxr-001.json](../../campaign/fixtures/testnet-cxr-001.json)) score a per-label hybrid of **AUROC / partial AUROC (`pAUROC(max_fpr)`) + chance-adjusted (and optionally prevalence-adjusted) F2** mapped through diminishing-returns / parabolic S-curves pinned in each campaign's `scoring_rule`, combined under `weighted_quality_speed_cost_v2` as `Q * (w_q + w_s * S + w_c * C)` (default weights `0.70 / 0.15 / 0.15`; see [docs/incentive_mechanism.md](../../docs/incentive_mechanism.md)).
- **MIMIC-CXR top-5 Macro-F1 (published by Google):**
  - MedGemma 2 4B (E4B): **86.3** *(vs. Gemma 4 E4B base: 74.2, MedGemma 1.5 4B: 89.5)*
  - MedGemma 2 26B MoE: **89.8** *(vs. Gemma 4 26B base: 84.9)*
- **Comparison with TorchXRayVision (`densenet121-res224-all`):**
  - Strong baseline on Western-cohort findings trained in its multi-dataset pool (cardiomegaly, effusion, edema, pneumonia, fibrosis), **but has no native output heads for `tuberculosis` or `silicosis`**.
  - As noted in [docs/implementation/R0.md](../../docs/implementation/R0.md), the DenseNet-121 reference miner is only a starter skeleton; competitive miners fine-tune or replace the backbone for RADiant's target labels.

---

## 2. Why Full VLM + JSON-Text Generation Struggles on v1 AUROC Campaigns

Even before considering platform limits, running an autoregressive 4B VLM with grammar-constrained JSON output (`{"tuberculosis": 0.72, ...}`) has two structural disadvantages under RADiant's v1 scoring rule:

1. **AUROC calibration & ranking:** AUROC depends on fine-grained continuous rankings across all 100 studies in a round. Autoregressively generated JSON floats cluster on coarse values (`0.05`, `0.1`, `0.2`, `0.8`, `0.9`), creating ties and poor ranking compared to continuous sigmoid logits. *(If a VLM is used for binary classification, extracting calibrated softmax logprobs over `Yes`/`No` tokens is substantially better for AUROC than generating JSON digits.)*
2. **Speed and cost penalty:** A 100-study pass through a compact vision backbone + classification head takes ~2–8 s on a T4 (`~$0.002–$0.005`), whereas autoregressive VLM decoding takes 10–30× longer and costs far more — forfeiting nearly all of the combined 30% quality-gated speed + cost multiplier (`Q * (0.15 S + 0.15 C)` under `v2`).

---

## 3. What Works *Today* Under SDK 1.0.0 (No Platform Changes)

Miners are already allowed to use any architecture inside their `radiant_sdk.models.v2:ChestXRayClassifierInference` (or legacy `v1:ChestXRayClassifier`) subclass ([radiant_sdk/checks.py](../checks.py)). Three MedGemma / HAI-DEF strategies fit current campaigns immediately *(subject to verifying HAI-DEF public-redistribution terms before R7 weight reveal)*:

1. **MedSigLIP + MAVL-style multi-label classifier (cleanest fit for contrastive/aspect matching):** Because MedGemma 2 has no joint contrastive text encoder, standalone **MedSigLIP** (`google/medsiglip-448`) is the direct match for vision-language classification. Pre-compute visual-aspect text embeddings (and optional visual prototypes) offline into `.safetensors`, drop the 400M text tower, and ship only the ~400M vision encoder (~800 MB FP16) + lightweight multi-label MAVL cross-attention head. See [`miner-resources.md`](./miner-resources.md#2-vision-language-embedding--multi-aspect-prompt-similarity-mavl).
2. **MedGemma 2 vision-tower classifier:** Extract MedGemma 2's native ~150M (E4B) vision encoder (stripped of text/audio decoders) and attach a fine-tuned multi-label classification or MAVL cross-attention head (paired offline with an external biomedical text encoder such as `ClinicalBERT` / `PubMedBERT` for aspect queries). Note that because Gemma 4's native vision tower was not separately contrastively pre-trained on medical data, expect to fine-tune it on CXR corpora rather than relying on frozen features.
3. **Offline distillation:** Use MedGemma 2 4B or 26B MoE offline as a teacher to generate soft targets / pseudo-labels over public chest X-ray corpora, and distill into a fast ConvNeXt / DenseNet / ViT / RAD-DINO student submitted to RADiant — this also avoids redistributing gated HAI-DEF weights on reveal.

---

## 4. Current SDK 1.0.0 / Manifest Blockers for Full E4B + vLLM / SGLang

Under the current `testnet-cxr-001` manifest and SDK `1.0.0` rules, a full MedGemma 2 E4B + vLLM/SGLang submission is blocked at five independent layers:

| Layer | Current Limit / Rule | Why Full E4B + vLLM / SGLang Fails |
| :--- | :--- | :--- |
| **Weight cap** | `max_weights_mb: 2048` ([testnet-cxr-001.json](../../campaign/fixtures/testnet-cxr-001.json)) | Full MedGemma 2 E4B is ~15–16 GB BF16 (~4–6 GB quantized), over the 2 GB cap. |
| **Image size & PyTorch pin** | `image_cap_gb: 10`; SDK base image pins `torch==2.5.1` ([radiant_sdk/base_image/requirements.in](../base_image/requirements.in)) with `--only-binary=:all:` + `.pth` hook ban ([radiant_sdk/validate.py](../validate.py)) | Gemma 4 / MedGemma 2 support in vLLM & SGLang requires newer PyTorch (`>=2.6`/`2.7+`), newer `transformers`, and heavy CUDA wheels that ABI-conflict with `torch==2.5.1` and push past 10 GB. |
| **Static import bans** | `BANNED_MODULES` forbids `subprocess`, `multiprocessing`, `asyncio`, `socket`, `http`, `requests`, `httpx`, `grpc`, `ctypes` ([radiant_sdk/checks.py](../checks.py)) | Miner code cannot launch `vllm serve` / `sglang.launch_server` or talk over localhost HTTP; even in-process `vllm.LLM` spawns multiprocessing workers and adds heavy cold-load latency against `model_load_timeout_s: 60`. |
| **Lower-end GPU (`T4`)** | `T4` is 16 GB VRAM, Turing SM75 | No native BF16 and no FlashAttention-2; Gemma models commonly overflow in FP16, and modern vLLM/SGLang kernels target Ada/Hopper (`L4` 24 GB / `L40S` 48 GB). |
| **Gated HF license vs. public reveal** | R7 switches every pinned HF repo to **public** on reveal ([storage/visibility.py](../../storage/visibility.py)) | Redistributing gated MedGemma weights publicly without an HAI-DEF gate requires legal review against Google's HAI-DEF Terms of Use. |

---

## 5. Post-Mainnet Expansion Plan (SDK 2.0.0+ / VLM Campaigns)

When RADiant expands beyond multi-label classification to **full 4B+ VLMs, structured clinical findings, or radiology report generation / VQA**:

1. **SDK `2.0.0` base image:**
   - Bump `radiant_sdk/base_image/requirements.in` to a newer PyTorch + CUDA + `transformers` stack compatible with Gemma 4 / MedGemma 2 and optional in-process guided decoding (`xgrammar` / `outlines` / in-process `vllm` if wheel/hash-lockable without `.pth` hooks or sdist builds).
   - Provide a dedicated VLM campaign base class (e.g. `radiant_sdk.models.v2:ChestXRayReportModel` or `ChestXRayVLMClassifier`) with explicit logprob or structured-output contract.
2. **Campaign manifest tuning:**
   - Raise `max_weights_mb` to `8192`–`16384` (and monitor `radiant-bittensor` HF private pin storage quota, currently 100 GB free tier).
   - Raise `image_cap_gb` (e.g. `20`–`25`), `model_load_timeout_s` (e.g. `180`–`240`), and `eval_timeout_min_s` as needed.
   - Restrict `hardware.allowed_gpus` to BF16-capable GPUs (`["L4", "L40S"]`, optionally `A100-40GB`, excluding `T4`).
3. **Evaluation metric & calibration:**
   - For classification campaigns allowing VLMs: encourage token-logprob or classification-head probability outputs (not free-text JSON digits) so AUROC remains crisp.
   - For future report-generation / VQA campaigns: introduce a campaign scoring rule supporting RadGraph-F1 / CheXbert-F1 / structured clinical metrics.
4. **License & reveal policy for gated foundation models:**
   - Check Google's HAI-DEF redistribution terms before enabling public weight reveals on campaigns that permit MedGemma weights; if redistribution must remain gated or adapter-only, support **LoRA / adapter-only submissions** (where miners submit only small safetensors adapters + base-model reference, keeping pins tiny and avoiding redistributing gated base weights).
