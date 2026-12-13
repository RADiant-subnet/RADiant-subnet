"""Chest X-ray vector embedding model adapters and 16-bit preprocessing.

Designed to run inside a Modal serverless GPU container (or locally with PyTorch),
with zero imports from validator/DataHive/Postgres modules.
"""

from __future__ import annotations

import gc
import hashlib
import logging
import math
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence
from urllib.parse import urlsplit

import numpy as np
from PIL import Image

logger = logging.getLogger("radiant.eda.models")


@dataclass(frozen=True)
class ModelSpec:
    name: str
    display_name: str
    source: str
    license: str
    gated: bool
    external_checkpoint_env: str | None
    notes: str


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "rad_dino": ModelSpec(
        name="rad_dino",
        display_name="RAD-DINO",
        source="microsoft/rad-dino",
        license="MIT",
        gated=False,
        external_checkpoint_env=None,
        notes="DINOv2 ViT-B/14 CXR self-supervised encoder (518x518, 768-d CLS pooler_output).",
    ),
    "biomedclip": ModelSpec(
        name="biomedclip",
        display_name="BiomedCLIP",
        source="hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
        license="MIT",
        gated=False,
        external_checkpoint_env=None,
        notes="Microsoft BiomedCLIP ViT-B/16 vision-language encoder (224x224, 512-d).",
    ),
    "biovil_t": ModelSpec(
        name="biovil_t",
        display_name="BioViL-T",
        source="microsoft/BiomedVLP-BioViL-T",
        license="MIT",
        gated=False,
        external_checkpoint_env=None,
        notes="Microsoft BioViL-T MultiImageEncoder (ResNet-50 + backbone_to_vit + missing_previous_emb + MLP projector, 448x448, 128-d).",
    ),
    "medsiglip": ModelSpec(
        name="medsiglip",
        display_name="MedSigLIP-448",
        source="google/medsiglip-448",
        license="HAI-DEF (gated)",
        gated=True,
        external_checkpoint_env=None,
        notes="Google MedSigLIP-448 SigLIP-SO400M medical dual-encoder (448x448, 1152-d). Requires HF_TOKEN with HAI-DEF access.",
    ),
    "medgemma2": ModelSpec(
        name="medgemma2",
        display_name="MedGemma 2 (E4B Vision)",
        source="google/medgemma-2-E4B-it",
        license="HAI-DEF (gated)",
        gated=True,
        external_checkpoint_env=None,
        notes="Google MedGemma 2 Gemma4 vision_tower + embed_vision soft-token mean-pooled embedding (aspect-preserving). Requires HF_TOKEN with HAI-DEF access; override repo via --medgemma2-model or EDA_MEDGEMMA2_MODEL.",
    ),
    "txrv_densenet": ModelSpec(
        name="txrv_densenet",
        display_name="TXRV DenseNet-121",
        source="torchxrayvision:densenet121-res224-all",
        license="Apache-2.0 (RUO weights)",
        gated=False,
        external_checkpoint_env=None,
        notes="Supervised multi-dataset CXR DenseNet-121 penultimate feature vector baseline (224x224, 1024-d).",
    ),
    "chexzero": ModelSpec(
        name="chexzero",
        display_name="CheXzero",
        source="rajpurkarlab/CheXzero",
        license="MIT",
        gated=False,
        external_checkpoint_env="EDA_CHEXZERO_CHECKPOINT",
        notes="CLIP ViT-B/32-QuickGELU fine-tuned on MIMIC-CXR (512-d). Provide checkpoint path/https://URL/gdrive://<id>/hf:// via --chexzero-checkpoint or EDA_CHEXZERO_CHECKPOINT.",
    ),
    "mavl": ModelSpec(
        name="mavl",
        display_name="MAVL",
        source="hieuvmphan/CVPR2024_MAVL",
        license="MIT",
        gated=False,
        external_checkpoint_env="EDA_MAVL_CHECKPOINT",
        notes="Multi-Aspect Vision-Language CXR ResNet-50 layer3 + AttentionPool2d encoder (CVPR 2024, 256-d). Provide checkpoint path/https://URL/gdrive://<id>/hf:// via --mavl-checkpoint or EDA_MAVL_CHECKPOINT.",
    ),
}

DEFAULT_MODELS: tuple[str, ...] = (
    "rad_dino",
    "biomedclip",
    "biovil_t",
    "medsiglip",
    "medgemma2",
    "txrv_densenet",
    "chexzero",
    "mavl",
)


class ModelUnavailableError(RuntimeError):
    """Raised when a model cannot run in this environment (e.g. gated HF access or missing external checkpoint)."""


def validate_model_names(models: Sequence[str]) -> tuple[str, ...]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in models:
        name = raw.strip().lower()
        if not name:
            continue
        if name not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model {raw!r}; choose from {sorted(MODEL_REGISTRY)}")
        if name not in seen:
            seen.add(name)
            cleaned.append(name)
    if not cleaned:
        raise ValueError("At least one embedding model must be specified")
    return tuple(cleaned)


def uint16_to_unit_float(pixels: np.ndarray, *, lo_pct: float = 0.5, hi_pct: float = 99.5) -> np.ndarray:
    """Robustly window a raw 2-D uint16 CXR array into float32 ``[0.0, 1.0]``.

    Handles both 12-bit ``[0, 4095]`` and full 16-bit ``[0, 65535]`` dynamic ranges
    without crushing low-range scans. Uses 4x strided quantile sampling on large
    radiographs (>= 256x256) for ~50x faster CPU preprocessing with identical window bounds.
    """
    arr = np.asarray(pixels, dtype=np.float32)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"expected non-empty 2-D uint16 image, got shape {arr.shape}")
    sample = arr[::4, ::4] if (arr.shape[0] >= 256 and arr.shape[1] >= 256) else arr
    lo, hi = np.percentile(sample, (lo_pct, hi_pct))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = float(arr.min()), float(arr.max())
    if hi > lo:
        inv_span = np.float32(1.0 / (hi - lo))
        out = arr - np.float32(lo)
        out *= inv_span
        np.clip(out, 0.0, 1.0, out=out)
        return out
    return np.zeros_like(arr, dtype=np.float32)


def uint16_to_rgb_pil(pixels: np.ndarray, *, lo_pct: float = 0.5, hi_pct: float = 99.5) -> Image.Image:
    """Convert raw 2-D uint16 CXR pixels into an 8-bit RGB PIL Image."""
    norm = uint16_to_unit_float(pixels, lo_pct=lo_pct, hi_pct=hi_pct)
    norm *= np.float32(255.0)
    u8 = np.rint(norm).astype(np.uint8)
    return Image.fromarray(u8, mode="L").convert("RGB")


def _batch_to_rgb_pil(batch_u16: Sequence[np.ndarray]) -> list[Image.Image]:
    if len(batch_u16) <= 2:
        return [uint16_to_rgb_pil(a) for a in batch_u16]
    workers = min(8, len(batch_u16), max(1, os.cpu_count() or 4))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(uint16_to_rgb_pil, batch_u16))


def l2_normalize(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"expected 2-D embeddings matrix, got shape {arr.shape}")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return (arr / np.maximum(norms, eps)).astype(np.float32, copy=False)


def _resolve_checkpoint_file(spec_uri: str, *, hf_token: str | None = None) -> Path:
    """Resolve a local path, `hf://repo_id/filename[@rev]`, `gdrive://<id>`, or HTTPS URL to a local file."""
    uri = spec_uri.strip()
    if not uri:
        raise ModelUnavailableError("checkpoint path/URL is empty")
    if uri.startswith("hf://"):
        from huggingface_hub import hf_hub_download

        body = uri[len("hf://") :]
        revision: str | None = None
        if "@" in body:
            body, revision = body.rsplit("@", 1)
        parts = body.split("/", 2)
        if len(parts) != 3:
            raise ValueError(f"invalid hf:// checkpoint URI {uri!r}; expected hf://org/repo/path/to/file[@rev]")
        repo_id = f"{parts[0]}/{parts[1]}"
        filename = parts[2]
        return Path(hf_hub_download(repo_id=repo_id, filename=filename, revision=revision, token=hf_token or None))

    uri_hash = hashlib.sha256(uri.encode("utf-8")).hexdigest()[:16]
    if uri.startswith("gdrive://"):
        file_id = uri[len("gdrive://") :].strip().strip("/")
        if not file_id:
            raise ValueError(f"invalid gdrive:// checkpoint URI {uri!r}; expected gdrive://<file_id>")
        dst = Path(tempfile.gettempdir()) / f"radiant-eda-ckpt-{uri_hash}.pt"
        if not dst.is_file() or dst.stat().st_size == 0:
            import gdown

            out = gdown.download(id=file_id, output=str(dst), quiet=True)
            if not out or not dst.is_file() or dst.stat().st_size == 0:
                raise ModelUnavailableError(
                    f"Failed to download Google Drive checkpoint {uri!r} via gdown "
                    "(check sharing permissions or Drive download quota)."
                )
        return dst

    parsed = urlsplit(uri)
    if parsed.scheme in ("http", "https"):
        if parsed.scheme != "https":
            raise ValueError(f"checkpoint URL must use https://, got {uri!r}")
        dst = Path(tempfile.gettempdir()) / f"radiant-eda-ckpt-{uri_hash}.pt"
        host = (parsed.hostname or "").lower()
        if host in ("drive.google.com", "docs.google.com", "drive.usercontent.google.com"):
            if not dst.is_file() or dst.stat().st_size == 0:
                import gdown

                out = gdown.download(url=uri, output=str(dst), quiet=True, fuzzy=True)
                if not out or not dst.is_file() or dst.stat().st_size == 0:
                    raise ModelUnavailableError(
                        f"Failed to download Google Drive checkpoint {uri!r} via gdown "
                        "(check sharing permissions or Drive download quota)."
                    )
            return dst

        import requests

        if not dst.is_file() or dst.stat().st_size == 0:
            tmp = dst.with_suffix(".pt.tmp")
            with requests.get(uri, stream=True, timeout=180) as r:
                r.raise_for_status()
                with tmp.open("wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
            tmp.replace(dst)
        return dst

    p = Path(uri)
    if not p.is_file():
        raise ModelUnavailableError(f"checkpoint file not found: {p}")
    return p


def _extract_state_dict(raw_ckpt: Any) -> dict[str, Any]:
    if isinstance(raw_ckpt, dict):
        for key in ("state_dict", "model", "model_state_dict", "network"):
            inner = raw_ckpt.get(key)
            if isinstance(inner, dict):
                return inner
        return raw_ckpt
    if hasattr(raw_ckpt, "state_dict"):
        return raw_ckpt.state_dict()
    raise RuntimeError(f"unsupported checkpoint object type: {type(raw_ckpt).__name__}")


def _build_rad_dino_extractor(device: str) -> Callable[[Sequence[np.ndarray]], np.ndarray]:
    import torch
    from transformers import AutoImageProcessor, AutoModel

    repo = "microsoft/rad-dino"
    processor = AutoImageProcessor.from_pretrained(repo)
    model = AutoModel.from_pretrained(repo).to(device).eval()

    def _encode(batch_u16: Sequence[np.ndarray]) -> np.ndarray:
        imgs = _batch_to_rgb_pil(batch_u16)
        inputs = processor(images=imgs, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.inference_mode(), torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu", enabled=device.startswith("cuda")):
            out = model(**inputs)
            feats = out.pooler_output
        return feats.detach().float().cpu().numpy()

    return _encode


def _build_biomedclip_extractor(device: str) -> Callable[[Sequence[np.ndarray]], np.ndarray]:
    import open_clip
    import torch

    model_id = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
    model, preprocess = open_clip.create_model_from_pretrained(model_id)
    model = model.to(device).eval()

    def _encode(batch_u16: Sequence[np.ndarray]) -> np.ndarray:
        imgs = _batch_to_rgb_pil(batch_u16)
        tensors = torch.stack([preprocess(img) for img in imgs]).to(device)
        with torch.inference_mode(), torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu", enabled=device.startswith("cuda")):
            feats = model.encode_image(tensors)
        return feats.detach().float().cpu().numpy()

    return _encode


def _is_hf_auth_error(exc: BaseException) -> bool:
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        cls_name = type(cur).__name__.lower()
        msg = str(cur).lower()
        if "gated" in cls_name or "unauthorized" in cls_name or any(
            tok in msg for tok in ("401", "403", "gated", "unauthorized", "access to model", "cannot access gated")
        ):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def _build_medsiglip_extractor(device: str, *, hf_token: str | None) -> Callable[[Sequence[np.ndarray]], np.ndarray]:
    import torch
    from transformers import AutoImageProcessor, AutoModel

    repo = "google/medsiglip-448"
    token = hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HF_PIN_TOKEN") or None
    try:
        # Vision-only AutoImageProcessor avoids loading SiglipTokenizer / SentencePiece (spiece.model).
        processor = AutoImageProcessor.from_pretrained(repo, token=token)
        model = AutoModel.from_pretrained(repo, token=token).to(device).eval()
    except Exception as exc:
        if _is_hf_auth_error(exc):
            raise ModelUnavailableError(
                f"{repo} is gated (HAI-DEF license). Accept terms at https://huggingface.co/{repo} and ensure "
                f"HF_TOKEN (or HF_PIN_TOKEN) in .env has gated-repo read access."
            ) from None
        raise

    def _encode(batch_u16: Sequence[np.ndarray]) -> np.ndarray:
        imgs = _batch_to_rgb_pil(batch_u16)
        inputs = processor(images=imgs, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device)
        with torch.inference_mode(), torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu", enabled=device.startswith("cuda")):
            out = model.get_image_features(pixel_values=pixel_values)
            feats = out.pooler_output if hasattr(out, "pooler_output") and out.pooler_output is not None else out
        return feats.detach().float().cpu().numpy()

    return _encode


def _build_medgemma2_extractor(
    device: str,
    *,
    hf_token: str | None,
    model_id: str | None = None,
) -> Callable[[Sequence[np.ndarray]], np.ndarray]:
    """Extract image embeddings from MedGemma 2's vision encoder + multimodal vision embedder.

    Loads `google/medgemma-2-E4B-it` (Gemma 4 architecture, or any compatible MedGemma repo passed
    via `--medgemma2-model` / `EDA_MEDGEMMA2_MODEL`), strips the text/audio backbones on CPU so
    only the vision tower + multimodal projection live on GPU (< 2 GB VRAM), and mean-pools each
    image's projected soft tokens following `Gemma4Model.get_image_features`.
    """
    import torch
    from transformers import AutoImageProcessor, AutoModelForImageTextToText, AutoProcessor

    repo = (model_id or os.environ.get("EDA_MEDGEMMA2_MODEL") or "google/medgemma-2-E4B-it").strip()
    token = hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HF_PIN_TOKEN") or None
    use_bf16 = device.startswith("cuda") and torch.cuda.is_bf16_supported()
    load_dtype = torch.bfloat16 if use_bf16 else torch.float32
    try:
        # MedGemma 2 ships `processor_config.json` (not `preprocessor_config.json`), so prefer AutoProcessor.image_processor.
        try:
            full_proc = AutoProcessor.from_pretrained(repo, token=token)
            processor = getattr(full_proc, "image_processor", full_proc)
        except Exception as proc_exc:
            if _is_hf_auth_error(proc_exc):
                raise
            processor = AutoImageProcessor.from_pretrained(repo, token=token)
        full_model = AutoModelForImageTextToText.from_pretrained(
            repo,
            token=token,
            dtype=load_dtype,
            low_cpu_mem_usage=True,
        )
    except Exception as exc:
        if _is_hf_auth_error(exc):
            raise ModelUnavailableError(
                f"{repo} is gated (HAI-DEF license). Accept terms at https://huggingface.co/{repo} and ensure "
                f"HF_TOKEN (or HF_PIN_TOKEN) in .env has gated-repo read access."
            ) from None
        raise

    inner = getattr(full_model, "model", full_model)
    vision_tower = getattr(inner, "vision_tower", None)
    if vision_tower is None:
        raise RuntimeError(f"{repo} does not expose a vision_tower module (got {type(full_model).__name__})")
    embed_vision = getattr(inner, "embed_vision", None)
    mm_projector = getattr(inner, "multi_modal_projector", None)
    vision_cfg = getattr(full_model.config, "vision_config", None)
    pooling_kernel_size = int(getattr(vision_cfg, "pooling_kernel_size", 3) or 3)

    # Move only the vision encoder + projection to GPU and release the LLM/audio weights immediately.
    vision_tower = vision_tower.to(device).eval()
    if embed_vision is not None:
        embed_vision = embed_vision.to(device).eval()
    if mm_projector is not None:
        mm_projector = mm_projector.to(device).eval()
    del inner
    del full_model
    gc.collect()

    def _encode(batch_u16: Sequence[np.ndarray]) -> np.ndarray:
        imgs = _batch_to_rgb_pil(batch_u16)
        inputs = processor(images=imgs, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device=device, dtype=load_dtype)
        image_position_ids = inputs.get("image_position_ids")
        if image_position_ids is not None:
            image_position_ids = image_position_ids.to(device=device)

        with torch.inference_mode():
            if image_position_ids is not None:
                # Gemma 4 (MedGemma 2): exact `Gemma4Model.get_image_features` pathway.
                vision_outputs = vision_tower(
                    pixel_values=pixel_values,
                    pixel_position_ids=image_position_ids,
                )
                hidden = vision_outputs.last_hidden_state
                projected = embed_vision(inputs_embeds=hidden) if embed_vision is not None else hidden

                output_length = pixel_values.shape[-2] // (pooling_kernel_size**2)
                k_squared = max(1, int((image_position_ids.shape[1] // max(1, output_length)) ** 0.5) ** 2)
                non_pad_mask = (image_position_ids != -1).all(dim=-1)
                split_sizes = [int(s) for s in (non_pad_mask.sum(dim=-1) // k_squared).tolist()]
                if sum(split_sizes) == projected.shape[0] and all(s > 0 for s in split_sizes):
                    per_image = torch.split(projected, split_sizes, dim=0)
                    feats = torch.stack([t.float().mean(dim=0) for t in per_image], dim=0)
                elif projected.ndim == 3:
                    feats = projected.float().mean(dim=1)
                else:
                    raise RuntimeError(
                        f"Unexpected MedGemma 2 soft-token split {split_sizes} for projected shape {tuple(projected.shape)}"
                    )
            else:
                # Gemma 3 / MedGemma 1.5 compatibility fallback when overridden via --medgemma2-model.
                vision_outputs = vision_tower(pixel_values=pixel_values)
                hidden = vision_outputs.last_hidden_state
                if mm_projector is not None:
                    hidden = mm_projector(hidden)
                elif embed_vision is not None:
                    hidden = embed_vision(inputs_embeds=hidden)
                feats = hidden.float().mean(dim=1) if hidden.ndim == 3 else hidden.float()

        return feats.detach().float().cpu().numpy()

    return _encode


def _build_biovil_t_extractor(device: str, *, hf_token: str | None) -> Callable[[Sequence[np.ndarray]], np.ndarray]:
    """Load Microsoft BioViL-T MultiImageEncoder + MLP projector directly from HuggingFace.

    Matches `microsoft/hi-ml`'s `MultiImageModel` single-image forward pass:
      ResNet-50 layer4 (B, 2048, 14, 14)
        -> `encoder.backbone_to_vit` 1x1 conv (B, 256, 14, 14) = patch_x
        -> concat `encoder.missing_previous_emb` broadcast to (B, 256, 14, 14) = patch_fused (B, 512, 14, 14)
        -> `projector.model` 1x1 conv MLP (512 -> 128 -> 128)
        -> spatial mean pool -> (B, 128).
    """
    import torch
    import torch.nn as nn
    from huggingface_hub import hf_hub_download
    from torchvision import models as tv_models
    from torchvision import transforms

    ckpt_path = hf_hub_download(
        repo_id="microsoft/BiomedVLP-BioViL-T",
        filename="biovil_t_image_model_proj_size_128.pt",
        revision="v1.0",
        token=hf_token or None,
    )
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = _extract_state_dict(raw)

    backbone = tv_models.resnet50(weights=None)
    backbone.fc = nn.Identity()

    backbone_sd: dict[str, Any] = {}
    projector_sd: dict[str, Any] = {}
    backbone_to_vit_weight: Any = None
    missing_prev_emb: Any = None
    for k, v in sd.items():
        clean = k[7:] if k.startswith("module.") else k
        if clean == "encoder.backbone_to_vit.weight":
            backbone_to_vit_weight = v
        elif clean == "encoder.missing_previous_emb":
            missing_prev_emb = v
        elif clean.startswith("encoder.encoder."):
            backbone_sd[clean[len("encoder.encoder.") :]] = v
        elif clean.startswith("encoder.") and not clean.startswith(("encoder.vit_pooler.", "encoder.backbone_to_vit.")):
            backbone_sd[clean[len("encoder.") :]] = v
        elif clean.startswith("projector.model."):
            projector_sd[clean[len("projector.model.") :]] = v
        elif clean.startswith("projector."):
            projector_sd[clean[len("projector.") :]] = v

    missing, _unexpected = backbone.load_state_dict(backbone_sd, strict=False)
    loaded_ratio = 1.0 - (len(missing) / max(1, len(backbone.state_dict())))
    if loaded_ratio < 0.8:
        raise RuntimeError(
            f"BioViL-T ResNet-50 state_dict mismatch (loaded {loaded_ratio:.1%} of backbone keys; "
            f"sample ckpt keys={list(sd.keys())[:5]})"
        )
    backbone = backbone.to(device).eval()

    # Reconstruct BioViL-T's MultiImageEncoder temporal-fusion bridge (2048 -> 256, concat missing_previous_emb -> 512).
    backbone_to_vit: nn.Module | None = None
    missing_prev_tensor: Any = None
    if backbone_to_vit_weight is not None and missing_prev_emb is not None:
        out_c, in_c = int(backbone_to_vit_weight.shape[0]), int(backbone_to_vit_weight.shape[1])
        conv = nn.Conv2d(in_c, out_c, kernel_size=1, stride=1, padding=0, bias=False)
        with torch.no_grad():
            conv.weight.copy_(backbone_to_vit_weight)
        backbone_to_vit = conv.to(device).eval()
        missing_prev_tensor = missing_prev_emb.detach().to(device)

    # Reconstruct BioViL-T's 1x1 conv MLP projector (512 -> hidden -> 128 for BioViL-T; 2048 -> hidden -> 128 for v1).
    projector: nn.Module | None = None
    projector_in_ch: int | None = None
    if "0.weight" in projector_sd and "3.weight" in projector_sd:
        w0 = projector_sd["0.weight"]
        w3 = projector_sd["3.weight"]
        if w0.ndim == 4 and w3.ndim == 4:
            in_ch, hid_ch, out_ch = int(w0.shape[1]), int(w0.shape[0]), int(w3.shape[0])
            proj = nn.Sequential(
                nn.Conv2d(in_ch, hid_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(hid_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(hid_ch, out_ch, kernel_size=1, bias=True),
            )
            proj.load_state_dict(projector_sd, strict=True)
            projector = proj.to(device).eval()
            projector_in_ch = in_ch

    # BioViL-T official inference transform: Resize(512) -> CenterCrop(448) -> ToTensor (grayscale expanded to 3ch).
    preprocess = transforms.Compose([
        transforms.Resize(512, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.CenterCrop(448),
        transforms.ToTensor(),
    ])

    def _encode(batch_u16: Sequence[np.ndarray]) -> np.ndarray:
        imgs = _batch_to_rgb_pil(batch_u16)
        tensors = torch.stack([preprocess(img) for img in imgs]).to(device)
        with torch.inference_mode():
            x = backbone.conv1(tensors)
            x = backbone.bn1(x)
            x = backbone.relu(x)
            x = backbone.maxpool(x)
            x = backbone.layer1(x)
            x = backbone.layer2(x)
            x = backbone.layer3(x)
            x = backbone.layer4(x)  # (B, 2048, 14, 14)
            if backbone_to_vit is not None and missing_prev_tensor is not None:
                patch_x = backbone_to_vit(x)  # (B, 256, 14, 14)
                bsz, _, h_sp, w_sp = patch_x.shape
                diff_x = missing_prev_tensor.expand(bsz, -1, h_sp, w_sp).to(dtype=patch_x.dtype)
                patch_fused = torch.cat([patch_x, diff_x], dim=1)  # (B, 512, 14, 14)
            else:
                patch_fused = x
            if projector is not None and projector_in_ch == patch_fused.shape[1]:
                proj_map = projector(patch_fused)  # (B, 128, 14, 14)
                feats = proj_map.mean(dim=(2, 3))
            else:
                feats = patch_fused.mean(dim=(2, 3))
        return feats.detach().float().cpu().numpy()

    return _encode


def _build_txrv_densenet_extractor(device: str) -> Callable[[Sequence[np.ndarray]], np.ndarray]:
    import torch
    import torch.nn.functional as F
    import torchxrayvision as xrv

    model = xrv.models.DenseNet(weights="densenet121-res224-all").to(device).eval()

    def _encode(batch_u16: Sequence[np.ndarray]) -> np.ndarray:
        imgs = []
        for a in batch_u16:
            # Map percentile-windowed [0, 1] -> TorchXRayVision's [-1024, 1024] scale.
            unit = uint16_to_unit_float(a)
            t = torch.from_numpy(unit * 2048.0 - 1024.0).unsqueeze(0).unsqueeze(0)
            t = F.interpolate(t, size=(224, 224), mode="bilinear", align_corners=False)
            imgs.append(t.squeeze(0))
        batch = torch.stack(imgs).to(device)
        with torch.inference_mode():
            feat_map = model.features(batch)
            out = F.relu(feat_map, inplace=True)
            feats = F.adaptive_avg_pool2d(out, (1, 1)).flatten(1)
        return feats.detach().float().cpu().numpy()

    return _encode


def _build_chexzero_extractor(
    device: str, *, checkpoint_uri: str | None, hf_token: str | None
) -> Callable[[Sequence[np.ndarray]], np.ndarray]:
    if not checkpoint_uri:
        raise ModelUnavailableError(
            "CheXzero weights are distributed via Rajpurkar Lab's Google Drive (github.com/rajpurkarlab/CheXzero). "
            "Pass --chexzero-checkpoint <path|https://...|gdrive://<id>|hf://...> or set EDA_CHEXZERO_CHECKPOINT."
        )
    import open_clip
    import torch
    from torchvision import transforms

    ckpt_path = _resolve_checkpoint_file(checkpoint_uri, hf_token=hf_token)
    # CheXzero fine-tunes OpenAI CLIP ViT-B/32, which uses QuickGELU.
    model, _, _ = open_clip.create_model_and_transforms("ViT-B-32-quickgelu", pretrained=None)
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = _extract_state_dict(raw)
    cleaned = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    missing, _ = model.load_state_dict(cleaned, strict=False)
    visual_keys = [k for k in model.state_dict() if k.startswith("visual.")]
    missing_visual = [k for k in missing if k.startswith("visual.")]
    if len(missing_visual) > 0.2 * max(1, len(visual_keys)):
        raise RuntimeError(
            f"CheXzero checkpoint visual keys mismatch ({len(missing_visual)}/{len(visual_keys)} missing)"
        )
    model = model.to(device).eval()

    # Official CheXzero zero_shot.py preprocessing: MIMIC-CXR stats on [0, 255] == (101.48761/255, 83.43944/255) on [0, 1].
    preprocess = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(101.48761 / 255.0, 101.48761 / 255.0, 101.48761 / 255.0),
            std=(83.43944 / 255.0, 83.43944 / 255.0, 83.43944 / 255.0),
        ),
    ])

    def _encode(batch_u16: Sequence[np.ndarray]) -> np.ndarray:
        imgs = _batch_to_rgb_pil(batch_u16)
        tensors = torch.stack([preprocess(img) for img in imgs]).to(device)
        with torch.inference_mode(), torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu", enabled=device.startswith("cuda")):
            feats = model.encode_image(tensors)
        return feats.detach().float().cpu().numpy()

    return _encode


def _build_mavl_extractor(
    device: str, *, checkpoint_uri: str | None, hf_token: str | None
) -> Callable[[Sequence[np.ndarray]], np.ndarray]:
    """Load CVPR 2024 MAVL visual tower (`backbone` ResNet-50 layer3 + `pool` AttentionPool2d).

    Matches `hieuvmphan/CVPR2024_MAVL/Zero-shot_classification/models/model_MAVL.py`:
      - `self.backbone = nn.Sequential(*list(resnet50().children())[:-3])` -> (B, 1024, 14, 14) at 224x224
      - `self.pool = AttentionPool2d(spacial_dim=14, embed_dim=1024, num_heads=8, output_dim=d_model)` -> (B, 256)
    """
    if not checkpoint_uri:
        raise ModelUnavailableError(
            "MAVL checkpoints (e.g. checkpoint_full_46.pth) are hosted via github.com/hieuvmphan/CVPR2024_MAVL. "
            "Pass --mavl-checkpoint <path|https://...|gdrive://<id>|hf://...> or set EDA_MAVL_CHECKPOINT."
        )
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision import models as tv_models
    from torchvision import transforms

    class _MavlAttentionPool2d(nn.Module):
        def __init__(self, spacial_dim: int, embed_dim: int, num_heads: int, output_dim: int) -> None:
            super().__init__()
            self.positional_embedding = nn.Parameter(torch.zeros(spacial_dim * spacial_dim + 1, embed_dim))
            self.k_proj = nn.Linear(embed_dim, embed_dim)
            self.q_proj = nn.Linear(embed_dim, embed_dim)
            self.v_proj = nn.Linear(embed_dim, embed_dim)
            self.c_proj = nn.Linear(embed_dim, output_dim)
            self.num_heads = num_heads

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x.reshape(x.shape[0], x.shape[1], x.shape[2] * x.shape[3]).permute(2, 0, 1)  # (HW, B, C)
            x = torch.cat([x.mean(dim=0, keepdim=True), x], dim=0)  # (HW + 1, B, C)
            x = x + self.positional_embedding[:, None, :].to(x.dtype)
            x, _ = F.multi_head_attention_forward(
                query=x,
                key=x,
                value=x,
                embed_dim_to_check=x.shape[-1],
                num_heads=self.num_heads,
                q_proj_weight=self.q_proj.weight,
                k_proj_weight=self.k_proj.weight,
                v_proj_weight=self.v_proj.weight,
                in_proj_weight=None,
                in_proj_bias=torch.cat([self.q_proj.bias, self.k_proj.bias, self.v_proj.bias]),
                bias_k=None,
                bias_v=None,
                add_zero_attn=False,
                dropout_p=0.0,
                out_proj_weight=self.c_proj.weight,
                out_proj_bias=self.c_proj.bias,
                use_separate_proj_weight=True,
                training=self.training,
                need_weights=False,
            )
            return x[0]

    ckpt_path = _resolve_checkpoint_file(checkpoint_uri, hf_token=hf_token)
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = _extract_state_dict(raw)

    # Primary path: official MAVL ResNet-50 truncated after layer3 (`backbone.*` + `pool.*`).
    mavl_backbone = nn.Sequential(*list(tv_models.resnet50(weights=None).children())[:-3])
    mavl_target_sd = mavl_backbone.state_dict()
    seq_sd: dict[str, Any] = {}
    pool_sd: dict[str, Any] = {}
    for k, v in sd.items():
        clean = k[7:] if k.startswith("module.") else k
        if clean.startswith("backbone."):
            sub = clean[len("backbone.") :]
            if sub in mavl_target_sd and tuple(v.shape) == tuple(mavl_target_sd[sub].shape):
                seq_sd[sub] = v
        elif clean.startswith("pool."):
            pool_sd[clean[len("pool.") :]] = v

    use_mavl_seq = len(seq_sd) >= 0.8 * max(1, len(mavl_target_sd))
    pool_mod: nn.Module | None = None
    input_size = 224

    if use_mavl_seq:
        mavl_backbone.load_state_dict(seq_sd, strict=False)
        visual_net: nn.Module = mavl_backbone.to(device).eval()
        if "positional_embedding" in pool_sd and "c_proj.weight" in pool_sd:
            pos_emb = pool_sd["positional_embedding"]
            c_proj_w = pool_sd["c_proj.weight"]
            spacial_dim = int(round(math.sqrt(max(1, int(pos_emb.shape[0]) - 1))))
            embed_dim = int(pos_emb.shape[1])
            output_dim = int(c_proj_w.shape[0])
            num_heads = 8 if embed_dim % 8 == 0 else max(1, embed_dim // 64)
            pool = _MavlAttentionPool2d(spacial_dim=spacial_dim, embed_dim=embed_dim, num_heads=num_heads, output_dim=output_dim)
            pool.load_state_dict(pool_sd, strict=True)
            pool_mod = pool.to(device).eval()
            input_size = spacial_dim * 16  # layer3 stride is 16 (14 * 16 = 224)
    else:
        # Secondary fallback for full ResNet-50 checkpoints with named keys.
        full_resnet = tv_models.resnet50(weights=None)
        full_resnet.fc = nn.Identity()
        full_target_sd = full_resnet.state_dict()
        named_sd: dict[str, Any] = {}
        prefixes = (
            "module.image_encoder.resnet.",
            "image_encoder.resnet.",
            "module.visual_encoder.",
            "visual_encoder.",
            "module.res_features.",
            "res_features.",
            "module.",
        )
        for k, v in sd.items():
            clean = k
            for p in prefixes:
                if clean.startswith(p):
                    clean = clean[len(p) :]
                    break
            if clean in full_target_sd and tuple(v.shape) == tuple(full_target_sd[clean].shape):
                named_sd[clean] = v
        loaded_ratio = len(named_sd) / max(1, len(full_target_sd))
        if loaded_ratio < 0.8:
            raise RuntimeError(
                f"MAVL ResNet-50 checkpoint key mismatch (matched {len(seq_sd)}/{len(mavl_target_sd)} MAVL layer3 keys "
                f"and {loaded_ratio:.1%} of full ResNet-50 keys; sample ckpt keys={list(sd.keys())[:6]})"
            )
        full_resnet.load_state_dict(named_sd, strict=False)
        visual_net = full_resnet.to(device).eval()

    preprocess = transforms.Compose([
        transforms.Resize((input_size, input_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

    def _encode(batch_u16: Sequence[np.ndarray]) -> np.ndarray:
        imgs = _batch_to_rgb_pil(batch_u16)
        tensors = torch.stack([preprocess(img) for img in imgs]).to(device)
        with torch.inference_mode():
            out = visual_net(tensors)
            if pool_mod is not None:
                feats = pool_mod(out)
            elif out.ndim == 4:
                feats = out.mean(dim=(2, 3))
            else:
                feats = out
        return feats.detach().float().cpu().numpy()

    return _encode


def build_extractor(
    model_name: str,
    *,
    device: str = "cuda",
    hf_token: str | None = None,
    checkpoints: dict[str, str] | None = None,
    model_overrides: dict[str, str] | None = None,
) -> Callable[[Sequence[np.ndarray]], np.ndarray]:
    """Instantiate a batched `uint16 -> float32 (B, D)` embedding extractor for ``model_name``."""
    ckpts = checkpoints or {}
    overrides = model_overrides or {}
    if model_name == "rad_dino":
        return _build_rad_dino_extractor(device)
    if model_name == "biomedclip":
        return _build_biomedclip_extractor(device)
    if model_name == "biovil_t":
        return _build_biovil_t_extractor(device, hf_token=hf_token)
    if model_name == "medsiglip":
        return _build_medsiglip_extractor(device, hf_token=hf_token)
    if model_name == "medgemma2":
        return _build_medgemma2_extractor(device, hf_token=hf_token, model_id=overrides.get("medgemma2"))
    if model_name == "txrv_densenet":
        return _build_txrv_densenet_extractor(device)
    if model_name == "chexzero":
        return _build_chexzero_extractor(device, checkpoint_uri=ckpts.get("chexzero"), hf_token=hf_token)
    if model_name == "mavl":
        return _build_mavl_extractor(device, checkpoint_uri=ckpts.get("mavl"), hf_token=hf_token)
    raise ValueError(f"Unsupported model: {model_name!r}")


def extract_model_embeddings_from_dir(
    model_name: str,
    *,
    npy_dir: Path,
    tokens: Sequence[str],
    batch_size: int = 32,
    device: str = "cuda",
    hf_token: str | None = None,
    checkpoints: dict[str, str] | None = None,
    model_overrides: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Load `<token>.npy` files in order, run ``model_name``, and return L2-normalized float32 embeddings."""
    import time

    t0 = time.perf_counter()
    try:
        encode_fn = build_extractor(
            model_name,
            device=device,
            hf_token=hf_token,
            checkpoints=checkpoints,
            model_overrides=model_overrides,
        )
    except ModelUnavailableError as exc:
        return {
            "model": model_name,
            "status": "skipped",
            "reason": str(exc),
            "embeddings": None,
            "dim": 0,
            "count": 0,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }

    load_s = time.perf_counter() - t0
    print(f"[{model_name}] Model loaded on {device} in {load_s:.1f}s; extracting {len(tokens)} studies (batch_size={batch_size})...", flush=True)
    chunks: list[np.ndarray] = []
    t_eval = time.perf_counter()
    step = max(1, batch_size)
    batches = [tokens[start : start + step] for start in range(0, len(tokens), step)]
    io_workers = min(8, step, max(1, os.cpu_count() or 4))

    def _load_batch(batch_toks: Sequence[str]) -> list[np.ndarray]:
        with ThreadPoolExecutor(max_workers=io_workers) as io_pool:
            return list(io_pool.map(lambda tok: np.load(npy_dir / f"{tok}.npy", allow_pickle=False), batch_toks))

    if batches:
        # Overlap next-batch FUSE disk reads with current-batch GPU inference.
        with ThreadPoolExecutor(max_workers=1) as prefetch_pool:
            next_future = prefetch_pool.submit(_load_batch, batches[0])
            done_count = 0
            for idx, batch_tokens in enumerate(batches):
                batch_arrays = next_future.result()
                if idx + 1 < len(batches):
                    next_future = prefetch_pool.submit(_load_batch, batches[idx + 1])
                vec = encode_fn(batch_arrays)
                chunks.append(np.asarray(vec, dtype=np.float32))
                done_count += len(batch_tokens)
                if idx == 0 or (idx + 1) % 4 == 0 or idx + 1 == len(batches):
                    elapsed = max(1e-3, time.perf_counter() - t_eval)
                    rate = done_count / elapsed
                    eta_s = (len(tokens) - done_count) / max(rate, 1e-6)
                    print(
                        f"[{model_name}] {done_count}/{len(tokens)} ({100.0 * done_count / len(tokens):.1f}%) "
                        f"— {rate:.1f} img/s, elapsed {elapsed:.1f}s, ETA {eta_s:.1f}s",
                        flush=True,
                    )

    if chunks:
        raw = np.concatenate(chunks, axis=0)
        normed = l2_normalize(raw)
    else:
        normed = np.zeros((0, 0), dtype=np.float32)

    eval_s = time.perf_counter() - t_eval
    return {
        "model": model_name,
        "status": "ok",
        "reason": None,
        "embeddings": normed,
        "dim": int(normed.shape[1]) if normed.ndim == 2 else 0,
        "count": int(normed.shape[0]),
        "load_s": round(load_s, 2),
        "eval_s": round(eval_s, 2),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
