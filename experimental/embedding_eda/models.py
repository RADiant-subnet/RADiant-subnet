"""Chest X-ray vector embedding model adapters and 16-bit preprocessing.

Designed to run inside a Modal serverless GPU container (or locally with PyTorch),
with zero imports from validator/DataHive/Postgres modules.
"""

from __future__ import annotations

import logging
import os
import tempfile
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
        notes="Microsoft BioViL-T CXR ResNet-50 + joint MLP projector (512x512, 128-d projected / 2048-d pooled).",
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
        notes="CLIP ViT-B/32 fine-tuned on MIMIC-CXR (512-d). Provide checkpoint path/URL/hf:// via --chexzero-checkpoint or EDA_CHEXZERO_CHECKPOINT.",
    ),
    "mavl": ModelSpec(
        name="mavl",
        display_name="MAVL",
        source="hieuvmphan/CVPR2024_MAVL",
        license="MIT",
        gated=False,
        external_checkpoint_env="EDA_MAVL_CHECKPOINT",
        notes="Multi-Aspect Vision-Language CXR ResNet-50 encoder (CVPR 2024). Provide checkpoint path/URL/hf:// via --mavl-checkpoint or EDA_MAVL_CHECKPOINT.",
    ),
}

DEFAULT_MODELS: tuple[str, ...] = (
    "rad_dino",
    "biomedclip",
    "biovil_t",
    "medsiglip",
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
    without crushing low-range scans.
    """
    arr = np.asarray(pixels, dtype=np.float32)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"expected non-empty 2-D uint16 image, got shape {arr.shape}")
    lo, hi = np.percentile(arr, (lo_pct, hi_pct))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = float(arr.min()), float(arr.max())
    if hi > lo:
        return np.clip((arr - lo) / (hi - lo), 0.0, 1.0).astype(np.float32, copy=False)
    return np.zeros_like(arr, dtype=np.float32)


def uint16_to_rgb_pil(pixels: np.ndarray, *, lo_pct: float = 0.5, hi_pct: float = 99.5) -> Image.Image:
    """Convert raw 2-D uint16 CXR pixels into an 8-bit RGB PIL Image."""
    norm = uint16_to_unit_float(pixels, lo_pct=lo_pct, hi_pct=hi_pct)
    u8 = np.rint(norm * 255.0).astype(np.uint8)
    rgb = np.stack([u8, u8, u8], axis=-1)
    return Image.fromarray(rgb, mode="RGB")


def l2_normalize(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"expected 2-D embeddings matrix, got shape {arr.shape}")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return (arr / np.maximum(norms, eps)).astype(np.float32, copy=False)


def _resolve_checkpoint_file(spec_uri: str, *, hf_token: str | None = None) -> Path:
    """Resolve a local path, `hf://repo_id/filename[@rev]`, or HTTPS URL to a local file."""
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

    parsed = urlsplit(uri)
    if parsed.scheme in ("http", "https"):
        import requests

        if parsed.scheme != "https":
            raise ValueError(f"checkpoint URL must use https://, got {uri!r}")
        dst = Path(tempfile.gettempdir()) / f"radiant-eda-ckpt-{abs(hash(uri)) & 0xFFFFFFFF:08x}.pt"
        if not dst.is_file():
            with requests.get(uri, stream=True, timeout=180) as r:
                r.raise_for_status()
                with dst.open("wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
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
        imgs = [uint16_to_rgb_pil(a) for a in batch_u16]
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
        tensors = torch.stack([preprocess(uint16_to_rgb_pil(a)) for a in batch_u16]).to(device)
        with torch.inference_mode(), torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu", enabled=device.startswith("cuda")):
            feats = model.encode_image(tensors)
        return feats.detach().float().cpu().numpy()

    return _encode


def _build_medsiglip_extractor(device: str, *, hf_token: str | None) -> Callable[[Sequence[np.ndarray]], np.ndarray]:
    import torch
    from transformers import AutoModel, AutoProcessor

    repo = "google/medsiglip-448"
    token = hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HF_PIN_TOKEN") or None
    try:
        processor = AutoProcessor.from_pretrained(repo, token=token)
        model = AutoModel.from_pretrained(repo, token=token).to(device).eval()
    except Exception as exc:
        msg = str(exc)
        if any(tok in msg.lower() for tok in ("401", "403", "gated", "unauthorized", "access")):
            raise ModelUnavailableError(
                f"{repo} is gated (HAI-DEF license). Accept the terms on Hugging Face and set HF_TOKEN "
                f"(or HF_PIN_TOKEN) in your .env file. Underlying error: {msg[:200]}"
            ) from None
        raise

    def _encode(batch_u16: Sequence[np.ndarray]) -> np.ndarray:
        imgs = [uint16_to_rgb_pil(a) for a in batch_u16]
        inputs = processor(images=imgs, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device)
        with torch.inference_mode(), torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu", enabled=device.startswith("cuda")):
            feats = model.get_image_features(pixel_values=pixel_values)
        return feats.detach().float().cpu().numpy()

    return _encode


def _build_biovil_t_extractor(device: str, *, hf_token: str | None) -> Callable[[Sequence[np.ndarray]], np.ndarray]:
    """Load Microsoft BioViL-T image encoder directly from HuggingFace without legacy hi-ml pins."""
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

    # Strip known BioViL-T encoder prefixes (`encoder.encoder.*`, `encoder.*`, `module.*`).
    backbone_sd: dict[str, Any] = {}
    projector_sd: dict[str, Any] = {}
    for k, v in sd.items():
        clean = k[7:] if k.startswith("module.") else k
        if clean.startswith("encoder.encoder."):
            backbone_sd[clean[len("encoder.encoder.") :]] = v
        elif clean.startswith("encoder."):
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

    # Reconstruct BioViL-T's 1x1 conv MLP projector (2048 -> hidden -> 128) if present in checkpoint.
    projector: nn.Module | None = None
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

    # BioViL-T image preprocessing: resize shorter edge to 512, center crop 448x448, grayscale replicated to 3ch.
    preprocess = transforms.Compose([
        transforms.Resize(512, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(448),
        transforms.ToTensor(),
    ])

    def _encode(batch_u16: Sequence[np.ndarray]) -> np.ndarray:
        tensors = torch.stack([preprocess(uint16_to_rgb_pil(a)) for a in batch_u16]).to(device)
        with torch.inference_mode():
            x = backbone.conv1(tensors)
            x = backbone.bn1(x)
            x = backbone.relu(x)
            x = backbone.maxpool(x)
            x = backbone.layer1(x)
            x = backbone.layer2(x)
            x = backbone.layer3(x)
            x = backbone.layer4(x)  # (B, 2048, H', W')
            if projector is not None:
                proj_map = projector(x)  # (B, 128, H', W')
                feats = proj_map.mean(dim=(2, 3))
            else:
                feats = x.mean(dim=(2, 3))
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
            "Pass --chexzero-checkpoint <path|https://...|hf://...> or set EDA_CHEXZERO_CHECKPOINT."
        )
    import open_clip
    import torch

    ckpt_path = _resolve_checkpoint_file(checkpoint_uri, hf_token=hf_token)
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained=None)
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

    def _encode(batch_u16: Sequence[np.ndarray]) -> np.ndarray:
        tensors = torch.stack([preprocess(uint16_to_rgb_pil(a)) for a in batch_u16]).to(device)
        with torch.inference_mode(), torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu", enabled=device.startswith("cuda")):
            feats = model.encode_image(tensors)
        return feats.detach().float().cpu().numpy()

    return _encode


def _build_mavl_extractor(
    device: str, *, checkpoint_uri: str | None, hf_token: str | None
) -> Callable[[Sequence[np.ndarray]], np.ndarray]:
    if not checkpoint_uri:
        raise ModelUnavailableError(
            "MAVL checkpoints (e.g. checkpoint_full_46.pth) are hosted via github.com/hieuvmphan/CVPR2024_MAVL. "
            "Pass --mavl-checkpoint <path|https://...|hf://...> or set EDA_MAVL_CHECKPOINT."
        )
    import torch
    import torch.nn as nn
    from torchvision import models as tv_models
    from torchvision import transforms

    ckpt_path = _resolve_checkpoint_file(checkpoint_uri, hf_token=hf_token)
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = _extract_state_dict(raw)

    backbone = tv_models.resnet50(weights=None)
    backbone.fc = nn.Identity()

    backbone_sd: dict[str, Any] = {}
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
        if clean in backbone.state_dict() and tuple(v.shape) == tuple(backbone.state_dict()[clean].shape):
            backbone_sd[clean] = v

    loaded_ratio = len(backbone_sd) / max(1, len(backbone.state_dict()))
    if loaded_ratio < 0.8:
        raise RuntimeError(
            f"MAVL ResNet-50 checkpoint key mismatch (matched {loaded_ratio:.1%} of backbone keys; "
            f"sample ckpt keys={list(sd.keys())[:6]})"
        )
    backbone.load_state_dict(backbone_sd, strict=False)
    backbone = backbone.to(device).eval()

    preprocess = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

    def _encode(batch_u16: Sequence[np.ndarray]) -> np.ndarray:
        tensors = torch.stack([preprocess(uint16_to_rgb_pil(a)) for a in batch_u16]).to(device)
        with torch.inference_mode():
            feats = backbone(tensors)
        return feats.detach().float().cpu().numpy()

    return _encode


def build_extractor(
    model_name: str,
    *,
    device: str = "cuda",
    hf_token: str | None = None,
    checkpoints: dict[str, str] | None = None,
) -> Callable[[Sequence[np.ndarray]], np.ndarray]:
    """Instantiate a batched `uint16 -> float32 (B, D)` embedding extractor for ``model_name``."""
    ckpts = checkpoints or {}
    if model_name == "rad_dino":
        return _build_rad_dino_extractor(device)
    if model_name == "biomedclip":
        return _build_biomedclip_extractor(device)
    if model_name == "biovil_t":
        return _build_biovil_t_extractor(device, hf_token=hf_token)
    if model_name == "medsiglip":
        return _build_medsiglip_extractor(device, hf_token=hf_token)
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
) -> dict[str, Any]:
    """Load `<token>.npy` files in order, run ``model_name``, and return L2-normalized float32 embeddings."""
    import time

    t0 = time.perf_counter()
    try:
        encode_fn = build_extractor(model_name, device=device, hf_token=hf_token, checkpoints=checkpoints)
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
    chunks: list[np.ndarray] = []
    t_eval = time.perf_counter()
    for start in range(0, len(tokens), max(1, batch_size)):
        batch_tokens = tokens[start : start + max(1, batch_size)]
        batch_arrays = [np.load(npy_dir / f"{tok}.npy", allow_pickle=False) for tok in batch_tokens]
        vec = encode_fn(batch_arrays)
        chunks.append(np.asarray(vec, dtype=np.float32))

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
