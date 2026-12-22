"""RADiant reference miner: EmbeddingGemma-Biomed MAVL-lite (Variant C).

Multi-aspect vision-language + Tip-Adapter + domain-debiased linear classifier
built on ``google/embeddinggemma-biomed`` (440M text+vision backbone,
``audio_config=None``, BF16 on L40S / FP32 fallback) wrapped in RADiant's
single-image stateless ``ChestXRayClassifier`` contract.

Architecture & experiment report:
  ``radiant_sdk/docs/embeddinggemma-mavl-lite-experiment.md``

Weights directory (``/weights``):
  - Stripped ``google/embeddinggemma-biomed`` safetensors + JSON configs
    (audio encoder tensors and gate-g5-forbidden files removed; ~880 MB BF16).
  - ``prototypes.safetensors`` and ``mavl_config.json`` containing pre-computed
    MAVL multi-aspect text embeddings (``SearchQuery``, ``Document``, raw),
    domain-matched Tip-Adapter visual prototypes, domain-debiased L2 linear
    head weights, and 5%-clinic-prior calibration parameters.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from radiant_sdk.models.v1 import ChestXRayClassifier

DEFAULT_LABELS = ("tuberculosis", "silicosis", "pneumonia", "fibrosis")


def _l2_norm(x: np.ndarray, axis: int = -1) -> np.ndarray:
    norm = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(norm, 1e-12)


def _logsumexp_1d(x: np.ndarray, tau: float = 12.0) -> float:
    z = x * tau
    m = float(np.max(z))
    return float((m + np.log(np.mean(np.exp(z - m)))) / tau)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x))


class EmbeddingGemmaMAVLLite(ChestXRayClassifier):
    """MAVL-lite multi-aspect + Tip-Adapter + calibrated hybrid classifier."""

    labels: tuple[str, ...] = DEFAULT_LABELS

    def __init__(self) -> None:
        self.encoder = None
        self.device = "cpu"
        self.protos: dict[str, np.ndarray] = {}
        self.cfg: dict[str, Any] = {}
        self._model_labels: tuple[str, ...] = DEFAULT_LABELS

    # ── loading ─────────────────────────────────────────────────────────────

    def load_model(self, weights_dir: Path, device: str) -> None:
        import torch
        from PIL import Image
        from sentence_transformers import SentenceTransformer

        wdir = Path(weights_dir)
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

        self.device = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
        dtype = (
            torch.bfloat16
            if (self.device == "cuda" and torch.cuda.is_bf16_supported())
            else torch.float32
        )

        # Load MAVL prototypes & calibration checkpoint
        self.load_model_checkpoint(wdir / "prototypes.safetensors")
        cfg_path = wdir / "mavl_config.json"
        if cfg_path.exists():
            self.cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            self._model_labels = tuple(self.cfg.get("labels", DEFAULT_LABELS))

        # Load stripped EmbeddingGemma-Biomed strictly offline (no audio tower)
        self.encoder = SentenceTransformer(
            str(wdir),
            device=self.device,
            local_files_only=True,
            model_kwargs={"dtype": dtype, "local_files_only": True},
            config_kwargs={"audio_config": None},
        )
        self.encoder.eval()

        max_soft_tokens = int(self.cfg.get("max_soft_tokens", 280))
        try:
            proc = self.encoder[0].tokenizer
            if hasattr(proc, "image_processor") and hasattr(proc.image_processor, "max_soft_tokens"):
                proc.image_processor.max_soft_tokens = max_soft_tokens
        except Exception:
            pass

        # Warm up CUDA kernels so the first scored request has steady latency
        dummy = Image.fromarray(np.zeros((256, 256, 3), dtype=np.uint8), mode="RGB")
        with torch.inference_mode():
            _ = self.encoder.encode(
                {"image": dummy},
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )

    def load_model_checkpoint(self, path: Path) -> None:
        from safetensors.numpy import load_file

        raw = load_file(str(path))
        self.protos = {k: np.asarray(v, dtype=np.float32) for k, v in raw.items()}

    # ── 16-bit CXR preprocessing ────────────────────────────────────────────

    @staticmethod
    def _preprocess_uint16(image: np.ndarray):
        from PIL import Image

        if image.ndim != 2:
            raise ValueError(f"expected a 2-D uint16 grayscale image, got shape {image.shape}")
        arr = np.asarray(image, dtype=np.float32)
        lo = float(np.percentile(arr, 0.5))
        hi = float(np.percentile(arr, 99.5))
        if hi - lo < 1e-6:
            lo, hi = float(arr.min()), float(arr.max())
        if hi - lo < 1e-6:
            u8 = np.zeros(arr.shape, dtype=np.uint8)
        else:
            norm = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
            u8 = np.round(norm * 255.0).astype(np.uint8)
        return Image.fromarray(u8, mode="L").convert("RGB")

    # ── stateless single-image scoring ──────────────────────────────────────

    def _score_embedding(self, emb: np.ndarray) -> np.ndarray:
        """Compute calibrated probabilities for self._model_labels in pure float32 NumPy."""
        emb = _l2_norm(emb.astype(np.float32).reshape(1, -1))[0]
        labels = self._model_labels
        prefix_modes = tuple(self.cfg.get("prefix_modes", ("search_query", "document", "raw")))
        tau = float(self.cfg.get("tau", 12.0))
        neg_w = float(self.cfg.get("neg_weight", 0.35))
        comp_w = float(self.cfg.get("competing_weight", 0.20))
        beta_tip = float(self.cfg.get("beta_tip", 12.0))
        variant = str(self.cfg.get("active_variant", "variant_c"))

        # 1. MAVL multi-aspect text similarity scores
        pos_txt = np.zeros(len(labels), dtype=np.float32)
        neg_txt = np.zeros(len(labels), dtype=np.float32)
        for pm in prefix_modes:
            for j, lbl in enumerate(labels):
                p_mat = self.protos[f"text.{pm}.{lbl}.positive"]
                n_mat = self.protos[f"text.{pm}.{lbl}.negative"]
                sim_p = p_mat @ emb
                sim_n = n_mat @ emb
                s_p = 0.60 * _logsumexp_1d(sim_p, tau=tau) + 0.40 * float(sim_p.mean())
                pos_txt[j] += s_p / len(prefix_modes)
                neg_txt[j] += float(sim_n.mean()) / len(prefix_modes)

        raw_txt = np.zeros(len(labels), dtype=np.float32)
        for j in range(len(labels)):
            others = [k for k in range(len(labels)) if k != j]
            comp_max = float(np.max(pos_txt[others])) if others else 0.0
            raw_txt[j] = pos_txt[j] - neg_w * neg_txt[j] - comp_w * (comp_max - pos_txt[j])

        if variant == "variant_a":
            logits = raw_txt * self.protos["cal.a.scale"] + self.protos["cal.a.bias"]
            return _sigmoid(logits)

        # 2. Tip-Adapter visual prototype scores
        pos_vis = np.zeros(len(labels), dtype=np.float32)
        neg_vis = np.zeros(len(labels), dtype=np.float32)
        for j, lbl in enumerate(labels):
            c_pos = float((self.protos[f"visual.{lbl}.pos_centroid"] @ emb).reshape(-1)[0])
            c_neg = float((self.protos[f"visual.{lbl}.neg_centroid"] @ emb).reshape(-1)[0])
            ex_sim = _logsumexp_1d(self.protos[f"visual.{lbl}.pos_exemplars"] @ emb, tau=beta_tip)
            pos_vis[j] = 0.55 * c_pos + 0.45 * ex_sim
            neg_vis[j] = c_neg

        raw_vis = np.zeros(len(labels), dtype=np.float32)
        for j in range(len(labels)):
            others = [k for k in range(len(labels)) if k != j]
            comp_max = float(np.max(pos_vis[others])) if others else 0.0
            raw_vis[j] = pos_vis[j] - neg_vis[j] - 0.15 * (comp_max - pos_vis[j])

        z_txt = (raw_txt - self.protos["norm.txt_mu"]) / self.protos["norm.txt_sd"]
        z_vis = (raw_vis - self.protos["norm.vis_mu"]) / self.protos["norm.vis_sd"]

        if variant == "variant_b":
            alpha = self.protos["cal.b.alpha_text"]
            fused = alpha * z_txt + (1.0 - alpha) * z_vis
            logits = fused * self.protos["cal.b.scale"] + self.protos["cal.b.bias"]
            return _sigmoid(logits)

        # 3. Domain-debiased Hybrid MAVL-lite + Ridge fusion (variant_c)
        raw_lin = self.protos["linear.weight"] @ emb + self.protos["linear.bias"]
        z_lin = (raw_lin - self.protos["norm.lin_mu"]) / self.protos["norm.lin_sd"]
        fused = (
            self.protos["cal.c.w_txt"] * z_txt
            + self.protos["cal.c.w_vis"] * z_vis
            + self.protos["cal.c.w_lin"] * z_lin
        )
        logits = fused * self.protos["cal.c.scale"] + self.protos["cal.c.bias"]
        return _sigmoid(logits)

    def predict(self, image: np.ndarray) -> Any:
        import torch

        if self.encoder is None:
            raise RuntimeError("load_model must be called before predict")
        pil_rgb = self._preprocess_uint16(image)
        with torch.inference_mode():
            emb = self.encoder.encode(
                {"image": pil_rgb},
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        return self._score_embedding(np.asarray(emb, dtype=np.float32))

    def map_to_labels(self, raw: Any) -> dict[str, float]:
        arr = np.asarray(raw, dtype=np.float64).reshape(-1)
        by_name = {lbl: float(np.clip(arr[i], 0.0, 1.0)) for i, lbl in enumerate(self._model_labels)}
        return {lbl: by_name.get(lbl, 0.0) for lbl in self.labels}
