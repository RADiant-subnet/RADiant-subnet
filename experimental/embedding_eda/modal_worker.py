"""Modal serverless GPU worker for extracting CXR embeddings from an ephemeral Modal Volume v2.

Privacy & operational guarantees:
  - Recycles `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`, and `RADIANT_MODAL_ENVIRONMENT` from
    the owner validator's `.env` file (zero separate Modal config needed).
  - Uploads ONLY bare metadata-stripped `<32hex>.npy` pixel files to an ephemeral
    Modal Volume v2 (`version=2`), enforcing `assert_volume_is_label_free` before and after upload.
  - Mounts the ephemeral Volume **read-only** at `/inputs` inside the GPU container.
  - Never passes DataHive API keys, filenames, or clinical labels into Modal.
  - Keeps top-level imports strictly free of `data.*` / validator modules so Modal containers
    can import this module cleanly with only `experimental` mounted.
  - Always deletes the ephemeral Modal Volume v2 in a `finally` block (unless `--keep-volume`).
"""

from __future__ import annotations

import io
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np

from .models import MODEL_REGISTRY, extract_model_embeddings_from_dir

if TYPE_CHECKING:
    from data.round_volume import VolumeBackend

logger = logging.getLogger("radiant.eda.modal")

MODAL_APP_NAME = "radiant-embedding-eda"
DEFAULT_MODAL_GPU = "L40S"
DEFAULT_MODAL_TIMEOUT_S = 3600

try:
    import modal as _modal
except ImportError:  # pragma: no cover - modal is installed in repo venv and remote containers
    _modal = None

if _modal is not None:
    EDA_IMAGE = (
        _modal.Image.debian_slim(python_version="3.12")
        .pip_install(
            "torch==2.7.1",
            "torchvision==0.22.1",
            "numpy==2.2.6",
            "pillow==11.3.0",
            "transformers==5.27.1",
            "accelerate==1.16.0",
            "timm==1.0.32",
            "open-clip-torch==4.3.0",
            "torchxrayvision==1.5.7",
            "huggingface-hub==2.7.0",
            "safetensors==0.8.0",
            "einops==0.8.1",
            "requests==2.32.3",
            "sentencepiece==0.2.3",
            "protobuf==7.37.0",
            "gdown==6.5.2",
        )
        .add_local_python_source("experimental")
    )

    app = _modal.App(MODAL_APP_NAME)

    @app.function(image=EDA_IMAGE, gpu=DEFAULT_MODAL_GPU, memory=32768, timeout=DEFAULT_MODAL_TIMEOUT_S)
    def extract_single_model_remote(
        model_name: str,
        tokens: list[str],
        batch_size: int = 32,
        checkpoints: dict[str, str] | None = None,
        model_overrides: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        res = extract_model_embeddings_from_dir(
            model_name,
            npy_dir=Path("/inputs"),
            tokens=tokens,
            batch_size=batch_size,
            device=device,
            hf_token=os.environ.get("HF_TOKEN") or None,
            checkpoints=checkpoints,
            model_overrides=model_overrides,
        )
        embeddings = res.pop("embeddings", None)
        npz_bytes: bytes | None = None
        if embeddings is not None and res["status"] == "ok":
            buf = io.BytesIO()
            np.savez_compressed(buf, embeddings=embeddings.astype(np.float32), tokens=np.array(tokens))
            npz_bytes = buf.getvalue()
        res["npz_bytes"] = npz_bytes
        res["gpu_observed"] = gpu_name
        return res
else:  # pragma: no cover
    EDA_IMAGE = None
    app = None
    extract_single_model_remote = None


def save_embedding_npz(path: Path, embeddings: np.ndarray, tokens: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, embeddings=np.asarray(embeddings, dtype=np.float32), tokens=np.array(list(tokens)))


def load_embedding_npz(path: Path) -> tuple[np.ndarray, list[str]]:
    with np.load(path, allow_pickle=False) as data:
        emb = np.asarray(data["embeddings"], dtype=np.float32)
        toks = [str(t) for t in data["tokens"].tolist()]
    return emb, toks


def run_modal_embedding_extraction(
    *,
    npy_dir: Path,
    tokens: Sequence[str],
    models: Sequence[str],
    embeddings_dir: Path,
    gpu: str = DEFAULT_MODAL_GPU,
    batch_size: int = 32,
    timeout_s: int = DEFAULT_MODAL_TIMEOUT_S,
    modal_environment: str = "",
    hf_token: str = "",
    checkpoints: dict[str, str] | None = None,
    model_overrides: dict[str, str] | None = None,
    keep_volume: bool = False,
    resume: bool = True,
    volume_backend: VolumeBackend | None = None,
) -> dict[str, dict[str, Any]]:
    """Upload bare uint16 `.npy` files to an ephemeral Modal Volume v2 and extract embeddings per model."""
    embeddings_dir = Path(embeddings_dir)
    embeddings_dir.mkdir(parents=True, exist_ok=True)
    token_list = list(tokens)
    ckpts = {k: v for k, v in (checkpoints or {}).items() if v}
    overrides = {k: v for k, v in (model_overrides or {}).items() if v}

    results: dict[str, dict[str, Any]] = {}
    pending_models: list[str] = []
    for name in models:
        spec = MODEL_REGISTRY[name]
        out_path = embeddings_dir / f"{name}.npz"
        if resume and out_path.is_file():
            emb, saved_tokens = load_embedding_npz(out_path)
            if saved_tokens == token_list and emb.shape[0] == len(token_list):
                logger.info("Reusing cached embeddings for %s (%s) from %s", name, emb.shape, out_path)
                results[name] = {
                    "model": name,
                    "status": "ok",
                    "cached": True,
                    "dim": int(emb.shape[1]) if emb.ndim == 2 else 0,
                    "count": int(emb.shape[0]),
                    "path": str(out_path),
                }
                continue
        # Fail-fast locally before paying for a Modal GPU cold start when required credentials/checkpoints are absent.
        if spec.external_checkpoint_env:
            ckpt_val = ckpts.get(name, "").strip()
            if not ckpt_val:
                logger.info("Skipping %s (no checkpoint configured; set %s or pass --%s-checkpoint).", name, spec.external_checkpoint_env, name)
                results[name] = {
                    "model": name,
                    "status": "skipped",
                    "reason": f"Requires checkpoint URI (https://, gdrive://<id>, or hf://) via --{name}-checkpoint or {spec.external_checkpoint_env}.",
                    "dim": 0,
                    "count": 0,
                }
                continue
            if not (ckpt_val.startswith("https://") or ckpt_val.startswith("hf://") or ckpt_val.startswith("gdrive://")):
                raise ValueError(
                    f"Modal worker requires an https:// URL, gdrive://<id>, or hf:// URI for {name} checkpoint, got local/unsupported path {ckpt_val!r}"
                )
        if spec.gated and not hf_token:
            logger.info("Skipping gated model %s (no HF_TOKEN / HF_PIN_TOKEN set in environment).", name)
            results[name] = {
                "model": name,
                "status": "skipped",
                "reason": f"{spec.source} is gated; accept terms on Hugging Face and set HF_TOKEN (or HF_PIN_TOKEN) in .env.",
                "dim": 0,
                "count": 0,
            }
            continue
        pending_models.append(name)

    if not pending_models:
        return results

    if _modal is None or app is None or extract_single_model_remote is None:
        raise RuntimeError("The `modal` package is required to run remote GPU embedding extraction.")

    # Local-only imports so remote Modal containers never need validator/data modules on PYTHONPATH.
    from data.round_volume import MODAL_VOLUME_VERSION, ModalVolumeBackend, assert_volume_is_label_free

    from .datahive_fetch import make_run_volume_name

    # Prepare strict label-free `<token>.npy` upload map and verify before touching Modal.
    staged_files: dict[str, Path] = {}
    for tok in token_list:
        local_path = npy_dir / f"{tok}.npy"
        if not local_path.is_file():
            raise FileNotFoundError(f"missing staged pixel file: {local_path}")
        staged_files[f"{tok}.npy"] = local_path
    expected_tokens = set(token_list)
    assert_volume_is_label_free(sorted(staged_files.keys()), expected_tokens)

    backend = volume_backend or ModalVolumeBackend(environment_name=modal_environment)
    volume_name = make_run_volume_name()
    logger.info(
        "Uploading %d label-free uint16 .npy studies to ephemeral Modal Volume v2 %s...",
        len(staged_files),
        volume_name,
    )
    try:
        remote_listing = backend.upload_files(volume_name, staged_files)
        assert_volume_is_label_free(remote_listing, expected_tokens)

        vol = _modal.Volume.from_name(
            volume_name,
            create_if_missing=False,
            version=MODAL_VOLUME_VERSION,
            environment_name=modal_environment or None,
        )

        with app.run(environment_name=modal_environment or None):
            for name in pending_models:
                spec = MODEL_REGISTRY[name]
                logger.info("Running %s (%s) on Modal GPU=%s...", spec.display_name, spec.source, gpu)
                secrets_list = (
                    [_modal.Secret.from_dict({"HF_TOKEN": hf_token})]
                    if (hf_token and (spec.gated or ckpts.get(name, "").startswith("hf://")))
                    else []
                )
                remote_fn = extract_single_model_remote.with_options(
                    gpu=gpu,
                    timeout=timeout_s,
                    volumes={"/inputs": vol.read_only()},
                    secrets=secrets_list,
                )
                try:
                    res = remote_fn.remote(
                        model_name=name,
                        tokens=token_list,
                        batch_size=batch_size,
                        checkpoints=ckpts,
                        model_overrides=overrides,
                    )
                except Exception as exc:
                    logger.exception("Modal extraction failed for %s", name)
                    results[name] = {
                        "model": name,
                        "status": "error",
                        "reason": str(exc)[:300],
                        "dim": 0,
                        "count": 0,
                    }
                    continue

                npz_bytes = res.pop("npz_bytes", None)
                if res.get("status") == "ok" and npz_bytes:
                    out_path = embeddings_dir / f"{name}.npz"
                    out_path.write_bytes(npz_bytes)
                    res["path"] = str(out_path)
                    logger.info(
                        "Extracted %s: shape=(%d, %d), gpu=%s, load=%.1fs, eval=%.1fs",
                        name,
                        res["count"],
                        res["dim"],
                        res.get("gpu_observed"),
                        res.get("load_s", 0.0),
                        res.get("eval_s", 0.0),
                    )
                else:
                    logger.warning("Model %s %s: %s", name, res.get("status"), res.get("reason"))
                results[name] = res
    finally:
        if not keep_volume:
            try:
                backend.delete_volume(volume_name)
                logger.info("Deleted ephemeral Modal Volume v2 %s.", volume_name)
            except Exception:
                logger.exception("Failed to delete ephemeral Modal Volume %s", volume_name)

    return results
