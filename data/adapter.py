"""Label extraction, PNG metadata stripping to bare uint16 .npy, opaque IDs, and secret shuffles.

Runs ONLY on the trusted validator host (e.g. inside RAM tmpfs on the Hippius CVM).
Nothing in this module ever places labels, findings, or DataHive IDs onto a Modal Volume.
"""

from __future__ import annotations

import hashlib
import hmac
import io
import random
import secrets
import warnings
from typing import Any, Iterable, Sequence

import numpy as np
from PIL import Image, UnidentifiedImageError

from radiant_sdk.png_codec import encode_uint16_png

DEFAULT_POSITIVE_CERTAINTY = ("definite", "probable")
NO_FINDING_CONDITIONS = frozenset({"normal", "no finding", "no findings"})
INACTIVE_STATUSES = frozenset({"previous", "resolved"})


class InvalidImageError(ValueError):
    """Raised when a downloaded PNG is corrupt, unreadable, or cannot become a 2-D uint16 array."""


def positives_from_findings(
    findings: Iterable[dict[str, Any]],
    *,
    positive_certainty: Sequence[str] = DEFAULT_POSITIVE_CERTAINTY,
) -> set[str]:
    """Extract normalized active positive condition names per the DataHive v1 spec.

    Spec rule: certainty in ``positive_certainty`` (default ``definite`` or ``probable``)
    counts as positive; ``possible`` does not. ``previous``/``resolved`` and ``normal``/
    ``no finding`` are excluded.
    """
    allowed = {c.strip().lower() for c in positive_certainty}
    out: set[str] = set()
    for f in findings or ():
        if not isinstance(f, dict):
            continue
        certainty = str(f.get("certainty", "definite")).strip().lower()
        if certainty not in allowed:
            continue
        status = str(f.get("status", "")).strip().lower()
        if status in INACTIVE_STATUSES:
            continue
        cond = str(f.get("condition", "")).strip().lower()
        if cond and cond not in NO_FINDING_CONDITIONS:
            out.add(cond)
    return out


def extract_labels(
    findings: Iterable[dict[str, Any]],
    manifest_labels: Sequence[str],
    *,
    positive_certainty: Sequence[str] = DEFAULT_POSITIVE_CERTAINTY,
) -> dict[str, int]:
    """Map DataHive findings onto the campaign's manifest labels as binary {label: 0|1}."""
    positives = positives_from_findings(findings, positive_certainty=positive_certainty)
    return {lbl: int(lbl in positives) for lbl in manifest_labels}


def decode_strip_uint16(raw_png: bytes) -> tuple[np.ndarray, bytes]:
    """Decode a PNG and serialize ONLY bare 2-D uint16 pixel values as a .npy buffer.

    All PNG ancillary chunks (tEXt, iTXt, zTXt), EXIF, ICC profiles, DICOM tags,
    and report text are completely discarded — only raw pixel intensities survive.
    """
    if not raw_png:
        raise InvalidImageError("empty image payload")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw_png)) as img:
                img.load()
                arr = np.asarray(img)
    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ) as exc:
        raise InvalidImageError(f"cannot decode PNG: {exc}") from None

    if arr.ndim == 3:
        if arr.shape[2] == 1:
            arr = arr[..., 0]
        elif arr.shape[2] in (3, 4):
            arr = np.rint(arr[..., :3].astype(np.float64).mean(axis=2))
        else:
            raise InvalidImageError(f"unsupported channel count: {arr.shape}")
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise InvalidImageError(f"expected non-empty 2-D image, got shape {arr.shape}")

    if arr.dtype == np.uint16:
        pixels = np.ascontiguousarray(arr, dtype=np.uint16)
    elif arr.dtype == np.uint8:
        pixels = np.ascontiguousarray(arr, dtype=np.uint16)
    elif np.issubdtype(arr.dtype, np.integer):
        lo, hi = int(arr.min()), int(arr.max())
        if lo < 0 or hi > 65535:
            raise InvalidImageError(f"integer pixels out of uint16 range: [{lo}, {hi}]")
        pixels = np.ascontiguousarray(arr, dtype=np.uint16)
    elif np.issubdtype(arr.dtype, np.floating):
        if not np.isfinite(arr).all():
            raise InvalidImageError("non-finite pixel values")
        lo, hi = float(arr.min()), float(arr.max())
        if lo < 0.0 or hi > 65535.0:
            raise InvalidImageError(f"float pixels out of uint16 range: [{lo}, {hi}]")
        pixels = np.ascontiguousarray(np.rint(arr), dtype=np.uint16)
    else:
        raise InvalidImageError(f"unsupported pixel dtype: {arr.dtype}")

    buf = io.BytesIO()
    np.save(buf, pixels, allow_pickle=False)
    return pixels, buf.getvalue()


def decode_strip_uint16_png(raw_png: bytes) -> tuple[np.ndarray, bytes]:
    """Decode a PNG and re-encode ONLY bare 2-D uint16 pixel values as a metadata-free 16-bit PNG.

    Used by ``ChestXRayClassifier`` single-image ``/inference`` rounds where the Coordinator CPU Sandbox
    relays base64-encoded PNGs one at a time to each miner's ``/inference`` endpoint.
    Because the image is decoded to raw uint16 pixels and re-encoded with ONLY ``IHDR``,
    ``IDAT``, and ``IEND`` chunks, all ancillary chunks (``tEXt``, ``iTXt``, ``zTXt``,
    ``eXIf``, ``iCCP``, ``pHYs``, DICOM tags, report text) are completely discarded.
    """
    pixels, _ = decode_strip_uint16(raw_png)
    try:
        png_bytes = encode_uint16_png(pixels)
    except ValueError as exc:
        raise InvalidImageError(f"cannot encode stripped uint16 PNG: {exc}") from None
    return pixels, png_bytes


def random_volume_token() -> str:
    """Random 128-bit hex token for naming `<token>.npy` on the per-round Modal Volume."""
    return secrets.token_hex(16)


def opaque_item_id(filename: str, hmac_secret: str) -> str:
    """Keyed HMAC-SHA256 of a DataHive filename for R8 public audit evidence.

    Cannot be inverted back to the DataHive filename or linked across secrets.
    """
    if not hmac_secret:
        raise ValueError("audit_hmac_secret is required")
    return hmac.new(hmac_secret.encode("utf-8"), filename.encode("utf-8"), hashlib.sha256).hexdigest()


def sandbox_order_seed(shuffle_secret: str, draw_id: int, submission_id: int) -> str:
    """Per-sandbox pseudorandom order seed derived from a validator secret.

    Safe to pass to ``radiant_sdk.harness --order-seed``: reveals nothing about
    ``shuffle_secret`` or about other sandboxes' orderings.
    """
    if not shuffle_secret:
        raise ValueError("shuffle_secret is required")
    msg = f"radiant-order-v1:{draw_id}:{submission_id}".encode("utf-8")
    return hmac.new(shuffle_secret.encode("utf-8"), msg, hashlib.sha256).hexdigest()


def permute_with_seed(items: Sequence[Any], order_seed: str) -> list[Any]:
    """Deterministic permutation of ``items`` keyed by ``order_seed``."""
    out = list(items)
    rng = random.Random(int(order_seed, 16) if _is_hex(order_seed) else order_seed)
    rng.shuffle(out)
    return out


def _is_hex(s: str) -> bool:
    if not s:
        return False
    try:
        int(s, 16)
        return True
    except ValueError:
        return False
