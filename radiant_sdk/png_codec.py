"""Metadata-free 16-bit grayscale PNG encoder & decoder (stdlib + NumPy, optional Pillow).

Runs inside the hermetic parent harness venv (``/opt/radiant-venv``), the lightweight
CPU coordinator sandbox, the validator host, and production ``radiant-sdk serve``
deployments without requiring extra third-party dependencies.

Design guarantees:
  - ``encode_uint16_png`` emits ONLY ``IHDR``, ``IDAT``, and ``IEND`` chunks
    (zero ``tEXt``, ``iTXt``, ``zTXt``, ``eXIf``, ``iCCP``, or ``tIME`` chunks).
  - ``decode_png_uint16`` validates the PNG signature, chunk CRCs, pixel-count
    decompression-bomb cap, and outputs a contiguous 2-D ``np.uint16`` array.
  - Supports base64 strings (with or without ``data:image/png;base64,`` URI prefix).
"""

from __future__ import annotations

import base64
import binascii
import io
import struct
import warnings
import zlib

import numpy as np

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
# Matches Pillow's default decompression-bomb ceiling (~89.5 MP).
MAX_IMAGE_PIXELS = 89_478_485
# Hard cap on raw PNG bytes accepted over HTTP /IPC (64 MB covers even large 16-bit CXRs).
MAX_PNG_BYTES = 64_000_000


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type)
    crc = zlib.crc32(data, crc) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def encode_uint16_png(pixels: np.ndarray, *, compress_level: int = 1) -> bytes:
    """Encode a 2-D ``uint16`` grayscale array into a strictly metadata-free 16-bit PNG."""
    arr = np.asarray(pixels)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"expected non-empty 2-D uint16 array, got shape {arr.shape}")
    if arr.dtype != np.uint16:
        raise ValueError(f"expected uint16 array, got dtype {arr.dtype}")
    h, w = int(arr.shape[0]), int(arr.shape[1])
    if h * w > MAX_IMAGE_PIXELS:
        raise ValueError(f"image exceeds maximum pixel count ({h}x{w} > {MAX_IMAGE_PIXELS})")

    # PNG stores 16-bit samples in big-endian byte order with 1 leading filter byte (0 = None) per row.
    be = np.ascontiguousarray(arr, dtype=">u2").view(np.uint8).reshape(h, w * 2)
    raw = np.empty((h, w * 2 + 1), dtype=np.uint8)
    raw[:, 0] = 0  # filter type 0 (None)
    raw[:, 1:] = be

    ihdr = struct.pack(">IIBBBBB", w, h, 16, 0, 0, 0, 0)
    idat = zlib.compress(raw.tobytes(), level=compress_level)
    png_bytes = PNG_SIGNATURE + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", idat) + _png_chunk(b"IEND", b"")
    if len(png_bytes) > MAX_PNG_BYTES:
        raise ValueError(
            f"encoded PNG exceeds MAX_PNG_BYTES ({len(png_bytes)} > {MAX_PNG_BYTES})"
        )
    return png_bytes


def _unfilter_scanlines(raw: bytes, height: int, row_bytes: int, bpp: int) -> np.ndarray:
    """Undo standard PNG scanline filters (0=None, 1=Sub, 2=Up, 3=Average, 4=Paeth)."""
    stride = row_bytes + 1
    if len(raw) != height * stride:
        raise ValueError(f"unexpected decompressed PNG length: got {len(raw)}, expected {height * stride}")
    src = np.frombuffer(raw, dtype=np.uint8).reshape(height, stride)
    filters = src[:, 0]
    data = src[:, 1:]
    # Fast path: all rows use filter 0 (None) — true for every RADiant-stripped PNG!
    if np.all(filters == 0):
        return np.ascontiguousarray(data)

    out = np.zeros((height, row_bytes), dtype=np.uint8)
    for y in range(height):
        f = int(filters[y])
        row = data[y]
        if f == 0:
            out[y] = row
        elif f == 1:  # Sub
            cur = bytearray(row)
            for x in range(bpp, row_bytes):
                cur[x] = (cur[x] + cur[x - bpp]) & 0xFF
            out[y] = np.frombuffer(cur, dtype=np.uint8)
        elif f == 2:  # Up
            if y == 0:
                out[y] = row
            else:
                out[y] = (row.astype(np.uint16) + out[y - 1].astype(np.uint16)).astype(np.uint8)
        elif f == 3:  # Average
            cur = bytearray(row)
            prev = out[y - 1] if y > 0 else None
            for x in range(row_bytes):
                a = cur[x - bpp] if x >= bpp else 0
                b = int(prev[x]) if prev is not None else 0
                cur[x] = (cur[x] + ((a + b) >> 1)) & 0xFF
            out[y] = np.frombuffer(cur, dtype=np.uint8)
        elif f == 4:  # Paeth
            cur = bytearray(row)
            prev = out[y - 1] if y > 0 else None
            for x in range(row_bytes):
                a = cur[x - bpp] if x >= bpp else 0
                b = int(prev[x]) if prev is not None else 0
                c = int(prev[x - bpp]) if (prev is not None and x >= bpp) else 0
                p = a + b - c
                pa = abs(p - a)
                pb = abs(p - b)
                pc = abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                cur[x] = (cur[x] + pr) & 0xFF
            out[y] = np.frombuffer(cur, dtype=np.uint8)
        else:
            raise ValueError(f"unsupported PNG filter type {f} at row {y}")
    return out


class _UnsupportedPngModeError(ValueError):
    """Raised when a valid PNG uses a mode (e.g. interlaced or paletted) that requires Pillow."""


def _decode_png_pure_python(raw_png: bytes) -> np.ndarray:
    """Decode an uncompressed/zlib PNG (8/16-bit grayscale or RGB/RGBA, non-interlaced) using stdlib + NumPy."""
    if not raw_png.startswith(PNG_SIGNATURE):
        raise ValueError("invalid PNG signature")
    pos = len(PNG_SIGNATURE)
    width = height = bit_depth = color_type = interlace = -1
    idat_parts: list[bytes] = []
    saw_iend = False
    while pos < len(raw_png):
        if pos + 12 > len(raw_png):
            raise ValueError("truncated PNG chunk")
        length = struct.unpack(">I", raw_png[pos : pos + 4])[0]
        ctype = raw_png[pos + 4 : pos + 8]
        cdata_start = pos + 8
        cdata_end = cdata_start + length
        if cdata_end + 4 > len(raw_png):
            raise ValueError(f"truncated PNG chunk {ctype!r}")
        cdata = raw_png[cdata_start:cdata_end]
        expected_crc = struct.unpack(">I", raw_png[cdata_end : cdata_end + 4])[0]
        actual_crc = zlib.crc32(cdata, zlib.crc32(ctype)) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise ValueError(f"CRC mismatch in PNG chunk {ctype!r}")
        pos = cdata_end + 4

        if ctype == b"IHDR":
            if length != 13:
                raise ValueError("invalid IHDR chunk length")
            width, height, bit_depth, color_type, compression, flt, interlace = struct.unpack(">IIBBBBB", cdata)
            if width <= 0 or height <= 0:
                raise ValueError(f"invalid PNG dimensions {width}x{height}")
            if width * height > MAX_IMAGE_PIXELS:
                raise ValueError(f"image exceeds maximum pixel count ({width}x{height} > {MAX_IMAGE_PIXELS})")
            if compression != 0 or flt != 0:
                raise ValueError("unsupported PNG compression or filter method")
            if interlace != 0:
                raise _UnsupportedPngModeError("interlaced PNGs require Pillow")
        elif ctype == b"IDAT":
            idat_parts.append(cdata)
        elif ctype == b"IEND":
            saw_iend = True
            break

    if width <= 0 or height <= 0 or not idat_parts or not saw_iend:
        raise ValueError("incomplete PNG stream")
    channels_map = {0: 1, 2: 3, 4: 2, 6: 4}
    if color_type not in channels_map or bit_depth not in (8, 16):
        raise _UnsupportedPngModeError(f"unsupported PNG color_type={color_type} bit_depth={bit_depth}")
    channels = channels_map[color_type]
    bytes_per_sample = bit_depth // 8
    bpp = channels * bytes_per_sample
    row_bytes = width * bpp
    expected_decompressed = height * (row_bytes + 1)

    decomp = zlib.decompressobj()
    buf = bytearray()
    try:
        for part in idat_parts:
            chunk = decomp.decompress(part, expected_decompressed + 1 - len(buf))
            buf.extend(chunk)
            if len(buf) > expected_decompressed:
                raise ValueError("decompressed PNG exceeds expected dimensions")
        buf.extend(decomp.flush())
    except zlib.error as exc:
        raise ValueError(f"corrupt PNG zlib stream: {exc}") from None
    if not decomp.eof:
        raise ValueError("truncated PNG zlib stream: missing end-of-stream marker")
    if len(buf) != expected_decompressed:
        raise ValueError(f"decompressed PNG size mismatch ({len(buf)} != {expected_decompressed})")

    pixels_u8 = _unfilter_scanlines(bytes(buf), height, row_bytes, bpp)
    if bit_depth == 16:
        arr = pixels_u8.view(">u2").reshape(height, width, channels).astype(np.uint16, copy=False)
    else:
        arr = pixels_u8.reshape(height, width, channels).astype(np.uint16)

    if channels == 1:
        return np.ascontiguousarray(arr[..., 0], dtype=np.uint16)
    if channels == 2:
        return np.ascontiguousarray(arr[..., 0], dtype=np.uint16)
    # RGB / RGBA -> luminance-mean grayscale matching data/adapter.py:decode_strip_uint16
    return np.ascontiguousarray(np.rint(arr[..., :3].astype(np.float64).mean(axis=2)), dtype=np.uint16)


def decode_png_uint16(raw_png: bytes) -> np.ndarray:
    """Decode PNG bytes into a contiguous 2-D ``np.uint16`` grayscale array."""
    if not isinstance(raw_png, (bytes, bytearray)) or not raw_png:
        raise ValueError("empty PNG payload")
    if len(raw_png) > MAX_PNG_BYTES:
        raise ValueError(f"PNG payload exceeds {MAX_PNG_BYTES} bytes")
    raw = bytes(raw_png)

    # Try pure-Python decoder first for our standard 16-bit grayscale PNGs (fast & zero-dep),
    # falling back to Pillow ONLY for valid exotic PNG color/interlace modes (never for CRC/bomb errors).
    try:
        return _decode_png_pure_python(raw)
    except _UnsupportedPngModeError as primary_exc:
        try:
            from PIL import Image, UnidentifiedImageError
        except ImportError:
            raise primary_exc from None
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(io.BytesIO(raw)) as img:
                    img.load()
                    arr = np.asarray(img)
        except (
            UnidentifiedImageError,
            OSError,
            ValueError,
            Image.DecompressionBombError,
            Image.DecompressionBombWarning,
        ) as exc:
            raise ValueError(f"cannot decode PNG: {exc}") from None

        if arr.ndim == 3:
            if arr.shape[2] == 1:
                arr = arr[..., 0]
            elif arr.shape[2] in (3, 4):
                arr = np.rint(arr[..., :3].astype(np.float64).mean(axis=2))
            else:
                raise ValueError(f"unsupported channel count: {arr.shape}")
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError(f"expected non-empty 2-D image, got shape {arr.shape}")
        if arr.shape[0] * arr.shape[1] > MAX_IMAGE_PIXELS:
            raise ValueError(f"image exceeds maximum pixel count ({arr.shape[0]}x{arr.shape[1]} > {MAX_IMAGE_PIXELS})")
        if arr.dtype in (np.uint16, np.uint8):
            return np.ascontiguousarray(arr, dtype=np.uint16)
        if np.issubdtype(arr.dtype, np.integer):
            lo, hi = int(arr.min()), int(arr.max())
            if lo < 0 or hi > 65535:
                raise ValueError(f"integer pixels out of uint16 range: [{lo}, {hi}]")
            return np.ascontiguousarray(arr, dtype=np.uint16)
        if np.issubdtype(arr.dtype, np.floating):
            if not np.isfinite(arr).all():
                raise ValueError("non-finite pixel values")
            lo, hi = float(arr.min()), float(arr.max())
            if lo < 0.0 or hi > 65535.0:
                raise ValueError(f"float pixels out of uint16 range: [{lo}, {hi}]")
            return np.ascontiguousarray(np.rint(arr), dtype=np.uint16)
        raise ValueError(f"unsupported pixel dtype: {arr.dtype}")


def encode_uint16_png_b64(pixels: np.ndarray, *, compress_level: int = 1) -> str:
    """Encode a 2-D ``uint16`` array as a base64-encoded metadata-free 16-bit PNG string."""
    return base64.b64encode(encode_uint16_png(pixels, compress_level=compress_level)).decode("ascii")


def decode_png_b64_uint16(image_b64: str) -> np.ndarray:
    """Decode a base64-encoded PNG string (optional data URI prefix) into a 2-D ``uint16`` array."""
    if not isinstance(image_b64, str) or not image_b64.strip():
        raise ValueError("image_base64 must be a non-empty string")
    payload = image_b64.strip()
    if payload.startswith("data:"):
        _, sep, rest = payload.partition(",")
        if not sep:
            raise ValueError("malformed data URI in image_base64")
        payload = rest.strip()
    # Upper-bound encoded string length before allocating decoded bytes.
    max_b64_len = ((MAX_PNG_BYTES + 2) // 3) * 4 + 1024
    if len(payload) > max_b64_len:
        raise ValueError("base64 PNG payload exceeds size limit")
    try:
        raw = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"invalid base64 image payload: {exc}") from None
    return decode_png_uint16(raw)
