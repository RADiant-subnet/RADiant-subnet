"""Operator manual CXR quality audit tool for DataHive API v1.

Samples chest X-rays across each campaign category (explicitly normal, each
manifest condition prioritizing isolated single-label studies, and multi-label
co-occurring studies), downloads them over IPv4 via DataHiveClient, verifies
SHA-256 + RADiant's uint16 PNG stripping pipeline, computes pixel/contrast/
resolution/metadata diagnostics, and displays the X-rays to the operator via:

  1. A RAM-only localhost HTTP viewer (``--serve 8765`` — tunnel over SSH with
     ``ssh -L 8765:127.0.0.1:8765 <vm>``; zero images touch disk), and/or
  2. A single self-contained ``0600`` HTML gallery (``--html-out /tmp/cxr-audit.html``)
     with interactive windowing/invert/lightbox controls and zero CDN assets.

Examples:
    # 100% read-only preview of what would be sampled (0 quota consumed):
    uv run --extra validator python -m scripts.datahive_cxr_audit \\
        --manifest campaign/fixtures/testnet-cxr-002.json \\
        --per-category 2 \\
        --dry-run

    # RAM-only live viewer on owner validator VM (tunnel via ssh -L 8765:127.0.0.1:8765 <vm>):
    uv run --extra validator python -m scripts.datahive_cxr_audit \\
        --manifest campaign/fixtures/testnet-cxr-002.json \\
        --per-category 2 \\
        --i-know-this-is-production \\
        --log-to-db \\
        --serve 8765

    # Sample only from specific UTC ingestion date(s) (comma- or space-separated):
    uv run --extra validator python -m scripts.datahive_cxr_audit \\
        --manifest campaign/fixtures/testnet-cxr-002.json \\
        --dates 2027-01-01 \\
        --per-category 2 \\
        --reset-after \\
        --serve 8765

    # Staging sample + HTML gallery + reset served state afterward:
    uv run --extra validator python -m scripts.datahive_cxr_audit \\
        --manifest campaign/fixtures/testnet-cxr-002.json \\
        --per-category 2 \\
        --html-out /tmp/cxr-audit.html \\
        --reset-after
"""

from __future__ import annotations

import argparse
import base64
import getpass
import hashlib
import html
import io
import json
import os
import random
import stat
import struct
import sys
import warnings
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, UnidentifiedImageError

from campaign.manifest import compute_manifest_hash, normalise_pins
from data.adapter import InvalidImageError, decode_strip_uint16_png, extract_labels
from data.datahive_client import ChecksumMismatchError, DataHiveClient, DataHiveError
from data.draw import _is_explicitly_normal
from scripts.datahive_uat import looks_like_production

DEFAULT_MANIFEST = "campaign/fixtures/testnet-cxr-002.json"
DEFAULT_PER_CATEGORY = 2
DEFAULT_MAX_IMAGES = 20
DEFAULT_PREVIEW_MAX_DIM = 768
_PNG_SIG = b"\x89PNG\r\n\x1a\n"
_METADATA_CHUNKS = frozenset({"tEXt", "iTXt", "zTXt", "eXIf"})


@dataclass(frozen=True)
class SelectedStudy:
    category: str
    entry: dict[str, Any]
    labels: dict[str, int]
    cardinality: int
    explicitly_normal: bool


@dataclass
class AuditedImage:
    category: str
    filename: str
    date: str
    country: str
    sex: str
    size_bytes: int
    expected_sha256: str | None
    actual_sha256: str | None
    sha256_ok: bool
    strip_ok: bool
    findings: list[dict[str, Any]]
    labels: dict[str, int]
    cardinality: int
    explicitly_normal: bool
    link_s: float = 0.0
    download_s: float = 0.0
    width: int | None = None
    height: int | None = None
    raw_mode: str | None = None
    raw_dtype: str | None = None
    effective_bits: int | None = None
    pixel_min: int | None = None
    pixel_p1: float | None = None
    pixel_median: float | None = None
    pixel_p99: float | None = None
    pixel_max: int | None = None
    pixel_mean: float | None = None
    pixel_std: float | None = None
    zero_pct: float | None = None
    saturated_pct: float | None = None
    border_median: float | None = None
    interior_median: float | None = None
    png_chunks: list[str] = field(default_factory=list)
    ancillary_metadata_chunks: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    error: str | None = None
    preview_png_b64: str | None = None

    def to_json_dict(self) -> dict[str, Any]:
        """Serialize metadata & diagnostics without embedded image bytes."""
        d = asdict(self)
        d.pop("preview_png_b64", None)
        return d


# ── Listing classification & per-category selection ──────────────────────────


def parse_dates(raw_values: Sequence[str] | None) -> list[str]:
    """Parse and validate optional UTC YYYY-MM-DD date arguments.

    Accepts comma-separated strings and/or multiple tokens. Returns deduplicated
    ISO dates preserving first-seen order.
    """
    if not raw_values:
        return []
    seen: set[str] = set()
    parsed: list[str] = []
    for raw in raw_values:
        for token in raw.split(","):
            val = token.strip()
            if not val:
                continue
            if len(val) != 10:
                raise ValueError(f"invalid date {val!r}; expected YYYY-MM-DD")
            try:
                norm = date.fromisoformat(val).isoformat()
            except ValueError as exc:
                raise ValueError(f"invalid date {val!r}; expected YYYY-MM-DD") from exc
            if norm not in seen:
                seen.add(norm)
                parsed.append(norm)
    return parsed


def _dedup_and_filter_entries(
    entries: Sequence[dict[str, Any]],
    *,
    labels: Sequence[str],
    positive_certainty: Sequence[str],
    countries: Sequence[str] = (),
    dates: Sequence[str] = (),
) -> list[tuple[dict[str, Any], dict[str, int], int, bool]]:
    """Deduplicate by filename & sha256, filter by country and date, and extract labels."""
    country_set = {c.strip().upper() for c in countries if c}
    date_set = {d.strip() for d in dates if d and d.strip()}
    seen_names: set[str] = set()
    seen_hashes: set[str] = set()
    out: list[tuple[dict[str, Any], dict[str, int], int, bool]] = []

    for entry in sorted(entries, key=lambda e: str(e.get("filename", ""))):
        name = str(entry.get("filename", ""))
        if not name or name in seen_names:
            continue
        if country_set and str(entry.get("country", "")).strip().upper() not in country_set:
            continue
        if date_set and str(entry.get("date", "")).strip() not in date_set:
            continue
        digest = str(entry.get("sha256", "")).strip().lower()
        if digest and digest in seen_hashes:
            continue
        seen_names.add(name)
        if digest:
            seen_hashes.add(digest)

        findings = entry.get("findings") or []
        lbls = extract_labels(findings, labels, positive_certainty=positive_certainty)
        card = sum(lbls.values())
        explicit_norm = card == 0 and _is_explicitly_normal(findings)
        out.append((entry, lbls, card, explicit_norm))
    return out


def default_categories(labels: Sequence[str], *, include_other_negative: bool = False) -> list[str]:
    cats = ["normal", *[lbl.strip().lower() for lbl in labels], "multi_label"]
    if include_other_negative:
        cats.append("other_negative")
    return cats


def _deterministic_shuffle(items: list[Any], *, seed: int, salt: str) -> list[Any]:
    out = list(items)
    key = hashlib.sha256(f"{seed}:{salt}".encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(key[:8], "big"))
    rng.shuffle(out)
    return out


def select_audit_samples(
    entries: Sequence[dict[str, Any]],
    *,
    labels: Sequence[str],
    positive_certainty: Sequence[str],
    countries: Sequence[str] = (),
    dates: Sequence[str] = (),
    per_category: int = DEFAULT_PER_CATEGORY,
    categories: Sequence[str] | None = None,
    include_other_negative: bool = False,
    max_images: int = DEFAULT_MAX_IMAGES,
    seed: int = 0,
) -> tuple[list[SelectedStudy], dict[str, int]]:
    """Select up to ``per_category`` distinct studies per category deterministically.

    Returns ``(selected, pool_counts_by_category)``.
    """
    norm_labels = [lbl.strip().lower() for lbl in labels]
    cleaned = _dedup_and_filter_entries(
        entries,
        labels=norm_labels,
        positive_certainty=positive_certainty,
        countries=countries,
        dates=dates,
    )

    normal_pool = [item for item in cleaned if item[3]]
    other_neg_pool = [item for item in cleaned if item[2] == 0 and not item[3]]
    multi_pool = [item for item in cleaned if item[2] >= 2]
    single_by_lbl: dict[str, list[tuple[dict[str, Any], dict[str, int], int, bool]]] = {
        lbl: [item for item in cleaned if item[2] == 1 and item[1][lbl] == 1]
        for lbl in norm_labels
    }
    any_pos_by_lbl: dict[str, list[tuple[dict[str, Any], dict[str, int], int, bool]]] = {
        lbl: [item for item in cleaned if item[1][lbl] == 1]
        for lbl in norm_labels
    }

    pool_counts: dict[str, int] = {
        "normal": len(normal_pool),
        **{lbl: len(any_pos_by_lbl[lbl]) for lbl in norm_labels},
        "multi_label": len(multi_pool),
        "other_negative": len(other_neg_pool),
    }

    target_cats = (
        [c.strip().lower() for c in categories if c.strip()]
        if categories
        else default_categories(norm_labels, include_other_negative=include_other_negative)
    )
    allowed_cats = set(default_categories(norm_labels, include_other_negative=True))
    unknown = [c for c in target_cats if c not in allowed_cats]
    if unknown:
        raise ValueError(f"unknown audit categories {unknown}; choose from {sorted(allowed_cats)}")

    picked_filenames: set[str] = set()
    selected: list[SelectedStudy] = []

    def _pick(cat: str, primary: list[Any], fallback: list[Any] = ()) -> None:
        nonlocal selected
        count = 0
        for bucket_idx, bucket in enumerate((primary, list(fallback))):
            ordered = _deterministic_shuffle(bucket, seed=seed, salt=f"{cat}:{bucket_idx}")
            for entry, lbls, card, exp_norm in ordered:
                if count >= per_category or len(selected) >= max_images:
                    return
                fname = str(entry["filename"])
                if fname in picked_filenames:
                    continue
                picked_filenames.add(fname)
                selected.append(
                    SelectedStudy(
                        category=cat,
                        entry=entry,
                        labels=lbls,
                        cardinality=card,
                        explicitly_normal=exp_norm,
                    )
                )
                count += 1

    for cat in target_cats:
        if len(selected) >= max_images:
            break
        if cat == "normal":
            _pick("normal", normal_pool)
        elif cat == "other_negative":
            _pick("other_negative", other_neg_pool)
        elif cat == "multi_label":
            # Prioritize distinct co-occurring condition combinations before repeating a combo
            by_combo: dict[tuple[str, ...], list[Any]] = {}
            for item in multi_pool:
                combo = tuple(lbl for lbl in norm_labels if item[1][lbl] == 1)
                by_combo.setdefault(combo, []).append(item)
            first_per_combo: list[Any] = []
            rest_multi: list[Any] = []
            for combo in sorted(by_combo):
                shuffled = _deterministic_shuffle(by_combo[combo], seed=seed, salt=f"combo:{'+'.join(combo)}")
                first_per_combo.append(shuffled[0])
                rest_multi.extend(shuffled[1:])
            _pick("multi_label", first_per_combo, rest_multi)
        else:
            # Prefer isolated single-condition studies; fall back to any positive if isolated is short
            _pick(cat, single_by_lbl[cat], any_pos_by_lbl[cat])

    return selected, pool_counts


# ── PNG inspection, quality metrics & display rendering ──────────────────────


def inspect_png_chunks(raw: bytes) -> list[str]:
    """Return ordered PNG chunk types (e.g. ['IHDR', 'tEXt', 'IDAT', 'IEND']) without full decode."""
    if len(raw) < 8 or raw[:8] != _PNG_SIG:
        return []
    chunks: list[str] = []
    pos = 8
    n = len(raw)
    while pos + 12 <= n:
        length, ctype_b = struct.unpack(">I4s", raw[pos : pos + 8])
        next_pos = pos + 12 + length
        if next_pos > n:
            break
        ctype = ctype_b.decode("ascii", errors="replace")
        chunks.append(ctype)
        pos = next_pos
        if ctype == "IEND":
            break
    return chunks


def _infer_effective_bits(max_val: int, raw_dtype: str | None) -> int:
    if raw_dtype == "uint8" or max_val <= 255:
        return 8
    if max_val <= 4095:
        return 12
    if max_val <= 16383:
        return 14
    return 16


def render_preview_png_b64(pixels: np.ndarray, *, max_dim: int = DEFAULT_PREVIEW_MAX_DIM) -> str:
    """Window a stripped 2-D uint16 CXR array to a display-ready 8-bit PNG (base64)."""
    arr = pixels.astype(np.float32, copy=False)
    lo = float(np.percentile(arr, 1.0))
    hi = float(np.percentile(arr, 99.0))
    if hi <= lo:
        lo = float(arr.min())
        hi = float(arr.max())
    if hi > lo:
        scaled = np.clip((arr - lo) / (hi - lo), 0.0, 1.0) * 255.0
    else:
        scaled = np.zeros_like(arr)
    img8 = Image.fromarray(np.rint(scaled).astype(np.uint8), mode="L")
    if max_dim > 0 and max(img8.size) > max_dim:
        img8.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img8.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def analyze_image(
    study: SelectedStudy,
    raw_png: bytes,
    *,
    actual_sha256: str,
    sha256_ok: bool,
    link_s: float = 0.0,
    download_s: float = 0.0,
    preview_max_dim: int = DEFAULT_PREVIEW_MAX_DIM,
) -> AuditedImage:
    """Inspect raw PNG metadata, run RADiant's uint16 stripper, compute quality flags & preview."""
    entry = study.entry
    chunks = inspect_png_chunks(raw_png)
    ancillary = sorted({c for c in chunks if c in _METADATA_CHUNKS})

    item = AuditedImage(
        category=study.category,
        filename=str(entry.get("filename", "")),
        date=str(entry.get("date", "")),
        country=str(entry.get("country", "")),
        sex=str(entry.get("sex", "")),
        size_bytes=len(raw_png),
        expected_sha256=entry.get("sha256") or None,
        actual_sha256=actual_sha256,
        sha256_ok=sha256_ok,
        strip_ok=False,
        findings=list(entry.get("findings") or []),
        labels=dict(study.labels),
        cardinality=study.cardinality,
        explicitly_normal=study.explicitly_normal,
        link_s=round(link_s, 3),
        download_s=round(download_s, 3),
        png_chunks=chunks,
        ancillary_metadata_chunks=ancillary,
    )

    if not sha256_ok:
        item.warnings.append("SHA256_MISMATCH")
    if ancillary:
        item.warnings.append(f"HAS_ANCILLARY_METADATA({','.join(ancillary)})")

    # Inspect original PIL mode & dtype before stripping
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw_png)) as im:
                im.load()
                raw_arr = np.asarray(im)
                item.raw_mode = im.mode
                item.raw_dtype = str(raw_arr.dtype)
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        item.error = f"raw PNG open failed: {exc}"
        item.warnings.append("DECODE_ERROR")
        return item

    # Verify RADiant's exact uint16 stripping pipeline
    try:
        pixels, _stripped = decode_strip_uint16_png(raw_png)
        item.strip_ok = True
    except InvalidImageError as exc:
        item.error = str(exc)
        item.warnings.append("DECODE_ERROR")
        return item

    h, w = int(pixels.shape[0]), int(pixels.shape[1])
    item.width = w
    item.height = h
    if item.raw_dtype != "uint16":
        item.warnings.append(f"NON_16BIT_SOURCE({item.raw_dtype})")
    if min(w, h) < 512:
        item.warnings.append(f"LOW_RESOLUTION({w}x{h})")

    pmin = int(pixels.min())
    pmax = int(pixels.max())
    eff_bits = _infer_effective_bits(pmax, item.raw_dtype)
    full_scale = float((1 << eff_bits) - 1)
    p1, p50, p99 = (float(v) for v in np.percentile(pixels, [1.0, 50.0, 99.0]))
    pmean = float(pixels.mean())
    pstd = float(pixels.std())
    zero_pct = float((pixels == 0).mean() * 100.0)
    sat_ceiling = (1 << eff_bits) - 1
    sat_pct = float((pixels >= sat_ceiling).mean() * 100.0)

    # Outer 5% border vs central 50% interior median (heuristic for MONOCHROME1 / white background)
    bh = max(1, h // 20)
    bw = max(1, w // 20)
    border_vals = np.concatenate(
        [
            pixels[:bh, :].ravel(),
            pixels[-bh:, :].ravel(),
            pixels[bh:-bh, :bw].ravel() if h > 2 * bh else np.empty(0, dtype=np.uint16),
            pixels[bh:-bh, -bw:].ravel() if h > 2 * bh else np.empty(0, dtype=np.uint16),
        ]
    )
    ih0, ih1 = h // 4, max(h // 4 + 1, (3 * h) // 4)
    iw0, iw1 = w // 4, max(w // 4 + 1, (3 * w) // 4)
    interior_vals = pixels[ih0:ih1, iw0:iw1].ravel()
    border_med = float(np.median(border_vals)) if border_vals.size else p50
    interior_med = float(np.median(interior_vals)) if interior_vals.size else p50

    item.effective_bits = eff_bits
    item.pixel_min = pmin
    item.pixel_p1 = round(p1, 1)
    item.pixel_median = round(p50, 1)
    item.pixel_p99 = round(p99, 1)
    item.pixel_max = pmax
    item.pixel_mean = round(pmean, 1)
    item.pixel_std = round(pstd, 1)
    item.zero_pct = round(zero_pct, 2)
    item.saturated_pct = round(sat_pct, 2)
    item.border_median = round(border_med, 1)
    item.interior_median = round(interior_med, 1)

    span = p99 - p1
    if span < 16.0 or pstd < 5.0:
        item.warnings.append("NEAR_BLANK")
    elif span < 0.08 * full_scale:
        item.warnings.append("LOW_CONTRAST")
    if zero_pct > 40.0 or sat_pct > 25.0:
        item.warnings.append(f"HEAVY_CLIPPING(zero={zero_pct:.1f}%,sat={sat_pct:.1f}%)")
    if span >= 16.0 and border_med > interior_med + 0.15 * span and border_med > 0.6 * p99:
        item.warnings.append("POSSIBLE_INVERTED_MONOCHROME1")

    item.preview_png_b64 = render_preview_png_b64(pixels, max_dim=preview_max_dim)
    return item


# ── Self-contained HTML gallery & localhost viewer ───────────────────────────


def _fmt_findings_html(findings: Sequence[dict[str, Any]]) -> str:
    if not findings:
        return '<span class="muted">none</span>'
    parts: list[str] = []
    for f in findings:
        if not isinstance(f, dict):
            continue
        cond = html.escape(str(f.get("condition", "?")))
        cert = html.escape(str(f.get("certainty", "")))
        status = html.escape(str(f.get("status", "")))
        extras = [x for x in (cert, status, str(f.get("laterality") or ""), str(f.get("location") or "")) if x]
        meta = f' <span class="muted">({html.escape(", ".join(extras))})</span>' if extras else ""
        parts.append(f"<li><strong>{cond}</strong>{meta}</li>")
    return f'<ul class="findings">{"".join(parts)}</ul>'


def render_html_gallery(
    items: Sequence[AuditedImage],
    *,
    campaign_id: str,
    manifest_hash: str,
    base_url: str,
    ran_at: str,
    categories: Sequence[str],
    pool_counts: dict[str, int],
    dates: Sequence[str] = (),
) -> str:
    """Build a single self-contained HTML audit gallery with inline CSS/JS and zero CDN deps."""
    by_cat: dict[str, list[AuditedImage]] = {c: [] for c in categories}
    for it in items:
        by_cat.setdefault(it.category, []).append(it)

    warn_count = sum(1 for it in items if it.warnings)
    err_count = sum(1 for it in items if it.error or not it.sha256_ok or not it.strip_ok)

    nav_pills = []
    sections: list[str] = []
    for cat in categories:
        cat_items = by_cat.get(cat, [])
        pool_n = pool_counts.get(cat, 0)
        cat_esc = html.escape(cat)
        nav_pills.append(
            f'<a class="pill" href="#cat-{cat_esc}">{cat_esc} '
            f'<span class="pill-count">{len(cat_items)}/{pool_n}</span></a>'
        )
        cards: list[str] = []
        for idx, it in enumerate(cat_items):
            fn_esc = html.escape(it.filename)
            warn_badges = "".join(
                f'<span class="badge warn">{html.escape(w)}</span>' for w in it.warnings
            ) or '<span class="badge ok">OK</span>'
            lbl_badges = "".join(
                f'<span class="badge {"pos" if v else "neg"}">{html.escape(k)}={v}</span>'
                for k, v in it.labels.items()
            )
            if it.preview_png_b64:
                img_html = (
                    f'<img class="cxr-img" src="data:image/png;base64,{it.preview_png_b64}" '
                    f'alt="{fn_esc}" data-caption="{cat_esc} | {fn_esc}" loading="lazy">'
                )
            else:
                img_html = f'<div class="img-error">No preview: {html.escape(it.error or "decode error")}</div>'
            dims = f"{it.width}×{it.height}" if it.width and it.height else "—"
            bits = f"{it.effective_bits}-bit ({it.raw_dtype or '?'})" if it.effective_bits else "—"
            rng = (
                f"min={it.pixel_min} p1={it.pixel_p1} med={it.pixel_median} p99={it.pixel_p99} max={it.pixel_max}"
                if it.pixel_min is not None
                else "—"
            )
            clip = (
                f"zero={it.zero_pct}% sat={it.saturated_pct}% std={it.pixel_std}"
                if it.zero_pct is not None
                else "—"
            )
            border_info = (
                f"border={it.border_median} interior={it.interior_median}"
                if it.border_median is not None
                else "—"
            )
            sha_badge = "PASS" if it.sha256_ok else "FAIL"
            strip_badge = "PASS" if it.strip_ok else "FAIL"
            cards.append(
                f"""
                <article class="card {'card-warn' if it.warnings else ''}" data-idx="{idx}">
                  <div class="img-wrap">{img_html}</div>
                  <div class="meta">
                    <div class="row-top">
                      <span class="cat-tag">{cat_esc}</span>
                      <code class="fname" title="{fn_esc}">{fn_esc}</code>
                    </div>
                    <div class="badges">{warn_badges}</div>
                    <div class="badges">{lbl_badges}</div>
                    <dl class="kv">
                      <dt>Study</dt><dd>{html.escape(it.date or '?')} · {html.escape(it.country or '?')} · sex={html.escape(it.sex or '?')} · {it.size_bytes:,} B</dd>
                      <dt>Geometry</dt><dd>{html.escape(dims)} · {html.escape(bits)} · mode={html.escape(it.raw_mode or '?')}</dd>
                      <dt>Intensity</dt><dd>{html.escape(rng)}</dd>
                      <dt>Quality</dt><dd>{html.escape(clip)} · {html.escape(border_info)}</dd>
                      <dt>Integrity</dt><dd>SHA-256={sha_badge} · uint16-strip={strip_badge} · dl={it.download_s}s</dd>
                    </dl>
                    <div class="findings-box"><strong>Findings:</strong> {_fmt_findings_html(it.findings)}</div>
                  </div>
                </article>"""
            )
        body = "".join(cards) if cards else '<p class="empty">No unserved studies available in this category.</p>'
        sections.append(
            f"""
            <section class="cat-section" id="cat-{cat_esc}">
              <h2>{cat_esc} <span class="sec-sub">showing {len(cat_items)} of {pool_n} unserved in pool</span></h2>
              <div class="grid">{body}</div>
            </section>"""
        )

    dates_html = (
        f" · Dates: <code>{html.escape(', '.join(dates))}</code>"
        if dates
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RADiant CXR Quality Audit — {html.escape(campaign_id)}</title>
<style>
  :root {{
    --bg: #0b0e14; --panel: #131822; --border: #252d3d; --text: #e6edf3;
    --muted: #8b949e; --ok: #2ea043; --warn: #d29922; --err: #f85149; --accent: #58a6ff;
    --cxr-filter: none;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); }}
  header {{ position: sticky; top: 0; z-index: 20; background: #0f141e; border-bottom: 1px solid var(--border); padding: 12px 20px; }}
  .head-row {{ display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; }}
  h1 {{ margin: 0; font-size: 18px; }}
  .sub {{ font-size: 12px; color: var(--muted); margin-top: 2px; }}
  .privacy {{ margin-top: 8px; padding: 6px 10px; border-radius: 6px; background: #261c0b; border: 1px solid #6e4e12; color: #f0c674; font-size: 12px; }}
  .controls {{ display: flex; flex-wrap: wrap; align-items: center; gap: 12px; margin-top: 10px; font-size: 12px; }}
  .controls label {{ display: inline-flex; align-items: center; gap: 6px; color: var(--muted); }}
  .controls button {{ background: #1d2536; color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 5px 10px; cursor: pointer; font-size: 12px; }}
  .controls button.active {{ background: #1f3b64; border-color: var(--accent); }}
  .pills {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }}
  .pill {{ text-decoration: none; color: var(--text); background: var(--panel); border: 1px solid var(--border); border-radius: 999px; padding: 4px 10px; font-size: 12px; }}
  .pill:hover {{ border-color: var(--accent); }}
  .pill-count {{ color: var(--muted); }}
  main {{ padding: 16px 20px 60px; max-width: 1600px; margin: 0 auto; }}
  .cat-section {{ margin-bottom: 32px; }}
  .cat-section h2 {{ font-size: 16px; border-bottom: 1px solid var(--border); padding-bottom: 6px; margin: 0 0 14px; text-transform: uppercase; letter-spacing: .04em; }}
  .sec-sub {{ font-size: 12px; color: var(--muted); text-transform: none; letter-spacing: 0; font-weight: 400; margin-left: 8px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(420px, 1fr)); gap: 16px; }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; overflow: hidden; display: flex; flex-direction: column; }}
  .card-warn {{ border-color: #7c5b16; }}
  .img-wrap {{ background: #000; display: flex; align-items: center; justify-content: center; min-height: 320px; max-height: 460px; overflow: hidden; cursor: zoom-in; }}
  .cxr-img {{ max-width: 100%; max-height: 460px; object-fit: contain; filter: var(--cxr-filter); }}
  .img-error {{ color: var(--err); padding: 24px; font-size: 13px; }}
  .meta {{ padding: 12px; font-size: 12px; display: flex; flex-direction: column; gap: 8px; }}
  .row-top {{ display: flex; align-items: center; gap: 8px; }}
  .cat-tag {{ background: #1d2536; color: var(--accent); padding: 2px 7px; border-radius: 4px; font-weight: 600; font-size: 11px; }}
  .fname {{ color: var(--muted); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
  .badges {{ display: flex; flex-wrap: wrap; gap: 5px; }}
  .badge {{ padding: 2px 6px; border-radius: 4px; font-size: 11px; font-weight: 600; }}
  .badge.ok {{ background: #132d1c; color: #56d364; }}
  .badge.warn {{ background: #332308; color: #e3b341; }}
  .badge.pos {{ background: #152b47; color: #79c0ff; }}
  .badge.neg {{ background: #1a1f29; color: #7d8590; }}
  dl.kv {{ display: grid; grid-template-columns: 76px 1fr; gap: 3px 8px; margin: 0; }}
  dl.kv dt {{ color: var(--muted); }}
  dl.kv dd {{ margin: 0; word-break: break-word; }}
  .findings-box {{ border-top: 1px solid var(--border); padding-top: 6px; }}
  ul.findings {{ margin: 4px 0 0; padding-left: 16px; }}
  .muted {{ color: var(--muted); }}
  .empty {{ color: var(--muted); font-style: italic; }}
  #lightbox {{ display: none; position: fixed; inset: 0; z-index: 100; background: rgba(0,0,0,.92); flex-direction: column; align-items: center; justify-content: center; padding: 20px; }}
  #lightbox.open {{ display: flex; }}
  #lightbox img {{ max-width: 94vw; max-height: 82vh; object-fit: contain; filter: var(--cxr-filter); }}
  #lb-cap {{ margin-top: 10px; color: var(--text); font-size: 13px; }}
  #lb-hint {{ margin-top: 4px; color: var(--muted); font-size: 11px; }}
</style>
</head>
<body>
<header>
  <div class="head-row">
    <div>
      <h1>RADiant CXR Quality Audit — {html.escape(campaign_id)}</h1>
      <div class="sub">
        Source: <code>{html.escape(base_url)}</code>{dates_html} · Manifest: <code>{html.escape(manifest_hash[:22])}…</code> ·
        Sampled: <strong>{len(items)}</strong> · Warnings: <strong>{warn_count}</strong> · Errors: <strong>{err_count}</strong> ·
        UTC: <code>{html.escape(ran_at)}</code>
      </div>
    </div>
  </div>
  <div class="privacy">
    Operator-only clinical preview (metadata-stripped uint16 → p1–p99 8-bit display window). Do not share or commit this file; delete it immediately after review.
  </div>
  <div class="controls">
    <button id="btn-invert" type="button">Invert (MONOCHROME1 check)</button>
    <label>Contrast <input id="rng-contrast" type="range" min="50" max="250" value="100"><span id="val-contrast">100%</span></label>
    <label>Brightness <input id="rng-bright" type="range" min="50" max="200" value="100"><span id="val-bright">100%</span></label>
    <button id="btn-reset" type="button">Reset view</button>
    <span class="muted">Click any X-ray to zoom (Esc / ← / →)</span>
  </div>
  <nav class="pills">{"".join(nav_pills)}</nav>
</header>
<main>{"".join(sections)}</main>
<div id="lightbox" role="dialog" aria-modal="true">
  <img id="lb-img" alt="">
  <div id="lb-cap"></div>
  <div id="lb-hint">Press Esc or click background to close · ← / → to navigate</div>
</div>
<script>
(function() {{
  let inverted = false;
  const root = document.documentElement;
  const btnInv = document.getElementById('btn-invert');
  const rngC = document.getElementById('rng-contrast');
  const rngB = document.getElementById('rng-bright');
  const valC = document.getElementById('val-contrast');
  const valB = document.getElementById('val-bright');
  function applyFilter() {{
    valC.textContent = rngC.value + '%';
    valB.textContent = rngB.value + '%';
    const inv = inverted ? 'invert(1) ' : '';
    root.style.setProperty('--cxr-filter', inv + 'contrast(' + rngC.value + '%) brightness(' + rngB.value + '%)');
    btnInv.classList.toggle('active', inverted);
  }}
  btnInv.addEventListener('click', () => {{ inverted = !inverted; applyFilter(); }});
  rngC.addEventListener('input', applyFilter);
  rngB.addEventListener('input', applyFilter);
  document.getElementById('btn-reset').addEventListener('click', () => {{
    inverted = false; rngC.value = 100; rngB.value = 100; applyFilter();
  }});

  const imgs = Array.from(document.querySelectorAll('.cxr-img'));
  const lb = document.getElementById('lightbox');
  const lbImg = document.getElementById('lb-img');
  const lbCap = document.getElementById('lb-cap');
  let cur = -1;
  function show(i) {{
    if (!imgs.length) return;
    cur = (i + imgs.length) % imgs.length;
    lbImg.src = imgs[cur].src;
    lbCap.textContent = imgs[cur].dataset.caption || imgs[cur].alt;
    lb.classList.add('open');
  }}
  imgs.forEach((im, i) => im.addEventListener('click', () => show(i)));
  lb.addEventListener('click', (e) => {{ if (e.target === lb) lb.classList.remove('open'); }});
  document.addEventListener('keydown', (e) => {{
    if (!lb.classList.contains('open')) return;
    if (e.key === 'Escape') lb.classList.remove('open');
    else if (e.key === 'ArrowRight') show(cur + 1);
    else if (e.key === 'ArrowLeft') show(cur - 1);
  }});
}})();
</script>
</body>
</html>
"""


def write_restricted_file(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` with 0600 permissions, refusing symlinks."""
    if path.is_symlink():
        raise ValueError(f"refusing to overwrite symlink: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(path), flags, 0o600)
    fd_owned = True
    try:
        os.fchmod(fd, stat.S_IRUSR | stat.S_IWUSR)
        fd_owned = False
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
    except Exception:
        if fd_owned:
            os.close(fd)
        raise


def make_loopback_server(html_doc: str, *, port: int) -> ThreadingHTTPServer:
    """Create a 127.0.0.1-only in-memory HTTP server serving ``html_doc`` on ``/``."""
    payload = html_doc.encode("utf-8")

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path not in ("/", "/index.html"):
                self.send_response(404)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(b"Not found\n")
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'",
            )
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    return ThreadingHTTPServer(("127.0.0.1", port), _Handler)


# ── Optional Postgres fetch logging (keeps usage_audit green) ────────────────


def _log_fetch_events(
    db_url: str,
    events: Sequence[tuple[str, str | None, dict[str, Any]]],
) -> int:
    if not events:
        return 0
    from psycopg.types.json import Jsonb

    from db.connection import connect

    with connect(db_url, autocommit=True) as conn:
        for ev_type, fname, detail in events:
            conn.execute(
                "INSERT INTO datahive_fetch_log (event_type, filename, draw_id, detail) VALUES (%s, %s, NULL, %s)",
                (ev_type, fname, Jsonb(detail)),
            )
    return len(events)


# ── CLI & runner ─────────────────────────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m scripts.datahive_cxr_audit",
        description=(
            "Sample DataHive X-rays across every campaign category, run pixel/strip quality checks, "
            "and render an operator-only HTML gallery (RAM-only localhost server or 0600 HTML file)."
        ),
    )
    p.add_argument(
        "--manifest",
        default=DEFAULT_MANIFEST,
        help=f"Campaign manifest JSON path (default: {DEFAULT_MANIFEST})",
    )
    p.add_argument(
        "--base",
        default=os.getenv("DATAHIVE_API_BASE", ""),
        help="DataHive API base URL ending in /api (default: $DATAHIVE_API_BASE)",
    )
    p.add_argument(
        "--api-key-env",
        default="DATAHIVE_API_KEY",
        help="Env var holding x-api-key (default: DATAHIVE_API_KEY; prompts on TTY if unset)",
    )
    p.add_argument(
        "--mode",
        choices=("spec", "demo"),
        default=os.getenv("DATAHIVE_API_MODE", "spec"),
        help="DataHive API mode (default: $DATAHIVE_API_MODE or spec)",
    )
    p.add_argument(
        "--max-rpm",
        type=int,
        default=int(os.getenv("DATAHIVE_MAX_RPM", "0") or 0),
        help="Optional client-side request pacing in req/min (default: $DATAHIVE_MAX_RPM or 0)",
    )
    p.add_argument(
        "--dates",
        "--date",
        dest="dates",
        action="extend",
        nargs="+",
        default=None,
        metavar="YYYY-MM-DD",
        help=(
            "Optional UTC YYYY-MM-DD date(s) to sample from; accepts comma-separated, "
            "space-separated, or repeated flags (e.g. --dates 2027-01-01 or "
            "--dates 2026-12-31,2027-01-01)"
        ),
    )
    p.add_argument(
        "--per-category",
        type=int,
        default=DEFAULT_PER_CATEGORY,
        help=f"Images to sample per category (default: {DEFAULT_PER_CATEGORY})",
    )
    p.add_argument(
        "--categories",
        default=None,
        help="Comma-separated subset of categories (default: normal,<manifest labels>,multi_label)",
    )
    p.add_argument(
        "--include-other-negative",
        action="store_true",
        help="Also include non-normal, non-campaign-label studies as an 'other_negative' category",
    )
    p.add_argument(
        "--max-images",
        type=int,
        default=DEFAULT_MAX_IMAGES,
        help=f"Hard cap on total images downloaded (default: {DEFAULT_MAX_IMAGES})",
    )
    p.add_argument("--seed", type=int, default=0, help="Deterministic sampling seed (default: 0)")
    p.add_argument(
        "--preview-max-dim",
        type=int,
        default=DEFAULT_PREVIEW_MAX_DIM,
        help=f"Max width/height in px for embedded HTML previews (default: {DEFAULT_PREVIEW_MAX_DIM})",
    )
    p.add_argument(
        "--feedback",
        choices=("unused", "none"),
        default="unused",
        help="Feedback sent for valid audited images in spec mode (default: unused; corrupt images send invalid)",
    )
    p.add_argument(
        "--reset-after",
        action="store_true",
        help="Call POST /reset after audit (non-production hosts only)",
    )
    p.add_argument(
        "--log-to-db",
        action="store_true",
        help="Record listed/url_issued/downloaded/feedback rows in datahive_fetch_log via $RADIANT_DATABASE_URL",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Read-only: list files, print quota and selected sample per category, download 0 images",
    )
    p.add_argument(
        "--i-know-this-is-production",
        action="store_true",
        help="Allow downloading audit images from a host that looks like production",
    )
    p.add_argument(
        "--html-out",
        default=None,
        metavar="PATH",
        help="Write self-contained 0600 HTML audit gallery to PATH",
    )
    p.add_argument(
        "--json-out",
        default=None,
        metavar="PATH",
        help="Write JSON diagnostics summary (metadata only, no image bytes) to PATH",
    )
    p.add_argument(
        "--serve",
        type=int,
        default=None,
        metavar="PORT",
        help="Serve the HTML gallery from RAM on 127.0.0.1:PORT (0 = ephemeral port; Ctrl-C to stop)",
    )
    p.add_argument("--timeout", type=float, default=60.0, help="HTTP timeout in seconds (default: 60)")
    return p


def _print_summary(
    *,
    campaign_id: str,
    manifest_hash: str,
    base_url: str,
    categories: Sequence[str],
    pool_counts: dict[str, int],
    selected: Sequence[SelectedStudy],
    audited: Sequence[AuditedImage] | None = None,
    dates: Sequence[str] = (),
) -> None:
    print(f"Campaign: {campaign_id} ({manifest_hash})")
    print(f"DataHive: {base_url}")
    if dates:
        print(f"Dates:    {', '.join(dates)}")
    print("\nCategory pool summary:")
    sel_counts = Counter(s.category for s in selected)
    for cat in categories:
        print(f"  - {cat:<16} selected={sel_counts[cat]}  unserved_in_pool={pool_counts.get(cat, 0)}")

    if audited is None:
        print(f"\n[DRY-RUN] Would download {len(selected)} study(ies):")
        for s in selected:
            pos = [k for k, v in s.labels.items() if v == 1]
            print(
                f"  [{s.category:<14}] {s.entry.get('filename')}  "
                f"date={s.entry.get('date','?')} country={s.entry.get('country','?')} "
                f"positives={pos or ['none']}"
            )
        return

    print(f"\nAudited {len(audited)} X-ray(s):")
    print(f"  {'CATEGORY':<14} {'FILENAME':<28} {'DIMS':<11} {'BITS':<6} {'RANGE(p1..p99)':<18} {'SHA/STRIP':<10} FLAGS")
    for it in audited:
        dims = f"{it.width}x{it.height}" if it.width and it.height else "ERR"
        bits = f"{it.effective_bits}b" if it.effective_bits else "—"
        rng = f"{it.pixel_p1:.0f}..{it.pixel_p99:.0f}" if it.pixel_p1 is not None and it.pixel_p99 is not None else "—"
        integ = f"{'OK' if it.sha256_ok else 'BAD'}/{'OK' if it.strip_ok else 'BAD'}"
        flags = ", ".join(it.warnings) if it.warnings else "OK"
        if it.error:
            flags = f"{flags} ({it.error})"
        fn = it.filename if len(it.filename) <= 28 else it.filename[:25] + "..."
        print(f"  {it.category:<14} {fn:<28} {dims:<11} {bits:<6} {rng:<18} {integ:<10} {flags}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.per_category < 1:
        print("error: --per-category must be >= 1", file=sys.stderr)
        return 2
    if args.max_images < 1:
        print("error: --max-images must be >= 1", file=sys.stderr)
        return 2

    try:
        target_dates = parse_dates(args.dates)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.dates is not None and not target_dates:
        print("error: --dates requires at least one YYYY-MM-DD value", file=sys.stderr)
        return 2

    base = (args.base or "").strip()
    if not base:
        print("error: set --base or DATAHIVE_API_BASE", file=sys.stderr)
        return 2

    is_prod = looks_like_production(base)
    if args.reset_after and is_prod:
        print("error: --reset-after is forbidden against a production-looking DataHive host", file=sys.stderr)
        return 2
    if not args.dry_run and is_prod and not args.i_know_this_is_production:
        print(
            "error: host looks like production and downloading images consumes daily quota; "
            "pass --dry-run to preview or --i-know-this-is-production to download",
            file=sys.stderr,
        )
        return 2

    manifest_raw = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    pinned = normalise_pins(manifest_raw)
    manifest_hash = compute_manifest_hash(pinned)
    campaign_id = str(pinned["campaign_id"])
    labels = list(pinned["labels"])
    data_pool = pinned["data_pool"]
    positive_certainty = list(data_pool.get("positive_certainty") or ("definite", "probable"))
    countries = list(data_pool.get("countries") or ())

    api_key = os.getenv(args.api_key_env, "").strip()
    if not api_key:
        if sys.stdin.isatty():
            api_key = getpass.getpass(f"{args.api_key_env}: ").strip()
        if not api_key:
            print(f"error: {args.api_key_env} is not set", file=sys.stderr)
            return 2

    db_url = os.getenv("RADIANT_DATABASE_URL", "").strip() if args.log_to_db else ""
    if args.log_to_db and not db_url:
        print("error: --log-to-db requires RADIANT_DATABASE_URL (e.g. from /etc/radiant/round-worker.env)", file=sys.stderr)
        return 2

    client = DataHiveClient(
        base,
        api_key,
        mode=args.mode,
        timeout_s=args.timeout,
        max_rpm=max(0, args.max_rpm),
    )

    fetch_events: list[tuple[str, str | None, dict[str, Any]]] = []
    try:
        if args.mode == "spec":
            try:
                usage = client.get_usage()
                print(
                    f"DataHive daily quota: used={usage.get('used_today')} "
                    f"remaining={usage.get('remaining_today')} / {usage.get('daily_limit')}"
                )
            except DataHiveError as exc:
                print(f"warning: GET /usage failed ({exc}); continuing", file=sys.stderr)

        entries: list[dict[str, Any]] = []
        if target_dates:
            for d in target_dates:
                try:
                    batch = client.list_all_files(date=d, page_size=1000)
                finally:
                    for _ in range(max(0, client.last_list_http_attempts)):
                        fetch_events.append(
                            (
                                "listed",
                                None,
                                {"source": "datahive_cxr_audit", "campaign_id": campaign_id, "date": d},
                            )
                        )
                entries.extend(batch)
            entries.sort(key=lambda e: str(e.get("filename", "")))
        else:
            try:
                entries = client.list_all_files(date=None, page_size=1000)
            finally:
                for _ in range(max(0, client.last_list_http_attempts)):
                    fetch_events.append(("listed", None, {"source": "datahive_cxr_audit", "campaign_id": campaign_id}))
    except Exception as exc:
        if db_url and fetch_events:
            _log_fetch_events(db_url, fetch_events)
        print(f"error: DataHive listing failed: {exc}", file=sys.stderr)
        return 1

    cat_filter = [c.strip() for c in args.categories.split(",") if c.strip()] if args.categories else None
    categories = (
        [c.lower() for c in cat_filter]
        if cat_filter
        else default_categories(labels, include_other_negative=args.include_other_negative)
    )
    try:
        selected, pool_counts = select_audit_samples(
            entries,
            labels=labels,
            positive_certainty=positive_certainty,
            countries=countries,
            dates=target_dates,
            per_category=args.per_category,
            categories=cat_filter,
            include_other_negative=args.include_other_negative,
            max_images=args.max_images,
            seed=args.seed,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.dry_run:
        if db_url and fetch_events:
            _log_fetch_events(db_url, fetch_events)
        _print_summary(
            campaign_id=campaign_id,
            manifest_hash=manifest_hash,
            base_url=client.base_url,
            categories=categories,
            pool_counts=pool_counts,
            selected=selected,
            audited=None,
            dates=target_dates,
        )
        return 0

    ran_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    audited: list[AuditedImage] = []
    feedback_items: list[dict[str, Any]] = []

    for study in selected:
        fname = str(study.entry["filename"])
        expected_sha = study.entry.get("sha256") or None
        try:
            dl = client.download_image(fname, expected_sha256=expected_sha)
            for _ in range(max(0, client.last_url_http_attempts)):
                fetch_events.append(("url_issued", fname, {"source": "datahive_cxr_audit"}))
            for _ in range(max(0, client.last_blob_http_attempts)):
                fetch_events.append(("downloaded", fname, {"source": "datahive_cxr_audit"}))
            item = analyze_image(
                study,
                dl.data,
                actual_sha256=dl.sha256,
                sha256_ok=True,
                link_s=dl.link_s,
                download_s=dl.download_s,
                preview_max_dim=args.preview_max_dim,
            )
            if item.strip_ok:
                if args.feedback == "unused":
                    feedback_items.append({"filename": fname, "status": "unused"})
            else:
                feedback_items.append(
                    {"filename": fname, "status": "invalid", "reason": (item.error or "decode error")[:400]}
                )
        except ChecksumMismatchError as exc:
            for _ in range(max(0, client.last_url_http_attempts)):
                fetch_events.append(("url_issued", fname, {"source": "datahive_cxr_audit"}))
            for _ in range(max(0, client.last_blob_http_attempts)):
                fetch_events.append(("downloaded", fname, {"source": "datahive_cxr_audit"}))
            item = AuditedImage(
                category=study.category,
                filename=fname,
                date=str(study.entry.get("date", "")),
                country=str(study.entry.get("country", "")),
                sex=str(study.entry.get("sex", "")),
                size_bytes=int(study.entry.get("size_bytes") or 0),
                expected_sha256=expected_sha,
                actual_sha256=None,
                sha256_ok=False,
                strip_ok=False,
                findings=list(study.entry.get("findings") or []),
                labels=dict(study.labels),
                cardinality=study.cardinality,
                explicitly_normal=study.explicitly_normal,
                warnings=["SHA256_MISMATCH"],
                error=str(exc),
            )
            if client.last_url_served:
                feedback_items.append({"filename": fname, "status": "invalid", "reason": str(exc)[:400]})
        except Exception as exc:
            for _ in range(max(0, client.last_url_http_attempts)):
                fetch_events.append(("url_issued", fname, {"source": "datahive_cxr_audit"}))
            for _ in range(max(0, client.last_blob_http_attempts)):
                fetch_events.append(("downloaded", fname, {"source": "datahive_cxr_audit"}))
            item = AuditedImage(
                category=study.category,
                filename=fname,
                date=str(study.entry.get("date", "")),
                country=str(study.entry.get("country", "")),
                sex=str(study.entry.get("sex", "")),
                size_bytes=int(study.entry.get("size_bytes") or 0),
                expected_sha256=expected_sha,
                actual_sha256=None,
                sha256_ok=False,
                strip_ok=False,
                findings=list(study.entry.get("findings") or []),
                labels=dict(study.labels),
                cardinality=study.cardinality,
                explicitly_normal=study.explicitly_normal,
                warnings=["DOWNLOAD_ERROR"],
                error=str(exc),
            )
            if client.last_url_served and args.feedback == "unused":
                feedback_items.append({"filename": fname, "status": "unused"})
        audited.append(item)

    if args.mode == "spec" and feedback_items:
        try:
            fb_res = client.post_feedback(feedback_items)
            fetch_events.append(
                ("feedback", None, {"source": "datahive_cxr_audit", "count": len(feedback_items)})
            )
            print(f"Sent POST /feedback for {len(feedback_items)} file(s): {fb_res}")
        except Exception as exc:
            print(f"warning: POST /feedback failed: {exc}", file=sys.stderr)

    if args.reset_after:
        try:
            reset_res = client.reset()
            print(f"Called POST /reset (non-prod): {reset_res}")
        except Exception as exc:
            print(f"warning: POST /reset failed: {exc}", file=sys.stderr)

    if db_url and fetch_events:
        n_logged = _log_fetch_events(db_url, fetch_events)
        print(f"Recorded {n_logged} event(s) in datahive_fetch_log.")

    _print_summary(
        campaign_id=campaign_id,
        manifest_hash=manifest_hash,
        base_url=client.base_url,
        categories=categories,
        pool_counts=pool_counts,
        selected=selected,
        audited=audited,
        dates=target_dates,
    )

    html_doc = render_html_gallery(
        audited,
        campaign_id=campaign_id,
        manifest_hash=manifest_hash,
        base_url=client.base_url,
        ran_at=ran_at,
        categories=categories,
        pool_counts=pool_counts,
        dates=target_dates,
    )

    if args.html_out:
        out_path = Path(args.html_out)
        write_restricted_file(out_path, html_doc)
        print(f"\nWrote 0600 HTML audit gallery: {out_path}")
        print("Reminder: delete this file immediately after manual review.")

    if args.json_out:
        json_path = Path(args.json_out)
        payload = {
            "campaign_id": campaign_id,
            "manifest_hash": manifest_hash,
            "base_url": client.base_url,
            "ran_at": ran_at,
            "dates": list(target_dates),
            "categories": list(categories),
            "pool_counts": pool_counts,
            "items": [it.to_json_dict() for it in audited],
        }
        write_restricted_file(json_path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
        print(f"Wrote JSON diagnostics: {json_path}")

    if not args.html_out and args.serve is None:
        print("\nTip: pass --serve 8765 (RAM-only localhost viewer) or --html-out /tmp/cxr-audit.html to visually inspect the X-rays.")

    if args.serve is not None:
        server = make_loopback_server(html_doc, port=args.serve)
        bound_port = server.server_address[1]
        print(f"\nServing RAM-only CXR audit gallery at http://127.0.0.1:{bound_port}/")
        print(f"From your laptop, tunnel over SSH:  ssh -L {bound_port}:127.0.0.1:{bound_port} <validator-vm>")
        print("Press Ctrl-C when done to stop and clear images from memory.")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped RAM-only audit viewer.")
        finally:
            server.server_close()

    had_hard_errors = any(it.error or not it.sha256_ok or not it.strip_ok for it in audited)
    return 1 if had_hard_errors else 0


if __name__ == "__main__":
    sys.exit(main())
