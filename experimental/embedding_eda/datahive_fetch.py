"""Fetch and stage South Africa (`ZA`) DataHive staging studies as metadata-stripped uint16 `.npy` files.

Preserves RADiant's validator privacy boundary:
  - Downloads PNGs on the trusted validator host using `DataHiveClient` (IPv4-only,
    RPM pacing, SHA-256 verification).
  - Decodes and strips all PNG metadata into bare 2-D `uint16` `.npy` files named
    with random 32-hex tokens (`<token>.npy`) before uploading to an ephemeral Modal Volume v2.
  - Keeps clinical metadata (`metadata.jsonl`) strictly local on the validator host.
  - Supports staging `/feedback` (`unused`) and optional `POST /reset` cleanup.
"""

from __future__ import annotations

import logging
import os
import random
import secrets
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import requests

from data.adapter import DEFAULT_POSITIVE_CERTAINTY, InvalidImageError, decode_strip_uint16, random_volume_token
from data.datahive_client import ChecksumMismatchError, DataHiveClient, DataHiveError

from .metadata import DEFAULT_CONDITIONS, StudyMetadata, parse_study_metadata, read_metadata_jsonl, write_metadata_jsonl

logger = logging.getLogger("radiant.eda.fetch")
_FEEDBACK_CHUNK_SIZE = 1000


@dataclass(frozen=True)
class FetchedCohort:
    cache_dir: Path
    npy_dir: Path
    metadata_path: Path
    records: tuple[StudyMetadata, ...]
    invalid_files: tuple[dict[str, str], ...]
    total_listed: int
    total_country_matched: int
    served_filenames: tuple[str, ...]


def select_cohort_entries(
    listing: Sequence[dict[str, Any]],
    *,
    country: str = "ZA",
    limit: int = 3000,
    seed: int = 42,
    sampling: str = "stratified",
    target_conditions: Sequence[str] = DEFAULT_CONDITIONS,
    positive_certainty: Sequence[str] = DEFAULT_POSITIVE_CERTAINTY,
) -> tuple[list[dict[str, Any]], int]:
    """Filter listing to ``country`` (deduped by filename/sha256) and deterministically pick up to ``limit``.

    Sampling strategies:
      - ``stratified`` (default): keeps all diseased studies (multi-condition, single-condition,
        and possible-only) first so minority pathologies, co-occurrences, descriptors, and
        laterality/certainty sub-zones have maximum statistical power, then fills remaining
        slots uniformly at random from normal/all-zero studies.
      - ``random``: pure uniform random sample of ``limit`` studies preserving natural prevalence.
    """
    if limit < 1:
        raise ValueError(f"limit must be >= 1, got {limit!r}")
    if sampling not in ("stratified", "random"):
        raise ValueError(f"sampling must be 'stratified' or 'random', got {sampling!r}")

    target_country = country.strip().upper()
    filtered: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    seen_hashes: set[str] = set()
    for entry in sorted(listing, key=lambda e: str(e["filename"])):
        name = str(entry["filename"])
        if name in seen_names:
            continue
        if target_country and str(entry.get("country", "")).strip().upper() != target_country:
            continue
        digest = str(entry.get("sha256", "")).strip().lower()
        if digest and digest in seen_hashes:
            continue
        seen_names.add(name)
        if digest:
            seen_hashes.add(digest)
        filtered.append(entry)

    total_matched = len(filtered)
    if total_matched <= limit:
        return filtered, total_matched

    rng = random.Random(seed)
    if sampling == "random":
        idxs = list(range(total_matched))
        rng.shuffle(idxs)
        chosen = [filtered[i] for i in sorted(idxs[:limit])]
        return chosen, total_matched

    # Stratified: prioritize co-occurring -> single-condition -> possible/other -> normal fill.
    co_occ: list[dict[str, Any]] = []
    single: list[dict[str, Any]] = []
    other_active: list[dict[str, Any]] = []
    normal: list[dict[str, Any]] = []
    for entry in filtered:
        meta = parse_study_metadata(
            entry,
            token="",
            target_conditions=target_conditions,
            positive_certainty=positive_certainty,
        )
        if meta.primary_condition == "co-occurring":
            co_occ.append(entry)
        elif meta.primary_condition in target_conditions:
            single.append(entry)
        elif meta.is_diseased:
            other_active.append(entry)
        else:
            normal.append(entry)

    selected: list[dict[str, Any]] = []
    for bucket in (co_occ, single, other_active, normal):
        if len(selected) >= limit:
            break
        rem = limit - len(selected)
        if len(bucket) <= rem:
            selected.extend(bucket)
        else:
            copy = list(bucket)
            rng.shuffle(copy)
            selected.extend(copy[:rem])

    selected.sort(key=lambda e: str(e["filename"]))
    return selected, total_matched


def post_staging_feedback(
    client: DataHiveClient,
    filenames: Sequence[str],
    *,
    status: str = "unused",
    invalid_files: Sequence[dict[str, str]] = (),
) -> int:
    """Report staging `/feedback` in 1,000-item chunks (DataHive v1 API cap)."""
    if client.mode == "demo":
        return 0
    payload: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in invalid_files:
        fn = str(item["filename"])
        if fn and fn not in seen:
            seen.add(fn)
            payload.append({"filename": fn, "status": "invalid", "reason": str(item.get("reason", "invalid"))[:180]})
    for fn in filenames:
        if fn and fn not in seen:
            seen.add(fn)
            payload.append({"filename": fn, "status": status})

    accepted = 0
    for i in range(0, len(payload), _FEEDBACK_CHUNK_SIZE):
        resp = client.post_feedback(payload[i : i + _FEEDBACK_CHUNK_SIZE])
        accepted += int(resp.get("accepted", 0))
    return accepted


def fetch_and_stage_cohort(
    client: DataHiveClient,
    *,
    cache_dir: Path,
    country: str = "ZA",
    limit: int = 3000,
    seed: int = 42,
    sampling: str = "stratified",
    target_conditions: Sequence[str] = DEFAULT_CONDITIONS,
    positive_certainty: Sequence[str] = DEFAULT_POSITIVE_CERTAINTY,
    concurrency: int = 8,
    date: str | None = None,
    page_size: int = 1000,
    resume: bool = True,
) -> FetchedCohort:
    """List, filter to ``country``, download PNGs, strip to bare uint16 `.npy`, and write local metadata."""
    cache_dir = Path(cache_dir)
    npy_dir = cache_dir / "npy"
    npy_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = cache_dir / "metadata.jsonl"

    existing_by_filename: dict[str, StudyMetadata] = {}
    if resume and metadata_path.is_file():
        for rec in read_metadata_jsonl(metadata_path):
            if (npy_dir / f"{rec.token}.npy").is_file():
                existing_by_filename[rec.filename] = rec

    logger.info("Listing DataHive studies (country=%s, page_size=%d)...", country, page_size)
    listing = client.list_all_files(date=date, country=country or None, page_size=page_size)
    selected_entries, total_country = select_cohort_entries(
        listing,
        country=country,
        limit=limit,
        seed=seed,
        sampling=sampling,
        target_conditions=target_conditions,
        positive_certainty=positive_certainty,
    )
    logger.info(
        "Listed %d studies (%d matched country=%s); selected %d (sampling=%s, cached=%d).",
        len(listing),
        total_country,
        country,
        len(selected_entries),
        sampling,
        sum(1 for e in selected_entries if str(e["filename"]) in existing_by_filename),
    )

    used_tokens: set[str] = {r.token for r in existing_by_filename.values()}
    to_download: list[dict[str, Any]] = []
    cached_records: dict[str, StudyMetadata] = {}
    for entry in selected_entries:
        fn = str(entry["filename"])
        if fn in existing_by_filename:
            cached_records[fn] = existing_by_filename[fn]
        else:
            to_download.append(entry)

    invalid_files: list[dict[str, str]] = []
    served_filenames: list[str] = []
    downloaded_records: dict[str, StudyMetadata] = {}
    daily_limit_hit = threading.Event()

    def _is_daily_limit_error(err_msg: str) -> bool:
        low = err_msg.lower()
        return "429" in low and ("daily" in low or "limit reached" in low)

    def _download_one(
        entry: dict[str, Any],
    ) -> tuple[dict[str, Any], bytes | None, str | None, str | None, bool, bool]:
        if daily_limit_hit.is_set():
            return entry, None, None, None, False, True
        fn = str(entry["filename"])
        exp_sha = entry.get("sha256") or None
        c = client.clone()
        try:
            dl = c.download_image(fn, expected_sha256=exp_sha)
            return entry, dl.data, dl.sha256, None, True, False
        except (ChecksumMismatchError, DataHiveError, requests.RequestException, KeyError, ValueError) as exc:
            err_text = str(exc)
            served = bool(getattr(c, "last_url_served", False))
            if not served and _is_daily_limit_error(err_text):
                daily_limit_hit.set()
            return entry, None, None, err_text, served, False

    if to_download:
        workers = min(max(1, concurrency), len(to_download))
        logger.info("Downloading and stripping %d PNGs with %d workers...", len(to_download), workers)
        skipped_after_limit = 0
        logged_daily_limit = False
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for done_idx, (entry, raw_bytes, actual_sha, err, was_served, skipped_limit) in enumerate(
                pool.map(_download_one, to_download), start=1
            ):
                if skipped_limit:
                    skipped_after_limit += 1
                    continue
                fn = str(entry["filename"])
                if err or raw_bytes is None or actual_sha is None:
                    if was_served:
                        invalid_files.append({"filename": fn, "reason": (err or "download failed")[:180]})
                    elif err and _is_daily_limit_error(err):
                        if not logged_daily_limit:
                            logger.warning(
                                "DataHive daily download limit reached (%s); aborting remaining downloads and keeping all staged studies.",
                                err,
                            )
                            logged_daily_limit = True
                    else:
                        logger.warning("Pre-serve fetch failure for %s: %s", fn, err)
                    continue

                try:
                    pixels, npy_bytes = decode_strip_uint16(raw_bytes)
                except InvalidImageError as exc:
                    invalid_files.append({"filename": fn, "reason": str(exc)[:180]})
                    continue

                token = random_volume_token()
                while token in used_tokens:
                    token = random_volume_token()
                used_tokens.add(token)

                out_path = npy_dir / f"{token}.npy"
                out_path.write_bytes(npy_bytes)
                os.chmod(out_path, 0o644)

                entry_with_sha = dict(entry)
                entry_with_sha["sha256"] = actual_sha
                meta = parse_study_metadata(
                    entry_with_sha,
                    token=token,
                    width=int(pixels.shape[1]),
                    height=int(pixels.shape[0]),
                    target_conditions=target_conditions,
                    positive_certainty=positive_certainty,
                )
                downloaded_records[fn] = meta
                served_filenames.append(fn)

                if done_idx % 250 == 0 or done_idx == len(to_download):
                    logger.info(
                        "Progress: %d/%d downloaded (%d valid, %d invalid).",
                        done_idx,
                        len(to_download),
                        len(downloaded_records),
                        len(invalid_files),
                    )
        if skipped_after_limit:
            logger.info(
                "Skipped %d remaining downloads after DataHive daily limit was hit (%d newly staged + %d cached preserved on disk).",
                skipped_after_limit,
                len(downloaded_records),
                len(cached_records),
            )

    ordered_records: list[StudyMetadata] = []
    for entry in selected_entries:
        fn = str(entry["filename"])
        if fn in cached_records:
            ordered_records.append(cached_records[fn])
        elif fn in downloaded_records:
            ordered_records.append(downloaded_records[fn])

    write_metadata_jsonl(ordered_records, metadata_path)
    return FetchedCohort(
        cache_dir=cache_dir,
        npy_dir=npy_dir,
        metadata_path=metadata_path,
        records=tuple(ordered_records),
        invalid_files=tuple(invalid_files),
        total_listed=len(listing),
        total_country_matched=total_country,
        served_filenames=tuple(served_filenames),
    )


def make_run_volume_name(prefix: str = "radiant-eda") -> str:
    return f"{prefix}-{secrets.token_hex(6)}"
