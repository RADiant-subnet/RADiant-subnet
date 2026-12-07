"""Deterministic seeded stratified selection of round studies from a DataHive listing.

Given the same finalised block hash, campaign ID, round ordinal, and stored
DataHive `/files` listing, ``select_round_studies`` always picks the exact same
studies in the exact same order so any auditor can replay the draw.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass
from typing import Any, Collection, Sequence

from .adapter import DEFAULT_POSITIVE_CERTAINTY, extract_labels

DEFAULT_MULTI_LABEL_SHARE = 0.20
DEFAULT_SINGLE_LABEL_SHARE = 0.50
DEFAULT_NORMAL_RESERVE_SHARE = 0.15


def compute_draw_seed(seed_block_hash: str, campaign_id: str, round_ordinal: int) -> str:
    """Deterministic 256-bit hex seed: sha256(finalised_block_hash | campaign_id | round_ordinal)."""
    if not seed_block_hash:
        raise ValueError("seed_block_hash is required")
    if round_ordinal < 1:
        raise ValueError("round_ordinal must be >= 1")
    payload = f"radiant-draw-v1:{seed_block_hash.strip().lower()}:{campaign_id}:{round_ordinal}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def canonical_listing_sha256(listing: Sequence[dict[str, Any]]) -> str:
    """Canonical SHA-256 of the sorted DataHive listing snapshot stored in Postgres."""
    ordered = sorted(listing, key=lambda e: str(e["filename"]))
    raw = json.dumps(ordered, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return "sha256:" + hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class DrawnCandidate:
    entry: dict[str, Any]
    labels: dict[str, int]


@dataclass(frozen=True)
class DrawSelection:
    draw_seed: str
    listing_sha256: str
    candidates: tuple[DrawnCandidate, ...]
    eligible_labels: tuple[str, ...]
    skipped_labels: tuple[str, ...]
    label_counts: dict[str, dict[str, int]]


def select_round_studies(
    listing: Sequence[dict[str, Any]],
    *,
    manifest_labels: Sequence[str],
    draw_seed: str,
    sample_size: int,
    min_positives: int,
    min_negatives: int,
    positive_certainty: Sequence[str] = DEFAULT_POSITIVE_CERTAINTY,
    countries: Collection[str] = (),
    exclude_sha256s: Collection[str] = (),
    multi_label_share: float = DEFAULT_MULTI_LABEL_SHARE,
    single_label_share: float = DEFAULT_SINGLE_LABEL_SHARE,
    normal_reserve_share: float = DEFAULT_NORMAL_RESERVE_SHARE,
) -> DrawSelection:
    """Select up to ``sample_size`` studies balancing co-occurring, single-label, and healthy scans.

    Positive quotas are filled round-robin in rarest-label-first order across three
    phases so rounds cover both multi-pathology co-occurrence and isolated single-label
    presentations (with cross-condition hard negatives), while falling back cleanly
    when any sub-population is scarce or absent in the DataHive pool:

      1a. Deficit-closer & bounded co-occurrence slice: when remaining positive slot
          budget (after a soft reserve for available all-zero healthy scans) is smaller
          than achievable unmet positive quotas, pack multi-label studies covering the
          most unmet quotas (``>= 2``) until the deficit closes; then fill up to
          ``multi_label_share * min_positives`` uniformly among multi-label positives.
      1b. Isolated single-label floor: fill up to ``single_label_share * min_positives``
          uniformly among single-label-only studies (``sum(labels) == 1``).
      1c. Uniform natural remainder: fill remaining positive quotas uniformly across
          all remaining positives (falling back to greedy unmet-quota packing only if
          a tight-slot deficit remains).

    Step 2 fills per-label negative quotas (rarest-negative-first), Step 2b tops up
    available all-zero (healthy) scans to the normal reserve, and Step 3 fills any
    remaining slots uniformly at random. Any label that still fails to meet
    ``min_positives`` or ``min_negatives`` is placed in ``skipped_labels``.
    """
    if sample_size < 1:
        raise ValueError("sample_size must be >= 1")
    for name, val in (
        ("multi_label_share", multi_label_share),
        ("single_label_share", single_label_share),
        ("normal_reserve_share", normal_reserve_share),
    ):
        if not math.isfinite(val) or not (0.0 <= val <= 1.0):
            raise ValueError(f"{name} must be in [0.0, 1.0], got {val!r}")
    if multi_label_share + single_label_share > 1.0 + 1e-9:
        raise ValueError("multi_label_share + single_label_share must be <= 1.0")

    labels = tuple(manifest_labels)
    country_set = {c.strip().upper() for c in countries if c}
    excluded = {h.strip().lower() for h in exclude_sha256s if h}

    listing_hash = canonical_listing_sha256(listing)

    # Filter and sort deterministically by filename, deduplicating filenames/hashes.
    pool: list[DrawnCandidate] = []
    seen_names: set[str] = set()
    seen_hashes: set[str] = set()
    for entry in sorted(listing, key=lambda e: str(e["filename"])):
        name = str(entry["filename"])
        if name in seen_names:
            continue
        if country_set and str(entry.get("country", "")).strip().upper() not in country_set:
            continue
        digest = str(entry.get("sha256", "")).strip().lower()
        if digest and (digest in excluded or digest in seen_hashes):
            continue
        seen_names.add(name)
        if digest:
            seen_hashes.add(digest)
        lbls = extract_labels(entry.get("findings", []), labels, positive_certainty=positive_certainty)
        pool.append(DrawnCandidate(entry=entry, labels=lbls))

    target = min(sample_size, len(pool))
    rng = random.Random(int(draw_seed, 16))
    selected_idx: list[int] = []
    chosen: set[int] = set()

    label_cardinality = [sum(c.labels[lbl] for lbl in labels) for c in pool]
    pos_indices = {lbl: [i for i, c in enumerate(pool) if c.labels[lbl] == 1] for lbl in labels}
    multi_indices = {lbl: [i for i in pos_indices[lbl] if label_cardinality[i] >= 2] for lbl in labels}
    single_indices = {lbl: [i for i in pos_indices[lbl] if label_cardinality[i] == 1] for lbl in labels}
    normal_indices = [i for i, card in enumerate(label_cardinality) if card == 0]

    # Order labels rarest-positive-first (tie-broken by label name for determinism).
    avail_pos = {lbl: len(pos_indices[lbl]) for lbl in labels}
    ordered_labels = sorted(labels, key=lambda lbl: (avail_pos[lbl], lbl))

    pos_counts = {lbl: 0 for lbl in labels}
    multi_counts = {lbl: 0 for lbl in labels}
    single_counts = {lbl: 0 for lbl in labels}
    remaining_avail_pos = dict(avail_pos)

    def _pick(idx: int) -> None:
        chosen.add(idx)
        selected_idx.append(idx)
        card = label_cardinality[idx]
        lbls = pool[idx].labels
        for other in labels:
            if lbls[other] == 1:
                pos_counts[other] += 1
                remaining_avail_pos[other] -= 1
                if card >= 2:
                    multi_counts[other] += 1
                elif card == 1:
                    single_counts[other] += 1

    def _achievable_unmet() -> int:
        return sum(
            min(max(0, min_positives - pos_counts[lbl]), remaining_avail_pos[lbl])
            for lbl in labels
        )

    def _has_deficit(*, reserve: int) -> bool:
        remaining_budget = max(0, (target - reserve) - len(selected_idx))
        return _achievable_unmet() > remaining_budget

    def _unmet_coverage(idx: int) -> int:
        lbls = pool[idx].labels
        return sum(1 for other in labels if pos_counts[other] < min_positives and lbls[other] == 1)

    def _counts() -> dict[str, dict[str, int]]:
        out = {lbl: {"pos": 0, "neg": 0} for lbl in labels}
        for idx in selected_idx:
            lbls = pool[idx].labels
            for lbl in labels:
                if lbls[lbl]:
                    out[lbl]["pos"] += 1
                else:
                    out[lbl]["neg"] += 1
        return out

    # Cap normal reserve by how many all-zero (healthy) studies actually exist in the pool.
    normal_reserve = min(round(target * normal_reserve_share), len(normal_indices))
    multi_target = math.floor(min_positives * multi_label_share + 1e-9)
    single_target = math.floor(min_positives * single_label_share + 1e-9)

    if min_positives > 0 and target > 0 and ordered_labels:
        # 1a-i. Deficit closer (fallback packing): only runs while remaining positive slots
        #       (after the soft normal reserve) are smaller than achievable unmet quotas.
        #       Round-robin spreads multi-label packing evenly across labels instead of
        #       concentrating it on the rarest few.
        while len(selected_idx) < target and _has_deficit(reserve=normal_reserve):
            progressed = False
            for lbl in ordered_labels:
                if len(selected_idx) >= target or not _has_deficit(reserve=normal_reserve):
                    break
                if pos_counts[lbl] >= min_positives:
                    continue
                avail = [i for i in multi_indices[lbl] if i not in chosen and _unmet_coverage(i) >= 2]
                if not avail:
                    continue
                rng.shuffle(avail)
                best = max(avail, key=_unmet_coverage)
                _pick(best)
                progressed = True
            if not progressed:
                break

        # 1a-ii. Bounded uniform co-occurrence slice: guarantee a bounded share of multi-label
        #        studies per label (sampled uniformly among multi-label studies, not max-packed)
        #        whenever available and no hard slot deficit exists.
        if multi_target > 0 and not _has_deficit(reserve=0):
            while len(selected_idx) < target:
                progressed = False
                for lbl in ordered_labels:
                    if len(selected_idx) >= target:
                        break
                    if pos_counts[lbl] >= min_positives or multi_counts[lbl] >= multi_target:
                        continue
                    avail = [i for i in multi_indices[lbl] if i not in chosen]
                    if not avail:
                        continue
                    rng.shuffle(avail)
                    _pick(avail[0])
                    progressed = True
                if not progressed:
                    break

        # 1b. Isolated single-label floor: guarantee isolated single-condition studies per label
        #     (and cross-condition hard negatives) when available and slots can cover remaining
        #     quotas without starving labels.
        if single_target > 0 and not _has_deficit(reserve=0):
            while len(selected_idx) < target:
                progressed = False
                for lbl in ordered_labels:
                    if len(selected_idx) >= target:
                        break
                    if pos_counts[lbl] >= min_positives or single_counts[lbl] >= single_target:
                        continue
                    avail = [i for i in single_indices[lbl] if i not in chosen]
                    if not avail:
                        continue
                    rng.shuffle(avail)
                    _pick(avail[0])
                    progressed = True
                if not progressed:
                    break

        # 1c. Uniform natural remainder: fill remaining positive quotas rarest-label-first
        #     uniformly across all remaining positives, falling back to greedy packing only if
        #     slots are still tight (finishing each label before moving on maximizes eligible
        #     labels when total quotas remain infeasible).
        for lbl in ordered_labels:
            while len(selected_idx) < target and pos_counts[lbl] < min_positives:
                avail = [i for i in pos_indices[lbl] if i not in chosen]
                if not avail:
                    break
                rng.shuffle(avail)
                if _has_deficit(reserve=0):
                    best = max(avail, key=_unmet_coverage)
                else:
                    best = avail[0]
                _pick(best)

    # 2. Fill negative quotas rarest-negative-first.
    avail_neg = {lbl: sum(1 for c in pool if c.labels[lbl] == 0) for lbl in labels}
    for lbl in sorted(labels, key=lambda l: (avail_neg[l], l)):
        if len(selected_idx) >= target:
            break
        cur = sum(1 for idx in selected_idx if pool[idx].labels[lbl] == 0)
        need = max(0, min_negatives - cur)
        if need == 0:
            continue
        avail = [i for i, c in enumerate(pool) if i not in chosen and c.labels[lbl] == 0]
        rng.shuffle(avail)
        for i in avail[: min(need, target - len(selected_idx))]:
            _pick(i)

    # 2b. Top up all-zero (healthy) scans to the soft normal reserve when available and slots remain.
    if normal_reserve > 0 and len(selected_idx) < target:
        chosen_normals = sum(1 for idx in selected_idx if label_cardinality[idx] == 0)
        need_normals = max(0, normal_reserve - chosen_normals)
        if need_normals > 0:
            avail_norm = [i for i in normal_indices if i not in chosen]
            rng.shuffle(avail_norm)
            for i in avail_norm[: min(need_normals, target - len(selected_idx))]:
                _pick(i)

    # 3. Random fill up to target.
    if len(selected_idx) < target:
        rest = [i for i in range(len(pool)) if i not in chosen]
        rng.shuffle(rest)
        for i in rest[: target - len(selected_idx)]:
            _pick(i)

    counts = _counts()
    eligible = tuple(
        lbl for lbl in labels if counts[lbl]["pos"] >= min_positives and counts[lbl]["neg"] >= min_negatives
    )
    skipped = tuple(lbl for lbl in labels if lbl not in eligible)

    return DrawSelection(
        draw_seed=draw_seed,
        listing_sha256=listing_hash,
        candidates=tuple(pool[i] for i in selected_idx),
        eligible_labels=eligible,
        skipped_labels=skipped,
        label_counts=counts,
    )
