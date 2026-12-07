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

    Priority order when constraints compete:
      1. Hard per-label positive and negative quotas (``min_positives``, ``min_negatives``).
      2. Isolated single-label floor (``single_label_share * min_positives``) when isolated
         studies and slots permit — takes precedence over the soft healthy-scan reserve.
      3. Soft all-zero healthy-scan reserve (``normal_reserve_share * sample_size``), capped
         by how many all-zero studies actually exist in the pool.

    Positive quotas are filled across three phases so rounds cover both multi-pathology
    co-occurrence and isolated single-label presentations (with cross-condition hard
    negatives), while falling back cleanly when any sub-population is scarce or absent:

      1a. Deficit-closer & bounded co-occurrence slice: when positive+negative quota needs
          exceed remaining slots (hard deficit), pack multi-label studies covering ``>= 2``
          unmet quotas round-robin while all quotas remain plausibly feasible (falling back
          to sequential Phase 1c if total quotas cannot all be satisfied). When hard quotas
          already fit but the soft normal reserve is short, pack further only on studies
          that do not push any covered label below its achievable isolated single-label
          target. Then fill up to ``multi_label_share * min_positives`` uniformly among
          multi-label positives.
      1b. Isolated single-label floor: fill up to ``single_label_share * min_positives``
          uniformly among single-label-only studies (``sum(labels) == 1``), including for
          labels whose ``min_positives`` was already met via incidental co-occurrence
          whenever spare slots remain beyond hard positive and negative quotas.
      1c. Uniform natural remainder: fill remaining positive quotas rarest-label-first
          uniformly across all remaining positives (falling back to greedy unmet-quota
          packing when slots are tight, while preserving achievable negative quotas).

    Step 2 fills per-label negative quotas (rarest-negative-first), Step 2b tops up
    available all-zero (healthy) scans to the soft normal reserve, and Step 3 fills any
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
    neg_indices = {lbl: [i for i, c in enumerate(pool) if c.labels[lbl] == 0] for lbl in labels}
    multi_indices = {lbl: [i for i in pos_indices[lbl] if label_cardinality[i] >= 2] for lbl in labels}
    single_indices = {lbl: [i for i in pos_indices[lbl] if label_cardinality[i] == 1] for lbl in labels}
    normal_indices = [i for i, card in enumerate(label_cardinality) if card == 0]

    # Order labels rarest-positive-first (tie-broken by label name for determinism).
    avail_pos = {lbl: len(pos_indices[lbl]) for lbl in labels}
    ordered_labels = sorted(labels, key=lambda lbl: (avail_pos[lbl], lbl))

    pos_counts = {lbl: 0 for lbl in labels}
    neg_counts = {lbl: 0 for lbl in labels}
    multi_counts = {lbl: 0 for lbl in labels}
    single_counts = {lbl: 0 for lbl in labels}
    remaining_avail_pos = dict(avail_pos)
    remaining_avail_neg = {lbl: len(neg_indices[lbl]) for lbl in labels}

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
            else:
                neg_counts[other] += 1
                remaining_avail_neg[other] -= 1

    def _pos_need(lbl: str) -> int:
        return min(max(0, min_positives - pos_counts[lbl]), remaining_avail_pos[lbl])

    def _neg_need(lbl: str) -> int:
        return min(max(0, min_negatives - neg_counts[lbl]), remaining_avail_neg[lbl])

    def _achievable_unmet_pos() -> int:
        return sum(_pos_need(lbl) for lbl in labels)

    def _neg_extra_slots() -> int:
        """Minimum extra slots beyond disjoint positive picks needed to satisfy negative quotas."""
        if min_negatives <= 0 or not labels:
            return 0
        pos_needs = {lbl: _pos_need(lbl) for lbl in labels}
        total_pos_needs = sum(pos_needs.values())
        unmet_pos_labels = tuple(lbl for lbl in labels if pos_needs[lbl] > 0)
        extra = 0
        for lbl in labels:
            nn = _neg_need(lbl)
            if nn == 0:
                continue
            other_pos_slots = total_pos_needs - pos_needs[lbl]
            need_cover = min(nn, other_pos_slots)
            covered = 0
            if need_cover > 0:
                for i in neg_indices[lbl]:
                    if i in chosen:
                        continue
                    lbls_i = pool[i].labels
                    if any(lbls_i[o] == 1 for o in unmet_pos_labels if o != lbl):
                        covered += 1
                        if covered >= need_cover:
                            break
            extra = max(extra, nn - covered)
        return extra

    def _has_deficit(*, reserve: int) -> bool:
        effective_reserve = max(reserve, _neg_extra_slots())
        remaining_budget = max(0, (target - len(selected_idx)) - effective_reserve)
        return _achievable_unmet_pos() > remaining_budget

    def _unmet_coverage(idx: int) -> int:
        lbls = pool[idx].labels
        return sum(1 for other in labels if pos_counts[other] < min_positives and lbls[other] == 1)

    def _preserves_neg_quotas(idx: int) -> bool:
        rem_before = target - len(selected_idx)
        rem_after = rem_before - 1
        lbls = pool[idx].labels
        for other in labels:
            cur_neg_need = _neg_need(other)
            if cur_neg_need == 0 or cur_neg_need > rem_before:
                continue
            if lbls[other] == 0:
                neg_need_after = cur_neg_need - 1
                avail_neg_after = remaining_avail_neg[other] - 1
            else:
                neg_need_after = cur_neg_need
                avail_neg_after = remaining_avail_neg[other]
            if neg_need_after > rem_after or neg_need_after > avail_neg_after:
                return False
            cur_pos_need = _pos_need(other)
            if cur_pos_need + cur_neg_need <= rem_before:
                pos_need_after = max(0, cur_pos_need - (1 if lbls[other] == 1 else 0))
                if pos_need_after + neg_need_after > rem_after:
                    return False
        return True

    def _all_quotas_plausibly_feasible() -> bool:
        unmet = _achievable_unmet_pos()
        if unmet == 0:
            return True
        rem_slots = max(0, (target - len(selected_idx)) - _neg_extra_slots())
        if rem_slots == 0:
            return False
        buckets = [0] * (len(labels) + 1)
        for i in range(len(pool)):
            if i in chosen or label_cardinality[i] == 0:
                continue
            cov = _unmet_coverage(i)
            if cov > 0:
                buckets[cov] += 1
        max_hits = 0
        slots_left = rem_slots
        for cov in range(len(labels), 0, -1):
            take = min(buckets[cov], slots_left)
            max_hits += take * cov
            slots_left -= take
            if max_hits >= unmet:
                return True
            if slots_left == 0:
                break
        return max_hits >= unmet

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
    single_target_avail = {lbl: min(single_target, len(single_indices[lbl])) for lbl in labels}

    def _preserves_single_target(idx: int) -> bool:
        """True if picking ``idx`` leaves room for every covered unmet label's achievable single_target."""
        lbls = pool[idx].labels
        for other in labels:
            if lbls[other] == 1 and pos_counts[other] < min_positives:
                rem_singles_needed = max(0, single_target_avail[other] - single_counts[other])
                if pos_counts[other] + rem_singles_needed >= min_positives:
                    return False
        return True

    if min_positives > 0 and target > 0 and ordered_labels:
        # 1a-i. Deficit closer (fallback packing): runs round-robin while all positive+negative
        #       quotas remain plausibly feasible. If quotas are infeasible across all labels,
        #       preserve slots for sequential label completion in Phase 1c. When hard quotas
        #       already fit and packing only serves the soft normal reserve, stop before
        #       pushing any covered label below its achievable isolated single-label target.
        while (
            len(selected_idx) < target
            and _has_deficit(reserve=normal_reserve)
            and _all_quotas_plausibly_feasible()
        ):
            hard_deficit = _has_deficit(reserve=0)
            progressed = False
            for lbl in ordered_labels:
                if (
                    len(selected_idx) >= target
                    or not _has_deficit(reserve=normal_reserve)
                    or not _all_quotas_plausibly_feasible()
                ):
                    break
                if pos_counts[lbl] >= min_positives:
                    continue
                hard_deficit = _has_deficit(reserve=0)
                avail = [
                    i
                    for i in multi_indices[lbl]
                    if i not in chosen
                    and _unmet_coverage(i) >= 2
                    and (hard_deficit or _preserves_single_target(i))
                ]
                if not avail:
                    continue
                safe = [i for i in avail if _preserves_neg_quotas(i)]
                if safe:
                    avail = safe
                elif not hard_deficit:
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
                    if len(selected_idx) >= target or _has_deficit(reserve=0):
                        break
                    if pos_counts[lbl] >= min_positives or multi_counts[lbl] >= multi_target:
                        continue
                    avail = [i for i in multi_indices[lbl] if i not in chosen and _preserves_neg_quotas(i)]
                    if not avail:
                        continue
                    rng.shuffle(avail)
                    _pick(avail[0])
                    progressed = True
                if not progressed:
                    break

        # 1b. Isolated single-label floor: guarantee isolated single-condition studies per label
        #     (and cross-condition hard negatives) when available and slots permit, including
        #     labels whose min_positives was already met via incidental co-occurrence whenever
        #     spare slots remain beyond hard positive and negative quotas.
        if single_target > 0 and not _has_deficit(reserve=0):
            while len(selected_idx) < target:
                progressed = False
                for lbl in ordered_labels:
                    if len(selected_idx) >= target or _has_deficit(reserve=0):
                        break
                    if single_counts[lbl] >= single_target:
                        continue
                    extra_single = pos_counts[lbl] >= min_positives
                    if extra_single:
                        rem_after = (target - len(selected_idx)) - 1
                        if rem_after < _achievable_unmet_pos() + _neg_extra_slots():
                            continue
                    avail = [i for i in single_indices[lbl] if i not in chosen and _preserves_neg_quotas(i)]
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
                safe = [i for i in avail if _preserves_neg_quotas(i)]
                if safe:
                    avail = safe
                rng.shuffle(avail)
                if _has_deficit(reserve=0):
                    best = max(avail, key=_unmet_coverage)
                else:
                    best = avail[0]
                _pick(best)

    # 2. Fill negative quotas rarest-negative-first, preferring studies that preserve
    #    other labels' achievable negative quotas (and packing unmet negatives when tight).
    avail_neg = {lbl: len(neg_indices[lbl]) for lbl in labels}
    for lbl in sorted(labels, key=lambda l: (avail_neg[l], l)):
        while len(selected_idx) < target and neg_counts[lbl] < min_negatives:
            avail = [i for i in neg_indices[lbl] if i not in chosen]
            if not avail:
                break
            safe = [i for i in avail if _preserves_neg_quotas(i)]
            if safe:
                avail = safe
            rng.shuffle(avail)
            total_neg_unmet = sum(_neg_need(other) for other in labels)
            if total_neg_unmet > (target - len(selected_idx)):
                best = max(
                    avail,
                    key=lambda i: sum(
                        1 for other in labels if neg_counts[other] < min_negatives and pool[i].labels[other] == 0
                    ),
                )
            else:
                best = avail[0]
            _pick(best)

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
