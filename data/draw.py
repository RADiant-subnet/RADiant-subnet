"""Deterministic seeded stratified selection of round studies from a DataHive listing.

Given the same finalised block hash, campaign ID, round ordinal, stored DataHive
``/files`` listing, and recorded draw policy/params, ``select_round_studies``
always picks the exact same studies in the exact same order so any auditor can
replay historical and current draws bit-for-bit.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass, field
from typing import Any, Collection, Sequence

from .adapter import (
    DEFAULT_POSITIVE_CERTAINTY,
    INACTIVE_STATUSES,
    NO_FINDING_CONDITIONS,
    extract_labels,
)

DRAW_POLICY_LEGACY = "greedy-v1"
DRAW_POLICY_BALANCED = "balanced-v2"
DEFAULT_DRAW_POLICY = DRAW_POLICY_BALANCED
SUPPORTED_DRAW_POLICIES = (DRAW_POLICY_LEGACY, DRAW_POLICY_BALANCED)

DEFAULT_MULTI_LABEL_SHARE = 0.20
DEFAULT_SINGLE_LABEL_SHARE = 0.50
DEFAULT_NORMAL_RESERVE_SHARE = 0.15
DEFAULT_MIN_NORMAL_STUDIES = 0
DRAW_FILL_UNIFORM = "uniform"
DRAW_FILL_NORMAL_FIRST = "normal_first"
DEFAULT_FILL_MODE = DRAW_FILL_UNIFORM
SUPPORTED_FILL_MODES = (DRAW_FILL_UNIFORM, DRAW_FILL_NORMAL_FIRST)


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
    policy: str = DEFAULT_DRAW_POLICY
    policy_params: dict[str, Any] = field(default_factory=dict)


def _select_greedy_v1(
    pool: Sequence[DrawnCandidate],
    labels: tuple[str, ...],
    rng: random.Random,
    *,
    target: int,
    min_positives: int,
    min_negatives: int,
) -> list[int]:
    """Legacy greedy multi-label selector retained verbatim for historical audit replay."""
    selected_idx: list[int] = []
    chosen: set[int] = set()

    avail_pos = {lbl: sum(1 for c in pool if c.labels[lbl] == 1) for lbl in labels}
    ordered_labels = sorted(labels, key=lambda lbl: (avail_pos[lbl], lbl))

    pos_counts = {lbl: 0 for lbl in labels}
    for lbl in ordered_labels:
        while len(selected_idx) < target and pos_counts[lbl] < min_positives:
            avail = [i for i, c in enumerate(pool) if i not in chosen and c.labels[lbl] == 1]
            if not avail:
                break
            rng.shuffle(avail)
            best = max(
                avail,
                key=lambda i: sum(1 for other in labels if pos_counts[other] < min_positives and pool[i].labels[other] == 1),
            )
            chosen.add(best)
            selected_idx.append(best)
            for other in labels:
                if pool[best].labels[other] == 1:
                    pos_counts[other] += 1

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
            chosen.add(i)
            selected_idx.append(i)

    if len(selected_idx) < target:
        rest = [i for i in range(len(pool)) if i not in chosen]
        rng.shuffle(rest)
        for i in rest[: target - len(selected_idx)]:
            chosen.add(i)
            selected_idx.append(i)

    return selected_idx


def _is_explicitly_normal(findings: Sequence[dict[str, Any]] | None) -> bool:
    """True iff ``findings`` has an explicit no-finding entry and zero active pathology findings (including 'possible')."""
    if not findings:
        return False
    saw_normal = False
    for f in findings:
        if not isinstance(f, dict):
            continue
        status = str(f.get("status", "")).strip().lower()
        if status in INACTIVE_STATUSES:
            continue
        cond = str(f.get("condition", "")).strip().lower()
        if not cond:
            continue
        if cond in NO_FINDING_CONDITIONS:
            saw_normal = True
        else:
            return False
    return saw_normal


def _can_complete_quotas(
    num_labels: int,
    pos_needs: Sequence[int],
    neg_needs: Sequence[int],
    rem_slots: int,
    avail_masks: dict[int, int],
    *,
    single_needs: Sequence[int] | None = None,
    normal_need: int = 0,
    max_nodes: int = 512,
) -> bool | None:
    """Check whether ``rem_slots`` studies from ``avail_masks`` can jointly satisfy all remaining needs.

    Returns ``True`` when a valid completion is proven to exist, ``False`` when no
    completion exists, and ``None`` when the ``max_nodes`` search budget is exhausted
    without proving completion (callers must not treat ``None`` as a completion proof).

    When ``single_needs`` or ``normal_need`` is supplied, the uniquely determined
    singleton masks ``1 << j`` and all-zero mask ``0`` are deducted first, and the
    remaining positive and negative quotas are checked on the residual slot budget via
    fast necessary/sufficient bounds plus bounded MRV backtracking with symmetry breaking
    over distinct bitmasks.
    """
    pn = list(pos_needs)
    nn = list(neg_needs)
    rem = rem_slots
    masks = dict(avail_masks)

    if normal_need > 0:
        if masks.get(0, 0) < normal_need or rem < normal_need:
            return False
        left = masks[0] - normal_need
        if left == 0:
            del masks[0]
        else:
            masks[0] = left
        rem -= normal_need
        for k in range(num_labels):
            if nn[k] > 0:
                nn[k] = max(0, nn[k] - normal_need)

    if single_needs is not None:
        for j in range(num_labels):
            sn = single_needs[j]
            if sn <= 0:
                continue
            sm = 1 << j
            if masks.get(sm, 0) < sn or rem < sn:
                return False
            left = masks[sm] - sn
            if left == 0:
                del masks[sm]
            else:
                masks[sm] = left
            rem -= sn
            if pn[j] > 0:
                pn[j] = max(0, pn[j] - sn)
            for k in range(num_labels):
                if k != j and nn[k] > 0:
                    nn[k] = max(0, nn[k] - sn)

    nodes_left = [max_nodes]

    def _bucket_max_hits(cur_masks: dict[int, int], slots: int, active_p: int, active_n: int) -> tuple[int, int, int]:
        p_buckets = [0] * (num_labels + 1)
        n_buckets = [0] * (num_labels + 1)
        b_buckets = [0] * (num_labels + 1)
        for m, cnt in cur_masks.items():
            pc = (m & active_p).bit_count() if active_p else 0
            nc = (active_n & ~m).bit_count() if active_n else 0
            p_buckets[pc] += cnt
            n_buckets[nc] += cnt
            b_buckets[pc + nc] += cnt

        def _top_sum(buckets: list[int]) -> int:
            total = 0
            left = slots
            for cov in range(len(buckets) - 1, 0, -1):
                if buckets[cov] == 0:
                    continue
                take = min(buckets[cov], left)
                total += take * cov
                left -= take
                if left == 0:
                    break
            return total

        return _top_sum(p_buckets), _top_sum(n_buckets), _top_sum(b_buckets)

    def _search(cur_p: list[int], cur_n: list[int], cur_rem: int, cur_masks: dict[int, int]) -> bool | None:
        total_p = sum(cur_p)
        total_n = sum(cur_n)
        if total_p == 0 and total_n == 0:
            return True
        if cur_rem <= 0:
            return False

        # Exact 1-slot check: one study must jointly satisfy every remaining 1-need.
        if cur_rem == 1:
            req_p = 0
            req_n = 0
            for j in range(num_labels):
                if cur_p[j] > 1 or cur_n[j] > 1:
                    return False
                if cur_p[j] == 1:
                    req_p |= 1 << j
                if cur_n[j] == 1:
                    req_n |= 1 << j
            return any((m & req_p) == req_p and (m & req_n) == 0 for m in cur_masks)

        active_p = 0
        active_n = 0
        max_n = 0
        for j in range(num_labels):
            pj = cur_p[j]
            nj = cur_n[j]
            if pj + nj > cur_rem:
                return False
            if pj > 0:
                active_p |= 1 << j
            if nj > 0:
                active_n |= 1 << j
                if nj > max_n:
                    max_n = nj

        # Per-label availability check across remaining masks.
        avail_p = [0] * num_labels
        avail_n = [0] * num_labels
        for m, cnt in cur_masks.items():
            for j in range(num_labels):
                if (m >> j) & 1:
                    avail_p[j] += cnt
                else:
                    avail_n[j] += cnt
        for j in range(num_labels):
            if cur_p[j] > avail_p[j] or cur_n[j] > avail_n[j]:
                return False

        # Fast sufficient conditions (exact by induction):
        # 1) cur_rem >= total_p + total_n with per-label availability guarantees completion.
        # 2) max_n all-zero studies clear all negatives without consuming any positive masks.
        if cur_rem >= total_p + total_n:
            return True
        if cur_masks.get(0, 0) >= max_n and cur_rem >= total_p + max_n:
            return True

        # Fast necessary upper-bound check via coverage buckets.
        max_p_hits, max_n_hits, max_b_hits = _bucket_max_hits(cur_masks, cur_rem, active_p, active_n)
        if max_p_hits < total_p or max_n_hits < total_n or max_b_hits < total_p + total_n:
            return False

        if nodes_left[0] <= 0:
            return None
        nodes_left[0] -= 1

        # MRV heuristic: branch on the active requirement with the fewest matching distinct masks.
        best_cands: list[int] | None = None
        for j in range(num_labels):
            bit = 1 << j
            if cur_p[j] > 0:
                cands = [m for m in cur_masks if (m & bit) != 0]
                if not cands:
                    return False
                if best_cands is None or len(cands) < len(best_cands):
                    best_cands = cands
            if cur_n[j] > 0:
                cands = [m for m in cur_masks if (m & bit) == 0]
                if not cands:
                    return False
                if best_cands is None or len(cands) < len(best_cands):
                    best_cands = cands

        assert best_cands is not None
        best_cands.sort(
            key=lambda m: (
                (m & active_p).bit_count() + (active_n & ~m).bit_count(),
                m,
            ),
            reverse=True,
        )

        # Symmetry breaking: once branch `m` is exhaustively proved infeasible (`ok is False`),
        # no completion uses `m`, so remove `m` for remaining sibling branches. If a branch is
        # unproven (`ok is None`), keep `m` and propagate `None` unless another branch succeeds.
        removed_siblings: list[tuple[int, int]] = []
        saw_unknown = False
        try:
            for m in best_cands:
                cnt = cur_masks.get(m, 0)
                if cnt <= 0:
                    continue
                if cnt == 1:
                    del cur_masks[m]
                else:
                    cur_masks[m] = cnt - 1

                next_p = [
                    (cur_p[j] - 1 if cur_p[j] > 0 and ((m >> j) & 1) else cur_p[j])
                    for j in range(num_labels)
                ]
                next_n = [
                    (cur_n[j] - 1 if cur_n[j] > 0 and not ((m >> j) & 1) else cur_n[j])
                    for j in range(num_labels)
                ]
                ok = _search(next_p, next_n, cur_rem - 1, cur_masks)
                cur_masks[m] = cnt
                if ok is True:
                    return True
                if ok is None:
                    saw_unknown = True
                else:
                    removed_siblings.append((m, cur_masks.pop(m)))
        finally:
            for m, cnt in removed_siblings:
                cur_masks[m] = cnt
        return None if saw_unknown else False

    return _search(pn, nn, rem, masks)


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
    policy: str = DEFAULT_DRAW_POLICY,
    multi_label_share: float = DEFAULT_MULTI_LABEL_SHARE,
    single_label_share: float = DEFAULT_SINGLE_LABEL_SHARE,
    normal_reserve_share: float = DEFAULT_NORMAL_RESERVE_SHARE,
    fill_mode: str = DEFAULT_FILL_MODE,
    min_normal_studies: int = DEFAULT_MIN_NORMAL_STUDIES,
    require_other_negatives: bool = False,
    skip_doomed_labels: bool = False,
) -> DrawSelection:
    """Select up to ``sample_size`` studies balancing co-occurring, single-label, and campaign-negative scans.

    Pass ``policy="greedy-v1"`` to replay historical draws produced before ``balanced-v2``.
    Under the default ``policy="balanced-v2"``, constraints follow an explicit priority order:

      1. Hard per-label positive and negative quotas (``min_positives``, ``min_negatives``),
         enforced via joint post-pick completion checks so tight draws do not pick a study
         that makes the remaining combined quotas impossible.
      2. Isolated single-label floor (``single_label_share * min_positives``) when isolated
         studies and slots permit — takes precedence over the soft campaign-negative reserve.
      3. Soft campaign-negative (``all-zero``) reserve (``normal_reserve_share * sample_size``),
         capped by available ``all-zero`` studies; Step 2b prefers explicitly finding-free
         (``normal``) studies first and falls back to other campaign-negative studies.

    Positive quotas are filled across three phases:
      1a. Deficit-closer & bounded co-occurrence slice: when positive+negative quota needs
          exceed remaining slots, pack multi-label studies covering ``>= 2`` unmet quotas
          round-robin while all quotas remain jointly feasible (falling back to sequential
          Phase 1c if all quotas cannot fit), preferring picks that also keep isolated
          single-label floors feasible. Soft-reserve packing stops before pushing any covered
          label below its achievable isolated target. Then fill up to
          ``multi_label_share * min_positives`` uniformly among multi-label positives.
      1b. Isolated single-label floor: fill up to ``single_label_share * min_positives``
          uniformly among single-label-only studies (``sum(labels) == 1``), including for
          labels whose ``min_positives`` was already met via incidental co-occurrence
          whenever a post-pick joint completion still satisfies all remaining hard quotas.
      1c. Uniform natural remainder: fill remaining positive quotas rarest-label-first
          uniformly among candidates that preserve a feasible completion (falling back to
          greedy unmet-quota packing when slots are tight).

    Step 2 fills per-label negative quotas (rarest-negative-first, preserving joint
    feasibility and packing unmet negatives when tight), Step 2b tops up campaign-negative
    studies (preferring finding-free ``normal`` scans) to the soft reserve, and Step 3 fills
    any remaining slots uniformly at random. Any label that still fails ``min_positives`` or
    ``min_negatives`` is placed in ``skipped_labels``.
    """
    if sample_size < 1:
        raise ValueError("sample_size must be >= 1")
    if policy not in SUPPORTED_DRAW_POLICIES:
        raise ValueError(f"unsupported draw policy {policy!r}; expected one of {SUPPORTED_DRAW_POLICIES}")
    if fill_mode not in SUPPORTED_FILL_MODES:
        raise ValueError(f"unsupported fill_mode {fill_mode!r}; expected one of {SUPPORTED_FILL_MODES}")
    if isinstance(min_normal_studies, bool) or not isinstance(min_normal_studies, int) or min_normal_studies < 0:
        raise ValueError(f"min_normal_studies must be a non-negative integer, got {min_normal_studies!r}")
    if policy == DRAW_POLICY_LEGACY and min_normal_studies > 0:
        raise ValueError("min_normal_studies requires policy='balanced-v2'")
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
    num_labels = len(labels)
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

    def _counts(indices: Sequence[int]) -> dict[str, dict[str, int]]:
        out = {lbl: {"pos": 0, "neg": 0} for lbl in labels}
        for idx in indices:
            lbls = pool[idx].labels
            for lbl in labels:
                if lbls[lbl]:
                    out[lbl]["pos"] += 1
                else:
                    out[lbl]["neg"] += 1
        return out

    if policy == DRAW_POLICY_LEGACY:
        selected_idx = _select_greedy_v1(
            pool, labels, rng, target=target, min_positives=min_positives, min_negatives=min_negatives
        )
        counts = _counts(selected_idx)
        strat_active = bool(require_other_negatives) and num_labels > 1
        normal_cnt = sum(1 for i in selected_idx if not any(pool[i].labels.values())) if strat_active else 0
        eligible_list: list[str] = []
        for lbl in labels:
            if counts[lbl]["pos"] < min_positives or counts[lbl]["neg"] < min_negatives:
                continue
            if strat_active:
                other_neg_cnt = sum(
                    1 for i in selected_idx if pool[i].labels[lbl] == 0 and any(pool[i].labels.values())
                )
                if normal_cnt < 1 or other_neg_cnt < 1:
                    continue
            eligible_list.append(lbl)
        eligible = tuple(eligible_list)
        skipped = tuple(lbl for lbl in labels if lbl not in eligible)
        legacy_params: dict[str, Any] = {}
        if strat_active:
            legacy_params["require_other_negatives"] = True
        return DrawSelection(
            draw_seed=draw_seed,
            listing_sha256=listing_hash,
            candidates=tuple(pool[i] for i in selected_idx),
            eligible_labels=eligible,
            skipped_labels=skipped,
            label_counts=counts,
            policy=DRAW_POLICY_LEGACY,
            policy_params=legacy_params,
        )

    selected_idx: list[int] = []
    chosen: set[int] = set()

    label_masks = [
        sum((1 << j) for j, lbl in enumerate(labels) if c.labels[lbl] == 1)
        for c in pool
    ]
    label_cardinality = [m.bit_count() for m in label_masks]
    all_masks_avail: dict[int, int] = {}
    for m in label_masks:
        all_masks_avail[m] = all_masks_avail.get(m, 0) + 1

    pos_indices = {lbl: [i for i, c in enumerate(pool) if c.labels[lbl] == 1] for lbl in labels}
    neg_indices = {lbl: [i for i, c in enumerate(pool) if c.labels[lbl] == 0] for lbl in labels}
    multi_indices = {lbl: [i for i in pos_indices[lbl] if label_cardinality[i] >= 2] for lbl in labels}
    single_indices = {lbl: [i for i in pos_indices[lbl] if label_cardinality[i] == 1] for lbl in labels}
    normal_indices = [i for i, card in enumerate(label_cardinality) if card == 0]
    pure_normal_indices = [
        i
        for i in normal_indices
        if _is_explicitly_normal(pool[i].entry.get("findings", []))
    ]
    pure_normal_set = set(pure_normal_indices)

    avail_pos = {lbl: len(pos_indices[lbl]) for lbl in labels}
    avail_neg = {lbl: len(neg_indices[lbl]) for lbl in labels}
    eligible_possible = {
        lbl: (avail_pos[lbl] >= min_positives and avail_neg[lbl] >= min_negatives)
        for lbl in labels
    }
    # Process achievable labels first (rarest-positive-first) so scarce doomed labels never crowd them out.
    ordered_labels = sorted(labels, key=lambda lbl: (not eligible_possible[lbl], avail_pos[lbl], lbl))

    pos_counts = {lbl: 0 for lbl in labels}
    neg_counts = {lbl: 0 for lbl in labels}
    multi_counts = {lbl: 0 for lbl in labels}
    single_counts = {lbl: 0 for lbl in labels}
    normal_count = 0
    remaining_avail_pos = dict(avail_pos)
    remaining_avail_neg = dict(avail_neg)
    normal_floor_feasible = min_normal_studies > 0 and len(normal_indices) >= min_normal_studies

    def _pick(idx: int) -> None:
        nonlocal normal_count
        chosen.add(idx)
        selected_idx.append(idx)
        m = label_masks[idx]
        if all_masks_avail[m] == 1:
            del all_masks_avail[m]
        else:
            all_masks_avail[m] -= 1
        card = label_cardinality[idx]
        if card == 0:
            normal_count += 1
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

    def _normal_need() -> int:
        if not normal_floor_feasible:
            return 0
        return max(0, min_normal_studies - normal_count)

    def _pos_need(lbl: str) -> int:
        if not eligible_possible[lbl]:
            return 0
        return min(max(0, min_positives - pos_counts[lbl]), remaining_avail_pos[lbl])

    def _neg_need(lbl: str) -> int:
        if not eligible_possible[lbl]:
            return 0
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
        effective_reserve = max(reserve, _neg_extra_slots(), _normal_need())
        remaining_budget = max(0, (target - len(selected_idx)) - effective_reserve)
        return _achievable_unmet_pos() > remaining_budget

    def _unmet_coverage(idx: int) -> int:
        lbls = pool[idx].labels
        return sum(1 for other in labels if eligible_possible[other] and pos_counts[other] < min_positives and lbls[other] == 1)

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

    # Cap campaign-negative reserve by how many all-zero studies actually exist in the pool,
    # ensuring the target is at least the hard min_normal_studies floor when feasible.
    normal_reserve = max(
        min(round(target * normal_reserve_share), len(normal_indices)),
        min(min_normal_studies, len(normal_indices)),
    )
    multi_target = math.floor(min_positives * multi_label_share + 1e-9)
    single_target = math.floor(min_positives * single_label_share + 1e-9)
    single_target_avail = {
        lbl: (min(single_target, len(single_indices[lbl])) if eligible_possible[lbl] else 0)
        for lbl in labels
    }

    def _current_can_complete(*, require_singles: bool = False) -> bool:
        pn = [_pos_need(lbl) for lbl in labels]
        nn = [_neg_need(lbl) for lbl in labels]
        sn = [max(0, single_target_avail[lbl] - single_counts[lbl]) for lbl in labels] if require_singles else None
        return (
            _can_complete_quotas(
                num_labels,
                pn,
                nn,
                target - len(selected_idx),
                all_masks_avail,
                single_needs=sn,
                normal_need=_normal_need(),
            )
            is True
        )

    def _filter_feasible_by_mask(cands: Sequence[int], *, require_singles: bool = False) -> list[int]:
        """Return candidates whose post-pick state is proven to admit a joint completion (memoized per mask)."""
        if not cands:
            return []
        rem_after = (target - len(selected_idx)) - 1
        if rem_after < 0:
            return []
        base_pn = [_pos_need(lbl) for lbl in labels]
        base_nn = [_neg_need(lbl) for lbl in labels]
        base_sn = [max(0, single_target_avail[lbl] - single_counts[lbl]) for lbl in labels] if require_singles else None
        base_norm = _normal_need()

        memo: dict[int, bool] = {}
        out: list[int] = []
        for idx in cands:
            m = label_masks[idx]
            if m not in memo:
                pn = [
                    (base_pn[j] - 1 if base_pn[j] > 0 and ((m >> j) & 1) else base_pn[j])
                    for j in range(num_labels)
                ]
                nn = [
                    (base_nn[j] - 1 if base_nn[j] > 0 and not ((m >> j) & 1) else base_nn[j])
                    for j in range(num_labels)
                ]
                sn: list[int] | None = None
                if base_sn is not None:
                    is_single = m.bit_count() == 1
                    sn = [
                        (base_sn[j] - 1 if is_single and base_sn[j] > 0 and ((m >> j) & 1) else base_sn[j])
                        for j in range(num_labels)
                    ]
                norm_after = base_norm - 1 if (base_norm > 0 and m == 0) else base_norm
                masks_after = dict(all_masks_avail)
                if masks_after[m] == 1:
                    del masks_after[m]
                else:
                    masks_after[m] -= 1
                res = _can_complete_quotas(
                    num_labels,
                    pn,
                    nn,
                    rem_after,
                    masks_after,
                    single_needs=sn,
                    normal_need=norm_after,
                )
                # Only a proven completion (`res is True`) admits the candidate; unproven `None` is rejected.
                memo[m] = res is True
            if memo[m]:
                out.append(idx)
        return out

    def _preserves_single_target(idx: int) -> bool:
        """True if picking ``idx`` leaves room for every covered unmet label's achievable single_target."""
        lbls = pool[idx].labels
        for other in labels:
            if lbls[other] == 1 and eligible_possible[other] and pos_counts[other] < min_positives:
                rem_singles_needed = max(0, single_target_avail[other] - single_counts[other])
                if pos_counts[other] + rem_singles_needed >= min_positives:
                    return False
        return True

    if min_positives > 0 and target > 0 and ordered_labels:
        # 1a-i. Deficit closer (fallback packing): runs round-robin while all positive+negative
        #       quotas remain jointly feasible. If quotas cannot all fit, preserve slots for
        #       sequential label completion in Phase 1c. Prefers candidates that also keep
        #       isolated single-label floors jointly feasible before ranking by coverage.
        while (
            len(selected_idx) < target
            and _has_deficit(reserve=normal_reserve)
            and _current_can_complete(require_singles=False)
        ):
            progressed = False
            # Try a full round-robin pass preserving both hard quotas and isolated floors first;
            # only fall back to hard-quota-only packing if no label has a floor-preserving pick
            # (and only during a hard deficit — soft normal reserve never breaks isolated floors).
            preserve_singles_first = single_target > 0 and _current_can_complete(require_singles=True)
            passes = (True, False) if preserve_singles_first else (False,)
            for req_singles in passes:
                if progressed:
                    break
                for lbl in ordered_labels:
                    if (
                        len(selected_idx) >= target
                        or not _has_deficit(reserve=normal_reserve)
                        or not _current_can_complete(require_singles=False)
                    ):
                        break
                    if not eligible_possible[lbl] or pos_counts[lbl] >= min_positives:
                        continue
                    hard_deficit = _has_deficit(reserve=0)
                    if not req_singles and not hard_deficit and preserve_singles_first:
                        continue
                    avail = [
                        i
                        for i in multi_indices[lbl]
                        if i not in chosen
                        and _unmet_coverage(i) >= 2
                        and (hard_deficit or _preserves_single_target(i))
                    ]
                    if not avail:
                        continue
                    chosen_pool = _filter_feasible_by_mask(avail, require_singles=req_singles)
                    if not chosen_pool:
                        continue
                    rng.shuffle(chosen_pool)
                    best = max(chosen_pool, key=_unmet_coverage)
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
                singles_feasible = single_target > 0 and _current_can_complete(require_singles=True)
                for lbl in ordered_labels:
                    if len(selected_idx) >= target or _has_deficit(reserve=0):
                        break
                    if not eligible_possible[lbl] or pos_counts[lbl] >= min_positives or multi_counts[lbl] >= multi_target:
                        continue
                    avail = [i for i in multi_indices[lbl] if i not in chosen]
                    if not avail:
                        continue
                    safe = _filter_feasible_by_mask(avail, require_singles=singles_feasible)
                    if not safe:
                        continue
                    rng.shuffle(safe)
                    _pick(safe[0])
                    progressed = True
                if not progressed:
                    break

        # 1b. Isolated single-label floor: guarantee isolated single-condition studies per label
        #     (and cross-condition hard negatives) when available and post-pick joint completion
        #     still satisfies all remaining hard quotas (including for labels whose min_positives
        #     was already met via incidental co-occurrence).
        if single_target > 0 and not _has_deficit(reserve=0):
            while len(selected_idx) < target:
                progressed = False
                for lbl in ordered_labels:
                    if len(selected_idx) >= target or _has_deficit(reserve=0):
                        break
                    if not eligible_possible[lbl] or single_counts[lbl] >= single_target:
                        continue
                    avail = [i for i in single_indices[lbl] if i not in chosen]
                    if not avail:
                        continue
                    singles_feasible = _current_can_complete(require_singles=True)
                    safe = (
                        _filter_feasible_by_mask(avail, require_singles=True)
                        if singles_feasible
                        else []
                    )
                    if not safe:
                        safe = _filter_feasible_by_mask(avail, require_singles=False)
                    if not safe:
                        continue
                    rng.shuffle(safe)
                    _pick(safe[0])
                    progressed = True
                if not progressed:
                    break

        # 1c. Uniform natural remainder: fill remaining positive quotas rarest-label-first
        #     uniformly among candidates that preserve a feasible joint completion, falling
        #     back to greedy packing when slots are tight (finishing each label sequentially
        #     maximizes eligible labels when total quotas are infeasible).
        for lbl in ordered_labels:
            if skip_doomed_labels and not eligible_possible[lbl]:
                continue
            while (
                len(selected_idx) < target
                and pos_counts[lbl] < min_positives
                and (target - len(selected_idx)) > _normal_need()
            ):
                avail = [i for i in pos_indices[lbl] if i not in chosen]
                if not avail:
                    break
                safe = _filter_feasible_by_mask(avail, require_singles=False)
                if safe:
                    avail = safe
                else:
                    neg_safe = [i for i in avail if _preserves_neg_quotas(i)]
                    if neg_safe:
                        avail = neg_safe
                rng.shuffle(avail)
                if _has_deficit(reserve=0):
                    best = max(avail, key=_unmet_coverage)
                else:
                    best = avail[0]
                _pick(best)

    # 2. Fill negative quotas rarest-negative-first, preserving joint completion
    #    (and packing unmet negatives when tight).
    for lbl in sorted(labels, key=lambda l: (not eligible_possible[l], avail_neg[l], l)):
        if skip_doomed_labels and not eligible_possible[lbl]:
            continue
        while len(selected_idx) < target and neg_counts[lbl] < min_negatives:
            avail = [i for i in neg_indices[lbl] if i not in chosen]
            if not avail:
                break
            if (target - len(selected_idx)) <= _normal_need():
                avail = [i for i in avail if label_cardinality[i] == 0]
                if not avail:
                    break
            safe = _filter_feasible_by_mask(avail, require_singles=False)
            if safe:
                avail = safe
            else:
                neg_safe = [i for i in avail if _preserves_neg_quotas(i)]
                if neg_safe:
                    avail = neg_safe
            if fill_mode == DRAW_FILL_NORMAL_FIRST or (target - len(selected_idx)) <= _normal_need():
                pure_cands = [i for i in avail if i in pure_normal_set]
                norm_cands = [i for i in avail if label_cardinality[i] == 0]
                if pure_cands:
                    avail = pure_cands
                elif norm_cands:
                    avail = norm_cands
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

    # 2a. When stratified negative weighting is active (require_other_negatives=True on
    #     multi-label campaigns), reserve >= 1 other-disease negative for every quota-eligible
    #     label (and >= 1 all-zero negative if missing) BEFORE normal_first/uniform fill can
    #     consume remaining slots. This lets doomed-label studies still supply required
    #     other-disease negatives for viable labels so feasible rounds are never voided.
    strat_active = bool(require_other_negatives) and num_labels > 1
    if strat_active and len(selected_idx) < target:
        quota_eligible = [
            lbl for lbl in labels if pos_counts[lbl] >= min_positives and neg_counts[lbl] >= min_negatives
        ]
        if quota_eligible:
            if normal_count < 1 and len(selected_idx) < target:
                norm_cands = [i for i in pure_normal_indices if i not in chosen] or [
                    i for i in normal_indices if i not in chosen
                ]
                if norm_cands:
                    rng.shuffle(norm_cands)
                    _pick(norm_cands[0])
            while len(selected_idx) < target and (target - len(selected_idx)) > _normal_need():
                needing_other = [
                    lbl
                    for lbl in quota_eligible
                    if not any(pool[i].labels[lbl] == 0 and label_cardinality[i] > 0 for i in selected_idx)
                ]
                if not needing_other:
                    break
                other_cands = [
                    i
                    for i in range(len(pool))
                    if i not in chosen
                    and label_cardinality[i] > 0
                    and any(pool[i].labels[lbl] == 0 for lbl in needing_other)
                ]
                if not other_cands:
                    break
                rng.shuffle(other_cands)
                best_other = max(
                    other_cands,
                    key=lambda i: sum(1 for lbl in needing_other if pool[i].labels[lbl] == 0),
                )
                _pick(best_other)

    # 2b. Top up campaign-negative (all-zero) scans to the soft reserve when slots remain,
    #     preferring explicitly finding-free (normal) studies before non-campaign findings.
    if normal_reserve > 0 and len(selected_idx) < target:
        chosen_normals = sum(1 for idx in selected_idx if label_cardinality[idx] == 0)
        need_normals = max(0, normal_reserve - chosen_normals)
        if need_normals > 0:
            pure_avail = [i for i in pure_normal_indices if i not in chosen]
            rng.shuffle(pure_avail)
            take_pure = min(need_normals, len(pure_avail), target - len(selected_idx))
            for i in pure_avail[:take_pure]:
                _pick(i)
            need_normals -= take_pure
        if need_normals > 0 and len(selected_idx) < target:
            other_norm = [i for i in normal_indices if i not in chosen]
            rng.shuffle(other_norm)
            for i in other_norm[: min(need_normals, target - len(selected_idx))]:
                _pick(i)

    # 3. Fill residual slots up to target. Under ``fill_mode='normal_first'``, prioritize
    #    explicitly normal then other campaign-negative scans before uniform pool fill so
    #    rounds stay closer to real-world low-prevalence screening specificity.
    if fill_mode == DRAW_FILL_NORMAL_FIRST and len(selected_idx) < target:
        pure_rest = [i for i in pure_normal_indices if i not in chosen]
        rng.shuffle(pure_rest)
        for i in pure_rest[: target - len(selected_idx)]:
            _pick(i)
    if fill_mode == DRAW_FILL_NORMAL_FIRST and len(selected_idx) < target:
        other_norm_rest = [i for i in normal_indices if i not in chosen]
        rng.shuffle(other_norm_rest)
        for i in other_norm_rest[: target - len(selected_idx)]:
            _pick(i)
    if len(selected_idx) < target:
        rest = [i for i in range(len(pool)) if i not in chosen]
        rng.shuffle(rest)
        for i in rest[: target - len(selected_idx)]:
            _pick(i)

    counts = _counts(selected_idx)
    if min_normal_studies > 0 and normal_count < min_normal_studies:
        eligible: tuple[str, ...] = ()
        skipped: tuple[str, ...] = tuple(labels)
    else:
        strat_active = bool(require_other_negatives) and num_labels > 1
        eligible_list: list[str] = []
        for lbl in labels:
            if counts[lbl]["pos"] < min_positives or counts[lbl]["neg"] < min_negatives:
                continue
            if strat_active:
                other_neg_cnt = sum(
                    1 for i in selected_idx if pool[i].labels[lbl] == 0 and label_cardinality[i] > 0
                )
                if normal_count < 1 or other_neg_cnt < 1:
                    continue
            eligible_list.append(lbl)
        eligible = tuple(eligible_list)
        skipped = tuple(lbl for lbl in labels if lbl not in eligible)

    policy_params: dict[str, Any] = {
        "multi_label_share": float(multi_label_share),
        "single_label_share": float(single_label_share),
        "normal_reserve_share": float(normal_reserve_share),
    }
    if fill_mode != DRAW_FILL_UNIFORM:
        policy_params["fill_mode"] = fill_mode
    if min_normal_studies > 0:
        policy_params["min_normal_studies"] = int(min_normal_studies)
    if require_other_negatives and num_labels > 1:
        policy_params["require_other_negatives"] = True
    if skip_doomed_labels:
        policy_params["skip_doomed_labels"] = True

    return DrawSelection(
        draw_seed=draw_seed,
        listing_sha256=listing_hash,
        candidates=tuple(pool[i] for i in selected_idx),
        eligible_labels=eligible,
        skipped_labels=skipped,
        label_counts=counts,
        policy=DRAW_POLICY_BALANCED,
        policy_params=policy_params,
    )
