"""Pre-launch Campaign Draw UAC (User Acceptance Check) for ``balanced-v2``.

Read-only verification that a campaign manifest (default: ``campaign/fixtures/testnet-cxr-001.json``)
and the live DataHive unserved pool (or an offline ``--listing-json`` snapshot) satisfy
RADiant's ``balanced-v2`` stratified draw requirements before opening a campaign:

  (i)   Explicitly normal / campaign-negative X-rays (``normal_reserve_share``, default 15%)
  (ii)  Isolated single-condition X-rays (``single_label_share``, default 50% of ``min_positives``)
  (iii) Co-occurring multi-condition X-rays (``multi_label_share``, default 20% of ``min_positives``)

Never calls ``GET /files/{filename}/url`` — serves ZERO images and consumes ZERO daily quota.

Examples:
    export DATAHIVE_API_BASE="https://api-stg.example.invalid/api"
    export DATAHIVE_API_KEY="..."   # or omit on a TTY to be prompted securely
    uv run python -m scripts.campaign_draw_uac
    uv run python -m scripts.campaign_draw_uac \\
        --manifest campaign/fixtures/testnet-cxr-001.json \\
        --simulate-rounds 3 \\
        --out /tmp/testnet-cxr-001-draw-uac.md \\
        --json-out /tmp/testnet-cxr-001-draw-uac.json
    uv run python -m scripts.campaign_draw_uac --listing-json /tmp/listing.json
"""

from __future__ import annotations

import argparse
import getpass
import json
import math
import os
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from campaign import models as campaign_models
from campaign.manifest import compute_manifest_hash, normalise_pins
from data.adapter import extract_labels
from data.datahive_client import DataHiveClient
from data.draw import (
    DEFAULT_DRAW_POLICY,
    DEFAULT_FILL_MODE,
    DEFAULT_MIN_NORMAL_STUDIES,
    DEFAULT_MULTI_LABEL_SHARE,
    DEFAULT_NORMAL_RESERVE_SHARE,
    DEFAULT_SINGLE_LABEL_SHARE,
    DrawSelection,
    _is_explicitly_normal,
    canonical_listing_sha256,
    compute_draw_seed,
    select_round_studies,
)

DEFAULT_MANIFEST = "campaign/fixtures/testnet-cxr-001.json"
DEFAULT_SEED_HASH = "0x" + "a5" * 32


@dataclass(frozen=True)
class GateResult:
    gate_id: str
    title: str
    status: str  # PASS | WARN | FAIL
    detail: str


def _classify_entries(
    entries: Sequence[dict[str, Any]],
    *,
    labels: Sequence[str],
    positive_certainty: Sequence[str],
    countries: Sequence[str] = (),
) -> dict[str, Any]:
    """Compute pool-level or round-level normal / single-condition / multi-condition metrics."""
    country_set = {c.strip().upper() for c in countries if c}
    seen_names: set[str] = set()
    seen_hashes: set[str] = set()
    dup_names = 0
    dup_hashes = 0
    country_filtered = 0

    kept: list[tuple[dict[str, Any], dict[str, int], int, bool]] = []
    country_counts: Counter[str] = Counter()
    certainty_counts: Counter[str] = Counter()
    date_counts: Counter[str] = Counter()
    combo_counts: Counter[str] = Counter()

    for entry in sorted(entries, key=lambda e: str(e.get("filename", ""))):
        name = str(entry.get("filename", ""))
        if not name or name in seen_names:
            dup_names += 1
            continue
        if country_set and str(entry.get("country", "")).strip().upper() not in country_set:
            country_filtered += 1
            continue
        digest = str(entry.get("sha256", "")).strip().lower()
        if digest and digest in seen_hashes:
            dup_hashes += 1
            continue
        seen_names.add(name)
        if digest:
            seen_hashes.add(digest)

        findings = entry.get("findings") or []
        lbls = extract_labels(findings, labels, positive_certainty=positive_certainty)
        active = [lbl for lbl in labels if lbls[lbl] == 1]
        card = len(active)
        explicit_norm = card == 0 and _is_explicitly_normal(findings)
        kept.append((entry, lbls, card, explicit_norm))

        country_counts[str(entry.get("country") or "?").strip().upper()] += 1
        if entry.get("date"):
            date_counts[str(entry["date"])] += 1
        for f in findings:
            if isinstance(f, dict) and f.get("certainty"):
                certainty_counts[str(f["certainty"]).strip().lower()] += 1
        if card >= 2:
            combo_counts["+".join(active)] += 1

    total = len(kept)
    explicit_normal_n = sum(1 for _e, _l, _c, en in kept if en)
    all_zero_n = sum(1 for _e, _l, c, _en in kept if c == 0)
    single_n = sum(1 for _e, _l, c, _en in kept if c == 1)
    multi_n = sum(1 for _e, _l, c, _en in kept if c >= 2)

    per_label: dict[str, dict[str, int]] = {}
    for lbl in labels:
        pos = sum(1 for _e, l, _c, _en in kept if l[lbl] == 1)
        neg = total - pos
        singles = sum(1 for _e, l, c, _en in kept if l[lbl] == 1 and c == 1)
        multis = sum(1 for _e, l, c, _en in kept if l[lbl] == 1 and c >= 2)
        per_label[lbl] = {
            "pos": pos,
            "neg": neg,
            "single": singles,
            "multi": multis,
        }

    def _pct(n: int) -> float:
        return round((100.0 * n / total), 1) if total > 0 else 0.0

    dates_sorted = sorted(date_counts.keys())
    return {
        "raw_entries": len(entries),
        "usable_entries": total,
        "country_filtered_out": country_filtered,
        "duplicate_filenames": dup_names,
        "duplicate_sha256s": dup_hashes,
        "date_range": [dates_sorted[0], dates_sorted[-1]] if dates_sorted else [],
        "distinct_dates": len(dates_sorted),
        "countries": dict(sorted(country_counts.items())),
        "certainties": dict(sorted(certainty_counts.items())),
        "composition": {
            "explicitly_normal": explicit_normal_n,
            "explicitly_normal_pct": _pct(explicit_normal_n),
            "all_zero_campaign_negative": all_zero_n,
            "all_zero_pct": _pct(all_zero_n),
            "single_condition": single_n,
            "single_condition_pct": _pct(single_n),
            "multi_condition": multi_n,
            "multi_condition_pct": _pct(multi_n),
        },
        "per_label": per_label,
        "top_multi_combos": dict(combo_counts.most_common(10)),
    }


def _round_summary(
    sel: DrawSelection,
    *,
    ordinal: int,
    labels: Sequence[str],
    positive_certainty: Sequence[str],
    min_positives: int,
    min_negatives: int,
    single_target: int,
    multi_target: int,
    normal_reserve: int,
) -> dict[str, Any]:
    drawn_entries = [c.entry for c in sel.candidates]
    stats = _classify_entries(drawn_entries, labels=labels, positive_certainty=positive_certainty)
    return {
        "round_ordinal": ordinal,
        "draw_seed": sel.draw_seed,
        "drawn_count": len(sel.candidates),
        "eligible_labels": list(sel.eligible_labels),
        "skipped_labels": list(sel.skipped_labels),
        "composition": stats["composition"],
        "per_label": stats["per_label"],
        "top_multi_combos": stats["top_multi_combos"],
        "targets": {
            "min_positives": min_positives,
            "min_negatives": min_negatives,
            "single_target": single_target,
            "multi_target": multi_target,
            "normal_reserve": normal_reserve,
        },
    }


def run_campaign_draw_uac(
    raw_manifest: dict[str, Any],
    listing: Sequence[dict[str, Any]],
    *,
    seed_block_hash: str = DEFAULT_SEED_HASH,
    simulate_rounds: int = 3,
    multi_label_share: float | None = None,
    single_label_share: float | None = None,
    normal_reserve_share: float | None = None,
    fill_mode: str | None = None,
    min_normal_studies: int | None = None,
    require_multi_label: bool = False,
    source_label: str = "datahive",
) -> dict[str, Any]:
    """Run all pre-launch ``balanced-v2`` UAC gates on a manifest and unserved listing."""
    if simulate_rounds < 1:
        raise ValueError("simulate_rounds must be >= 1")

    gates: list[GateResult] = []

    # C1: Manifest validation & canonical hash
    pinned = normalise_pins(raw_manifest)
    manifest_hash = compute_manifest_hash(pinned)
    manifest_warnings = campaign_models.scoring_warnings(pinned["scoring_rule"]) + campaign_models.round_warnings(
        pinned["rounds"], pinned["labels"]
    )
    campaign_id = str(pinned["campaign_id"])
    labels = tuple(pinned["labels"])
    data_pool = pinned["data_pool"]
    rounds_cfg = pinned["rounds"]
    sampling_cfg = rounds_cfg.get("sampling") or {}
    multi_label_share = (
        float(sampling_cfg.get("multi_label_share", DEFAULT_MULTI_LABEL_SHARE))
        if multi_label_share is None
        else float(multi_label_share)
    )
    single_label_share = (
        float(sampling_cfg.get("single_label_share", DEFAULT_SINGLE_LABEL_SHARE))
        if single_label_share is None
        else float(single_label_share)
    )
    normal_reserve_share = (
        float(sampling_cfg.get("normal_reserve_share", DEFAULT_NORMAL_RESERVE_SHARE))
        if normal_reserve_share is None
        else float(normal_reserve_share)
    )
    fill_mode = str(sampling_cfg.get("fill_mode", DEFAULT_FILL_MODE)) if fill_mode is None else str(fill_mode)
    min_normal_studies = (
        int(sampling_cfg.get("min_normal_studies", DEFAULT_MIN_NORMAL_STUDIES))
        if min_normal_studies is None
        else int(min_normal_studies)
    )
    draw_policy = str(sampling_cfg.get("policy", DEFAULT_DRAW_POLICY))
    scoring_cfg = pinned.get("scoring_rule") or {}
    require_other_neg = len(labels) > 1 and scoring_cfg.get("healthy_negative_weight") is not None
    skip_doomed = draw_policy != "greedy-v1"
    sample_size = int(rounds_cfg["round_sample_size"])
    min_pos = int(rounds_cfg["min_positives_per_label"])
    min_neg = int(rounds_cfg["min_negatives_per_label"])
    countries = tuple(data_pool.get("countries") or ())
    pos_cert = tuple(data_pool.get("positive_certainty") or ("definite", "probable"))

    single_target = math.floor(min_pos * single_label_share + 1e-9)
    multi_target = math.floor(min_pos * multi_label_share + 1e-9)
    normal_reserve = max(round(sample_size * normal_reserve_share), min_normal_studies)

    gates.append(
        GateResult(
            "C1",
            "Manifest validation & hash",
            "PASS",
            f"campaign_id={campaign_id}, labels={list(labels)}, sample_size={sample_size}, "
            f"min_pos={min_pos}, min_neg={min_neg}, warnings={len(manifest_warnings)}",
        )
    )

    # Pool analysis
    listing_sha = canonical_listing_sha256(listing)
    pool = _classify_entries(listing, labels=labels, positive_certainty=pos_cert, countries=countries)
    usable = int(pool["usable_entries"])

    # C2: Pool size
    gates.append(
        GateResult(
            "C2",
            "Listing pool size >= round_sample_size",
            "PASS" if usable >= sample_size else "FAIL",
            f"usable={usable} (raw={pool['raw_entries']}, dup_sha256={pool['duplicate_sha256s']}, "
            f"country_filtered={pool['country_filtered_out']}) vs sample_size={sample_size}",
        )
    )

    # C3: Per-label hard quota supply
    short_pos = [lbl for lbl in labels if pool["per_label"][lbl]["pos"] < min_pos]
    short_neg = [lbl for lbl in labels if pool["per_label"][lbl]["neg"] < min_neg]
    gates.append(
        GateResult(
            "C3",
            "Pool per-label positive & negative quota supply",
            "PASS" if (not short_pos and not short_neg) else "FAIL",
            "all labels meet min_positives & min_negatives"
            if (not short_pos and not short_neg)
            else f"short_pos={short_pos}, short_neg={short_neg}",
        )
    )

    # C4: Subpopulation availability (normal / single / multi)
    comp = pool["composition"]
    short_single = [lbl for lbl in labels if pool["per_label"][lbl]["single"] < single_target]
    short_multi = [lbl for lbl in labels if pool["per_label"][lbl]["multi"] < multi_target]
    short_normal = comp["explicitly_normal"] < normal_reserve or comp["all_zero_campaign_negative"] < min_normal_studies
    c4_hard_fail = short_normal or bool(short_single) or (require_multi_label and bool(short_multi))
    if c4_hard_fail:
        c4_status = "FAIL"
    elif short_multi:
        c4_status = "WARN"
    else:
        c4_status = "PASS"
    c4_parts = [
        f"normal={comp['explicitly_normal']} ({comp['explicitly_normal_pct']}%, target>={normal_reserve}, hard_floor>={min_normal_studies})",
        f"single_short={short_single or 'none'} (target>={single_target}/label)",
        f"multi_short={short_multi or 'none'} (target>={multi_target}/label, pool_multi={comp['multi_condition']})",
    ]
    gates.append(GateResult("C4", "Pool subpopulations (normal / single / multi)", c4_status, "; ".join(c4_parts)))

    # C5: Determinism & order-invariance on reversed listing
    rounds_out: list[dict[str, Any]] = []
    if usable > 0:
        seed1 = compute_draw_seed(seed_block_hash, campaign_id, 1)
        sel1 = select_round_studies(
            listing,
            manifest_labels=labels,
            draw_seed=seed1,
            sample_size=sample_size,
            min_positives=min_pos,
            min_negatives=min_neg,
            positive_certainty=pos_cert,
            countries=countries,
            policy=draw_policy,
            multi_label_share=multi_label_share,
            single_label_share=single_label_share,
            normal_reserve_share=normal_reserve_share,
            fill_mode=fill_mode,
            min_normal_studies=min_normal_studies,
            require_other_negatives=require_other_neg,
            skip_doomed_labels=skip_doomed,
        )
        sel1_rev = select_round_studies(
            list(reversed(listing)),
            manifest_labels=labels,
            draw_seed=seed1,
            sample_size=sample_size,
            min_positives=min_pos,
            min_negatives=min_neg,
            positive_certainty=pos_cert,
            countries=countries,
            policy=draw_policy,
            multi_label_share=multi_label_share,
            single_label_share=single_label_share,
            normal_reserve_share=normal_reserve_share,
            fill_mode=fill_mode,
            min_normal_studies=min_normal_studies,
            require_other_negatives=require_other_neg,
            skip_doomed_labels=skip_doomed,
        )
        same_order = [c.entry["filename"] for c in sel1.candidates] == [c.entry["filename"] for c in sel1_rev.candidates]
        same_hash = sel1.listing_sha256 == sel1_rev.listing_sha256
        gates.append(
            GateResult(
                "C5",
                "Determinism & order-invariance (reversed listing)",
                "PASS" if (same_order and same_hash) else "FAIL",
                f"identical_selection={same_order}, identical_listing_sha256={same_hash}",
            )
        )

        # Simulate rounds 1..simulate_rounds sequentially without replacement
        excluded_hashes: set[str] = set()
        excluded_names: set[str] = set()
        for ordinal in range(1, simulate_rounds + 1):
            if ordinal == 1:
                sel = sel1
            else:
                rem_listing = [
                    e
                    for e in listing
                    if str(e.get("filename", "")) not in excluded_names
                    and str(e.get("sha256", "")).strip().lower() not in excluded_hashes
                ]
                seed_k = compute_draw_seed(seed_block_hash, campaign_id, ordinal)
                sel = select_round_studies(
                    rem_listing,
                    manifest_labels=labels,
                    draw_seed=seed_k,
                    sample_size=sample_size,
                    min_positives=min_pos,
                    min_negatives=min_neg,
                    positive_certainty=pos_cert,
                    countries=countries,
                    exclude_sha256s=excluded_hashes,
                    policy=draw_policy,
                    multi_label_share=multi_label_share,
                    single_label_share=single_label_share,
                    normal_reserve_share=normal_reserve_share,
                    fill_mode=fill_mode,
                    min_normal_studies=min_normal_studies,
                    require_other_negatives=require_other_neg,
                    skip_doomed_labels=skip_doomed,
                )
            rs = _round_summary(
                sel,
                ordinal=ordinal,
                labels=labels,
                positive_certainty=pos_cert,
                min_positives=min_pos,
                min_negatives=min_neg,
                single_target=single_target,
                multi_target=multi_target,
                normal_reserve=normal_reserve,
            )
            rounds_out.append(rs)
            for cand in sel.candidates:
                excluded_names.add(str(cand.entry.get("filename", "")))
                digest = str(cand.entry.get("sha256", "")).strip().lower()
                if digest:
                    excluded_hashes.add(digest)

        # C6: Round 1 draw quality
        r1 = rounds_out[0]
        r1_comp = r1["composition"]
        r1_short_single = [
            lbl
            for lbl in labels
            if r1["per_label"][lbl]["single"] < min(single_target, pool["per_label"][lbl]["single"])
        ]
        r1_short_multi = [
            lbl
            for lbl in labels
            if r1["per_label"][lbl]["multi"] < min(multi_target, pool["per_label"][lbl]["multi"])
        ]
        r1_norm_target = max(min(normal_reserve, comp["all_zero_campaign_negative"]), min_normal_studies)
        r1_norm_ok = r1_comp["all_zero_campaign_negative"] >= r1_norm_target
        c6_ok = (
            r1["drawn_count"] == sample_size
            and not r1["skipped_labels"]
            and not r1_short_single
            and (not require_multi_label or not r1_short_multi)
            and r1_norm_ok
        )
        gates.append(
            GateResult(
                "C6",
                "Round 1 balanced-v2 draw meets quotas & shares",
                "PASS" if c6_ok else "FAIL",
                f"drawn={r1['drawn_count']}/{sample_size}, skipped={r1['skipped_labels'] or 'none'}, "
                f"normal={r1_comp['explicitly_normal']} (all-zero={r1_comp['all_zero_campaign_negative']}), "
                f"single={r1_comp['single_condition']} ({r1_comp['single_condition_pct']}%), "
                f"multi={r1_comp['multi_condition']} ({r1_comp['multi_condition_pct']}%), "
                f"single_miss={r1_short_single or 'none'}, multi_miss={r1_short_multi or 'none'}",
            )
        )

        # C7: Multi-round sustainability
        failing_rounds = [
            r["round_ordinal"]
            for r in rounds_out
            if r["drawn_count"] < sample_size or bool(r["skipped_labels"])
        ]
        gates.append(
            GateResult(
                "C7",
                f"Multi-round sustainability ({simulate_rounds} consecutive disjoint rounds)",
                "PASS" if not failing_rounds else "FAIL",
                f"all {simulate_rounds} consecutive {sample_size}-study rounds passed with 0 skipped labels"
                if not failing_rounds
                else f"rounds with skipped labels or short draws: {failing_rounds}",
            )
        )
    else:
        gates.append(GateResult("C5", "Determinism & order-invariance", "FAIL", "empty usable pool"))
        gates.append(GateResult("C6", "Round 1 balanced-v2 draw", "FAIL", "empty usable pool"))
        gates.append(GateResult("C7", f"Multi-round sustainability ({simulate_rounds} rounds)", "FAIL", "empty usable pool"))

    return {
        "ran_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": source_label,
        "manifest": {
            "campaign_id": campaign_id,
            "manifest_hash": manifest_hash,
            "labels": list(labels),
            "countries": list(countries),
            "positive_certainty": list(pos_cert),
            "round_sample_size": sample_size,
            "min_positives_per_label": min_pos,
            "min_negatives_per_label": min_neg,
            "warnings": manifest_warnings,
        },
        "policy": {
            "name": draw_policy,
            "multi_label_share": multi_label_share,
            "single_label_share": single_label_share,
            "normal_reserve_share": normal_reserve_share,
            "fill_mode": fill_mode,
            "min_normal_studies": min_normal_studies,
            "single_target_per_label": single_target,
            "multi_target_per_label": multi_target,
            "normal_reserve_studies": normal_reserve,
            "require_multi_label": require_multi_label,
        },
        "listing_sha256": listing_sha,
        "pool": pool,
        "simulated_rounds": rounds_out,
        "gates": [asdict(g) for g in gates],
        "passed": all(g.status != "FAIL" for g in gates),
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    m = report["manifest"]
    p = report["policy"]
    pool = report["pool"]
    comp = pool["composition"]
    labels = m["labels"]

    lines = [
        f"# Campaign Pre-Launch Draw UAC — `{m['campaign_id']}`",
        "",
        f"- **Ran at (UTC):** `{report['ran_at']}`",
        f"- **Source:** `{report['source']}` (read-only; 0 images served)",
        f"- **Manifest hash:** `{m['manifest_hash']}`",
        f"- **Listing SHA-256:** `{report['listing_sha256']}`",
        f"- **Draw policy:** `{p['name']}` (fill_mode `{p['fill_mode']}`, normal reserve `{p['normal_reserve_share']:.0%}` = {p['normal_reserve_studies']}, "
        f"hard normal floor `{p['min_normal_studies']}`, "
        f"single-label floor `{p['single_label_share']:.0%}` = {p['single_target_per_label']}/label, "
        f"multi-label slice `{p['multi_label_share']:.0%}` = {p['multi_target_per_label']}/label)",
        f"- **Campaign quotas:** `round_sample_size={m['round_sample_size']}`, "
        f"`min_positives_per_label={m['min_positives_per_label']}`, "
        f"`min_negatives_per_label={m['min_negatives_per_label']}`, "
        f"`positive_certainty={m['positive_certainty']}`, `countries={m['countries'] or ['ANY']}`",
        "",
        "## 1. UAC Gates",
        "",
        "| Gate | Check | Status | Details |",
        "| --- | --- | --- | --- |",
    ]
    for g in report["gates"]:
        detail = str(g["detail"]).replace("|", "\\|")
        lines.append(f"| {g['gate_id']} | {g['title']} | **{g['status']}** | {detail} |")

    verdict = "READY FOR LAUNCH" if report["passed"] else "BLOCKED — FIX FAILED GATES"
    lines.extend(["", f"**Overall Verdict:** **{verdict}**", ""])

    lines.extend(
        [
            "## 2. Available Pool Breakdown",
            "",
            f"- **Usable unserved studies:** `{pool['usable_entries']}` (raw `{pool['raw_entries']}`, duplicate SHA-256s `{pool['duplicate_sha256s']}`, country-filtered `{pool['country_filtered_out']}`)",
            f"- **Date span:** `{pool['date_range']}` ({pool['distinct_dates']} UTC day(s))",
            f"- **Countries:** `{pool['countries']}`",
            f"- **Finding certainties:** `{pool['certainties']}`",
            "",
            "| Bucket | Count | Share of Pool |",
            "| --- | ---: | ---: |",
            f"| (i) Explicitly normal (`normal`, zero active/possible pathology) | {comp['explicitly_normal']} | {comp['explicitly_normal_pct']:.1f}% |",
            f"| (i-b) All-zero (campaign-negative) | {comp['all_zero_campaign_negative']} | {comp['all_zero_pct']:.1f}% |",
            f"| (ii) Single-condition (`cardinality == 1`) | {comp['single_condition']} | {comp['single_condition_pct']:.1f}% |",
            f"| (iii) Multi-condition co-occurring (`cardinality >= 2`) | {comp['multi_condition']} | {comp['multi_condition_pct']:.1f}% |",
            "",
            "### Pool Supply per Campaign Label",
            "",
            "| Label | Positives | Negatives | Isolated Singles | Multi-Label Pos | Est. Solo-Quota Rounds |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    min_pos = max(1, int(m["min_positives_per_label"]))
    for lbl in labels:
        st = pool["per_label"][lbl]
        est = st["pos"] // min_pos
        lines.append(
            f"| `{lbl}` | {st['pos']} | {st['neg']} | {st['single']} | {st['multi']} | ~{est} |"
        )

    if pool["top_multi_combos"]:
        lines.extend(["", "### Top Multi-Condition Co-Occurrences in Pool", "", "| Combination | Count |", "| --- | ---: |"])
        for combo, cnt in pool["top_multi_combos"].items():
            lines.append(f"| `{combo}` | {cnt} |")

    lines.extend(["", "## 3. Simulated Consecutive `balanced-v2` Rounds (Without Replacement)", ""])
    lines.extend(
        [
            "| Round | Drawn | Skipped Labels | (i) Normal (All-Zero) | (ii) Single-Condition | (iii) Multi-Condition |",
            "| ---: | ---: | --- | ---: | ---: | ---: |",
        ]
    )
    for r in report["simulated_rounds"]:
        rc = r["composition"]
        skipped = ", ".join(r["skipped_labels"]) if r["skipped_labels"] else "none"
        lines.append(
            f"| {r['round_ordinal']} | {r['drawn_count']} | {skipped} | "
            f"{rc['explicitly_normal']} ({rc['explicitly_normal_pct']:.1f}%) / {rc['all_zero_campaign_negative']} ({rc['all_zero_pct']:.1f}%) | "
            f"{rc['single_condition']} ({rc['single_condition_pct']:.1f}%) | "
            f"{rc['multi_condition']} ({rc['multi_condition_pct']:.1f}%) |"
        )

    for r in report["simulated_rounds"]:
        lines.extend(
            [
                "",
                f"### Round {r['round_ordinal']} Per-Label Breakdown (`seed={r['draw_seed'][:16]}…`)",
                "",
                "| Label | Pos (min) | Neg (min) | Single (target) | Multi (target) | Eligible |",
                "| --- | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        t = r["targets"]
        elig_set = set(r["eligible_labels"])
        for lbl in labels:
            st = r["per_label"][lbl]
            ok = "YES" if lbl in elig_set else "NO"
            lines.append(
                f"| `{lbl}` | {st['pos']} ({t['min_positives']}) | {st['neg']} ({t['min_negatives']}) | "
                f"{st['single']} ({t['single_target']}) | {st['multi']} ({t['multi_target']}) | **{ok}** |"
            )

    return "\n".join(lines) + "\n"


def _load_listing_file(path: Path) -> list[dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict) and isinstance(raw.get("files"), list):
        return raw["files"]
    raise ValueError(f"listing JSON at {path} must be a list of FileEntry objects or a dict with 'files'")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m scripts.campaign_draw_uac",
        description="Read-only pre-launch UAC for balanced-v2 campaign draws against a DataHive listing.",
    )
    p.add_argument(
        "--manifest",
        default=DEFAULT_MANIFEST,
        help=f"Path to campaign manifest JSON (default: {DEFAULT_MANIFEST})",
    )
    p.add_argument(
        "--base",
        default=os.getenv("DATAHIVE_API_BASE", ""),
        help="DataHive API base URL ending in /api (default: $DATAHIVE_API_BASE)",
    )
    p.add_argument(
        "--api-key-env",
        default="DATAHIVE_API_KEY",
        help="Environment variable holding x-api-key (default: DATAHIVE_API_KEY; prompts on TTY if unset)",
    )
    p.add_argument(
        "--mode",
        choices=("spec", "demo"),
        default=os.getenv("DATAHIVE_API_MODE", "spec"),
        help="DataHive client mode (default: spec)",
    )
    p.add_argument("--date", default=None, help="Optional UTC YYYY-MM-DD date filter for GET /files")
    p.add_argument(
        "--listing-json",
        default=None,
        metavar="PATH",
        help="Run offline against a saved /files JSON snapshot instead of querying DataHive",
    )
    p.add_argument(
        "--save-listing-json",
        default=None,
        metavar="PATH",
        help="Optional path to save the fetched /files listing snapshot for offline replay",
    )
    p.add_argument(
        "--simulate-rounds",
        type=int,
        default=3,
        help="Number of consecutive non-overlapping rounds to simulate (default: 3)",
    )
    p.add_argument(
        "--seed-hash",
        default=DEFAULT_SEED_HASH,
        help="Synthetic finalized block hash used to seed deterministic draw simulation",
    )
    p.add_argument("--multi-label-share", type=float, default=None)
    p.add_argument("--single-label-share", type=float, default=None)
    p.add_argument("--normal-reserve-share", type=float, default=None)
    p.add_argument("--fill-mode", choices=("uniform", "normal_first"), default=None)
    p.add_argument("--min-normal-studies", type=int, default=None)
    p.add_argument(
        "--require-multi-label",
        action="store_true",
        help="Fail C4/C6 if any label falls short of multi_label_share (default: WARN when scarce in pool)",
    )
    p.add_argument("--timeout", type=float, default=60.0, help="HTTP timeout in seconds (default: 60)")
    try:
        default_max_rpm = max(0, int((os.getenv("DATAHIVE_MAX_RPM") or "0").strip() or "0"))
    except ValueError:
        default_max_rpm = 0
    p.add_argument(
        "--max-rpm",
        type=int,
        default=default_max_rpm,
        help="Max DataHive requests/minute pacing for GET /files pagination (default: $DATAHIVE_MAX_RPM or 0)",
    )
    p.add_argument("--out", default=None, metavar="PATH", help="Write Markdown UAC report to PATH")
    p.add_argument("--json-out", default=None, metavar="PATH", help="Write structured JSON report to PATH")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    manifest_path = Path(args.manifest)
    if not manifest_path.is_file():
        print(f"error: manifest not found: {manifest_path}", file=sys.stderr)
        return 2
    raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    list_http_attempts = 0
    list_pages = 0
    if args.listing_json:
        listing_path = Path(args.listing_json)
        listing = _load_listing_file(listing_path)
        source_label = f"offline:{listing_path}"
    else:
        base = (args.base or "").strip()
        if not base:
            print(
                "error: set --base / DATAHIVE_API_BASE or pass --listing-json PATH",
                file=sys.stderr,
            )
            return 2
        api_key = os.getenv(args.api_key_env, "").strip()
        if not api_key:
            if sys.stdin.isatty():
                api_key = getpass.getpass(f"{args.api_key_env}: ").strip()
            if not api_key:
                print(f"error: {args.api_key_env} is not set", file=sys.stderr)
                return 2
        client = DataHiveClient(
            base,
            api_key,
            mode=args.mode,
            timeout_s=args.timeout,
            max_rpm=max(0, args.max_rpm),
        )
        listing = client.list_all_files(date=args.date, page_size=1000)
        list_pages = int(getattr(client, "last_list_pages", 0) or 0)
        list_http_attempts = int(getattr(client, "last_list_http_attempts", 0) or list_pages)
        source_label = f"{args.mode}:{client.base_url}"
        if args.save_listing_json:
            save_p = Path(args.save_listing_json)
            save_p.parent.mkdir(parents=True, exist_ok=True)
            save_p.write_text(json.dumps(listing, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    report = run_campaign_draw_uac(
        raw_manifest,
        listing,
        seed_block_hash=args.seed_hash,
        simulate_rounds=args.simulate_rounds,
        multi_label_share=args.multi_label_share,
        single_label_share=args.single_label_share,
        normal_reserve_share=args.normal_reserve_share,
        fill_mode=args.fill_mode,
        min_normal_studies=args.min_normal_studies,
        require_multi_label=args.require_multi_label,
        source_label=source_label,
    )
    report["list_pages"] = list_pages
    report["list_http_attempts"] = list_http_attempts

    md = render_markdown_report(report)
    print(md, end="")

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md, encoding="utf-8")
        print(f"Wrote Markdown report: {out_path}", file=sys.stderr)

    if args.json_out:
        json_path = Path(args.json_out)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Wrote JSON report: {json_path}", file=sys.stderr)

    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
