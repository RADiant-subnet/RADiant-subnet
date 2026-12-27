"""Auditor validator: verify owner round evidence and set weights every 360 blocks.

    # Recomputing auditor (default in CLI, R7.5): verifies every open campaign's
    # manifest_hash, leader_history (paginated to crown origin & bound to weight-set
    # snapshot cutoff), per-round evidence (AUROC + chance-adjusted F2-beta, relative
    # speed/cost, crown rule), independent burn UID, metagraph UID ownership, and
    # linear-decay weight vector bit-for-bit before submitting on-chain. Falls back
    # to the last verified vector ONLY when chain/subnet/API identity and current
    # metagraph UID holders still match.
    python -m scripts.auditor --api-url https://api.joinradiant.app --once --dry-run
    python -m scripts.auditor --api-url https://api.joinradiant.app \\
        --wallet-name val --wallet-hotkey default \\
        --burn-hotkey 5OwnerHotkey... \\
        --state-file ~/.local/state/radiant/auditor-state.json

    # Legacy R7 copy-only mode (no evidence recomputation):
    python -m scripts.auditor --api-url https://api.joinradiant.app --copy-only --once --dry-run
"""

from __future__ import annotations

import argparse
import asyncio
import ipaddress
import json
import logging
import math
import os
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import config
from campaign.manifest import compute_manifest_hash
from campaign.models import ACTIVE_CAMPAIGN_STATUSES
from chain.weights import submit_weights_on_chain, validate_weight_vector
from round.quality import compute_entry_quality
from round.rank import rank_round
from round.score import (
    EntryMetrics,
    clinical_overtake_quality_only_for,
    efficiency_overtake_for,
    eligible_label_aurocs,
    eligible_label_qualities,
    mean_eligible_auroc,
    min_crown_quality_for,
    min_overtake_error_reduction_for,
    min_overtake_pauroc_gain_for,
    require_non_regressing_quality_for,
    score_round_entries,
)
from sandbox.pricing import CURRENT_PRICING_VERSION, PRICING_SCHEDULES, compute_cost_usd
from weights.build import _allocate_weights, linear_decay_share

logger = logging.getLogger("radiant.auditor")

_FLOAT_TOL = 1e-6
_STATE_SCHEMA_VERSION = 2
_MAX_HISTORY_PAGES = 50
_DEFAULT_MAX_429_RETRIES = 5
_DEFAULT_MAX_RETRY_AFTER_S = 120.0


class AuditMismatchError(RuntimeError):
    """Raised when recomputed evidence, crowns, or emissions disagree with the owner API."""


class _HttpStatusError(RuntimeError):
    """HTTP error carrying the numeric status code for targeted route fallbacks."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


def _is_http_not_found(exc: Exception) -> bool:
    if isinstance(exc, _HttpStatusError):
        return exc.status_code == 404
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code == 404
    return False


def _parse_exact_int(value: Any) -> int | None:
    """Return ``int(value)`` only for exact integer identifiers; reject bools and fractional numbers."""
    if value is None or isinstance(value, (bool, float)):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        try:
            return int(s)
        except ValueError:
            return None
    return None


def _is_loopback_host(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _validate_api_url(api_url: str, *, allow_loopback_http: bool = False) -> str:
    base = api_url.rstrip("/")
    parsed = urllib.parse.urlsplit(base)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if scheme == "https" and host:
        return base
    if scheme == "http" and allow_loopback_http and host and _is_loopback_host(host):
        return base
    if scheme == "http":
        raise ValueError(
            f"api_url must use https:// for live submissions "
            f"(loopback http:// is permitted only for --dry-run): {api_url!r}"
        )
    raise ValueError(f"api_url must use https:// (or loopback http:// in --dry-run): {api_url!r}")


def _parse_retry_after(header_val: str | None, *, default_s: float, max_s: float) -> float:
    if header_val:
        try:
            val = float(header_val.strip())
            if math.isfinite(val) and val > 0:
                return min(val, max_s)
        except ValueError:
            pass
    return min(default_s, max_s)


def _http_get_json(
    url: str,
    *,
    timeout_s: float = 30.0,
    max_429_retries: int = _DEFAULT_MAX_429_RETRIES,
    max_retry_after_s: float = _DEFAULT_MAX_RETRY_AFTER_S,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Any:
    """GET JSON with bounded HTTP 429 Retry-After backoff so multi-round audits can finish."""
    req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "radiant-auditor/2.0"})
    for attempt in range(max_429_retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw = resp.read().decode("utf-8")
            return json.loads(raw)
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt < max_429_retries:
                retry_hdr = exc.headers.get("Retry-After") if exc.headers else None
                wait_s = _parse_retry_after(
                    retry_hdr,
                    default_s=float(min(60, 2 ** (attempt + 1))),
                    max_s=max_retry_after_s,
                )
                logger.info("auditor hit HTTP 429 on %s; waiting %.1fs (attempt %d/%d)", url, wait_s, attempt + 1, max_429_retries)
                sleep_fn(wait_s)
                continue
            body = exc.read().decode("utf-8", errors="replace")[:300]
            raise _HttpStatusError(exc.code, f"GET {url} returned HTTP {exc.code}: {body}") from None
    raise RuntimeError(f"GET {url} exhausted {max_429_retries} rate-limit retries")


def fetch_owner_weights(
    api_url: str,
    *,
    timeout_s: float = 30.0,
    allow_loopback_http: bool = False,
) -> dict[str, Any]:
    """Fetch and validate the latest weight vector from the owner's ``GET /v1/weights``."""
    base = _validate_api_url(api_url, allow_loopback_http=allow_loopback_http)
    payload = _http_get_json(f"{base}/v1/weights", timeout_s=timeout_s)
    raw_weights = payload.get("weights")
    if not isinstance(raw_weights, dict) or not raw_weights:
        raise ValueError("owner /v1/weights returned an empty or malformed weights map")
    clean = validate_weight_vector(raw_weights)
    return {
        "weight_set_id": payload.get("weight_set_id", payload.get("id")),
        "block_number": payload.get("block_number"),
        "burn_uid": payload.get("burn_uid"),
        "weights": clean,
        "breakdown": payload.get("breakdown", []),
    }


def _close(a: Any, b: Any, *, tol: float = _FLOAT_TOL) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, bool) or isinstance(b, bool):
        return False
    try:
        fa, fb = float(a), float(b)
    except (TypeError, ValueError):
        return False
    if not (math.isfinite(fa) and math.isfinite(fb)):
        return False
    return abs(fa - fb) <= tol


def verify_pricing_disclosure(disclosed: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Cross-check ``GET /v1/pricing`` against the auditor's local locked schedules.

    Raises ``AuditMismatchError`` if the owner API advertises unknown or tampered
    GPU/CPU/RAM rates or omits required schedule fields.
    """
    if not isinstance(disclosed, Mapping):
        raise AuditMismatchError("owner /v1/pricing returned a non-object payload")
    pv = disclosed.get("pricing_version")
    if not isinstance(pv, str) or pv not in PRICING_SCHEDULES:
        raise AuditMismatchError(
            f"owner /v1/pricing advertises unknown pricing_version={pv!r} (known: {sorted(PRICING_SCHEDULES)})"
        )

    def _check_one(version: str, reported: Mapping[str, Any]) -> dict[str, Any]:
        expected = PRICING_SCHEDULES.get(version)
        if expected is None:
            raise AuditMismatchError(f"owner /v1/pricing schedule {version!r} is not in auditor locked schedules")
        if not isinstance(reported, Mapping):
            raise AuditMismatchError(f"owner /v1/pricing schedule {version!r} is malformed")
        for field in ("sandbox_cpu_mem_multiplier", "cpu_usd_per_core_s", "memory_usd_per_gib_s"):
            if not _close(expected[field], reported.get(field), tol=1e-9):
                raise AuditMismatchError(
                    f"owner /v1/pricing schedule {version!r} {field} mismatch "
                    f"(api={reported.get(field)!r}, expected={expected[field]!r})"
                )
        rep_gpus = reported.get("gpu_usd_per_s")
        exp_gpus = expected["gpu_usd_per_s"]
        if not isinstance(rep_gpus, Mapping) or set(rep_gpus) != set(exp_gpus):
            raise AuditMismatchError(
                f"owner /v1/pricing schedule {version!r} GPU tier set mismatch "
                f"(api={sorted(rep_gpus) if isinstance(rep_gpus, Mapping) else rep_gpus!r}, expected={sorted(exp_gpus)})"
            )
        for tier, exp_rate in exp_gpus.items():
            if not _close(exp_rate, rep_gpus.get(tier), tol=1e-9):
                raise AuditMismatchError(
                    f"owner /v1/pricing schedule {version!r} GPU {tier!r} rate mismatch "
                    f"(api={rep_gpus.get(tier)!r}, expected={exp_rate!r})"
                )
        return dict(expected)

    verified: dict[str, dict[str, Any]] = {pv: _check_one(pv, disclosed)}
    schedules = disclosed.get("schedules")
    if schedules is not None:
        if not isinstance(schedules, Mapping) or pv not in schedules:
            raise AuditMismatchError(f"owner /v1/pricing schedules map missing active version {pv!r}")
        for k, sched in schedules.items():
            verified[str(k)] = _check_one(str(k), sched)
    return verified


def verify_round_evidence(
    evidence: Mapping[str, Any],
    campaign_manifest: Mapping[str, Any],
    *,
    expected_manifest_hash: str | None = None,
    verified_pricing: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Recompute every entry's quality (AUROC + chance-adjusted F-beta), speed, cost,
    final_score, and crown decision from settled round evidence
    (``GET /v1/campaigns/{campaign_id}/rounds/{round_ordinal}/evidence`` or
    ``GET /v1/rounds/{id}/evidence``).

    Raises ``AuditMismatchError`` on any discrepancy.
    """
    round_id = evidence.get("round_id")
    if evidence.get("status") != "completed":
        raise AuditMismatchError(f"round {round_id}: expected status='completed', got {evidence.get('status')!r}")

    calc_hash = compute_manifest_hash(campaign_manifest)
    if expected_manifest_hash and calc_hash != expected_manifest_hash:
        raise AuditMismatchError(
            f"round {round_id}: campaign manifest hash mismatch (computed {calc_hash}, expected {expected_manifest_hash})"
        )
    ev_hash = evidence.get("manifest_hash")
    if ev_hash and ev_hash != calc_hash:
        raise AuditMismatchError(
            f"round {round_id}: evidence manifest_hash {ev_hash} does not match campaign manifest {calc_hash}"
        )

    items = evidence.get("items")
    entries = evidence.get("entries")
    if not isinstance(items, list) or not items:
        raise AuditMismatchError(f"round {round_id}: evidence has no ground-truth items")
    if not isinstance(entries, list) or not entries:
        raise AuditMismatchError(f"round {round_id}: evidence has no round entries")

    # P1-1: Independently recompute draw-level eligible_labels & skipped_labels from
    # ground-truth items + manifest quotas instead of trusting owner-reported lists.
    from round.quality import compute_eligible_labels, min_eligible_labels_for

    expected_eligible, expected_skipped = compute_eligible_labels(items, campaign_manifest)
    reported_eligible = list(evidence.get("eligible_labels") or [])
    reported_skipped = list(evidence.get("skipped_labels") or [])
    if reported_eligible != expected_eligible or reported_skipped != expected_skipped:
        raise AuditMismatchError(
            f"round {round_id}: eligible/skipped labels mismatch "
            f"(recomputed eligible={expected_eligible}, skipped={expected_skipped}; "
            f"reported eligible={reported_eligible}, skipped={reported_skipped})"
        )
    if len(expected_eligible) < min_eligible_labels_for(campaign_manifest):
        raise AuditMismatchError(
            f"round {round_id}: only {len(expected_eligible)} eligible labels, below minimum "
            f"{min_eligible_labels_for(campaign_manifest)}"
        )
    draw_eligible_labels = expected_eligible
    manifest_labels = list(campaign_manifest["labels"])
    scoring_rule = campaign_manifest["scoring_rule"]

    metrics_list: list[EntryMetrics] = []
    entry_by_sub: dict[int, Mapping[str, Any]] = {}

    for entry in entries:
        sub_id = int(entry["submission_id"])
        role = str(entry["role"])
        status = str(entry["status"])
        commit_block = int(entry.get("commit_block", 0))
        entry_by_sub[sub_id] = entry

        if status == "scored":
            preds = entry.get("predictions")
            if not isinstance(preds, Mapping):
                raise AuditMismatchError(f"round {round_id} sub {sub_id}: missing predictions map")
            q_rep = compute_entry_quality(
                items=items,
                predictions_by_key=preds,
                key_field="opaque_item_id",
                manifest=campaign_manifest,
                eligible_labels=draw_eligible_labels,
            )
            if not _close(q_rep.quality, entry.get("quality_score")):
                raise AuditMismatchError(
                    f"round {round_id} sub {sub_id}: quality_score mismatch "
                    f"(recomputed={q_rep.quality}, reported={entry.get('quality_score')})"
                )
            if int(entry.get("failed_items", 0)) != q_rep.failed_items:
                raise AuditMismatchError(
                    f"round {round_id} sub {sub_id}: failed_items mismatch "
                    f"(recomputed={q_rep.failed_items}, reported={entry.get('failed_items')})"
                )
            reported_per_label = entry.get("per_label_metrics") or {}
            for lbl in manifest_labels:
                rec = q_rep.per_label.get(lbl)
                rep = reported_per_label.get(lbl)
                if not isinstance(rep, Mapping) or rec is None:
                    raise AuditMismatchError(f"round {round_id} sub {sub_id} label {lbl!r}: missing per_label_metrics")
                if bool(rep.get("included")) != bool(rec.get("included")):
                    raise AuditMismatchError(
                        f"round {round_id} sub {sub_id} label {lbl!r}: included mismatch "
                        f"(recomputed={rec.get('included')}, reported={rep.get('included')})"
                    )
                if rec.get("included"):
                    for field in (
                        "raw_metric",
                        "q",
                        "auroc",
                        "q_auroc",
                        "fbeta",
                        "chance_baseline",
                        "adjusted_fbeta",
                        "q_fbeta",
                        "max_fpr",
                        "target_prevalence",
                        "healthy_negative_weight",
                    ):
                        if field in rec and not _close(rec[field], rep.get(field)):
                            raise AuditMismatchError(
                                f"round {round_id} sub {sub_id} label {lbl!r} {field}: mismatch "
                                f"(recomputed={rec[field]}, reported={rep.get(field)})"
                            )
                    for int_field in ("healthy_negatives", "other_disease_negatives"):
                        if int_field in rec and rep.get(int_field) != rec[int_field]:
                            raise AuditMismatchError(
                                f"round {round_id} sub {sub_id} label {lbl!r} {int_field}: mismatch "
                                f"(recomputed={rec[int_field]}, reported={rep.get(int_field)})"
                            )
                elif rec.get("reason") and rep.get("reason") != rec.get("reason"):
                    raise AuditMismatchError(
                        f"round {round_id} sub {sub_id} label {lbl!r}: exclusion reason mismatch "
                        f"(recomputed={rec.get('reason')!r}, reported={rep.get('reason')!r})"
                    )
            wall_s = float(entry.get("sandbox_wall_s") or 0.0)
            cpus_req = entry.get("cpus_requested")
            mem_req = entry.get("memory_mib_requested")
            manifest_pv = scoring_rule.get("pricing_version") if isinstance(scoring_rule, Mapping) else None
            entry_pv_raw = entry.get("pricing_version")
            if manifest_pv is not None and entry_pv_raw is not None and str(entry_pv_raw) != str(manifest_pv):
                raise AuditMismatchError(
                    f"round {round_id} sub {sub_id}: pricing_version mismatch "
                    f"(entry={entry_pv_raw!r}, manifest={manifest_pv!r})"
                )
            requires_cost_check = (
                entry_pv_raw is not None
                or manifest_pv is not None
                or cpus_req is not None
                or mem_req is not None
            )
            if requires_cost_check:
                if (
                    cpus_req is None
                    or mem_req is None
                    or isinstance(cpus_req, bool)
                    or isinstance(mem_req, bool)
                ):
                    raise AuditMismatchError(
                        f"round {round_id} sub {sub_id}: missing or invalid cpus_requested/memory_mib_requested "
                        f"for independent cost verification"
                    )
                raw_gpu_req = entry.get("gpu_requested")
                gpu_req = None if raw_gpu_req is None else str(raw_gpu_req)
                entry_pv_str = str(entry_pv_raw or manifest_pv or CURRENT_PRICING_VERSION)
                if verified_pricing is not None and entry_pv_str not in verified_pricing:
                    raise AuditMismatchError(
                        f"round {round_id} sub {sub_id}: pricing_version {entry_pv_str!r} not in verified /v1/pricing schedules"
                    )
                try:
                    recomputed_cost = compute_cost_usd(
                        gpu_req,
                        wall_s,
                        cpus=int(cpus_req),
                        memory_mib=int(mem_req),
                        pricing_version=entry_pv_str,
                    )
                except (TypeError, ValueError) as exc:
                    raise AuditMismatchError(
                        f"round {round_id} sub {sub_id}: invalid hardware for cost verification ({exc})"
                    ) from None
                if not _close(recomputed_cost, entry.get("cost_usd")):
                    raise AuditMismatchError(
                        f"round {round_id} sub {sub_id}: cost_usd mismatch "
                        f"(recomputed={recomputed_cost}, reported={entry.get('cost_usd')})"
                    )
                verified_cost = recomputed_cost
            else:
                verified_cost = float(entry.get("cost_usd") or 0.0)
            metrics_list.append(
                EntryMetrics(
                    submission_id=sub_id,
                    role=role,
                    status="scored",
                    quality=q_rep.quality,
                    eval_s=wall_s,
                    cost_usd=verified_cost,
                    commit_block=commit_block,
                    mean_auroc=mean_eligible_auroc(q_rep.per_label),
                    label_aurocs=eligible_label_aurocs(q_rep.per_label),
                    label_qualities=eligible_label_qualities(q_rep.per_label),
                )
            )
        else:
            metrics_list.append(
                EntryMetrics(
                    submission_id=sub_id,
                    role=role,
                    status=status,
                    quality=0.0,
                    eval_s=0.0,
                    cost_usd=0.0,
                    commit_block=commit_block,
                )
            )

    recomputed_scored = score_round_entries(metrics_list, scoring_rule)
    for sub_id, sc in recomputed_scored.items():
        rep = entry_by_sub[sub_id]
        if sc.status == "scored":
            for name, rec_v, rep_v in (
                ("quality_score", sc.quality, rep.get("quality_score")),
                ("speed_score", sc.speed, rep.get("speed_score")),
                ("cost_score", sc.cost, rep.get("cost_score")),
                ("final_score", sc.final_score, rep.get("final_score")),
            ):
                if not _close(rec_v, rep_v):
                    raise AuditMismatchError(
                        f"round {round_id} sub {sub_id}: {name} mismatch (recomputed={rec_v}, reported={rep_v})"
                    )
        else:
            if rep.get("final_score") not in (None, 0, 0.0):
                raise AuditMismatchError(
                    f"round {round_id} sub {sub_id}: non-scored entry has non-zero final_score={rep.get('final_score')}"
                )

    overtake_epsilon = float(scoring_rule.get("overtake_epsilon", 0.01))
    min_crown_quality = min_crown_quality_for(scoring_rule)
    min_overtake_pauroc_gain = min_overtake_pauroc_gain_for(scoring_rule)
    min_overtake_error_reduction = min_overtake_error_reduction_for(scoring_rule)
    clinical_overtake_quality_only = clinical_overtake_quality_only_for(scoring_rule)
    require_non_regressing_quality = require_non_regressing_quality_for(scoring_rule)
    efficiency_overtake = efficiency_overtake_for(scoring_rule)
    decision = rank_round(
        metrics_list,
        recomputed_scored,
        overtake_epsilon=overtake_epsilon,
        min_crown_quality=min_crown_quality,
        min_overtake_pauroc_gain=min_overtake_pauroc_gain,
        min_overtake_error_reduction=min_overtake_error_reduction,
        clinical_overtake_quality_only=clinical_overtake_quality_only,
        require_non_regressing_quality=require_non_regressing_quality,
        efficiency_overtake=efficiency_overtake,
    )
    if decision.status != "completed":
        raise AuditMismatchError(
            f"round {round_id}: recomputed rank status is {decision.status!r} ({decision.void_reason}), expected 'completed'"
        )
    if decision.winner_submission_id != evidence.get("winner_submission_id"):
        raise AuditMismatchError(
            f"round {round_id}: winner_submission_id mismatch "
            f"(recomputed={decision.winner_submission_id}, reported={evidence.get('winner_submission_id')})"
        )
    if bool(decision.overtaken) != bool(evidence.get("overtaken")):
        raise AuditMismatchError(
            f"round {round_id}: overtaken mismatch "
            f"(recomputed={decision.overtaken}, reported={evidence.get('overtaken')})"
        )
    if not _close(decision.leader_quality, evidence.get("leader_quality")):
        raise AuditMismatchError(
            f"round {round_id}: leader_quality mismatch "
            f"(recomputed={decision.leader_quality}, reported={evidence.get('leader_quality')})"
        )

    winner_score = (
        recomputed_scored[decision.winner_submission_id].final_score
        if decision.winner_submission_id is not None and decision.winner_submission_id in recomputed_scored
        else None
    )
    leader_entry_ev = next((e for e in entries if str(e.get("role")) == "leader"), None)
    leader_sub_id = evidence.get("leader_submission_id")
    if leader_sub_id is None and leader_entry_ev is not None:
        leader_sub_id = int(leader_entry_ev["submission_id"])
    leader_hk = (
        entry_by_sub[int(leader_sub_id)]["hotkey"]
        if leader_sub_id is not None and int(leader_sub_id) in entry_by_sub
        else None
    )
    return {
        "round_id": int(round_id) if round_id is not None else None,
        "seed_block": int(evidence["seed_block"]),
        "leader_submission_id": int(leader_sub_id) if leader_sub_id is not None else None,
        "leader_hotkey": leader_hk,
        "winner_submission_id": decision.winner_submission_id,
        "winner_hotkey": entry_by_sub[decision.winner_submission_id]["hotkey"]
        if decision.winner_submission_id in entry_by_sub
        else None,
        "overtaken": decision.overtaken,
        "overtake_path": decision.overtake_path,
        "leader_quality": decision.leader_quality,
        "winner_score": winner_score,
        "scored": recomputed_scored,
    }


def _fetch_campaign_history_to_origin(
    base: str,
    campaign_id: str,
    getter: Callable[[str], Any],
    *,
    max_id: int | None = None,
    page_limit: int = 200,
    max_pages: int = _MAX_HISTORY_PAGES,
) -> list[dict[str, Any]]:
    """Paginate backward through ``leader-history`` until reaching the current crown's decay origin.

    Walks back across any ``defended`` rows and any decay-preserving ``overtaken`` rows
    (Path-2 efficiency or same-hotkey overtakes sharing the same ``won_at_block``) until
    reaching the originating ``seeded``, ``vacated``, or clinical ``overtaken`` anchor.
    Raises ``AuditMismatchError`` if history is truncated without an originating anchor.
    """
    collected: list[dict[str, Any]] = []
    before_id: int | None = None
    found_anchor = False
    target_won_at: int | None = None
    done = False

    for _ in range(max_pages):
        params = [f"limit={page_limit}"]
        if max_id is not None:
            params.append(f"max_id={max_id}")
        if before_id is not None:
            params.append(f"before_id={before_id}")
        url = f"{base}/v1/campaigns/{campaign_id}/leader-history?{'&'.join(params)}"
        payload = getter(url)
        page = payload.get("history", []) if isinstance(payload, Mapping) else []
        if not page:
            break
        for row in page:
            ev = str(row.get("event"))
            row_won_at = row.get("won_at_block")
            if not collected and row_won_at is not None:
                target_won_at = int(row_won_at)
            # Once we already anchored the current decay epoch (won_at_block == target_won_at),
            # stop before crossing into an older decay epoch — except walk through an immediate
            # seed-leader predecessor chain (is_seed_leader=True back to 'seeded') so Path-2 or
            # same-hotkey overtakes of a seed leader remain self-contained and verifiable.
            if (
                found_anchor
                and target_won_at is not None
                and row_won_at is not None
                and int(row_won_at) != target_won_at
            ):
                if bool(row.get("is_seed_leader")):
                    collected.append(dict(row))
                    if ev == "seeded":
                        done = True
                        break
                    continue
                done = True
                break
            collected.append(dict(row))
            if ev in ("seeded", "vacated"):
                found_anchor = True
                done = True
                break
            if ev == "overtaken":
                found_anchor = True
                if target_won_at is None:
                    done = True
                    break
        if done:
            break
        has_more = bool(payload.get("has_more")) if isinstance(payload, Mapping) else False
        next_before = payload.get("next_before_id") if isinstance(payload, Mapping) else None
        if not has_more:
            break
        if next_before is None:
            next_before = int(page[-1]["id"])
        if before_id is not None and int(next_before) >= before_id:
            raise AuditMismatchError(f"campaign {campaign_id}: leader-history pagination stalled at before_id={before_id}")
        before_id = int(next_before)

    if not collected:
        return []
    if not found_anchor:
        raise AuditMismatchError(
            f"campaign {campaign_id}: leader history truncated before reaching originating seeded/overtaken/vacated event"
        )
    return sorted(collected, key=lambda r: int(r["id"]))


def verify_campaign_leader_history(
    campaign: Mapping[str, Any],
    history: Sequence[Mapping[str, Any]],
    fetch_round_evidence: Callable[[int], dict[str, Any]],
    *,
    verified_pricing: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Replay a campaign's ``leader_history`` chronologically against per-round evidence.

    Requires every ``defended`` row to have a verified originating ``seeded`` or
    ``overtaken`` predecessor so defense rows can never forge ``won_at_block``,
    ``hotkey``, or ``is_seed_leader``. Returns the verified current leader dict
    (or ``None`` when vacant).
    """
    cid = str(campaign["campaign_id"])
    manifest = campaign["manifest"]
    expected_hash = str(campaign["manifest_hash"])
    if compute_manifest_hash(manifest) != expected_hash:
        raise AuditMismatchError(f"campaign {cid}: manifest does not match stored manifest_hash {expected_hash}")

    if not history:
        return None

    ordered = sorted(history, key=lambda r: int(r["id"]))
    round_cache: dict[int, dict[str, Any]] = {}
    current: dict[str, Any] | None = None

    for row in ordered:
        event = str(row["event"])
        if event == "vacated":
            if row.get("submission_id") is not None:
                raise AuditMismatchError(f"campaign {cid} history #{row['id']}: vacated row has submission_id")
            if row.get("round_id") is not None:
                rid = int(row["round_id"])
                if rid not in round_cache:
                    ev = fetch_round_evidence(rid)
                    if str(ev.get("campaign_id")) != cid:
                        raise AuditMismatchError(
                            f"campaign {cid} history #{row['id']}: round {rid} belongs to {ev.get('campaign_id')!r}"
                        )
                    round_cache[rid] = verify_round_evidence(
                        ev,
                        manifest,
                        expected_manifest_hash=expected_hash,
                        verified_pricing=verified_pricing,
                    )
                rs = round_cache[rid]
                if rs["winner_submission_id"] is not None or rs["overtaken"]:
                    raise AuditMismatchError(
                        f"campaign {cid} round {rid}: history says vacated, evidence has winner {rs['winner_submission_id']}"
                    )
            current = None
            continue
        if event == "seeded":
            if not row.get("is_seed_leader"):
                raise AuditMismatchError(f"campaign {cid} history #{row['id']}: seeded row must have is_seed_leader=true")
            current = {
                "leader_history_id": int(row["id"]),
                "submission_id": int(row["submission_id"]),
                "hotkey": str(row["hotkey"]),
                "won_at_block": int(row["won_at_block"]),
                "is_seed_leader": True,
                "round_id": row.get("round_id"),
            }
            continue
        if event not in ("overtaken", "defended"):
            raise AuditMismatchError(f"campaign {cid} history #{row['id']}: unknown event {event!r}")

        round_id = row.get("round_id")
        if round_id is None:
            raise AuditMismatchError(f"campaign {cid} history #{row['id']}: {event} row missing round_id")
        rid = int(round_id)
        if rid not in round_cache:
            ev = fetch_round_evidence(rid)
            if str(ev.get("campaign_id")) != cid:
                raise AuditMismatchError(
                    f"campaign {cid} history #{row['id']}: round {rid} belongs to {ev.get('campaign_id')!r}"
                )
            round_cache[rid] = verify_round_evidence(
                ev,
                manifest,
                expected_manifest_hash=expected_hash,
                verified_pricing=verified_pricing,
            )
        rs = round_cache[rid]

        sub_id = int(row["submission_id"])
        won_at = int(row["won_at_block"])

        if event == "overtaken":
            if not rs["overtaken"]:
                raise AuditMismatchError(f"campaign {cid} round {rid}: history says overtaken, evidence says defended")
            if sub_id != rs["winner_submission_id"]:
                raise AuditMismatchError(
                    f"campaign {cid} round {rid}: history winner {sub_id} != evidence winner {rs['winner_submission_id']}"
                )
            if rs["winner_hotkey"] and str(row["hotkey"]) != str(rs["winner_hotkey"]):
                raise AuditMismatchError(
                    f"campaign {cid} round {rid}: history hotkey {row['hotkey']} != evidence hotkey {rs['winner_hotkey']}"
                )
            if current is not None and (
                rs.get("leader_submission_id") is None
                or current["submission_id"] != int(rs["leader_submission_id"])
                or rs.get("leader_hotkey") is None
                or str(current["hotkey"]) != str(rs["leader_hotkey"])
            ):
                raise AuditMismatchError(
                    f"campaign {cid} round {rid}: predecessor {current['submission_id']} ({current['hotkey']}) "
                    f"!= evidence leader {rs.get('leader_submission_id')} ({rs.get('leader_hotkey')})"
                )
            preserve_decay = (
                current is not None
                and not bool(current["is_seed_leader"])
                and (
                    rs.get("overtake_path") == "efficiency"
                    or (rs["winner_hotkey"] is not None and str(rs["winner_hotkey"]) == str(current["hotkey"]))
                )
            )
            if preserve_decay:
                expected_won_at = int(current["won_at_block"])
            else:
                if (
                    current is None
                    and rs.get("leader_submission_id") is not None
                    and (
                        rs.get("overtake_path") == "efficiency"
                        or (
                            rs.get("winner_hotkey") is not None
                            and rs.get("leader_hotkey") is not None
                            and str(rs["winner_hotkey"]) == str(rs["leader_hotkey"])
                        )
                    )
                ):
                    raise AuditMismatchError(
                        f"campaign {cid} round {rid}: efficiency or same-hotkey overtake lacks verified predecessor leader row"
                    )
                expected_won_at = rs["seed_block"]
            if won_at != expected_won_at:
                raise AuditMismatchError(
                    f"campaign {cid} round {rid}: overtaken won_at_block {won_at} != expected {expected_won_at}"
                )
            if row.get("is_seed_leader"):
                raise AuditMismatchError(f"campaign {cid} round {rid}: overtaken leader cannot be is_seed_leader")
            if not _close(row.get("score"), rs["winner_score"]):
                raise AuditMismatchError(
                    f"campaign {cid} round {rid}: history score {row.get('score')} != recomputed {rs['winner_score']}"
                )
            if not _close(row.get("quality"), rs["leader_quality"]):
                raise AuditMismatchError(
                    f"campaign {cid} round {rid}: history quality {row.get('quality')} != recomputed {rs['leader_quality']}"
                )
            current = {
                "leader_history_id": int(row["id"]),
                "submission_id": sub_id,
                "hotkey": str(row["hotkey"]),
                "won_at_block": won_at,
                "is_seed_leader": False,
                "round_id": rid,
            }
        else:  # defended
            if current is None:
                raise AuditMismatchError(
                    f"campaign {cid} round {rid}: defended row #{row['id']} has no verified originating crown event"
                )
            if rs["overtaken"]:
                raise AuditMismatchError(f"campaign {cid} round {rid}: history says defended, evidence says overtaken")
            if sub_id != rs["winner_submission_id"]:
                raise AuditMismatchError(
                    f"campaign {cid} round {rid}: defended sub {sub_id} != evidence leader {rs['winner_submission_id']}"
                )
            if current["submission_id"] != sub_id:
                raise AuditMismatchError(
                    f"campaign {cid} round {rid}: defended sub {sub_id} != prior leader {current['submission_id']}"
                )
            if str(row["hotkey"]) != current["hotkey"]:
                raise AuditMismatchError(
                    f"campaign {cid} round {rid}: defended hotkey {row['hotkey']} != prior leader {current['hotkey']}"
                )
            if rs["winner_hotkey"] and str(row["hotkey"]) != str(rs["winner_hotkey"]):
                raise AuditMismatchError(
                    f"campaign {cid} round {rid}: defended hotkey {row['hotkey']} != evidence leader {rs['winner_hotkey']}"
                )
            if won_at != current["won_at_block"]:
                raise AuditMismatchError(
                    f"campaign {cid} round {rid}: defense reset won_at_block ({won_at} != {current['won_at_block']})"
                )
            if bool(row.get("is_seed_leader")) != bool(current["is_seed_leader"]):
                raise AuditMismatchError(
                    f"campaign {cid} round {rid}: defense altered is_seed_leader "
                    f"({bool(row.get('is_seed_leader'))} != {bool(current['is_seed_leader'])})"
                )
            if not _close(row.get("score"), rs["winner_score"]):
                raise AuditMismatchError(
                    f"campaign {cid} round {rid}: defense score {row.get('score')} != recomputed {rs['winner_score']}"
                )
            if not _close(row.get("quality"), rs["leader_quality"]):
                raise AuditMismatchError(
                    f"campaign {cid} round {rid}: defense quality {row.get('quality')} != recomputed {rs['leader_quality']}"
                )
            # Carry forward the verified identity and seed flag rather than trusting mutable fields.
            current = {
                "leader_history_id": int(row["id"]),
                "submission_id": current["submission_id"],
                "hotkey": current["hotkey"],
                "won_at_block": current["won_at_block"],
                "is_seed_leader": current["is_seed_leader"],
                "round_id": rid,
            }

    return current


def _verify_burn_uid(
    burn_uid: int,
    *,
    expected_burn_uid: int | None,
    expected_burn_hotkey: str,
    uid_by_hotkey: Mapping[str, int] | None,
) -> None:
    if expected_burn_hotkey:
        if uid_by_hotkey is None:
            raise AuditMismatchError(
                "cannot verify expected_burn_hotkey without metagraph uid_by_hotkey"
            )
        derived = uid_by_hotkey.get(expected_burn_hotkey)
        if derived is None:
            raise AuditMismatchError(
                f"configured burn hotkey {expected_burn_hotkey} is not registered in auditor metagraph"
            )
        if derived != burn_uid:
            raise AuditMismatchError(
                f"owner burn_uid={burn_uid} != metagraph UID {derived} for configured burn hotkey {expected_burn_hotkey}"
            )
    if expected_burn_uid is not None and burn_uid != expected_burn_uid:
        raise AuditMismatchError(
            f"owner burn_uid={burn_uid} != expected_burn_uid={expected_burn_uid}"
        )


def audit_owner_weights(
    api_url: str,
    *,
    timeout_s: float = 30.0,
    allow_loopback_http: bool = False,
    get_json: Callable[[str], Any] | None = None,
    uid_by_hotkey: Mapping[str, int] | None = None,
    expected_burn_uid: int | None = None,
    expected_burn_hotkey: str = "",
) -> dict[str, Any]:
    """Fetch and mathematically audit the owner's weight vector against settled evidence.

    Recomputes every campaign's manifest hash, paginated/snapshot-bound leader
    history, round evidence scores (AUROC + chance-adjusted F-beta), independent
    burn UID, metagraph UID ownership, linear-decay emission share, and
    integer-millionth burn allocation, raising ``AuditMismatchError`` on any
    discrepancy.
    """
    base = _validate_api_url(api_url, allow_loopback_http=allow_loopback_http)
    getter = get_json or (lambda url: _http_get_json(url, timeout_s=timeout_s))

    weights_payload = getter(f"{base}/v1/weights")
    raw_owner_weights = weights_payload.get("weights")
    if not isinstance(raw_owner_weights, dict) or not raw_owner_weights:
        raise AuditMismatchError("owner /v1/weights returned an empty or malformed weights map")
    try:
        owner_weights = validate_weight_vector(raw_owner_weights)
    except ValueError as exc:
        raise AuditMismatchError(f"invalid owner weight vector: {exc}") from None
    owner_block = int(weights_payload["block_number"])
    burn_uid = int(weights_payload["burn_uid"])
    _verify_burn_uid(
        burn_uid,
        expected_burn_uid=expected_burn_uid,
        expected_burn_hotkey=expected_burn_hotkey,
        uid_by_hotkey=uid_by_hotkey,
    )

    breakdown = weights_payload.get("breakdown")
    if not isinstance(breakdown, list):
        raise AuditMismatchError("owner /v1/weights missing breakdown list")

    campaigns_payload = getter(f"{base}/v1/campaigns")
    if not isinstance(campaigns_payload, list):
        raise AuditMismatchError("owner /v1/campaigns returned a non-list payload")

    campaigns_by_id = {str(c["campaign_id"]): c for c in campaigns_payload}
    breakdown_by_cid: dict[str, Mapping[str, Any]] = {}
    for b in breakdown:
        cid = str(b.get("campaign_id", ""))
        if not cid or cid in breakdown_by_cid:
            raise AuditMismatchError(f"invalid or duplicate breakdown entry for campaign {cid!r}")
        breakdown_by_cid[cid] = b

    # Every currently-active (open or submissions_closed) campaign that was already open at
    # owner_block MUST appear in breakdown. Campaigns opened strictly after owner_block
    # (opened_at_block > owner_block) are allowed to be absent, and campaigns closed after
    # owner_block are fetched individually below.
    missing_active = [
        cid
        for cid, c in campaigns_by_id.items()
        if c.get("status") in ACTIVE_CAMPAIGN_STATUSES
        and (c.get("opened_at_block") is None or int(c["opened_at_block"]) <= owner_block)
        and cid not in breakdown_by_cid
    ]
    if missing_active:
        raise AuditMismatchError(f"active campaigns missing from owner weight breakdown: {sorted(missing_active)}")

    # Resolve every campaign present in breakdown (falling back to GET /v1/campaigns/{cid}
    # if it transitioned out of the default listing after the weight set was persisted).
    audit_campaigns: dict[str, Mapping[str, Any]] = {}
    for cid in sorted(breakdown_by_cid):
        camp = campaigns_by_id.get(cid)
        if camp is None:
            camp = getter(f"{base}/v1/campaigns/{cid}")
        if not isinstance(camp, Mapping) or camp.get("status") == "draft":
            raise AuditMismatchError(f"campaign {cid} in weight breakdown is draft or invalid")
        opened_at = camp.get("opened_at_block")
        if opened_at is not None and int(opened_at) > owner_block:
            raise AuditMismatchError(
                f"campaign {cid} opened at block {opened_at}, after weight set block {owner_block}"
            )
        audit_campaigns[cid] = camp

    evidence_cache: dict[int, dict[str, Any]] = {}

    def _make_evidence_fetcher(cid: str, ordinal_by_round: Mapping[int, int]) -> Callable[[int], dict[str, Any]]:
        encoded_cid = urllib.parse.quote(cid, safe="")

        def _fetch(rid: int) -> dict[str, Any]:
            if rid not in evidence_cache:
                ordinal = ordinal_by_round.get(rid)
                if ordinal is not None:
                    ordinal_url = f"{base}/v1/campaigns/{encoded_cid}/rounds/{ordinal}/evidence"
                    try:
                        ev = getter(ordinal_url)
                    except Exception as exc:
                        if not _is_http_not_found(exc):
                            raise
                        logger.info(
                            "campaign-scoped evidence route %s returned 404; falling back to /v1/rounds/%d/evidence",
                            ordinal_url,
                            rid,
                        )
                        ev = getter(f"{base}/v1/rounds/{rid}/evidence")
                else:
                    ev = getter(f"{base}/v1/rounds/{rid}/evidence")

                if not isinstance(ev, Mapping):
                    raise AuditMismatchError(
                        f"campaign {cid} round {rid}: evidence payload is not a JSON object"
                    )
                ev_rid = ev.get("round_id")
                ev_rid_int = _parse_exact_int(ev_rid)
                if ev_rid_int is None:
                    raise AuditMismatchError(
                        f"campaign {cid} round {rid}: evidence missing valid integer round_id ({ev_rid!r})"
                    )
                if ev_rid_int != rid:
                    raise AuditMismatchError(
                        f"campaign {cid} round {rid}: evidence round_id {ev_rid_int} != expected {rid}"
                    )
                if ordinal is not None:
                    ev_ord = ev.get("round_ordinal")
                    ev_ord_int = _parse_exact_int(ev_ord)
                    if ev_ord_int is None:
                        raise AuditMismatchError(
                            f"campaign {cid} round {rid}: evidence missing valid integer round_ordinal ({ev_ord!r})"
                        )
                    if ev_ord_int != ordinal:
                        raise AuditMismatchError(
                            f"campaign {cid} round {rid}: evidence round_ordinal {ev_ord_int} != expected {ordinal}"
                        )
                evidence_cache[rid] = ev
            return evidence_cache[rid]

        return _fetch

    # Fetch and verify disclosed Modal Sandbox pricing schedule when the API exposes /v1/pricing
    # (falls back gracefully to local locked schedules only when /v1/pricing returns 404).
    verified_pricing: dict[str, dict[str, Any]] | None = None
    pricing_url = f"{base}/v1/pricing"
    try:
        disclosed_pricing = getter(pricing_url)
    except (_HttpStatusError, urllib.error.HTTPError) as exc:
        if not _is_http_not_found(exc):
            raise
        logger.debug("owner API %s returned 404; using local locked pricing schedules", pricing_url)
    except KeyError:
        # In-memory test stubs that do not register /v1/pricing fall back to local locked schedules.
        logger.debug("test getter omitted %s; using local locked pricing schedules", pricing_url)
    else:
        verified_pricing = verify_pricing_disclosure(disclosed_pricing)

    raw_weights: dict[int, float] = {}
    uid_holders: dict[int, str] = {}
    verified_rounds: set[int] = set()

    for cid, camp in sorted(audit_campaigns.items()):
        b = breakdown_by_cid[cid]
        snapshot_lh_id = b.get("leader_history_id")
        max_id = int(snapshot_lh_id) if snapshot_lh_id is not None else None
        history = _fetch_campaign_history_to_origin(base, cid, getter, max_id=max_id)
        ordinal_by_round: dict[int, int] = {}
        for h in history:
            if h.get("round_id") is not None:
                rid = _parse_exact_int(h["round_id"])
                if rid is None or rid < 1:
                    raise AuditMismatchError(
                        f"campaign {cid} history #{h.get('id')}: invalid round_id {h.get('round_id')!r}"
                    )
                verified_rounds.add(rid)
                raw_ord = h.get("round_ordinal")
                if raw_ord is not None:
                    ordinal = _parse_exact_int(raw_ord)
                    if ordinal is None or ordinal < 1:
                        raise AuditMismatchError(
                            f"campaign {cid} history #{h.get('id')}: invalid round_ordinal {raw_ord!r}"
                        )
                    prev_ord = ordinal_by_round.get(rid)
                    if prev_ord is not None and prev_ord != ordinal:
                        raise AuditMismatchError(
                            f"campaign {cid} round {rid}: conflicting round_ordinal values ({prev_ord} vs {ordinal})"
                        )
                    ordinal_by_round[rid] = ordinal

        leader = verify_campaign_leader_history(
            camp,
            history,
            _make_evidence_fetcher(cid, ordinal_by_round),
            verified_pricing=verified_pricing,
        )
        b_status = str(b.get("status", ""))
        rule = camp["manifest"]["emission_rule"]

        if leader is None:
            if b_status != "vacant" or not _close(b.get("emission_share", 0.0), 0.0):
                raise AuditMismatchError(f"campaign {cid}: vacant crown claimed status={b_status!r} share={b.get('emission_share')}")
            continue

        if leader["is_seed_leader"]:
            if b_status != "burned_seed_leader" or not _close(b.get("emission_share", 0.0), 0.0):
                raise AuditMismatchError(f"campaign {cid}: seed leader claimed status={b_status!r}")
            continue

        if int(b.get("submission_id", -1)) != leader["submission_id"] or str(b.get("hotkey", "")) != leader["hotkey"]:
            raise AuditMismatchError(
                f"campaign {cid}: breakdown leader ({b.get('submission_id')}, {b.get('hotkey')}) "
                f"!= verified leader ({leader['submission_id']}, {leader['hotkey']})"
            )

        if b_status == "burned_disqualified":
            if not _close(b.get("emission_share", 0.0), 0.0):
                raise AuditMismatchError(f"campaign {cid}: disqualified leader has non-zero share")
            continue

        if b_status == "burned_deregistered":
            if uid_by_hotkey is not None and leader["hotkey"] in uid_by_hotkey:
                raise AuditMismatchError(
                    f"campaign {cid}: leader hotkey {leader['hotkey']} is registered as UID "
                    f"{uid_by_hotkey[leader['hotkey']]}, but owner marked burned_deregistered"
                )
            if not _close(b.get("emission_share", 0.0), 0.0):
                raise AuditMismatchError(f"campaign {cid}: deregistered leader has non-zero share")
            continue

        if b_status != "active":
            raise AuditMismatchError(f"campaign {cid}: unexpected breakdown status {b_status!r}")

        if int(b.get("won_at_block", -1)) != leader["won_at_block"]:
            raise AuditMismatchError(
                f"campaign {cid}: breakdown won_at_block {b.get('won_at_block')} != verified {leader['won_at_block']}"
            )
        blocks_held = max(0, owner_block - leader["won_at_block"])
        if int(b.get("blocks_held", -1)) != blocks_held:
            raise AuditMismatchError(
                f"campaign {cid}: breakdown blocks_held {b.get('blocks_held')} != expected {blocks_held}"
            )
        theoretical = linear_decay_share(rule, blocks_held)
        if not _close(round(theoretical, 6), b.get("emission_share")):
            raise AuditMismatchError(
                f"campaign {cid}: emission_share mismatch "
                f"(recomputed={round(theoretical, 6)}, reported={b.get('emission_share')})"
            )

        uid = int(b["uid"])
        if uid_by_hotkey is not None:
            expected_uid = uid_by_hotkey.get(leader["hotkey"])
            if expected_uid is None:
                raise AuditMismatchError(
                    f"campaign {cid}: active leader {leader['hotkey']} is not registered in auditor metagraph"
                )
            if expected_uid != uid:
                raise AuditMismatchError(
                    f"campaign {cid}: owner paid UID {uid}, but auditor metagraph maps {leader['hotkey']} to UID {expected_uid}"
                )

        if uid in uid_holders and uid_holders[uid] != leader["hotkey"]:
            raise AuditMismatchError(
                f"campaign {cid}: conflicting hotkeys claimed for UID {uid}: {uid_holders[uid]} vs {leader['hotkey']}"
            )
        uid_holders[uid] = leader["hotkey"]

        if theoretical > 0:
            raw_weights[uid] = raw_weights.get(uid, 0.0) + theoretical

    if expected_burn_hotkey:
        uid_holders.setdefault(burn_uid, expected_burn_hotkey)

    recomputed_weights = _allocate_weights(raw_weights, burn_uid=burn_uid)
    if set(recomputed_weights) != set(owner_weights) or any(
        not _close(recomputed_weights[u], owner_weights[u]) for u in recomputed_weights
    ):
        raise AuditMismatchError(
            f"weight vector mismatch: recomputed={recomputed_weights} != owner={owner_weights}"
        )

    return {
        "weight_set_id": weights_payload.get("weight_set_id", weights_payload.get("id")),
        "block_number": owner_block,
        "burn_uid": burn_uid,
        "burn_hotkey": expected_burn_hotkey or None,
        "weights": recomputed_weights,
        "uid_holders": uid_holders,
        "breakdown": breakdown,
        "verified": True,
        "pricing_version": next(iter(verified_pricing), CURRENT_PRICING_VERSION) if verified_pricing else CURRENT_PRICING_VERSION,
        "verified_campaigns": sorted(audit_campaigns),
        "verified_rounds": sorted(verified_rounds),
    }


def _load_verified_state(
    path: Path | None,
    *,
    network: str,
    netuid: int,
    api_url: str,
) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if int(data.get("schema_version", 0)) != _STATE_SCHEMA_VERSION:
            logger.warning("ignoring auditor state file %s with missing/old schema_version", path)
            return None
        if (
            data.get("network") != network
            or int(data.get("netuid", -1)) != int(netuid)
            or str(data.get("api_url", "")).rstrip("/") != api_url.rstrip("/")
        ):
            logger.warning(
                "rejecting auditor state file %s: target mismatch (file=%s/%s/%s, current=%s/%s/%s)",
                path,
                data.get("network"),
                data.get("netuid"),
                data.get("api_url"),
                network,
                netuid,
                api_url,
            )
            return None
        weights = validate_weight_vector(data["weights"])
        raw_holders = data.get("uid_holders")
        if not isinstance(raw_holders, dict):
            logger.warning("rejecting auditor state file %s: missing uid_holders binding", path)
            return None
        uid_holders = {int(k): str(v) for k, v in raw_holders.items() if str(v)}
        return {
            "weight_set_id": data.get("weight_set_id"),
            "block_number": data.get("block_number"),
            "burn_uid": int(data["burn_uid"]) if data.get("burn_uid") is not None else None,
            "burn_hotkey": data.get("burn_hotkey"),
            "weights": weights,
            "uid_holders": uid_holders,
        }
    except Exception as exc:
        logger.warning("ignoring unreadable auditor state file %s: %s", path, exc)
        return None


def _save_verified_state(
    path: Path | None,
    state: Mapping[str, Any],
    *,
    network: str,
    netuid: int,
    api_url: str,
) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    uid_holders = state.get("uid_holders") or {}
    payload = json.dumps(
        {
            "schema_version": _STATE_SCHEMA_VERSION,
            "network": network,
            "netuid": int(netuid),
            "api_url": api_url.rstrip("/"),
            "weight_set_id": state.get("weight_set_id"),
            "block_number": state.get("block_number"),
            "burn_uid": state.get("burn_uid"),
            "burn_hotkey": state.get("burn_hotkey"),
            "uid_holders": {str(u): hk for u, hk in sorted(uid_holders.items())},
            "weights": {str(u): w for u, w in sorted(state["weights"].items())},
        },
        indent=2,
        sort_keys=True,
    ) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _validate_fallback_holders(
    prior: Mapping[str, Any],
    *,
    uid_by_hotkey: Mapping[str, int] | None,
    expected_burn_uid: int | None,
    expected_burn_hotkey: str,
    require_metagraph: bool,
) -> bool:
    """Confirm every paid UID in a fallback vector still belongs to its verified holder hotkey."""
    weights: Mapping[int, float] = prior["weights"]
    burn_uid = prior.get("burn_uid")
    uid_holders: Mapping[int, str] = prior.get("uid_holders") or {}

    if burn_uid is not None:
        try:
            _verify_burn_uid(
                int(burn_uid),
                expected_burn_uid=expected_burn_uid,
                expected_burn_hotkey=expected_burn_hotkey,
                uid_by_hotkey=uid_by_hotkey,
            )
        except AuditMismatchError as exc:
            logger.error("fallback rejected (burn UID check failed): %s", exc)
            return False

    non_burn_uids = [u for u, w in weights.items() if w > 0 and u != burn_uid]
    for uid in non_burn_uids:
        if uid not in uid_holders:
            logger.error("fallback rejected: paid UID %d has no recorded holder hotkey", uid)
            return False

    if uid_by_hotkey is None:
        if require_metagraph and (non_burn_uids or expected_burn_hotkey or prior.get("burn_hotkey")):
            logger.error("fallback rejected: metagraph uid_by_hotkey is required to verify UID holders on live run")
            return False
        return True

    for uid, expected_hk in uid_holders.items():
        if weights.get(uid, 0.0) <= 0:
            continue
        live_uid = uid_by_hotkey.get(expected_hk)
        if live_uid != uid:
            logger.error(
                "fallback rejected: UID %d holder changed (expected %s at UID %d, metagraph has %s)",
                uid,
                expected_hk,
                uid,
                live_uid,
            )
            return False
    return True


def run_once(
    *,
    api_url: str,
    network: str,
    netuid: int,
    wallet_name: str,
    wallet_hotkey: str,
    dry_run: bool = False,
    verify: bool = False,
    state_file: Path | None = None,
    fallback_state: Mapping[str, Any] | None = None,
    uid_by_hotkey: Mapping[str, int] | None = None,
    expected_burn_uid: int | None = None,
    expected_burn_hotkey: str = "",
    get_json: Callable[[str], Any] | None = None,
    fetch_fn: Callable[[str], dict[str, Any]] | None = None,
    submit_fn: Callable[..., tuple[bool, str]] | None = None,
) -> dict[str, Any]:
    """Fetch (and optionally recompute-verify) the owner's weight vector, then submit on-chain.

    When ``verify=True``, recomputes scores, crowns, and decayed emissions from
    ``/v1/campaigns/{campaign_id}/rounds/{round_ordinal}/evidence`` (falling
    back to ``/v1/rounds/{id}/evidence`` if ``round_ordinal`` is unavailable).
    On ``AuditMismatchError``, logs an alert and
    falls back to ``fallback_state`` (or the chain/holder-bound ``state_file``)
    ONLY if every paid UID still belongs to its recorded holder hotkey;
    otherwise re-raises ``AuditMismatchError`` without submitting.
    """
    verified = False
    fallback_used = False
    audit_error: str | None = None
    verified_rounds: list[int] = []
    verified_uid_holders: dict[int, str] = {}

    if fetch_fn is not None and not verify:
        fetched = fetch_fn(api_url)
    elif verify:
        normalized_url = _validate_api_url(api_url, allow_loopback_http=dry_run)
        try:
            fetched = audit_owner_weights(
                normalized_url,
                allow_loopback_http=dry_run,
                get_json=get_json,
                uid_by_hotkey=uid_by_hotkey,
                expected_burn_uid=expected_burn_uid,
                expected_burn_hotkey=expected_burn_hotkey,
            )
            verified = True
            verified_rounds = list(fetched.get("verified_rounds", []))
            verified_uid_holders = dict(fetched.get("uid_holders") or {})
            _save_verified_state(
                state_file,
                fetched,
                network=network,
                netuid=netuid,
                api_url=normalized_url,
            )
        except AuditMismatchError as exc:
            audit_error = str(exc)
            logger.error("AUDIT MISMATCH ALERT: %s", audit_error)
            prior: dict[str, Any] | None = None
            if fallback_state is not None:
                prior = {
                    "weight_set_id": fallback_state.get("weight_set_id"),
                    "block_number": fallback_state.get("block_number"),
                    "burn_uid": fallback_state.get("burn_uid"),
                    "burn_hotkey": fallback_state.get("burn_hotkey"),
                    "weights": validate_weight_vector(fallback_state["weights"]),
                    "uid_holders": {int(k): str(v) for k, v in (fallback_state.get("uid_holders") or {}).items()},
                }
            else:
                prior = _load_verified_state(
                    state_file,
                    network=network,
                    netuid=netuid,
                    api_url=normalized_url,
                )
            if prior is None or not _validate_fallback_holders(
                prior,
                uid_by_hotkey=uid_by_hotkey,
                expected_burn_uid=expected_burn_uid,
                expected_burn_hotkey=expected_burn_hotkey,
                require_metagraph=not dry_run,
            ):
                raise
            logger.warning("falling back to last verified weight vector: %s", prior["weights"])
            fetched = prior
            verified_uid_holders = dict(prior.get("uid_holders") or {})
            fallback_used = True
    else:
        fetched = fetch_owner_weights(api_url, allow_loopback_http=dry_run)

    clean = validate_weight_vector(fetched["weights"])
    result: dict[str, Any] = {
        "weight_set_id": fetched.get("weight_set_id"),
        "owner_block_number": fetched.get("block_number"),
        "burn_uid": fetched.get("burn_uid"),
        "burn_hotkey": fetched.get("burn_hotkey"),
        "weights": {str(u): w for u, w in clean.items()},
        "uid_holders": {str(u): hk for u, hk in sorted(verified_uid_holders.items())},
        "verified": verified,
        "verified_rounds": verified_rounds,
        "fallback_used": fallback_used,
        "audit_error": audit_error,
        "dry_run": dry_run,
        "set_on_chain": False,
        "message": None,
    }
    if dry_run:
        return result
    if not wallet_name or not wallet_hotkey:
        raise RuntimeError(
            "RADIANT_VALIDATOR_WALLET / --wallet-name and RADIANT_VALIDATOR_HOTKEY / --wallet-hotkey "
            "must be set (or pass --dry-run)"
        )
    ok, msg = (submit_fn or submit_weights_on_chain)(
        network=network,
        netuid=netuid,
        wallet_name=wallet_name,
        wallet_hotkey=wallet_hotkey,
        weights=clean,
    )
    result["set_on_chain"] = bool(ok)
    result["message"] = msg
    return result


def _fetch_metagraph_hotkeys(
    network: str,
    netuid: int,
    *,
    subtensor: Any = None,
) -> dict[str, int]:
    """Fetch ``{hotkey: uid}`` for ``netuid`` using Bittensor 11.x async metagraph fetch.

    Falls back to ``subtensor.metagraph(netuid)`` only when a caller/test passes
    a subtensor object that exposes a callable ``metagraph`` method.
    """
    if subtensor is not None and callable(getattr(subtensor, "metagraph", None)):
        mg = subtensor.metagraph(netuid)
    else:
        import bittensor as bt
        import bittensor.metagraph as mg_mod

        async def _fetch() -> Any:
            async with bt.Client(network) as client:
                return await mg_mod.fetch(client, netuid, commitments=False)

        mg = asyncio.run(_fetch())
    if mg is None:
        raise RuntimeError(f"subnet {netuid} does not exist on {network}")
    hotkeys = list(getattr(mg, "hotkeys", []) or [])
    return {str(hk): int(uid) for uid, hk in enumerate(hotkeys)}


def main(argv: list[str] | None = None) -> int:
    s = config.settings()
    p = argparse.ArgumentParser(prog="python -m scripts.auditor")
    p.add_argument("--api-url", default=os.environ.get("RADIANT_API_URL", ""), help="owner validator API base URL")
    p.add_argument("--network", default=s.network)
    p.add_argument("--netuid", type=int, default=s.netuid)
    p.add_argument("--wallet-name", default=s.validator_wallet_name)
    p.add_argument("--wallet-hotkey", default=s.validator_wallet_hotkey)
    p.add_argument("--burn-uid", type=int, default=None, help="independent expected burn UID (overrides env)")
    p.add_argument("--burn-hotkey", default=s.burn_hotkey, help="independent expected burn owner hotkey")
    p.add_argument("--interval-blocks", type=int, default=s.weights_interval_blocks)
    p.add_argument("--poll-s", type=float, default=s.poll_interval_s)
    p.add_argument(
        "--copy-only",
        action="store_true",
        help="skip round-evidence recomputation and copy /v1/weights directly (legacy R7 mode)",
    )
    p.add_argument(
        "--state-file",
        type=Path,
        default=None,
        help="persist chain/holder-bound last verified weight vector for fallback on audit mismatch",
    )
    p.add_argument("--once", action="store_true", help="fetch and set weights once, then exit")
    p.add_argument("--dry-run", action="store_true", help="fetch and validate weights without submitting on-chain")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    if not args.api_url:
        print("auditor: --api-url or RADIANT_API_URL is required", file=sys.stderr)
        return 2
    try:
        _validate_api_url(args.api_url, allow_loopback_http=args.dry_run)
    except ValueError as exc:
        print(f"auditor: {exc}", file=sys.stderr)
        return 2

    verify_mode = not args.copy_only
    expected_burn_hotkey = (args.burn_hotkey or "").strip()
    expected_burn_uid = args.burn_uid
    env_burn_uid_set = bool(os.environ.get("RADIANT_BURN_UID", "").strip())
    if verify_mode and not args.dry_run and expected_burn_uid is None and not expected_burn_hotkey:
        if args.network == "finney":
            if not env_burn_uid_set or s.burn_uid == 0:
                print(
                    "auditor: live verification on finney requires --burn-hotkey / RADIANT_BURN_HOTKEY "
                    "or an explicit --burn-uid",
                    file=sys.stderr,
                )
                return 2
            expected_burn_uid = s.burn_uid
        elif env_burn_uid_set:
            expected_burn_uid = s.burn_uid
        else:
            logger.warning(
                "no --burn-uid or --burn-hotkey configured on %s; accepting owner-reported burn_uid "
                "(pass --burn-uid or --burn-hotkey to pin it independently)",
                args.network,
            )

    last_verified_state: dict[str, Any] | None = None
    last_block: int | None = None
    while True:
        try:
            current_block: int | None = None
            uid_by_hotkey: dict[str, int] | None = None
            need_block = not args.once
            need_metagraph = (verify_mode and not args.dry_run) or bool(expected_burn_hotkey)
            should_wait = False
            if need_block or need_metagraph:
                import bittensor as bt

                subtensor = None
                if need_block or callable(getattr(bt.Subtensor, "metagraph", None)):
                    subtensor = bt.Subtensor(network=args.network)
                try:
                    if need_block:
                        assert subtensor is not None
                        current_block = int(subtensor.block)
                        if last_block is not None and (current_block - last_block) < args.interval_blocks:
                            should_wait = True
                    if not should_wait and need_metagraph:
                        uid_by_hotkey = _fetch_metagraph_hotkeys(
                            args.network, args.netuid, subtensor=subtensor
                        )
                finally:
                    if subtensor is not None and hasattr(subtensor, "close"):
                        try:
                            subtensor.close()
                        except Exception:
                            pass
            if should_wait:
                time.sleep(args.poll_s)
                continue

            res = run_once(
                api_url=args.api_url,
                network=args.network,
                netuid=args.netuid,
                wallet_name=args.wallet_name,
                wallet_hotkey=args.wallet_hotkey,
                dry_run=args.dry_run,
                verify=verify_mode,
                state_file=args.state_file.expanduser() if args.state_file is not None else None,
                fallback_state=last_verified_state,
                uid_by_hotkey=uid_by_hotkey,
                expected_burn_uid=expected_burn_uid,
                expected_burn_hotkey=expected_burn_hotkey,
            )
            if res.get("verified"):
                last_verified_state = {
                    "weight_set_id": res["weight_set_id"],
                    "block_number": res["owner_block_number"],
                    "burn_uid": res["burn_uid"],
                    "burn_hotkey": res["burn_hotkey"],
                    "weights": {int(u): float(w) for u, w in res["weights"].items()},
                    "uid_holders": {int(u): hk for u, hk in (res.get("uid_holders") or {}).items()},
                }
            if not args.dry_run and not res["set_on_chain"]:
                raise RuntimeError(f"on-chain set_weights rejected: {res.get('message') or 'unknown error'}")
            if current_block is not None:
                last_block = current_block
            logger.info(
                "auditor weight_set=%s owner_block=%s verified=%s fallback=%s set_on_chain=%s weights=%s",
                res["weight_set_id"],
                res["owner_block_number"],
                res["verified"],
                res["fallback_used"],
                res["set_on_chain"],
                res["weights"],
            )
            if args.once:
                print(json.dumps(res, indent=2))
                return 0
        except Exception as exc:
            logger.exception("auditor cycle failed: %s", exc)
            if args.once:
                print(f"auditor: FAILED: {exc}", file=sys.stderr)
                return 1
        time.sleep(args.poll_s)


if __name__ == "__main__":
    sys.exit(main())
