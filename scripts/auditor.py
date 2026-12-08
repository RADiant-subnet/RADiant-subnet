"""Auditor validator: verify owner round evidence and set weights every 360 blocks.

    # Recomputing auditor (default in CLI, R7.5): verifies every open campaign's
    # manifest_hash, leader_history, per-round evidence (AUROC + chance-adjusted
    # F2-beta, relative speed/cost, crown rule), and linear-decay weight vector
    # bit-for-bit before submitting on-chain. Falls back to the last verified
    # vector on mismatch.
    python -m scripts.auditor --api-url https://api.radiant.example --once --dry-run
    python -m scripts.auditor --api-url https://api.radiant.example \\
        --wallet-name val --wallet-hotkey default --state-file /var/lib/radiant/auditor-state.json

    # Legacy R7 copy-only mode (no evidence recomputation):
    python -m scripts.auditor --api-url https://api.radiant.example --copy-only --once --dry-run
"""

from __future__ import annotations

import argparse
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
from chain.weights import submit_weights_on_chain, validate_weight_vector
from round.quality import compute_entry_quality
from round.rank import rank_round
from round.score import EntryMetrics, score_round_entries
from weights.build import _allocate_weights, linear_decay_share

logger = logging.getLogger("radiant.auditor")

_FLOAT_TOL = 1e-6


class AuditMismatchError(RuntimeError):
    """Raised when recomputed evidence, crowns, or emissions disagree with the owner API."""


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


def _http_get_json(url: str, *, timeout_s: float = 30.0) -> Any:
    req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "radiant-auditor/2.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"GET {url} returned HTTP {exc.code}: {body}") from None
    return json.loads(raw)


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


def verify_round_evidence(
    evidence: Mapping[str, Any],
    campaign_manifest: Mapping[str, Any],
    *,
    expected_manifest_hash: str | None = None,
) -> dict[str, Any]:
    """Recompute every entry's quality (AUROC + chance-adjusted F-beta), speed, cost,
    final_score, and crown decision from ``GET /v1/rounds/{id}/evidence``.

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

    eligible_labels = list(evidence.get("eligible_labels") or [])
    skipped_labels = list(evidence.get("skipped_labels") or [])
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
                eligible_labels=eligible_labels,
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
                    for field in ("raw_metric", "q", "auroc", "q_auroc", "fbeta", "chance_baseline", "adjusted_fbeta", "q_fbeta"):
                        if field in rec and not _close(rec[field], rep.get(field)):
                            raise AuditMismatchError(
                                f"round {round_id} sub {sub_id} label {lbl!r} {field}: mismatch "
                                f"(recomputed={rec[field]}, reported={rep.get(field)})"
                            )
            if list(q_rep.eligible_labels) != eligible_labels:
                raise AuditMismatchError(
                    f"round {round_id} sub {sub_id}: eligible_labels mismatch "
                    f"(recomputed={list(q_rep.eligible_labels)}, reported={eligible_labels})"
                )
            if list(q_rep.skipped_labels) != skipped_labels:
                raise AuditMismatchError(
                    f"round {round_id} sub {sub_id}: skipped_labels mismatch "
                    f"(recomputed={list(q_rep.skipped_labels)}, reported={skipped_labels})"
                )
            metrics_list.append(
                EntryMetrics(
                    submission_id=sub_id,
                    role=role,
                    status="scored",
                    quality=q_rep.quality,
                    eval_s=float(entry.get("sandbox_wall_s") or 0.0),
                    cost_usd=float(entry.get("cost_usd") or 0.0),
                    commit_block=commit_block,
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
    decision = rank_round(metrics_list, recomputed_scored, overtake_epsilon=overtake_epsilon)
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
    return {
        "round_id": int(round_id) if round_id is not None else None,
        "seed_block": int(evidence["seed_block"]),
        "winner_submission_id": decision.winner_submission_id,
        "winner_hotkey": entry_by_sub[decision.winner_submission_id]["hotkey"]
        if decision.winner_submission_id in entry_by_sub
        else None,
        "overtaken": decision.overtaken,
        "leader_quality": decision.leader_quality,
        "winner_score": winner_score,
        "scored": recomputed_scored,
    }


def verify_campaign_leader_history(
    campaign: Mapping[str, Any],
    history: Sequence[Mapping[str, Any]],
    fetch_round_evidence: Callable[[int], dict[str, Any]],
) -> dict[str, Any] | None:
    """Replay a campaign's ``leader_history`` chronologically against per-round evidence.

    Returns the verified current leader dict (or ``None`` when vacant).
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
            current = None
            continue
        if event == "seeded":
            if not row.get("is_seed_leader"):
                raise AuditMismatchError(f"campaign {cid} history #{row['id']}: seeded row must have is_seed_leader=true")
            current = {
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
            round_cache[rid] = verify_round_evidence(ev, manifest, expected_manifest_hash=expected_hash)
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
            if won_at != rs["seed_block"]:
                raise AuditMismatchError(
                    f"campaign {cid} round {rid}: overtaken won_at_block {won_at} != round seed_block {rs['seed_block']}"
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
                "submission_id": sub_id,
                "hotkey": str(row["hotkey"]),
                "won_at_block": won_at,
                "is_seed_leader": False,
                "round_id": rid,
            }
        else:  # defended
            if rs["overtaken"]:
                raise AuditMismatchError(f"campaign {cid} round {rid}: history says defended, evidence says overtaken")
            if sub_id != rs["winner_submission_id"]:
                raise AuditMismatchError(
                    f"campaign {cid} round {rid}: defended sub {sub_id} != evidence leader {rs['winner_submission_id']}"
                )
            if current is not None:
                if current["submission_id"] != sub_id:
                    raise AuditMismatchError(
                        f"campaign {cid} round {rid}: defended sub {sub_id} != prior leader {current['submission_id']}"
                    )
                if won_at != current["won_at_block"]:
                    raise AuditMismatchError(
                        f"campaign {cid} round {rid}: defense reset won_at_block ({won_at} != {current['won_at_block']})"
                    )
            current = {
                "submission_id": sub_id,
                "hotkey": str(row["hotkey"]),
                "won_at_block": won_at,
                "is_seed_leader": bool(row.get("is_seed_leader")),
                "round_id": rid,
            }

    return current


def audit_owner_weights(
    api_url: str,
    *,
    timeout_s: float = 30.0,
    allow_loopback_http: bool = False,
    get_json: Callable[[str], Any] | None = None,
    uid_by_hotkey: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Fetch and cryptographically/mathematically audit the owner's weight vector.

    Recomputes every open campaign's manifest hash, round evidence scores (both
    AUROC and chance-adjusted F-beta), crown history, linear-decay emission share,
    and integer-millionth burn allocation, raising ``AuditMismatchError`` on any
    discrepancy.
    """
    base = _validate_api_url(api_url, allow_loopback_http=allow_loopback_http)
    getter = get_json or (lambda url: _http_get_json(url, timeout_s=timeout_s))

    weights_payload = getter(f"{base}/v1/weights")
    raw_owner_weights = weights_payload.get("weights")
    if not isinstance(raw_owner_weights, dict) or not raw_owner_weights:
        raise AuditMismatchError("owner /v1/weights returned an empty or malformed weights map")
    owner_weights = validate_weight_vector(raw_owner_weights)
    owner_block = int(weights_payload["block_number"])
    burn_uid = int(weights_payload["burn_uid"])
    breakdown = weights_payload.get("breakdown")
    if not isinstance(breakdown, list):
        raise AuditMismatchError("owner /v1/weights missing breakdown list")

    campaigns_payload = getter(f"{base}/v1/campaigns")
    if not isinstance(campaigns_payload, list):
        raise AuditMismatchError("owner /v1/campaigns returned a non-list payload")

    open_campaigns = {str(c["campaign_id"]): c for c in campaigns_payload if c.get("status") == "open"}
    breakdown_by_cid: dict[str, Mapping[str, Any]] = {}
    for b in breakdown:
        cid = str(b.get("campaign_id", ""))
        if not cid or cid in breakdown_by_cid:
            raise AuditMismatchError(f"invalid or duplicate breakdown entry for campaign {cid!r}")
        breakdown_by_cid[cid] = b

    if set(breakdown_by_cid) != set(open_campaigns):
        raise AuditMismatchError(
            f"breakdown campaigns {sorted(breakdown_by_cid)} != open campaigns {sorted(open_campaigns)}"
        )

    evidence_cache: dict[int, dict[str, Any]] = {}

    def _fetch_evidence(rid: int) -> dict[str, Any]:
        if rid not in evidence_cache:
            evidence_cache[rid] = getter(f"{base}/v1/rounds/{rid}/evidence")
        return evidence_cache[rid]

    raw_weights: dict[int, float] = {}
    verified_rounds: set[int] = set()

    for cid, camp in sorted(open_campaigns.items()):
        hist_payload = getter(f"{base}/v1/campaigns/{cid}/leader-history?limit=200")
        history = hist_payload.get("history", []) if isinstance(hist_payload, Mapping) else []
        for h in history:
            if h.get("round_id") is not None:
                verified_rounds.add(int(h["round_id"]))

        leader = verify_campaign_leader_history(camp, history, _fetch_evidence)
        b = breakdown_by_cid[cid]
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

        if theoretical > 0:
            raw_weights[uid] = raw_weights.get(uid, 0.0) + theoretical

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
        "weights": recomputed_weights,
        "breakdown": breakdown,
        "verified": True,
        "verified_campaigns": sorted(open_campaigns),
        "verified_rounds": sorted(verified_rounds),
    }


def _load_verified_state(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        weights = validate_weight_vector(data["weights"])
        return {
            "weight_set_id": data.get("weight_set_id"),
            "block_number": data.get("block_number"),
            "burn_uid": data.get("burn_uid"),
            "weights": weights,
        }
    except Exception as exc:
        logger.warning("ignoring unreadable auditor state file %s: %s", path, exc)
        return None


def _save_verified_state(path: Path | None, state: Mapping[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        {
            "weight_set_id": state.get("weight_set_id"),
            "block_number": state.get("block_number"),
            "burn_uid": state.get("burn_uid"),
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
    fallback_weights: Mapping[int, float] | None = None,
    uid_by_hotkey: Mapping[str, int] | None = None,
    get_json: Callable[[str], Any] | None = None,
    fetch_fn: Callable[[str], dict[str, Any]] | None = None,
    submit_fn: Callable[..., tuple[bool, str]] | None = None,
) -> dict[str, Any]:
    """Fetch (and optionally recompute-verify) the owner's weight vector, then submit on-chain.

    When ``verify=True``, recomputes scores, crowns, and decayed emissions from
    ``/v1/rounds/{id}/evidence``. On ``AuditMismatchError``, logs an alert and
    falls back to ``fallback_weights`` (or the persisted ``state_file``) if
    available; otherwise raises ``AuditMismatchError`` without submitting.
    """
    verified = False
    fallback_used = False
    audit_error: str | None = None
    verified_rounds: list[int] = []

    if fetch_fn is not None and not verify:
        fetched = fetch_fn(api_url)
    elif verify:
        try:
            fetched = audit_owner_weights(
                api_url,
                allow_loopback_http=dry_run,
                get_json=get_json,
                uid_by_hotkey=uid_by_hotkey,
            )
            verified = True
            verified_rounds = list(fetched.get("verified_rounds", []))
            _save_verified_state(state_file, fetched)
        except AuditMismatchError as exc:
            audit_error = str(exc)
            logger.error("AUDIT MISMATCH ALERT: %s", audit_error)
            prior = (
                {"weights": validate_weight_vector(fallback_weights), "weight_set_id": None, "block_number": None, "burn_uid": None}
                if fallback_weights is not None
                else _load_verified_state(state_file)
            )
            if prior is None:
                raise
            logger.warning("falling back to last verified weight vector: %s", prior["weights"])
            fetched = prior
            fallback_used = True
    else:
        fetched = fetch_owner_weights(api_url, allow_loopback_http=dry_run)

    clean = validate_weight_vector(fetched["weights"])
    result: dict[str, Any] = {
        "weight_set_id": fetched.get("weight_set_id"),
        "owner_block_number": fetched.get("block_number"),
        "burn_uid": fetched.get("burn_uid"),
        "weights": {str(u): w for u, w in clean.items()},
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


def main(argv: list[str] | None = None) -> int:
    s = config.settings()
    p = argparse.ArgumentParser(prog="python -m scripts.auditor")
    p.add_argument("--api-url", default=os.environ.get("RADIANT_API_URL", ""), help="owner validator API base URL")
    p.add_argument("--network", default=s.network)
    p.add_argument("--netuid", type=int, default=s.netuid)
    p.add_argument("--wallet-name", default=s.validator_wallet_name)
    p.add_argument("--wallet-hotkey", default=s.validator_wallet_hotkey)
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
        help="persist last verified weight vector for fallback on audit mismatch",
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
    last_verified_weights: dict[int, float] | None = None
    last_block: int | None = None
    while True:
        try:
            current_block: int | None = None
            uid_by_hotkey: dict[str, int] | None = None
            if not args.once:
                import bittensor as bt

                subtensor = bt.Subtensor(network=args.network)
                try:
                    current_block = int(subtensor.block)
                    if verify_mode:
                        mg = subtensor.metagraph(args.netuid)
                        uid_by_hotkey = {str(hk): int(uid) for uid, hk in enumerate(mg.hotkeys)}
                finally:
                    if hasattr(subtensor, "close"):
                        try:
                            subtensor.close()
                        except Exception:
                            pass
                if last_block is not None and (current_block - last_block) < args.interval_blocks:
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
                state_file=args.state_file,
                fallback_weights=last_verified_weights,
                uid_by_hotkey=uid_by_hotkey,
            )
            if res.get("verified"):
                last_verified_weights = {int(u): float(w) for u, w in res["weights"].items()}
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
