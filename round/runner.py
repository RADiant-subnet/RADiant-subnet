"""End-to-end round execution engine (R6): draw -> label-free Volume -> isolated sandboxes -> score -> rank -> feedback -> teardown."""

from __future__ import annotations

import inspect
import logging
import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from psycopg.types.json import Jsonb

from campaign import store as campaign_store
from data import round_volume
from data.adapter import sandbox_order_seed
from data.datahive_client import DataHiveClient
from sandbox import submission_app_name
from sandbox.modal_runner import SandboxEvalOutcome, run_round_entry

from .create import CreatedRound, current_leader
from .quality import compute_entry_quality
from .rank import RankDecision, rank_round
from .score import (
    EntryMetrics,
    ScoredEntry,
    clinical_overtake_quality_only_for,
    efficiency_overtake_for,
    eligible_label_aurocs,
    eligible_label_qualities,
    ensure_supported_scoring_rule,
    mean_eligible_auroc,
    min_crown_quality_for,
    min_overtake_error_reduction_for,
    min_overtake_pauroc_gain_for,
    require_non_regressing_quality_for,
    score_round_entries,
)

logger = logging.getLogger("radiant.round")

EvalEntryFn = Callable[..., SandboxEvalOutcome]


class RoundFencedError(RuntimeError):
    """Raised when a round is no longer in 'running' state (e.g., already voided by a stale reaper)."""


@dataclass(frozen=True)
class RoundSettlement:
    round_id: int
    campaign_id: str
    round_ordinal: int
    draw_id: int | None
    status: str  # 'completed' | 'void'
    void_reason: str | None
    winner_submission_id: int | None
    overtaken: bool
    leader_quality: float | None
    scored_entries: dict[int, ScoredEntry]
    feedback_status: str
    feedback_accepted: int


def _bounded_positive_int(raw: Any, *, default: int, lo: int = 1, hi: int) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < lo:
        return default
    return min(raw, hi)


def _descriptor_for_submission(
    sub: dict[str, Any], manifest: dict[str, Any]
) -> tuple[str | None, int, int]:
    """Resolve (gpu, cpus, memory_mib) from submission columns, qualification metadata, or campaign defaults."""
    qual = sub.get("qualification") or {}
    hw = manifest["hardware"]
    max_cpus = int(hw["max_cpus"])
    max_mem = int(hw["max_memory_mib"])
    raw_gpu = sub.get("gpu")
    gpu = str(raw_gpu) if raw_gpu is not None else None
    raw_cpus = sub.get("cpus") if sub.get("cpus") is not None else qual.get("cpus")
    raw_mem = sub.get("memory_mib") if sub.get("memory_mib") is not None else qual.get("memory_mib")
    cpus = _bounded_positive_int(raw_cpus, default=min(4, max_cpus), lo=1, hi=max_cpus)
    memory_mib = _bounded_positive_int(raw_mem, default=max_mem, lo=128, hi=max_mem)
    return gpu, cpus, memory_mib


def _settle_challenger_infra_failure(
    conn,
    sub_id: int,
    *,
    reason_code: str,
    round_id: int,
    retry_after_s: int,
) -> str:
    """First infra failure -> requeued to `queued` after backoff; second -> terminal `infra_failed`."""
    row = conn.execute("SELECT infra_failures FROM submissions WHERE id = %s", (sub_id,)).fetchone()
    count = int(row["infra_failures"]) + 1 if row else 1
    if count <= 1:
        next_at = datetime.now(timezone.utc) + timedelta(seconds=max(0, retry_after_s))
        conn.execute(
            """
            UPDATE submissions
            SET state = 'queued', infra_failures = %s, next_attempt_at = %s,
                reason_code = %s, updated_at = now()
            WHERE id = %s AND state = 'in_round'
            """,
            (count, next_at, reason_code, sub_id),
        )
        conn.execute(
            "INSERT INTO submission_events (submission_id, state, detail) VALUES (%s, 'round_infra_requeued', %s)",
            (sub_id, Jsonb({"round_id": round_id, "reason_code": reason_code, "infra_failures": count})),
        )
        return "queued"

    conn.execute(
        """
        UPDATE submissions
        SET state = 'infra_failed', infra_failures = %s, next_attempt_at = NULL,
            reason_code = %s, updated_at = now()
        WHERE id = %s AND state = 'in_round'
        """,
        (count, reason_code, sub_id),
    )
    conn.execute(
        "INSERT INTO submission_events (submission_id, state, detail) VALUES (%s, 'infra_failed', %s)",
        (sub_id, Jsonb({"round_id": round_id, "reason_code": reason_code, "infra_failures": count})),
    )
    return "infra_failed"


def _record_pending_feedback(
    conn,
    draw_id: int,
    *,
    status: str,
    invalid_files: tuple[dict[str, str], ...] | list[dict[str, str]] = (),
) -> None:
    """Persist DataHive feedback intent durably before attempting the HTTP POST."""
    if status not in ("used", "unused"):
        raise ValueError("status must be 'used' or 'unused'")
    conn.execute(
        """
        UPDATE round_data_draws
        SET feedback_status = %s,
            feedback_invalid_json = %s
        WHERE id = %s AND feedback_sent_at IS NULL
        """,
        (status, Jsonb([dict(item) for item in invalid_files]), draw_id),
    )


def _deliver_pending_feedback(conn, client: DataHiveClient, draw_id: int) -> int:
    """Send a persisted pending feedback report to DataHive and mark it sent only upon acceptance."""
    row = conn.execute(
        """
        SELECT feedback_status, feedback_invalid_json, volume_state
        FROM round_data_draws
        WHERE id = %s AND feedback_status IS NOT NULL AND feedback_sent_at IS NULL
        """,
        (draw_id,),
    ).fetchone()
    if row is None:
        return 0
    # Do not report feedback while the draw is still downloading/staging: item rows and
    # invalid_files are not finalized yet, so sending early would report an empty payload.
    if row.get("volume_state") == "pending":
        return 0
    fb_status = str(row["feedback_status"])
    invalid_files = list(row["feedback_invalid_json"] or [])
    item_rows = conn.execute(
        "SELECT filename FROM round_data_items WHERE draw_id = %s ORDER BY item_index",
        (draw_id,),
    ).fetchall()
    if not item_rows and not invalid_files:
        # Never treat an empty report as a remote acknowledgment.
        return 0
    resp = round_volume.report_round_feedback(
        conn, client, draw_id, status=fb_status, invalid_files=invalid_files
    )
    accepted = int(resp.get("accepted", 0))
    if accepted <= 0:
        logger.warning(
            "DataHive feedback returned accepted=%d for non-empty draw_id=%d; keeping pending for retry",
            accepted,
            draw_id,
        )
        return 0
    conn.execute(
        "UPDATE round_data_draws SET feedback_sent_at = now() WHERE id = %s AND feedback_sent_at IS NULL",
        (draw_id,),
    )
    return accepted


def retry_pending_feedback(conn, client: DataHiveClient) -> int:
    """Retry any persisted DataHive feedback reports that have not yet been accepted."""
    rows = conn.execute(
        """
        SELECT id
        FROM round_data_draws
        WHERE feedback_status IS NOT NULL
          AND feedback_sent_at IS NULL
          AND volume_state <> 'pending'
        ORDER BY id ASC
        """
    ).fetchall()
    delivered = 0
    for r in rows:
        did = int(r["id"])
        try:
            if _deliver_pending_feedback(conn, client, did) > 0:
                delivered += 1
        except Exception:
            logger.warning("retry DataHive feedback failed for draw_id=%d; will retry later", did, exc_info=True)
    return delivered


def _write_entry_fenced(
    conn,
    *,
    round_id: int,
    draw_id: int,
    invalid_files: tuple[dict[str, str], ...],
    update_sql: str,
    params: tuple[Any, ...],
) -> None:
    """Update a round_entries row only while the owning round is still running (fenced against reaping)."""
    fenced = False
    with conn.transaction():
        live = conn.execute(
            "SELECT 1 FROM rounds WHERE id = %s AND status = 'running' FOR SHARE",
            (round_id,),
        ).fetchone()
        if live is None:
            fenced = True
        else:
            conn.execute(update_sql, params)
    if fenced:
        with conn.transaction():
            _record_pending_feedback(conn, draw_id, status="unused", invalid_files=invalid_files)
        raise RoundFencedError(f"round {round_id} is no longer running after entry evaluation")


def execute_round(
    conn,
    created: CreatedRound,
    client: DataHiveClient,
    *,
    scratch_root: Path,
    hmac_secret: str,
    shuffle_secret: str,
    gpu_wait_s: float = 900.0,
    infra_retry_after_s: int = 900,
    fetch_concurrency: int = 8,
    modal_environment: str = "",
    sample_size_override: int | None = None,
    min_positives_override: int | None = None,
    min_negatives_override: int | None = None,
    min_normals_override: int | None = None,
    volume_backend: round_volume.VolumeBackend | None = None,
    eval_entry_fn: EvalEntryFn = run_round_entry,
) -> RoundSettlement:
    """Execute one created round end-to-end and always tear down its ephemeral Modal Volume."""
    camp = campaign_store.get_campaign(conn, created.campaign_id)
    if camp is None:
        raise LookupError(f"campaign {created.campaign_id!r} not found")
    manifest = camp["manifest"]
    ensure_supported_scoring_rule((manifest or {}).get("scoring_rule") or {})
    decimals = int(manifest["harness"]["prediction_decimals"])

    # 1. R5 Option A: fetch into RAM tmpfs -> strip PNG->uint16 -> upload label-free Modal Volume.
    try:
        prepared = round_volume.prepare_and_upload_round_volume(
            conn,
            client,
            campaign_id=created.campaign_id,
            manifest=manifest,
            round_ordinal=created.round_ordinal,
            seed_block=created.seed_block,
            seed_block_hash=created.seed_block_hash,
            scratch_root=scratch_root,
            hmac_secret=hmac_secret,
            concurrency=fetch_concurrency,
            sample_size_override=sample_size_override,
            min_positives_override=min_positives_override,
            min_negatives_override=min_negatives_override,
            min_normals_override=min_normals_override,
            modal_environment=modal_environment,
            volume_backend=volume_backend,
        )
    except RoundFencedError:
        raise
    except Exception:
        logger.exception(
            "round %d (campaign=%s ordinal=%d) data preparation failed; voiding immediately",
            created.round_id,
            created.campaign_id,
            created.round_ordinal,
        )
        draw_id: int | None = None
        fenced = False
        with conn.transaction():
            d_row = conn.execute(
                "SELECT id FROM round_data_draws WHERE campaign_id = %s AND round_ordinal = %s",
                (created.campaign_id, created.round_ordinal),
            ).fetchone()
            if d_row is not None:
                draw_id = int(d_row["id"])
            claimed = conn.execute(
                """
                UPDATE rounds
                SET status = 'void',
                    void_reason = 'void_data_prep_failed',
                    draw_id = COALESCE(draw_id, %s),
                    settled_at = now()
                WHERE id = %s AND status = 'running'
                """,
                (draw_id, created.round_id),
            ).rowcount
            if claimed != 1:
                fenced = True
            else:
                # Apply a backoff window without incrementing infra_failures so a transient
                # DataHive outage cannot spin-retry every poll interval and burn MAX_ROUNDS_PER_24H.
                retry_at = datetime.now(timezone.utc) + timedelta(seconds=max(0, infra_retry_after_s))
                for sid in created.challenger_submission_ids:
                    conn.execute(
                        """
                        UPDATE submissions
                        SET state = 'queued',
                            next_attempt_at = GREATEST(COALESCE(next_attempt_at, %s), %s),
                            updated_at = now()
                        WHERE id = %s AND state = 'in_round'
                        """,
                        (retry_at, retry_at, sid),
                    )
                    conn.execute(
                        "INSERT INTO submission_events (submission_id, state, detail) VALUES (%s, 'round_void_requeued', %s)",
                        (sid, Jsonb({"round_id": created.round_id, "void_reason": "void_data_prep_failed"})),
                    )
        if fenced:
            raise RoundFencedError(f"round {created.round_id} is no longer running after data prep failure")

        fb_accepted = 0
        if draw_id is not None:
            try:
                fb_accepted = _deliver_pending_feedback(conn, client, draw_id)
            except Exception:
                logger.warning(
                    "DataHive feedback delivery failed for failed draw_id=%d; persisted for retry",
                    draw_id,
                    exc_info=True,
                )
        return RoundSettlement(
            round_id=created.round_id,
            campaign_id=created.campaign_id,
            round_ordinal=created.round_ordinal,
            draw_id=draw_id,
            status="void",
            void_reason="void_data_prep_failed",
            winner_submission_id=created.leader_submission_id,
            overtaken=False,
            leader_quality=None,
            scored_entries={},
            feedback_status="unused",
            feedback_accepted=fb_accepted,
        )

    has_served_items = prepared.item_count > 0 or bool(prepared.invalid_files)

    try:
        attached = conn.execute(
            """
            UPDATE rounds
            SET draw_id = %s, eligible_labels = %s, skipped_labels = %s, heartbeat_at = now()
            WHERE id = %s AND status = 'running'
            """,
            (prepared.draw_id, Jsonb(list(prepared.eligible_labels)), Jsonb(list(prepared.skipped_labels)), created.round_id),
        ).rowcount
        if attached != 1:
            if has_served_items:
                with conn.transaction():
                    _record_pending_feedback(conn, prepared.draw_id, status="unused", invalid_files=prepared.invalid_files)
            raise RoundFencedError(f"round {created.round_id} is no longer running before draw attach")

        # 2. If too few labels met quota, void without penalising challengers, apply backoff
        #    so a depleted pool cannot spin-burn MAX_ROUNDS_PER_24H, and report any downloaded images unused.
        from .quality import min_eligible_labels_for

        min_eligible = min_eligible_labels_for(manifest)
        if len(prepared.eligible_labels) < min_eligible:
            fenced = False
            with conn.transaction():
                claimed = conn.execute(
                    """
                    UPDATE rounds
                    SET status = 'void', void_reason = 'void_no_eligible_labels', settled_at = now()
                    WHERE id = %s AND status = 'running'
                    """,
                    (created.round_id,),
                ).rowcount
                if claimed != 1:
                    fenced = True
                else:
                    retry_at = datetime.now(timezone.utc) + timedelta(seconds=max(0, infra_retry_after_s))
                    for sid in created.challenger_submission_ids:
                        conn.execute(
                            """
                            UPDATE submissions
                            SET state = 'queued',
                                next_attempt_at = GREATEST(COALESCE(next_attempt_at, %s), %s),
                                updated_at = now()
                            WHERE id = %s AND state = 'in_round'
                            """,
                            (retry_at, retry_at, sid),
                        )
                        conn.execute(
                            "INSERT INTO submission_events (submission_id, state, detail) VALUES (%s, 'round_void_requeued', %s)",
                            (sid, Jsonb({"round_id": created.round_id, "void_reason": "void_no_eligible_labels"})),
                        )
                    if has_served_items:
                        _record_pending_feedback(
                            conn, prepared.draw_id, status="unused", invalid_files=prepared.invalid_files
                        )
            if fenced:
                if has_served_items:
                    with conn.transaction():
                        _record_pending_feedback(
                            conn, prepared.draw_id, status="unused", invalid_files=prepared.invalid_files
                        )
                raise RoundFencedError(f"round {created.round_id} is no longer running during no-label void")

            fb_accepted = 0
            if has_served_items:
                try:
                    fb_accepted = _deliver_pending_feedback(conn, client, prepared.draw_id)
                except Exception:
                    logger.warning(
                        "DataHive feedback delivery failed for draw_id=%d (status=unused); persisted for retry",
                        prepared.draw_id,
                        exc_info=True,
                    )
            return RoundSettlement(
                round_id=created.round_id,
                campaign_id=created.campaign_id,
                round_ordinal=created.round_ordinal,
                draw_id=prepared.draw_id,
                status="void",
                void_reason="void_no_eligible_labels",
                winner_submission_id=created.leader_submission_id,
                overtaken=False,
                leader_quality=None,
                scored_entries={},
                feedback_status="unused",
                feedback_accepted=fb_accepted,
            )

        # 3. Load Postgres-only ground-truth items for external scoring & megapixel budget.
        items = conn.execute(
            """
            SELECT item_index, filename, opaque_item_id, volume_token, width, height, labels_json
            FROM round_data_items
            WHERE draw_id = %s
            ORDER BY item_index
            """,
            (prepared.draw_id,),
        ).fetchall()
        total_megapixels = sum(int(it["width"]) * int(it["height"]) for it in items) / 1e6
        token_to_opaque = {str(it["volume_token"]): str(it["opaque_item_id"]) for it in items}

        entry_rows = conn.execute(
            """
            SELECT re.id, re.submission_id, re.role, re.gpu_requested,
                   s.hotkey, s.commit_block, s.image_id, s.gpu, s.cpus, s.memory_mib, s.qualification
            FROM round_entries re
            JOIN submissions s ON s.id = re.submission_id
            WHERE re.round_id = %s
            ORDER BY CASE WHEN re.role = 'leader' THEN 0 ELSE 1 END, re.id ASC
            """,
            (created.round_id,),
        ).fetchall()

        metrics_list: list[EntryMetrics] = []
        leader_infra_failed = False

        # 4. Run one fresh isolated sandbox per entry (leader first so leader infra failure short-circuits).
        for er in entry_rows:
            sub_id = int(er["submission_id"])
            role = str(er["role"])
            if leader_infra_failed:
                # Leader already hit infra failure: do not waste GPU time on challengers.
                continue

            hb = conn.execute(
                "UPDATE rounds SET heartbeat_at = now() WHERE id = %s AND status = 'running'",
                (created.round_id,),
            ).rowcount
            if hb != 1:
                with conn.transaction():
                    _record_pending_feedback(
                        conn, prepared.draw_id, status="unused", invalid_files=prepared.invalid_files
                    )
                raise RoundFencedError(f"round {created.round_id} is no longer running before entry {sub_id}")
            conn.execute("UPDATE round_entries SET status = 'running' WHERE id = %s", (er["id"],))

            gpu, cpus, memory_mib = _descriptor_for_submission(er, manifest)
            order_seed = sandbox_order_seed(shuffle_secret, prepared.draw_id, sub_id)

            eval_kwargs: dict[str, Any] = dict(
                image_id=str(er["image_id"] or ""),
                volume_name=prepared.volume_name,
                gpu=gpu,
                cpus=cpus,
                manifest=manifest,
                total_megapixels=total_megapixels,
                order_seed=order_seed,
                gpu_wait_s=gpu_wait_s,
                modal_environment=modal_environment,
            )
            sig_params = inspect.signature(eval_entry_fn).parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values())
            if eval_entry_fn is run_round_entry or "memory_mib" in sig_params or has_var_kw:
                eval_kwargs["memory_mib"] = memory_mib
            if eval_entry_fn is run_round_entry or "expected_item_count" in sig_params or has_var_kw:
                eval_kwargs["expected_item_count"] = prepared.item_count
            if eval_entry_fn is run_round_entry or "submission_id" in sig_params or has_var_kw:
                eval_kwargs["submission_id"] = sub_id
            if eval_entry_fn is run_round_entry or "app_name" in sig_params or has_var_kw:
                eval_kwargs["app_name"] = submission_app_name(created.campaign_id, sub_id, "eval")
            outcome = eval_entry_fn(**eval_kwargs)

            entry_pricing_version = str(
                getattr(outcome, "pricing_version", "")
                or (manifest.get("scoring_rule") or {}).get("pricing_version")
                or "modal-sandbox-v2"
            )
            if outcome.status == "infra_failed":
                _write_entry_fenced(
                    conn,
                    round_id=created.round_id,
                    draw_id=prepared.draw_id,
                    invalid_files=prepared.invalid_files,
                    update_sql="""
                    UPDATE round_entries
                    SET status = 'infra_failed', reason_code = %s, gpu_observed = %s,
                        cpus_requested = %s, memory_mib_requested = %s, pricing_version = %s,
                        completed_at = now()
                    WHERE id = %s
                    """,
                    params=(outcome.reason_code, outcome.gpu_observed, cpus, memory_mib, entry_pricing_version, er["id"]),
                )
                metrics_list.append(
                    EntryMetrics(
                        submission_id=sub_id,
                        role=role,
                        status="infra_failed",
                        quality=0.0,
                        eval_s=0.0,
                        cost_usd=0.0,
                        commit_block=int(er["commit_block"]),
                    )
                )
                if role == "leader":
                    leader_infra_failed = True
                continue

            if outcome.status != "scored":
                entry_status = outcome.status if outcome.status in ("failed", "score_drift") else "failed"
                _write_entry_fenced(
                    conn,
                    round_id=created.round_id,
                    draw_id=prepared.draw_id,
                    invalid_files=prepared.invalid_files,
                    update_sql="""
                    UPDATE round_entries
                    SET status = %s, reason_code = %s, gpu_observed = %s,
                        cpus_requested = %s, memory_mib_requested = %s, pricing_version = %s,
                        host_load_s = %s, host_eval_s = %s, sandbox_wall_s = %s, cost_usd = %s,
                        quality_score = 0.0, speed_score = 0.0, cost_score = 0.0, final_score = 0.0,
                        completed_at = now()
                    WHERE id = %s
                    """,
                    params=(
                        entry_status,
                        outcome.reason_code,
                        outcome.gpu_observed,
                        cpus,
                        memory_mib,
                        entry_pricing_version,
                        outcome.host_load_s,
                        outcome.host_eval_s,
                        outcome.sandbox_wall_s,
                        outcome.cost_usd,
                        er["id"],
                    ),
                )
                metrics_list.append(
                    EntryMetrics(
                        submission_id=sub_id,
                        role=role,
                        status=entry_status,
                        quality=0.0,
                        eval_s=outcome.sandbox_wall_s,
                        cost_usd=outcome.cost_usd,
                        commit_block=int(er["commit_block"]),
                    )
                )
                continue

            # Outside-sandbox quality computation against Postgres labels.
            q_rep = compute_entry_quality(
                items=items,
                predictions_by_key=outcome.predictions,
                key_field="volume_token",
                manifest=manifest,
                eligible_labels=prepared.eligible_labels,
            )

            # Store rounded predictions keyed by opaque_item_id (never volume_token or DataHive filename).
            evidence_preds: dict[str, dict[str, float] | None] = {}
            for tok, oid in token_to_opaque.items():
                raw_p = outcome.predictions.get(tok)
                if isinstance(raw_p, dict):
                    try:
                        cleaned: dict[str, float] = {}
                        for lbl in manifest["labels"]:
                            v = raw_p[lbl]
                            if isinstance(v, bool):
                                raise ValueError("bool prediction")
                            fv = float(v)
                            if not math.isfinite(fv) or not 0.0 <= fv <= 1.0:
                                raise ValueError("out-of-range prediction")
                            cleaned[lbl] = round(fv, decimals)
                        evidence_preds[oid] = cleaned
                    except Exception:
                        evidence_preds[oid] = None
                else:
                    evidence_preds[oid] = None

            _write_entry_fenced(
                conn,
                round_id=created.round_id,
                draw_id=prepared.draw_id,
                invalid_files=prepared.invalid_files,
                update_sql="""
                UPDATE round_entries
                SET status = 'scored', reason_code = NULL, gpu_observed = %s,
                    cpus_requested = %s, memory_mib_requested = %s, pricing_version = %s,
                    host_load_s = %s, host_eval_s = %s, sandbox_wall_s = %s, cost_usd = %s,
                    quality_score = %s, per_label_metrics = %s, failed_items = %s,
                    predictions_json = %s, completed_at = now()
                WHERE id = %s
                """,
                params=(
                    outcome.gpu_observed,
                    cpus,
                    memory_mib,
                    entry_pricing_version,
                    outcome.host_load_s,
                    outcome.host_eval_s,
                    outcome.sandbox_wall_s,
                    outcome.cost_usd,
                    q_rep.quality,
                    Jsonb(q_rep.per_label),
                    q_rep.failed_items,
                    Jsonb(evidence_preds),
                    er["id"],
                ),
            )
            metrics_list.append(
                EntryMetrics(
                    submission_id=sub_id,
                    role=role,
                    status="scored",
                    quality=q_rep.quality,
                    eval_s=outcome.sandbox_wall_s,
                    cost_usd=outcome.cost_usd,
                    commit_block=int(er["commit_block"]),
                    mean_auroc=mean_eligible_auroc(q_rep.per_label),
                    label_aurocs=eligible_label_aurocs(q_rep.per_label),
                    label_qualities=eligible_label_qualities(q_rep.per_label),
                )
            )

        # 5. Relative speed/cost + composite scores + crown / void decision.
        scored = score_round_entries(metrics_list, manifest["scoring_rule"])
        decision: RankDecision = rank_round(
            metrics_list,
            scored,
            overtake_epsilon=float(manifest["scoring_rule"]["overtake_epsilon"]),
            min_crown_quality=min_crown_quality_for(manifest["scoring_rule"]),
            min_overtake_pauroc_gain=min_overtake_pauroc_gain_for(manifest["scoring_rule"]),
            min_overtake_error_reduction=min_overtake_error_reduction_for(manifest["scoring_rule"]),
            clinical_overtake_quality_only=clinical_overtake_quality_only_for(manifest["scoring_rule"]),
            require_non_regressing_quality=require_non_regressing_quality_for(manifest["scoring_rule"]),
            efficiency_overtake=efficiency_overtake_for(manifest["scoring_rule"]),
        )

        # 6. Atomically commit terminal round status, entry scores, submission transitions,
        #    leader_history, and durable pending DataHive feedback intent in one transaction.
        by_sub = {m.submission_id: m for m in metrics_list}
        hotkeys = {int(er["submission_id"]): str(er["hotkey"]) for er in entry_rows}
        fb_status = "unused" if decision.status == "void" else "used"
        fenced = False

        with conn.transaction():
            claimed = conn.execute(
                """
                UPDATE rounds
                SET status = %s, void_reason = %s, winner_submission_id = %s,
                    overtaken = %s, leader_quality = %s, settled_at = now()
                WHERE id = %s AND status = 'running'
                """,
                (
                    decision.status,
                    decision.void_reason,
                    decision.winner_submission_id,
                    decision.overtaken,
                    decision.leader_quality,
                    created.round_id,
                ),
            ).rowcount
            if claimed != 1:
                fenced = True
            else:
                for sid, sc in scored.items():
                    conn.execute(
                        """
                        UPDATE round_entries
                        SET quality_score = %s, speed_score = %s, cost_score = %s, final_score = %s
                        WHERE round_id = %s AND submission_id = %s
                        """,
                        (sc.quality, sc.speed, sc.cost, sc.final_score, created.round_id, sid),
                    )

                if decision.status == "void":
                    if decision.void_reason == "void_leader_infra":
                        # Requeue ALL challengers back to queued WITHOUT spending their infra retry,
                        # applying backoff so persistent leader infra issues don't spin-burn rounds.
                        retry_at = datetime.now(timezone.utc) + timedelta(seconds=max(0, infra_retry_after_s))
                        for sid in created.challenger_submission_ids:
                            conn.execute(
                                """
                                UPDATE submissions
                                SET state = 'queued',
                                    next_attempt_at = GREATEST(COALESCE(next_attempt_at, %s), %s),
                                    updated_at = now()
                                WHERE id = %s AND state = 'in_round'
                                """,
                                (retry_at, retry_at, sid),
                            )
                            conn.execute(
                                "INSERT INTO submission_events (submission_id, state, detail) VALUES (%s, 'round_void_requeued', %s)",
                                (sid, Jsonb({"round_id": created.round_id, "void_reason": decision.void_reason})),
                            )
                    else:
                        # All challengers hit infra failure -> apply normal per-challenger retry budget,
                        # preserving each challenger's recorded infrastructure failure reason.
                        for sid in created.challenger_submission_ids:
                            rc = conn.execute(
                                "SELECT reason_code FROM round_entries WHERE round_id = %s AND submission_id = %s",
                                (created.round_id, sid),
                            ).fetchone()
                            _settle_challenger_infra_failure(
                                conn,
                                sid,
                                reason_code=(rc["reason_code"] if rc and rc["reason_code"] else "GPU_UNAVAILABLE"),
                                round_id=created.round_id,
                                retry_after_s=infra_retry_after_s,
                            )
                else:
                    for sid in created.challenger_submission_ids:
                        m = by_sub.get(sid)
                        if m is not None and m.status == "infra_failed":
                            rc = conn.execute(
                                "SELECT reason_code FROM round_entries WHERE round_id = %s AND submission_id = %s",
                                (created.round_id, sid),
                            ).fetchone()
                            _settle_challenger_infra_failure(
                                conn,
                                sid,
                                reason_code=(rc["reason_code"] if rc and rc["reason_code"] else "GPU_UNAVAILABLE"),
                                round_id=created.round_id,
                                retry_after_s=infra_retry_after_s,
                            )
                        else:
                            sc = scored.get(sid)
                            conn.execute(
                                "UPDATE submissions SET state = 'scored', updated_at = now() WHERE id = %s AND state = 'in_round'",
                                (sid,),
                            )
                            conn.execute(
                                "INSERT INTO submission_events (submission_id, state, detail) VALUES (%s, 'scored', %s)",
                                (
                                    sid,
                                    Jsonb({
                                        "round_id": created.round_id,
                                        "status": m.status if m else "unknown",
                                        "final_score": sc.final_score if sc else 0.0,
                                        "quality": sc.quality if sc else 0.0,
                                    }),
                                ),
                            )

                    # Append leader_history event:
                    # - Defending preserves the original won_at_block.
                    # - Path-2 efficiency overtakes and same-hotkey self-overtakes against a non-seed
                    #   leader also preserve won_at_block (P1-2: prevents sleep/hardware decay-reset ladders).
                    # - Leader crash / SCORE_DRIFT with no qualifying challenger records 'vacated' (P1-6).
                    if decision.winner_submission_id is not None:
                        win_sid = decision.winner_submission_id
                        win_sc = scored[win_sid]
                        prev = current_leader(conn, created.campaign_id)
                        if decision.overtaken:
                            preserve_decay = (
                                prev is not None
                                and not bool(prev["is_seed_leader"])
                                and (
                                    decision.overtake_path == "efficiency"
                                    or hotkeys[win_sid] == prev["hotkey"]
                                )
                            )
                            won_at = int(prev["won_at_block"]) if preserve_decay else created.seed_block
                            conn.execute(
                                """
                                INSERT INTO leader_history
                                  (campaign_id, round_id, submission_id, hotkey, event, won_at_block, is_seed_leader, score, quality)
                                VALUES (%s, %s, %s, %s, 'overtaken', %s, false, %s, %s)
                                """,
                                (
                                    created.campaign_id,
                                    created.round_id,
                                    win_sid,
                                    hotkeys[win_sid],
                                    won_at,
                                    win_sc.final_score,
                                    win_sc.quality,
                                ),
                            )
                        else:
                            won_at = int(prev["won_at_block"]) if prev else created.seed_block
                            is_seed = bool(prev["is_seed_leader"]) if prev else False
                            conn.execute(
                                """
                                INSERT INTO leader_history
                                  (campaign_id, round_id, submission_id, hotkey, event, won_at_block, is_seed_leader, score, quality)
                                VALUES (%s, %s, %s, %s, 'defended', %s, %s, %s, %s)
                                """,
                                (
                                    created.campaign_id,
                                    created.round_id,
                                    win_sid,
                                    hotkeys[win_sid],
                                    won_at,
                                    is_seed,
                                    win_sc.final_score,
                                    win_sc.quality,
                                ),
                            )
                    elif created.leader_submission_id is not None and decision.overtake_path == "vacated":
                        conn.execute(
                            """
                            INSERT INTO leader_history
                              (campaign_id, round_id, submission_id, hotkey, event, won_at_block, is_seed_leader, score, quality)
                            VALUES (%s, %s, NULL, NULL, 'vacated', %s, false, NULL, NULL)
                            """,
                            (
                                created.campaign_id,
                                created.round_id,
                                created.seed_block,
                            ),
                        )

                    # Record served study hashes in seen_eval_images only when the round
                    # actually settles as 'completed' (never on voided or fenced rounds),
                    # keeping the local hash backstop aligned with DataHive 'used' feedback.
                    round_volume.record_seen_eval_images(conn, prepared.draw_id)

                _record_pending_feedback(
                    conn, prepared.draw_id, status=fb_status, invalid_files=prepared.invalid_files
                )

        if fenced:
            with conn.transaction():
                _record_pending_feedback(
                    conn, prepared.draw_id, status="unused", invalid_files=prepared.invalid_files
                )
            raise RoundFencedError(f"round {created.round_id} is no longer running at settlement")

        fb_accepted = 0
        try:
            fb_accepted = _deliver_pending_feedback(conn, client, prepared.draw_id)
        except Exception:
            logger.warning(
                "DataHive feedback delivery failed for draw_id=%d (status=%s); persisted for retry",
                prepared.draw_id,
                fb_status,
                exc_info=True,
            )
        return RoundSettlement(
            round_id=created.round_id,
            campaign_id=created.campaign_id,
            round_ordinal=created.round_ordinal,
            draw_id=prepared.draw_id,
            status=decision.status,
            void_reason=decision.void_reason,
            winner_submission_id=decision.winner_submission_id,
            overtaken=decision.overtaken,
            leader_quality=decision.leader_quality,
            scored_entries=scored,
            feedback_status=fb_status,
            feedback_accepted=fb_accepted,
        )
    finally:
        # Always tear down the ephemeral per-round Modal Volume when one was created.
        if prepared.volume_name:
            try:
                round_volume.teardown_round_volume(
                    conn, prepared.draw_id, modal_environment=modal_environment, volume_backend=volume_backend
                )
            except Exception:
                logger.exception(
                    "failed to tear down Modal Volume via DB for draw_id=%d; attempting direct delete",
                    prepared.draw_id,
                )
                try:
                    backend = volume_backend or round_volume.ModalVolumeBackend(environment_name=modal_environment)
                    backend.delete_volume(prepared.volume_name)
                except Exception:
                    logger.exception("failed direct Modal Volume delete for volume=%s", prepared.volume_name)
