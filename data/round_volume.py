"""Option A evaluation data pipeline: CVM tmpfs fetch -> label-free read-only Modal Volume.

Security boundary enforced by this module:
  1. Runs ONLY on the trusted validator host (Hippius SEV-SNP CVM `radiant-round-worker`,
     regular VM, or dev container) — NEVER inside a miner Modal sandbox.
  2. Downloads PNGs from DataHive into a per-round directory under ``scratch_root``
     (RAM-backed ``tmpfs`` at ``/var/lib/radiant/scratch`` on CVMs), verifies SHA-256,
     decodes and strips all metadata into bare 2-D ``uint16`` ``.npy`` arrays named
     with random 32-hex tokens (``<token>.npy``).
  3. True labels, clinical findings, and DataHive filenames are written ONLY to
     Postgres (``round_data_items``). ZERO labels, findings, JSON files, PNGs,
     DataHive IDs, or secrets are ever uploaded to the Modal Volume.
  4. Immediately deletes the local scratch directory in a ``finally`` block after
     uploading to the ephemeral per-round Modal Volume.
  5. ``teardown_round_volume`` deletes the Modal Volume as soon as the round settles.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import secrets
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import requests
from psycopg.types.json import Jsonb

from .adapter import (
    InvalidImageError,
    decode_strip_uint16_png,
    opaque_item_id,
    random_volume_token,
)
from .datahive_client import ChecksumMismatchError, DataHiveClient, DataHiveError
from .draw import (
    DEFAULT_DRAW_POLICY,
    DEFAULT_FILL_MODE,
    DEFAULT_MIN_NORMAL_STUDIES,
    DEFAULT_MULTI_LABEL_SHARE,
    DEFAULT_NORMAL_RESERVE_SHARE,
    DEFAULT_SINGLE_LABEL_SHARE,
    DrawSelection,
    compute_draw_seed,
    select_round_studies,
)

logger = logging.getLogger(__name__)

VOLUME_FILE_RE = re.compile(r"^[0-9a-f]{32}\.png$")
# Modal Volumes v2 is required for HIPAA-scoped medical workloads (v1 is out of scope
# and does not guarantee purge-on-delete). Passing version=2 enforces v2 on create & open.
MODAL_VOLUME_VERSION = 2
FEEDBACK_MAX_BATCH_ITEMS = 1000
FEEDBACK_REASON_MAX_LEN = 500
_UNSERVED_HTTP_STATUSES = frozenset({400, 401, 403, 404, 409, 429})


class _DrawTornDownError(RuntimeError):
    """Raised when a draw was reaped concurrently before volume upload committed."""


class VolumeBackend(Protocol):
    def upload_files(self, volume_name: str, files: dict[str, Path]) -> list[str]:
        """Create/populate ``volume_name`` with ``{remote_filename: local_path}`` and return remote listing."""

    def list_files(self, volume_name: str) -> list[str]:
        """Return sorted remote filenames on ``volume_name``."""

    def delete_volume(self, volume_name: str) -> None:
        """Delete ``volume_name`` (idempotent if already absent)."""

    def volume_exists(self, volume_name: str) -> bool:
        """True if ``volume_name`` still exists."""


class ModalVolumeBackend:
    """Real Modal Volume v2 backend (modal==1.6.4, version=2 enforced)."""

    def __init__(self, environment_name: str = "") -> None:
        self.environment_name = environment_name or None

    def upload_files(self, volume_name: str, files: dict[str, Path]) -> list[str]:
        import modal

        vol = modal.Volume.from_name(
            volume_name,
            create_if_missing=True,
            version=MODAL_VOLUME_VERSION,
            environment_name=self.environment_name,
        )
        with vol.batch_upload(force=True) as batch:
            for remote_name, local_path in sorted(files.items()):
                batch.put_file(str(local_path), f"/{remote_name}")
        return self.list_files(volume_name)

    def list_files(self, volume_name: str) -> list[str]:
        import modal

        vol = modal.Volume.from_name(
            volume_name,
            create_if_missing=False,
            version=MODAL_VOLUME_VERSION,
            environment_name=self.environment_name,
        )
        entries = vol.listdir("/", recursive=True)
        return sorted(e.path.lstrip("/") for e in entries)

    def delete_volume(self, volume_name: str) -> None:
        import modal

        modal.Volume.objects.delete(volume_name, allow_missing=True, environment_name=self.environment_name)

    def volume_exists(self, volume_name: str) -> bool:
        import modal

        not_found = getattr(getattr(modal, "exception", None), "NotFoundError", None)
        if not_found is None:
            try:
                from modal.exception import NotFoundError as not_found
            except ImportError:
                not_found = None
        try:
            vol = modal.Volume.from_name(
                volume_name,
                create_if_missing=False,
                version=MODAL_VOLUME_VERSION,
                environment_name=self.environment_name,
            )
            vol.listdir("/")
            return True
        except Exception as exc:
            if not_found is not None and isinstance(exc, not_found):
                return False
            raise


class LocalDirVolumeBackend:
    """Filesystem-backed Volume double for fast unit tests (mirrors Modal Volume semantics)."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _dir(self, volume_name: str) -> Path:
        return self.root / volume_name

    def upload_files(self, volume_name: str, files: dict[str, Path]) -> list[str]:
        d = self._dir(volume_name)
        d.mkdir(parents=True, exist_ok=True)
        for remote_name, local_path in sorted(files.items()):
            shutil.copy2(local_path, d / remote_name)
        return self.list_files(volume_name)

    def list_files(self, volume_name: str) -> list[str]:
        d = self._dir(volume_name)
        if not d.exists():
            raise FileNotFoundError(f"volume {volume_name!r} does not exist")
        return sorted(p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file())

    def delete_volume(self, volume_name: str) -> None:
        d = self._dir(volume_name)
        if d.exists():
            shutil.rmtree(d)

    def volume_exists(self, volume_name: str) -> bool:
        return self._dir(volume_name).exists()


@dataclass(frozen=True)
class PreparedRoundData:
    draw_id: int
    campaign_id: str
    round_ordinal: int
    draw_seed: str
    listing_sha256: str
    volume_name: str
    volume_files: tuple[str, ...]
    item_count: int
    invalid_files: tuple[dict[str, str], ...]
    eligible_labels: tuple[str, ...]
    skipped_labels: tuple[str, ...]
    scratch_dir: Path


def assert_volume_is_label_free(
    remote_files: list[str],
    expected_tokens: set[str],
    *,
    suffix: str = "png",
) -> None:
    """Hard invariant check: the per-round Volume must hold ONLY metadata-free `<32hex>.<suffix>` pixel files."""
    if suffix not in ("png", "npy"):
        raise ValueError(f"unsupported volume suffix {suffix!r}")
    pattern = VOLUME_FILE_RE if suffix == "png" else re.compile(r"^[0-9a-f]{32}\.npy$")
    expected_names = {f"{t}.{suffix}" for t in expected_tokens}
    bad = [f for f in remote_files if not pattern.fullmatch(f)]
    if bad:
        raise RuntimeError(f"refusing non-pixel files on round Modal Volume: {bad}")
    if set(remote_files) != expected_names:
        raise RuntimeError(
            f"round Modal Volume inventory mismatch: missing={sorted(expected_names - set(remote_files))}, "
            f"extra={sorted(set(remote_files) - expected_names)}"
        )


def _log_fetch(conn, event_type: str, *, filename: str | None = None, draw_id: int | None = None,
               detail: dict[str, Any] | None = None) -> None:
    conn.execute(
        "INSERT INTO datahive_fetch_log (event_type, filename, draw_id, detail) VALUES (%s, %s, %s, %s)",
        (event_type, filename, draw_id, Jsonb(detail or {})),
    )


def prepare_and_upload_round_volume(
    conn,
    client: DataHiveClient,
    *,
    campaign_id: str,
    manifest: dict[str, Any],
    round_ordinal: int,
    seed_block: int,
    seed_block_hash: str,
    scratch_root: Path,
    hmac_secret: str,
    concurrency: int = 8,
    date: str | None = None,
    sample_size_override: int | None = None,
    min_positives_override: int | None = None,
    min_negatives_override: int | None = None,
    min_normals_override: int | None = None,
    modal_environment: str = "",
    volume_backend: VolumeBackend | None = None,
) -> PreparedRoundData:
    """List, draw, fetch into tmpfs, strip metadata, upload label-free uint16 Volume, and store labels in Postgres."""
    backend = volume_backend or ModalVolumeBackend(environment_name=modal_environment)
    labels: list[str] = list(manifest["labels"])
    data_pool = manifest.get("data_pool", {})
    rounds_cfg = manifest.get("rounds", {})

    sample_size = sample_size_override if sample_size_override is not None else int(rounds_cfg["round_sample_size"])
    min_pos = min_positives_override if min_positives_override is not None else int(rounds_cfg["min_positives_per_label"])
    min_neg = min_negatives_override if min_negatives_override is not None else int(rounds_cfg["min_negatives_per_label"])
    countries = tuple(data_pool.get("countries") or ())
    pos_cert = tuple(data_pool.get("positive_certainty") or ("definite", "probable"))

    # 1. List unserved images from DataHive and record one fetch-log entry per HTTP attempt,
    #    including completed attempts if pagination aborts mid-way so /usage audit stays in sync.
    listing: list[dict[str, Any]] | None = None
    try:
        listing = client.list_all_files(date=date)
    finally:
        recorded_attempts = int(getattr(client, "last_list_http_attempts", 0) or getattr(client, "last_list_pages", 0))
        list_attempts = max(1, recorded_attempts) if listing is not None else max(0, recorded_attempts)
        for page_idx in range(list_attempts):
            detail = {
                "count": len(listing) if listing is not None else None,
                "attempt": page_idx + 1,
                "date": date,
                "mode": client.mode,
            }
            if listing is None:
                detail["aborted"] = True
            try:
                _log_fetch(conn, "listed", detail=detail)
            except Exception:
                if listing is None:
                    logger.exception("failed to record aborted listing fetch_log entry %d/%d", page_idx + 1, list_attempts)
                    break
                raise

    # 2. Load validator-side seen image hashes as duplicate backstop and snapshot the
    #    subset intersecting this listing alongside effective draw inputs for exact replay.
    seen_hashes = {str(r["image_sha256"]).strip().lower() for r in conn.execute("SELECT image_sha256 FROM seen_eval_images")}
    listing_hashes = {
        str(e.get("sha256", "")).strip().lower()
        for e in listing
        if e.get("sha256")
    }
    excluded_in_listing = sorted(seen_hashes & listing_hashes)
    draw_inputs = {
        "manifest_labels": list(labels),
        "sample_size": sample_size,
        "min_positives": min_pos,
        "min_negatives": min_neg,
        "positive_certainty": list(pos_cert),
        "countries": list(countries),
        "exclude_sha256s": excluded_in_listing,
    }

    # 3. Deterministic seeded stratified draw (honoring manifest rounds.sampling when pinned).
    sampling_cfg = rounds_cfg.get("sampling") or {}
    scoring_cfg = manifest.get("scoring_rule") or {}
    require_other_neg = len(labels) > 1 and scoring_cfg.get("healthy_negative_weight") is not None
    min_normals = (
        int(min_normals_override)
        if min_normals_override is not None
        else int(sampling_cfg.get("min_normal_studies", DEFAULT_MIN_NORMAL_STUDIES))
    )
    draw_policy = str(sampling_cfg.get("policy", DEFAULT_DRAW_POLICY))
    draw_seed = compute_draw_seed(seed_block_hash, campaign_id, round_ordinal)
    selection: DrawSelection = select_round_studies(
        listing,
        manifest_labels=labels,
        draw_seed=draw_seed,
        sample_size=sample_size,
        min_positives=min_pos,
        min_negatives=min_neg,
        positive_certainty=pos_cert,
        countries=countries,
        exclude_sha256s=excluded_in_listing,
        policy=draw_policy,
        multi_label_share=float(sampling_cfg.get("multi_label_share", DEFAULT_MULTI_LABEL_SHARE)),
        single_label_share=float(sampling_cfg.get("single_label_share", DEFAULT_SINGLE_LABEL_SHARE)),
        normal_reserve_share=float(sampling_cfg.get("normal_reserve_share", DEFAULT_NORMAL_RESERVE_SHARE)),
        fill_mode=str(sampling_cfg.get("fill_mode", DEFAULT_FILL_MODE)),
        min_normal_studies=min_normals,
        require_other_negatives=require_other_neg,
        skip_doomed_labels=(draw_policy != "greedy-v1"),
    )
    # Fast-path pre-download void: if zero candidates are available or zero labels met
    # quota at draw time (e.g., empty unserved pool or normal floor unmet), record the
    # auditable draw row directly in volume_state='deleted' without downloading from
    # DataHive, uploading a Modal Volume, or blacklisting seen_eval_images.
    if not selection.candidates or not selection.eligible_labels:
        skipped = list(selection.skipped_labels) if not selection.eligible_labels else list(labels)
        row = conn.execute(
            """
            INSERT INTO round_data_draws
              (campaign_id, round_ordinal, seed_block, seed_block_hash, draw_seed, api_mode,
               listing_json, listing_sha256, volume_name, volume_state, eligible_labels, skipped_labels,
               draw_policy, draw_policy_params, draw_inputs_json, torn_down_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, 'deleted', %s, %s, %s, %s, %s, now())
            RETURNING id
            """,
            (
                campaign_id,
                round_ordinal,
                seed_block,
                seed_block_hash,
                selection.draw_seed,
                client.mode,
                Jsonb(sorted(listing, key=lambda e: str(e["filename"]))),
                selection.listing_sha256,
                None,
                Jsonb([]),
                Jsonb(skipped),
                selection.policy,
                Jsonb(selection.policy_params),
                Jsonb(draw_inputs),
            ),
        ).fetchone()
        draw_id = int(row["id"])
        return PreparedRoundData(
            draw_id=draw_id,
            campaign_id=campaign_id,
            round_ordinal=round_ordinal,
            draw_seed=selection.draw_seed,
            listing_sha256=selection.listing_sha256,
            volume_name="",
            volume_files=(),
            item_count=0,
            invalid_files=(),
            eligible_labels=(),
            skipped_labels=tuple(skipped),
            scratch_dir=Path(scratch_root) / f"round-{draw_id}-void",
        )

    volume_name = f"radiant-round-{campaign_id}-r{round_ordinal}-{secrets.token_hex(4)}"
    row = conn.execute(
        """
        INSERT INTO round_data_draws
          (campaign_id, round_ordinal, seed_block, seed_block_hash, draw_seed, api_mode,
           listing_json, listing_sha256, volume_name, volume_state, eligible_labels, skipped_labels,
           draw_policy, draw_policy_params, draw_inputs_json)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, 'pending', %s, %s, %s, %s, %s)
        RETURNING id
        """,
        (
            campaign_id,
            round_ordinal,
            seed_block,
            seed_block_hash,
            selection.draw_seed,
            client.mode,
            Jsonb(sorted(listing, key=lambda e: str(e["filename"]))),
            selection.listing_sha256,
            volume_name,
            Jsonb(list(selection.eligible_labels)),
            Jsonb(list(selection.skipped_labels)),
            selection.policy,
            Jsonb(selection.policy_params),
            Jsonb(draw_inputs),
        ),
    ).fetchone()
    draw_id = int(row["id"])

    scratch_root = Path(scratch_root)
    scratch_root.mkdir(parents=True, exist_ok=True)
    round_scratch = scratch_root / f"round-{draw_id}-{secrets.token_hex(4)}"
    round_scratch.mkdir(parents=True, exist_ok=False)

    staged_files: dict[str, Path] = {}
    valid_items: list[dict[str, Any]] = []
    invalid_files: list[dict[str, str]] = []
    served_filenames: set[str] = set()
    served_lock = threading.Lock()
    seen_in_round: set[str] = set()
    used_tokens: set[str] = set()
    upload_attempted = False

    try:
        # 4. Log fetch intents before starting downloads so concurrent or post-abort
        # breach audits never flag legitimate requests, then stream results into tmpfs.
        for cand in selection.candidates:
            fname = str(cand.entry["filename"])
            if client.mode == "spec":
                _log_fetch(conn, "url_issued", filename=fname, draw_id=draw_id)
            _log_fetch(conn, "downloaded", filename=fname, draw_id=draw_id, detail={"intent": True})

        def _download_one(cand) -> tuple[Any, bytes | None, str | None, str | None, int, int, bool, bool]:
            fname = str(cand.entry["filename"])
            exp_sha = cand.entry.get("sha256") or None
            c = client.clone()
            recorded_served = False
            try:
                dl = c.download_image(fname, expected_sha256=exp_sha)
                recorded_served = True
                with served_lock:
                    served_filenames.add(fname)
                url_attempts = max(1, getattr(c, "last_url_http_attempts", 0) or getattr(c, "last_download_attempts", 1))
                blob_attempts = max(1, getattr(c, "last_blob_http_attempts", 0) or getattr(c, "last_download_attempts", 1))
                return cand, dl.data, dl.sha256, None, url_attempts, blob_attempts, True, False
            except (ChecksumMismatchError, DataHiveError, requests.RequestException, KeyError, ValueError) as exc:
                url_served = getattr(c, "last_url_served", None)
                if url_served is None:
                    served = not (isinstance(exc, DataHiveError) and exc.status in _UNSERVED_HTTP_STATUSES)
                else:
                    served = bool(url_served)
                if served:
                    recorded_served = True
                    with served_lock:
                        served_filenames.add(fname)
                is_transient_blob = isinstance(exc, requests.RequestException) or (
                    isinstance(exc, DataHiveError) and (exc.status == 429 or exc.status >= 500)
                )
                url_attempts = max(1, getattr(c, "last_url_http_attempts", 0) or getattr(c, "last_download_attempts", 1))
                blob_attempts = max(
                    0 if not served else 1,
                    getattr(c, "last_blob_http_attempts", 0) or (getattr(c, "last_download_attempts", 1) if served else 0),
                )
                return cand, None, None, str(exc), url_attempts, blob_attempts, served, is_transient_blob
            finally:
                # Even if an unexpected exception (e.g. AttributeError on null JSON) escapes
                # download_image after DataHive served the URL, record fname so recovery
                # feedback returns it as 'unused'.
                if not recorded_served and bool(getattr(c, "last_url_served", False)):
                    with served_lock:
                        served_filenames.add(fname)

        with ThreadPoolExecutor(max_workers=min(max(1, concurrency), len(selection.candidates))) as pool:
            for cand, raw_bytes, actual_sha, err, url_attempts, blob_attempts, served, is_transient_blob in pool.map(
                _download_one, selection.candidates
            ):
                fname = str(cand.entry["filename"])
                if client.mode == "spec":
                    for _ in range(max(0, url_attempts - 1)):
                        _log_fetch(conn, "url_issued", filename=fname, draw_id=draw_id, detail={"retry": True})
                for _ in range(max(0, blob_attempts - 1)):
                    _log_fetch(conn, "downloaded", filename=fname, draw_id=draw_id, detail={"retry": True})
                if err or raw_bytes is None or actual_sha is None:
                    if served:
                        if is_transient_blob:
                            # Transient CDN/S3 5xx/429/timeout after URL issuance is NOT a corrupt study:
                            # report status='unused' so DataHive does not permanently quarantine a healthy scan.
                            invalid_files.append({"filename": fname, "status": "unused"})
                        else:
                            reason = ((err or "").strip() or "download failed")[:FEEDBACK_REASON_MAX_LEN]
                            invalid_files.append({"filename": fname, "status": "invalid", "reason": reason})
                    else:
                        logger.warning(
                            "skipping unserved DataHive image %s for draw %d (omitted from /feedback): %s",
                            fname,
                            draw_id,
                            err,
                        )
                    continue

                # Duplicate hash backstop (even if DataHive served an identical image under a new filename).
                if actual_sha in seen_hashes or actual_sha in seen_in_round:
                    invalid_files.append({"filename": fname, "status": "invalid", "reason": "duplicate image sha256"})
                    continue

                try:
                    pixels, payload_bytes = decode_strip_uint16_png(raw_bytes)
                except InvalidImageError as exc:
                    reason = ((str(exc) or "").strip() or "invalid image")[:FEEDBACK_REASON_MAX_LEN]
                    invalid_files.append({"filename": fname, "status": "invalid", "reason": reason})
                    continue

                seen_in_round.add(actual_sha)
                token = random_volume_token()
                while token in used_tokens:
                    token = random_volume_token()
                used_tokens.add(token)
                remote_name = f"{token}.png"
                local_path = round_scratch / remote_name
                local_path.write_bytes(payload_bytes)
                os.chmod(local_path, 0o644)
                staged_files[remote_name] = local_path

                valid_items.append({
                    "filename": fname,
                    "opaque_item_id": opaque_item_id(fname, hmac_secret),
                    "volume_token": token,
                    "image_sha256": actual_sha,
                    "pixel_sha256": hashlib.sha256(payload_bytes).hexdigest(),
                    "height": int(pixels.shape[0]),
                    "width": int(pixels.shape[1]),
                    "raw_bytes": len(raw_bytes),
                    "country": cand.entry.get("country"),
                    "study_date": cand.entry.get("date"),
                    "findings": cand.entry.get("findings", []),
                    "labels": cand.labels,
                })

        if not valid_items:
            conn.execute(
                """
                UPDATE round_data_draws
                SET volume_state = 'failed',
                    eligible_labels = '[]'::jsonb,
                    skipped_labels = %s,
                    feedback_status = CASE WHEN feedback_sent_at IS NULL AND %s THEN 'unused' ELSE feedback_status END,
                    feedback_invalid_json = CASE WHEN feedback_sent_at IS NULL AND %s THEN %s ELSE feedback_invalid_json END
                WHERE id = %s
                """,
                (Jsonb(list(labels)), bool(invalid_files), bool(invalid_files), Jsonb(invalid_files), draw_id),
            )
            raise RuntimeError(f"all {len(selection.candidates)} downloaded images were invalid for draw {draw_id}")

        # Recompute per-label eligibility from the successfully staged items so download,
        # duplicate, or decode rejections cannot drop a label or the hard normal floor
        # below quota silently.
        eligible_labels: list[str] = []
        skipped_labels: list[str] = []
        valid_normals = sum(
            1 for it in valid_items if all(int(it["labels"].get(l, 0)) == 0 for l in labels)
        )
        if min_normals > 0 and valid_normals < min_normals:
            skipped_labels = list(labels)
        else:
            for lbl in labels:
                pos_cnt = sum(1 for it in valid_items if int(it["labels"].get(lbl, 0)) == 1)
                neg_cnt = len(valid_items) - pos_cnt
                strat_ok = True
                if require_other_neg:
                    other_neg_cnt = sum(
                        1
                        for it in valid_items
                        if int(it["labels"].get(lbl, 0)) == 0
                        and any(int(it["labels"].get(other, 0)) == 1 for other in labels if other != lbl)
                    )
                    strat_ok = valid_normals >= 1 and other_neg_cnt >= 1
                if pos_cnt >= min_pos and neg_cnt >= min_neg and strat_ok:
                    eligible_labels.append(lbl)
                else:
                    skipped_labels.append(lbl)

        remote_listing: list[str] = []
        if eligible_labels:
            # 5. Enforce label-free invariant before AND after uploading to the ephemeral Modal Volume.
            expected_tokens = {it["volume_token"] for it in valid_items}
            assert_volume_is_label_free(sorted(staged_files.keys()), expected_tokens)
            upload_attempted = True
            remote_listing = backend.upload_files(volume_name, staged_files)
            assert_volume_is_label_free(remote_listing, expected_tokens)

        # 6. Persist true labels, findings, opaque IDs, and hashes ONLY in Postgres.
        # Wrap all item inserts + the volume_state transition in one atomic transaction
        # fenced on volume_state = 'pending' so a concurrent reaper never sees a partial
        # item subset and a stale preparer never resurrects a torn-down draw.
        # seen_eval_images is NOT written here: it is recorded atomically when the round
        # settles as 'completed' (see record_seen_eval_images), so voided or reaped
        # rounds (which report status='unused' back to DataHive) never permanently
        # blacklist unseen studies locally.
        # When eligible_labels is empty (post-decode void), commit directly to
        # volume_state='deleted' with volume_name=NULL while keeping round_data_items so
        # DataHive /feedback returns every downloaded valid study to the unserved pool
        # as 'unused'.
        tx_ctx = conn.transaction() if hasattr(conn, "transaction") else nullcontext()
        with tx_ctx:
            for idx, it in enumerate(valid_items):
                conn.execute(
                    """
                    INSERT INTO round_data_items
                      (draw_id, item_index, filename, opaque_item_id, volume_token, image_sha256,
                       pixel_sha256, width, height, raw_bytes, country, study_date, findings_json, labels_json)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        draw_id,
                        idx,
                        it["filename"],
                        it["opaque_item_id"],
                        it["volume_token"],
                        it["image_sha256"],
                        it["pixel_sha256"],
                        it["width"],
                        it["height"],
                        it["raw_bytes"],
                        it["country"],
                        it["study_date"],
                        Jsonb(it["findings"]),
                        Jsonb(it["labels"]),
                    ),
                )

            if eligible_labels:
                cur = conn.execute(
                    """
                    UPDATE round_data_draws
                    SET volume_state = 'uploaded',
                        eligible_labels = %s,
                        skipped_labels = %s
                    WHERE id = %s AND volume_state = 'pending'
                    """,
                    (Jsonb(eligible_labels), Jsonb(skipped_labels), draw_id),
                )
            else:
                cur = conn.execute(
                    """
                    UPDATE round_data_draws
                    SET volume_state = 'deleted',
                        volume_name = NULL,
                        torn_down_at = now(),
                        eligible_labels = %s,
                        skipped_labels = %s
                    WHERE id = %s AND volume_state = 'pending'
                    """,
                    (Jsonb(eligible_labels), Jsonb(skipped_labels), draw_id),
                )
            if getattr(cur, "rowcount", 1) == 0:
                raise _DrawTornDownError(f"draw {draw_id} was torn down before volume upload committed")

        return PreparedRoundData(
            draw_id=draw_id,
            campaign_id=campaign_id,
            round_ordinal=round_ordinal,
            draw_seed=selection.draw_seed,
            listing_sha256=selection.listing_sha256,
            volume_name=volume_name if eligible_labels else "",
            volume_files=tuple(remote_listing),
            item_count=len(valid_items),
            invalid_files=tuple(invalid_files),
            eligible_labels=tuple(eligible_labels),
            skipped_labels=tuple(skipped_labels),
            scratch_dir=round_scratch,
        )
    except BaseException as exc:
        if upload_attempted:
            try:
                backend.delete_volume(volume_name)
            except Exception:
                logger.exception("failed to delete round volume %s", volume_name)
        recovery_feedback = [{"filename": it["filename"], "status": "unused"} for it in valid_items]
        recovery_feedback.extend(dict(item) for item in invalid_files)
        accounted = {item["filename"] for item in recovery_feedback}
        with served_lock:
            extra_served = sorted(served_filenames - accounted)
        for fname in extra_served:
            recovery_feedback.append({"filename": fname, "status": "unused"})
        try:
            if isinstance(exc, _DrawTornDownError):
                # Draw was already reaped (volume_state='deleted') and the atomic
                # round_data_items insert rolled back; persist the finalized per-file
                # unused/invalid payload in a separate recovery transaction without
                # disturbing volume_state so _deliver_pending_feedback can report it.
                if recovery_feedback:
                    with conn.transaction():
                        conn.execute(
                            """
                            UPDATE round_data_draws
                            SET feedback_status = 'unused',
                                feedback_invalid_json = %s
                            WHERE id = %s AND feedback_sent_at IS NULL
                            """,
                            (Jsonb(recovery_feedback), draw_id),
                        )
            else:
                conn.execute(
                    """
                    UPDATE round_data_draws
                    SET volume_state = 'failed',
                        feedback_status = CASE WHEN feedback_sent_at IS NULL AND %s THEN 'unused' ELSE feedback_status END,
                        feedback_invalid_json = CASE WHEN feedback_sent_at IS NULL AND %s THEN %s ELSE feedback_invalid_json END
                    WHERE id = %s AND volume_state = 'pending'
                    """,
                    (bool(recovery_feedback), bool(recovery_feedback), Jsonb(recovery_feedback), draw_id),
                )
        except Exception:
            logger.exception("failed to mark draw %s failed", draw_id)
        raise
    finally:
        # Always wipe local RAM/tmpfs scratch immediately once uploaded (or on error).
        shutil.rmtree(round_scratch, ignore_errors=True)


def teardown_round_volume(
    conn,
    draw_id: int,
    *,
    modal_environment: str = "",
    volume_backend: VolumeBackend | None = None,
) -> str:
    """Delete the ephemeral per-round Modal Volume and record teardown in Postgres."""
    row = conn.execute("SELECT volume_name FROM round_data_draws WHERE id = %s", (draw_id,)).fetchone()
    if not row:
        raise LookupError(f"round_data_draws id={draw_id} not found")
    vol_name = str(row["volume_name"] or "")
    if not vol_name:
        conn.execute(
            "UPDATE round_data_draws SET volume_state = 'deleted', torn_down_at = COALESCE(torn_down_at, now()) WHERE id = %s",
            (draw_id,),
        )
        return ""
    backend = volume_backend or ModalVolumeBackend(environment_name=modal_environment)
    backend.delete_volume(vol_name)
    conn.execute(
        "UPDATE round_data_draws SET volume_state = 'deleted', torn_down_at = now() WHERE id = %s",
        (draw_id,),
    )
    return vol_name


def record_seen_eval_images(conn, draw_id: int) -> int:
    """Record all round_data_items for a completed draw in ``seen_eval_images``.

    Called atomically inside round settlement only when a round settles as
    ``completed`` (never on voided or reaped rounds), keeping the local hash
    backstop aligned with DataHive ``status='used'`` feedback while requiring
    only ``SELECT, INSERT`` privileges on ``seen_eval_images``.
    """
    cur = conn.execute(
        """
        INSERT INTO seen_eval_images (image_sha256, filename, first_draw_id)
        SELECT image_sha256, filename, draw_id
        FROM round_data_items
        WHERE draw_id = %s
        ORDER BY item_index
        ON CONFLICT (image_sha256) DO NOTHING
        """,
        (draw_id,),
    )
    return int(getattr(cur, "rowcount", 0) or 0)


def report_round_feedback(
    conn,
    client: DataHiveClient,
    draw_id: int,
    *,
    status: str,
    invalid_files: list[dict[str, str]] | tuple[dict[str, str], ...] = (),
) -> dict[str, Any]:
    """Send POST /feedback for every served image in ``draw_id`` ('used' or 'unused') plus any invalid ones.

    Deduplicates filenames, guarantees a non-empty reason <= 500 chars on every ``invalid``
    entry, and chunks batches to DataHive's 1,000-item per-request ceiling.
    """
    if status not in ("used", "unused"):
        raise ValueError("status must be 'used' or 'unused'")
    rows = conn.execute(
        "SELECT filename FROM round_data_items WHERE draw_id = %s ORDER BY item_index",
        (draw_id,),
    ).fetchall()
    payload: list[dict[str, str]] = []
    seen_filenames: set[str] = set()
    for r in rows:
        fname = str(r["filename"])
        if fname in seen_filenames:
            continue
        seen_filenames.add(fname)
        payload.append({"filename": fname, "status": status})
    for raw_item in invalid_files:
        fname = str(raw_item["filename"])
        if fname in seen_filenames:
            continue
        seen_filenames.add(fname)
        item_status = str(raw_item.get("status", "invalid"))
        entry: dict[str, str] = {"filename": fname, "status": item_status}
        if item_status == "invalid":
            reason = str(raw_item.get("reason") or "").strip() or "invalid image"
            entry["reason"] = reason[:FEEDBACK_REASON_MAX_LEN]
        payload.append(entry)

    total_accepted = 0
    for start in range(0, len(payload), FEEDBACK_MAX_BATCH_ITEMS):
        batch = payload[start : start + FEEDBACK_MAX_BATCH_ITEMS]
        resp = client.post_feedback(batch)
        total_accepted += int(resp.get("accepted", 0))
    conn.execute(
        "UPDATE round_data_items SET feedback_status = %s WHERE draw_id = %s",
        (status, draw_id),
    )
    _log_fetch(conn, "feedback", draw_id=draw_id, detail={"status": status, "count": len(payload)})
    return {"accepted": total_accepted}
