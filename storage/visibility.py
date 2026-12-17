"""Submission reveal engine (R7): stripped zip publication + HF pin public switch.

Rules:
- Every evaluated submission (winner or loser) is eligible for reveal once its
  first completed round settles (``rounds.status = 'completed'`` and
  ``round_entries.status IN ('scored', 'failed')``). Void rounds and
  ``infra_failed`` entries never start the reveal clock.
- Delay comes from ``campaign.visibility.reveal_delay_for(policy, leader_quality)``:
  48 h by default, or ``fast_reveal_delay_s`` when the round's leader quality Q
  was below ``fast_reveal_quality_threshold``. ``mode = 'private'`` never reveals.
- Before copying to the public S3 prefix, the bytes are re-verified: zero ``.env``
  entries and exact ``code_sha256`` match against ``submissions.code_sha256``.
- Once ``revealed_at`` is set, the reveal is permanent even if the campaign's
  visibility policy is later changed to ``private``.
- Runs in the gate worker (which holds ``HF_PIN_TOKEN``); the public API never
  needs Hugging Face credentials.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

from psycopg.types.json import Jsonb

import config
from campaign.visibility import reveal_delay_for, validate_visibility
from radiant_sdk.checks import code_sha256, read_zip

logger = logging.getLogger("radiant.visibility")


class RevealIntegrityError(RuntimeError):
    """Raised when a stored zip fails .env or code_sha256 verification before reveal."""


@dataclass(frozen=True)
class RevealEligibility:
    submission_id: int
    campaign_id: str
    sha256: str
    code_sha256: str
    already_revealed: bool
    revealed_at: datetime | None
    public_object_key: str | None
    pin_repo: str | None
    pin_revision: str | None
    pin_public: bool
    first_round_id: int | None
    first_round_settled_at: datetime | None
    leader_quality: float | None
    delay_s: int | None
    fast_reveal: bool
    eligible_at: datetime | None
    is_due: bool


@dataclass(frozen=True)
class RevealResult:
    submission_id: int
    published: bool
    already_revealed: bool
    public_object_key: str | None
    pin_public: bool


def _as_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def verify_stripped_zip(
    data: bytes,
    expected_code_sha256: str,
    *,
    max_zip_mb: int = 1024,
    max_unzipped_mb: int = 4096,
) -> dict[str, bytes]:
    """Verify a zip contains zero .env files and hashes to ``expected_code_sha256``."""
    files = read_zip(data, max_zip_mb=max_zip_mb, max_unzipped_mb=max_unzipped_mb)
    env_hits = [name for name in files if name == ".env" or name.endswith("/.env")]
    if env_hits:
        raise RevealIntegrityError(f"stripped zip contains forbidden .env entries: {env_hits}")
    actual = code_sha256(files)
    if actual != expected_code_sha256:
        raise RevealIntegrityError(
            f"stripped zip code_sha256 mismatch: expected {expected_code_sha256}, got {actual}"
        )
    return files


def reveal_eligibility(
    conn,
    submission_id: int,
    *,
    now: datetime | None = None,
) -> RevealEligibility | None:
    """Compute reveal state and schedule for a single submission."""
    ts_now = _as_utc(now) or datetime.now(timezone.utc)
    sub = conn.execute(
        """
        SELECT s.id, s.campaign_id, s.sha256, s.code_sha256,
               s.stripped_object_key, s.public_object_key, s.revealed_at,
               s.pin_repo, s.pin_revision, s.pin_public,
               c.visibility
        FROM submissions s
        JOIN campaigns c ON c.id = s.campaign_id
        WHERE s.id = %s
        """,
        (submission_id,),
    ).fetchone()
    if sub is None:
        return None

    first_round = conn.execute(
        """
        SELECT r.id AS round_id, r.settled_at, r.leader_quality, r.winner_submission_id,
               we.status AS winner_status
        FROM round_entries re
        JOIN rounds r ON r.id = re.round_id
        LEFT JOIN round_entries we
          ON we.round_id = r.id AND we.submission_id = r.winner_submission_id
        WHERE re.submission_id = %s
          AND r.status = 'completed'
          AND r.settled_at IS NOT NULL
          AND re.status IN ('scored', 'failed', 'score_drift')
        ORDER BY r.settled_at ASC, r.id ASC
        LIMIT 1
        """,
        (submission_id,),
    ).fetchone()

    policy = validate_visibility(sub["visibility"])
    first_round_id = int(first_round["round_id"]) if first_round else None
    settled_at = _as_utc(first_round["settled_at"]) if first_round else None
    # Only a measured, scored winner can trigger fast_reveal: a round that stayed
    # vacant (winner_submission_id IS NULL) or retained a crashed incumbent
    # (winner_status != 'scored', with crash-assigned 0.0) has no measured leader
    # quality and must keep the standard reveal_delay_s.
    has_scored_winner = (
        first_round is not None
        and (
            "winner_submission_id" not in first_round
            or first_round["winner_submission_id"] is not None
        )
        and (
            "winner_status" not in first_round
            or first_round["winner_status"] == "scored"
        )
    )
    leader_quality = (
        float(first_round["leader_quality"])
        if has_scored_winner and first_round["leader_quality"] is not None
        else None
    )

    delay_s = reveal_delay_for(policy, leader_quality) if first_round else None
    fast_thresh = policy.get("fast_reveal_quality_threshold")
    fast_reveal = bool(
        delay_s is not None
        and fast_thresh is not None
        and leader_quality is not None
        and leader_quality < float(fast_thresh)
    )
    eligible_at = (
        settled_at + timedelta(seconds=delay_s)
        if (settled_at is not None and delay_s is not None)
        else None
    )

    revealed_at = _as_utc(sub["revealed_at"])
    already_revealed = revealed_at is not None
    is_due = (not already_revealed) and (eligible_at is not None) and (ts_now >= eligible_at)

    return RevealEligibility(
        submission_id=int(sub["id"]),
        campaign_id=str(sub["campaign_id"]),
        sha256=str(sub["sha256"]),
        code_sha256=str(sub["code_sha256"]),
        already_revealed=already_revealed,
        revealed_at=revealed_at,
        public_object_key=sub["public_object_key"],
        pin_repo=sub["pin_repo"],
        pin_revision=sub["pin_revision"],
        pin_public=bool(sub["pin_public"]),
        first_round_id=first_round_id,
        first_round_settled_at=settled_at,
        leader_quality=leader_quality,
        delay_s=delay_s,
        fast_reveal=fast_reveal,
        eligible_at=eligible_at,
        is_due=is_due,
    )


REVEAL_LEASE_S = 300


def _release_reveal_lease(conn, submission_id: int, lease_until: datetime) -> None:
    """Best-effort release of a reveal publication/cancellation lease we still own."""
    try:
        with conn.transaction():
            conn.execute(
                """
                UPDATE submissions
                SET lease_until = NULL,
                    updated_at = now()
                WHERE id = %s AND revealed_at IS NULL AND lease_until = %s
                """,
                (submission_id, lease_until),
            )
    except Exception:
        logger.warning("could not release reveal lease for submission %d", submission_id, exc_info=True)


def publish_reveal(
    conn,
    submission_id: int,
    *,
    fetch_fn: Callable[[str, int], bytes],
    put_fn: Callable[[str, bytes], None],
    make_public_fn: Callable[[str, str | None], Any] | None,
    public_key_fn: Callable[[str, str], str],
    now: datetime | None = None,
    verify_pin_fn: Callable[[str, str | None], None] | None = None,
    is_published_fn: Callable[[str, str | None], bool] | None = None,
    lease_s: int = REVEAL_LEASE_S,
) -> RevealResult:
    """Publish one submission if due; idempotent if already revealed.

    Reveal authorization is serialized against campaign visibility updates via
    ``pg_advisory_xact_lock(hashtext('radiant_visibility:' || campaign_id))``
    (enforced on visibility writes by ``radiant_campaign_guard``) and a row lock
    on ``submissions``. A per-submission ``submissions.lease_until`` fence
    serializes active Phase 2 publication against concurrent sweepers and
    ``private`` cancellation so another caller cannot clear ``public_object_key``
    while a publisher is in flight. Read-only HF pin-ref verification runs
    BEFORE durable intent (``public_object_key``) or S3 writes.
    """
    ts_now = _as_utc(now) or datetime.now(timezone.utc)
    elig = reveal_eligibility(conn, submission_id, now=ts_now)
    if elig is None:
        raise ValueError(f"submission {submission_id} not found")
    if elig.already_revealed:
        return RevealResult(
            submission_id=elig.submission_id,
            published=False,
            already_revealed=True,
            public_object_key=elig.public_object_key,
            pin_public=elig.pin_public,
        )
    if not elig.is_due and elig.public_object_key is None:
        return RevealResult(
            submission_id=elig.submission_id,
            published=False,
            already_revealed=False,
            public_object_key=None,
            pin_public=False,
        )

    held_lease: datetime | None = None
    checked_remote = False

    def _try_cancel_unpublished(pub_key: str, pin_repo: str | None, lease: datetime) -> RevealResult | None:
        nonlocal checked_remote, held_lease
        assert is_published_fn is not None
        if is_published_fn(pub_key, pin_repo):
            checked_remote = True
            return None
        with conn.transaction():
            conn.execute(
                "SELECT pg_advisory_xact_lock(hashtext('radiant_visibility:' || %s))",
                (elig.campaign_id,),
            )
            conn.execute("SELECT id FROM submissions WHERE id = %s FOR UPDATE", (submission_id,))
            fresh_chk = reveal_eligibility(conn, submission_id, now=ts_now)
            if (
                fresh_chk is not None
                and not fresh_chk.already_revealed
                and not fresh_chk.is_due
                and fresh_chk.public_object_key is not None
            ):
                cur = conn.execute(
                    """
                    UPDATE submissions
                    SET public_object_key = NULL,
                        lease_until = NULL,
                        updated_at = now()
                    WHERE id = %s AND revealed_at IS NULL AND lease_until = %s
                    """,
                    (submission_id, lease),
                )
                cleared = getattr(cur, "rowcount", 1) > 0
                return RevealResult(
                    submission_id=submission_id,
                    published=False,
                    already_revealed=False,
                    public_object_key=None if cleared else fresh_chk.public_object_key,
                    pin_public=False if cleared else fresh_chk.pin_public,
                )
        return None

    if not elig.is_due and elig.public_object_key is not None and is_published_fn is not None:
        pending_cancel_lease: datetime | None = None
        cancel_pub_key: str | None = None
        cancel_pin_repo: str | None = None
        with conn.transaction():
            conn.execute(
                "SELECT pg_advisory_xact_lock(hashtext('radiant_visibility:' || %s))",
                (elig.campaign_id,),
            )
            lock_row = conn.execute(
                "SELECT id, lease_until FROM submissions WHERE id = %s FOR UPDATE",
                (submission_id,),
            ).fetchone()
            fresh_chk = reveal_eligibility(conn, submission_id, now=ts_now)
            if fresh_chk is None or fresh_chk.already_revealed:
                return RevealResult(
                    submission_id=submission_id,
                    published=False,
                    already_revealed=bool(fresh_chk and fresh_chk.already_revealed),
                    public_object_key=fresh_chk.public_object_key if fresh_chk else None,
                    pin_public=fresh_chk.pin_public if fresh_chk else False,
                )
            if not fresh_chk.is_due and fresh_chk.public_object_key is None:
                return RevealResult(
                    submission_id=submission_id,
                    published=False,
                    already_revealed=False,
                    public_object_key=None,
                    pin_public=False,
                )
            if not fresh_chk.is_due and fresh_chk.public_object_key is not None:
                existing_lease = _as_utc(lock_row.get("lease_until")) if lock_row else None
                if existing_lease is not None and existing_lease > ts_now:
                    # Another publisher holds an active Phase 2 lease; never clear its intent.
                    return RevealResult(
                        submission_id=submission_id,
                        published=False,
                        already_revealed=False,
                        public_object_key=fresh_chk.public_object_key,
                        pin_public=fresh_chk.pin_public,
                    )
                pending_cancel_lease = ts_now + timedelta(seconds=lease_s)
                cancel_pub_key = fresh_chk.public_object_key
                cancel_pin_repo = fresh_chk.pin_repo
                conn.execute(
                    """
                    UPDATE submissions
                    SET lease_until = %s,
                        updated_at = now()
                    WHERE id = %s AND revealed_at IS NULL
                    """,
                    (pending_cancel_lease, submission_id),
                )
        held_lease = pending_cancel_lease

        if held_lease is not None and cancel_pub_key is not None:
            try:
                cancelled = _try_cancel_unpublished(cancel_pub_key, cancel_pin_repo, held_lease)
            except BaseException:
                _release_reveal_lease(conn, submission_id, held_lease)
                raise
            if cancelled is not None:
                held_lease = None
                return cancelled

    try:
        row = conn.execute(
            """
            SELECT s.stripped_object_key, c.manifest
            FROM submissions s
            JOIN campaigns c ON c.id = s.campaign_id
            WHERE s.id = %s
            """,
            (submission_id,),
        ).fetchone()
        if row is None or not row["stripped_object_key"]:
            raise RevealIntegrityError(f"submission {submission_id} has no stripped_object_key; refusing to reveal")

        limits = (row["manifest"] or {}).get("limits", {})
        max_zip_mb = int(limits.get("max_solution_zip_mb", 64))
        max_unzipped_mb = int(limits.get("max_solution_unzipped_mb", 256))
        cap_bytes = max_zip_mb * 1_000_000

        data = fetch_fn(str(row["stripped_object_key"]), cap_bytes)
        verify_stripped_zip(
            data,
            elig.code_sha256,
            max_zip_mb=max_zip_mb,
            max_unzipped_mb=max_unzipped_mb,
        )

        # Pre-verify HF pin refs read-only BEFORE committing durable intent or writing S3.
        if elig.pin_repo and verify_pin_fn is not None:
            verify_pin_fn(elig.pin_repo, elig.pin_revision)

        # Phase 1: serialize authorization with campaign visibility updates, acquire
        # the per-submission reveal lease, and commit durable intent (public_object_key)
        # before touching external S3/HF state.
        with conn.transaction():
            conn.execute(
                "SELECT pg_advisory_xact_lock(hashtext('radiant_visibility:' || %s))",
                (elig.campaign_id,),
            )
            lock_row = conn.execute(
                "SELECT id, lease_until FROM submissions WHERE id = %s FOR UPDATE",
                (submission_id,),
            ).fetchone()
            fresh = reveal_eligibility(conn, submission_id, now=ts_now)
            if fresh is None:
                raise ValueError(f"submission {submission_id} not found")
            if fresh.already_revealed:
                return RevealResult(
                    submission_id=fresh.submission_id,
                    published=False,
                    already_revealed=True,
                    public_object_key=fresh.public_object_key,
                    pin_public=fresh.pin_public,
                )
            if not fresh.is_due and fresh.public_object_key is None:
                if held_lease is not None:
                    conn.execute(
                        "UPDATE submissions SET lease_until = NULL, updated_at = now() "
                        "WHERE id = %s AND revealed_at IS NULL AND lease_until = %s",
                        (submission_id, held_lease),
                    )
                    held_lease = None
                return RevealResult(
                    submission_id=fresh.submission_id,
                    published=False,
                    already_revealed=False,
                    public_object_key=None,
                    pin_public=False,
                )
            existing_lease = _as_utc(lock_row.get("lease_until")) if lock_row else None
            if existing_lease is not None and existing_lease > ts_now and existing_lease != held_lease:
                return RevealResult(
                    submission_id=fresh.submission_id,
                    published=False,
                    already_revealed=False,
                    public_object_key=fresh.public_object_key,
                    pin_public=fresh.pin_public,
                )
            if fresh.pin_repo and make_public_fn is None:
                raise RuntimeError(f"submission {submission_id} has pin_repo={fresh.pin_repo} but no make_public_fn")
            pub_key = fresh.public_object_key or public_key_fn(fresh.campaign_id, fresh.sha256)
            my_lease = ts_now + timedelta(seconds=lease_s)
            need_remote_check = (
                not fresh.is_due
                and fresh.public_object_key is not None
                and not checked_remote
                and is_published_fn is not None
            )
            conn.execute(
                """
                UPDATE submissions
                SET public_object_key = %s,
                    lease_until = %s,
                    updated_at = now()
                WHERE id = %s AND revealed_at IS NULL
                """,
                (pub_key, my_lease, submission_id),
            )
        held_lease = my_lease

        if need_remote_check:
            cancelled = _try_cancel_unpublished(pub_key, fresh.pin_repo, held_lease)
            if cancelled is not None:
                held_lease = None
                return cancelled

        # Phase 2: idempotent external publication (S3 public copy + HF pin public switch).
        put_fn(pub_key, data)

        pin_public = fresh.pin_public
        if fresh.pin_repo:
            assert make_public_fn is not None
            make_public_fn(fresh.pin_repo, fresh.pin_revision)
            pin_public = True

        # Phase 3: record permanent reveal completion only if we still own the lease.
        with conn.transaction():
            updated = conn.execute(
                """
                UPDATE submissions
                SET revealed_at = %s,
                    public_object_key = %s,
                    pin_public = %s,
                    lease_until = NULL,
                    updated_at = now()
                WHERE id = %s AND revealed_at IS NULL AND lease_until = %s
                RETURNING id
                """,
                (ts_now, pub_key, pin_public, submission_id, held_lease),
            ).fetchone()
            if updated:
                conn.execute(
                    """
                    INSERT INTO submission_events (submission_id, state, detail)
                    VALUES (%s, 'revealed', %s)
                    """,
                    (
                        submission_id,
                        Jsonb({
                            "public_object_key": pub_key,
                            "pin_repo": fresh.pin_repo,
                            "pin_public": pin_public,
                            "round_id": fresh.first_round_id,
                            "delay_s": fresh.delay_s,
                            "fast_reveal": fresh.fast_reveal,
                        }),
                    ),
                )
        held_lease = None
    except BaseException:
        if held_lease is not None:
            _release_reveal_lease(conn, submission_id, held_lease)
        raise

    if updated:
        return RevealResult(
            submission_id=submission_id,
            published=True,
            already_revealed=False,
            public_object_key=pub_key,
            pin_public=pin_public,
        )
    # Lease ownership was lost (or another publisher already finished): report actual DB state,
    # never falsely claiming a lost-ownership update completed the reveal.
    post = reveal_eligibility(conn, submission_id, now=ts_now)
    return RevealResult(
        submission_id=submission_id,
        published=False,
        already_revealed=bool(post and post.already_revealed),
        public_object_key=post.public_object_key if post else None,
        pin_public=post.pin_public if post else False,
    )


def sweep_reveals(
    conn,
    s: config.Settings,
    *,
    now: datetime | None = None,
    fetch_fn: Callable[[str, int], bytes] | None = None,
    put_fn: Callable[[str, bytes], None] | None = None,
    make_public_fn: Callable[[str, str | None], Any] | None = None,
    public_key_fn: Callable[[str, str], str] | None = None,
) -> list[RevealResult]:
    """Publish every evaluated submission whose reveal delay has elapsed."""
    from build.hf_pin import make_public, verify_pin_refs
    from storage import s3

    def _default_verify_pin(repo: str, rev: str | None) -> None:
        if rev:
            from huggingface_hub import HfApi

            if not s.hf_pin_token:
                raise RuntimeError("HF_PIN_TOKEN must be set to publish a pinned repo")
            api = HfApi(token=s.hf_pin_token)
            try:
                verify_pin_refs(api, repo, rev)
            except RuntimeError as exc:
                raise RevealIntegrityError(str(exc)) from None

    def _default_make_public(repo: str, rev: str | None) -> Any:
        # Verify the entire repo's default branch and refs BEFORE flipping visibility so a
        # tampered commit, extra branch, or tag is never exposed publicly.
        _default_verify_pin(repo, rev)
        return make_public(repo, token=s.hf_pin_token, expected_revision=rev)

    def _default_is_published(pub_key: str, pin_repo: str | None) -> bool:
        if s3.head_size(s, pub_key) is not None:
            return True
        if pin_repo and s.hf_pin_token:
            from huggingface_hub import HfApi

            info = HfApi(token=s.hf_pin_token).model_info(pin_repo)
            if not getattr(info, "private", True):
                return True
        return False

    _fetch = fetch_fn or (lambda key, cap: s3.fetch_bounded(s, key, cap))
    _put = put_fn or (lambda key, data: s3.put_object(s, key, data))
    _make_public = make_public_fn or _default_make_public
    _verify_pin = _default_verify_pin if make_public_fn is None else None
    _is_published = _default_is_published if (put_fn is None and make_public_fn is None) else None
    _pub_key = public_key_fn or (lambda cid, digest: s3.public_object_key_for(s, cid, digest))

    candidates = conn.execute(
        """
        SELECT DISTINCT s.id
        FROM submissions s
        JOIN round_entries re ON re.submission_id = s.id
        JOIN rounds r ON r.id = re.round_id
        WHERE s.revealed_at IS NULL
          AND r.status = 'completed'
          AND r.settled_at IS NOT NULL
          AND re.status IN ('scored', 'failed', 'score_drift')
        ORDER BY s.id ASC
        """
    ).fetchall()

    published: list[RevealResult] = []
    for row in candidates:
        sid = int(row["id"])
        try:
            res = publish_reveal(
                conn,
                sid,
                fetch_fn=_fetch,
                put_fn=_put,
                make_public_fn=_make_public,
                public_key_fn=_pub_key,
                now=now,
                verify_pin_fn=_verify_pin,
                is_published_fn=_is_published,
            )
            if res.published:
                logger.info(
                    "revealed submission %d (public_key=%s, pin_public=%s)",
                    sid,
                    res.public_object_key,
                    res.pin_public,
                )
                published.append(res)
        except Exception:
            logger.exception("reveal failed for submission %d; will retry next cycle", sid)
    return published
