"""Public API behind Caddy.

R7.5 adds:
    GET  /v1/campaigns/{id}/rounds/{round_ordinal}/evidence
    GET  /v1/rounds/{id}/evidence  settled per-item audit evidence (opaque IDs, true labels,
                                   3-decimal predictions, scoring rule & quality breakdown; never images)
    Per-IP sliding-window read/write rate limiting behind Caddy.

R3 adds:
    POST /v1/uploads/solution      hotkey-signed request -> presigned PUT
    GET  /v1/submissions/{sha256}  state, events and any intake rejections
    GET  /v1/submissions/{sha256}/logs   build and qualification logs (R4)

R1 routes:
    GET /health                    database reachable, migrations applied
    GET /v1/info                   network, netuid, supported SDK versions, active pricing version
    GET /v1/pricing                locked Modal Sandbox GPU/CPU/RAM pricing schedules (active + historical)
    GET /v1/campaigns              every non-draft campaign (drafts with ?include_drafts=1)
    GET /v1/campaigns/{id}         manifest, hash, fee history, reveal policy

The API container holds only Postgres and bucket credentials: no Modal,
Hugging Face, DataHive or wallet keys. Read routes use a bounded in-process
TTL + single-flight cache (`api/cache.py`) to shield Neon Postgres from
concurrent dashboard traffic; write routes, raw solution downloads, and errors
are never cached (`Cache-Control: no-store`).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from datetime import datetime, timezone
import ipaddress
import math
import re
import threading
import time
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from api.cache import CacheKey, CacheResult, ResponseCache, cached_json_response
from campaign import store
from db.connection import connect

app = FastAPI(title="RADiant API", version="0.1.0")


# ── in-process response cache (shields Neon Postgres) ───────────────────────

_response_cache = ResponseCache()

_TERMINAL_SUBMISSION_STATES = frozenset({"scored", "rejected", "rejected_duplicate", "infra_failed"})
_SETTLED_ROUND_STATES = frozenset({"completed", "void"})


def reset_response_cache() -> None:
    """Clear in-memory cached API responses and counters (intended for tests)."""
    _response_cache.reset()


def response_cache_stats() -> dict[str, int]:
    """Return current in-process response cache counters and occupancy."""
    return _response_cache.stats()


def _public_cc(ttl_s: int) -> str:
    return f"public, max-age={ttl_s}" if ttl_s > 0 else "no-store"


def _cached(key: CacheKey, loader: Callable[[], CacheResult]) -> Response:
    import config

    s = config.settings()
    return cached_json_response(
        _response_cache,
        key,
        loader,
        enabled=s.api_cache_enabled,
        max_entries=s.api_cache_max_entries,
        max_bytes=s.api_cache_max_bytes,
        max_entry_bytes=s.api_cache_max_entry_bytes,
    )


# ── per-IP rate limiting (R7.5) ─────────────────────────────────────────────

class _SlidingWindowLimiter:
    """Thread-safe, memory-bounded per-key 60-second sliding-window rate limiter."""

    def __init__(self, *, window_s: float = 60.0, max_keys: int = 8192) -> None:
        self._window_s = window_s
        self._max_keys = max_keys
        self._lock = threading.Lock()
        self._hits: dict[tuple[str, str], deque[float]] = {}

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()

    def check(self, bucket: str, client_key: str, limit: int, *, now: float | None = None) -> tuple[bool, int]:
        if limit <= 0:
            return True, 0
        ts = time.monotonic() if now is None else now
        cutoff = ts - self._window_s
        key = (bucket, client_key)
        with self._lock:
            q = self._hits.get(key)
            if q is None:
                if len(self._hits) >= self._max_keys:
                    # Evict expired keys first; if still full, drop oldest key to bound memory.
                    expired = [k for k, v in self._hits.items() if not v or v[-1] <= cutoff]
                    for k in expired:
                        self._hits.pop(k, None)
                    if len(self._hits) >= self._max_keys:
                        self._hits.pop(next(iter(self._hits)), None)
                q = deque()
                self._hits[key] = q
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= limit:
                retry_after = max(1, int(math.ceil(q[0] + self._window_s - ts)))
                return False, retry_after
            q.append(ts)
            return True, 0


_rate_limiter = _SlidingWindowLimiter()


def reset_rate_limiter() -> None:
    """Clear in-memory rate-limit counters (intended for tests)."""
    _rate_limiter.reset()


_TRUSTED_PROXY_NETS = (
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("fc00::/7"),
)


def _is_trusted_proxy(host: str) -> bool:
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return any(ip in net for net in _TRUSTED_PROXY_NETS)


def _client_ip(request: Request) -> str:
    peer = (request.client.host if request.client else "") or "unknown"
    if _is_trusted_proxy(peer):
        # Caddy overwrites X-Real-IP with {remote_host}; prefer it when present and valid.
        real_ip = (request.headers.get("x-real-ip") or "").strip()
        if real_ip:
            try:
                return str(ipaddress.ip_address(real_ip))
            except ValueError:
                pass
        xff = request.headers.get("x-forwarded-for") or ""
        if xff:
            # Rightmost hop added by our reverse proxy is not client-spoofable.
            for part in reversed([p.strip() for p in xff.split(",") if p.strip()]):
                try:
                    return str(ipaddress.ip_address(part))
                except ValueError:
                    continue
    return peer


@app.middleware("http")
async def _rate_limit_middleware(request: Request, call_next):
    if request.url.path == "/health":
        return await call_next(request)
    import config

    s = config.settings()
    is_write = request.method.upper() not in ("GET", "HEAD", "OPTIONS")
    fresh_param = (request.query_params.get("fresh") or "").strip().lower()
    is_fresh_read = (not is_write) and fresh_param in ("1", "true", "yes", "on")
    if is_write:
        bucket = "write"
        limit = s.api_rate_limit_write_per_min
    elif is_fresh_read:
        bucket = "fresh_read"
        limit = s.api_rate_limit_write_per_min
    else:
        bucket = "read"
        limit = s.api_rate_limit_read_per_min
    allowed, retry_after = _rate_limiter.check(bucket, _client_ip(request), limit)
    if not allowed:
        return JSONResponse(
            status_code=429,
            content={"detail": f"rate limit exceeded ({limit} {bucket} requests/min); retry after {retry_after}s"},
            headers={"Retry-After": str(retry_after), "Cache-Control": "no-store"},
        )
    return await call_next(request)


def _public(row: dict[str, Any]) -> dict[str, Any]:
    history = row["submission_fee_history"]
    return {
        "campaign_id": row["id"],
        "title": row["title"],
        "status": row["status"],
        "accepting_submissions": row["status"] in store.SUBMISSION_ACCEPTING_STATUSES,
        "manifest_hash": row["manifest_hash"],
        "manifest": row["manifest"],
        "labels": row["manifest"]["labels"],
        "allowed_gpus": row["manifest"]["hardware"]["allowed_gpus"],
        "submission_fee": {k: history[-1][k] for k in ("amount_tao", "recipient")},
        "submission_fee_history": history,
        "visibility": row["visibility"],
        "opened_at_block": row.get("opened_at_block"),
        "created_at": row["created_at"].isoformat(),
        "updated_at": row["updated_at"].isoformat(),
    }


@app.get("/health")
def health() -> Response:
    import config

    def _load() -> CacheResult:
        s = config.settings()
        try:
            with connect() as conn:
                n = conn.execute("SELECT count(*) AS n FROM schema_migrations").fetchone()["n"]
        except Exception as exc:
            raise HTTPException(503, f"database unavailable: {type(exc).__name__}") from None
        return CacheResult(
            payload={"ok": True, "migrations": n},
            ttl_s=s.api_cache_ttl_detail_s,
            cache_control="no-store",
        )

    return _cached(("health",), _load)


@app.get("/v1/info")
def info(response: Response) -> dict[str, Any]:
    """Which chain this validator runs on, so the SDK can refuse to pay on the wrong one (R3)."""
    import config
    from radiant_sdk import SDK_VERSION
    from sandbox.pricing import CURRENT_PRICING_VERSION

    s = config.settings()
    response.headers["Cache-Control"] = _public_cc(s.api_cache_ttl_short_s)
    return {
        "network": s.network,
        "netuid": s.netuid,
        "sdk_versions": [SDK_VERSION],
        "fee_currency": "testTAO" if s.network == "test" else "TAO",
        "pricing_version": CURRENT_PRICING_VERSION,
    }


@app.get("/v1/pricing")
def pricing(response: Response) -> dict[str, Any]:
    """Disclose the locked Modal Sandbox GPU/CPU/RAM pricing schedules used for round cost scoring."""
    import config
    from sandbox.pricing import pricing_disclosure

    s = config.settings()
    response.headers["Cache-Control"] = _public_cc(s.api_cache_ttl_short_s)
    return pricing_disclosure()


@app.get("/v1/campaigns")
def campaigns(include_drafts: bool = False) -> Response:
    import config

    def _load() -> CacheResult:
        s = config.settings()
        with connect() as conn:
            rows = store.list_campaigns(conn)
        payload = [_public(r) for r in rows if include_drafts or r["status"] != "draft"]
        ttl_s = s.api_cache_ttl_short_s
        return CacheResult(payload=payload, ttl_s=ttl_s, cache_control=_public_cc(ttl_s))

    return _cached(("campaigns", bool(include_drafts)), _load)


@app.get("/v1/campaigns/{campaign_id}")
def campaign(campaign_id: str, fresh: bool = False) -> Response:
    import config

    def _load() -> CacheResult:
        s = config.settings()
        with connect() as conn:
            row = store.get_campaign(conn, campaign_id)
        if row is None:
            raise HTTPException(404, "no such campaign")
        ttl_s = 0 if fresh else s.api_cache_ttl_short_s
        return CacheResult(payload=_public(row), ttl_s=ttl_s, cache_control=_public_cc(ttl_s))

    if fresh:
        return cached_json_response(_response_cache, ("campaign", campaign_id), _load, enabled=False)
    return _cached(("campaign", campaign_id), _load)



# ── uploads (R3) ────────────────────────────────────────────────────────────

class UploadRequest(BaseModel):
    campaign_id: str = Field(pattern=r"^[a-z0-9-]{2,24}$")
    hotkey: str = Field(pattern=r"^5[1-9A-HJ-NP-Za-km-z]{46,47}$")
    sha256: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    code_sha256: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    size_bytes: int = Field(gt=0)
    upload_id: str = Field(pattern=r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
    expires_at: int
    network: str
    netuid: int
    signature: str = Field(pattern=r"^[0-9a-f]{128}$")


@app.post("/v1/uploads/solution")
def upload_solution(body: UploadRequest, response: Response) -> dict[str, Any]:
    import config
    from storage import s3
    from storage.upload_auth import verify_upload_request

    response.headers["Cache-Control"] = "no-store"
    s = config.settings()
    fields = body.model_dump(exclude={"signature"})
    try:
        remaining = verify_upload_request(fields, body.signature, s)
    except ValueError as exc:
        raise HTTPException(403, str(exc)) from None
    with connect() as conn:
        row = store.get_campaign(conn, body.campaign_id)
        if row is None:
            raise HTTPException(404, "no such campaign")
        if row["status"] not in store.SUBMISSION_ACCEPTING_STATUSES:
            raise HTTPException(
                400,
                f"campaign {body.campaign_id} is not accepting new submissions (status={row['status']})",
            )
        # Only the subnet's own, non-disqualified hotkeys may use the bucket the validator pays for.
        synced, registered = store.registration(conn, body.hotkey)
        if not synced:
            raise HTTPException(503, "validator is still syncing the metagraph; retry in a minute")
        if not registered:
            raise HTTPException(403, f"hotkey is not registered on netuid {s.netuid}")
        dq = store.disqualification_reason(conn, body.campaign_id, body.hotkey)
        if dq is not None:
            raise HTTPException(403, f"hotkey is disqualified from {body.campaign_id}: {dq}")
        cap = row["manifest"]["limits"]["max_solution_zip_mb"] * 1_000_000
        if body.size_bytes > cap:
            raise HTTPException(413, f"solution zip is {body.size_bytes} bytes, over the campaign's {cap}")
        # Serialise per-hotkey rate checks so concurrent requests can't burst past the hourly cap.
        conn.execute("SELECT pg_advisory_xact_lock(hashtext('radiant_upload:' || %s))", (body.hotkey,))
        recent = store.uploads_in_last_hour(conn, body.hotkey)
        if recent >= s.uploads_per_hotkey_per_hour:
            raise HTTPException(429, f"at most {s.uploads_per_hotkey_per_hour} uploads per hotkey per hour")
        try:
            p = s3.presign_upload(s, campaign_id=body.campaign_id, hotkey=body.hotkey, sha256=body.sha256,
                                  size_bytes=body.size_bytes, upload_id=body.upload_id,
                                  expires_in=min(remaining, s.presign_expires_s))
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from None
        except Exception:
            raise HTTPException(503, "upload storage unavailable") from None
        if not p.already_uploaded:
            store.record_upload(conn, hotkey=body.hotkey, campaign_id=body.campaign_id, sha256=body.sha256,
                                object_key=p.object_key, size_bytes=body.size_bytes)
    return {"upload_url": p.upload_url, "object_key": p.object_key, "expires_in": p.expires_in,
            "required_headers": p.required_headers, "already_uploaded": p.already_uploaded}


def _submission_detail_payload(
    conn,
    r: dict[str, Any],
    *,
    camp: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize one submission row with its gate events and round scorecards."""
    entries = conn.execute(
        """
        SELECT re.id AS entry_id, re.round_id, rd.round_ordinal, rd.status AS round_status,
               re.role, re.status, re.reason_code, re.gpu_requested, re.gpu_observed,
               re.cpus_requested, re.memory_mib_requested, re.pricing_version,
               re.host_load_s, re.host_eval_s, re.sandbox_wall_s, re.cost_usd,
               re.quality_score, re.speed_score, re.cost_score, re.final_score,
               re.per_label_metrics, re.failed_items, rd.settled_at
        FROM round_entries re
        JOIN rounds rd ON rd.id = re.round_id
        WHERE re.submission_id = %s
        ORDER BY rd.round_ordinal DESC, re.id DESC
        """,
        (r["id"],),
    ).fetchall()
    revealed = r.get("revealed_at") is not None
    if camp is None:
        camp = store.get_campaign(conn, r["campaign_id"])
    scoring_rule = (camp or {}).get("manifest", {}).get("scoring_rule")
    return {
        "submission_id": r["id"],
        "campaign_id": r["campaign_id"],
        "hotkey": r["hotkey"],
        "code_sha256": r.get("code_sha256"),
        "gpu": r.get("gpu"),
        "cpus": r.get("cpus"),
        "memory_mib": r.get("memory_mib"),
        "size_bytes": int(r["size_bytes"]) if r.get("size_bytes") is not None else None,
        "state": r["state"],
        "commit_block": r["commit_block"],
        "reason_code": r.get("reason_code"),
        "reason_detail": r.get("reason_detail"),
        "pin_repo": r.get("pin_repo") if revealed else None,
        "pin_revision": r.get("pin_revision") if revealed else None,
        "pin_public": bool(r.get("pin_public")) if revealed else False,
        "revealed": revealed,
        "revealed_at": r["revealed_at"].isoformat() if revealed else None,
        "payment": None if r["payment_block"] is None else f"{r['payment_block']}-{r['payment_tx']}",
        "created_at": r["created_at"].isoformat() if r.get("created_at") else None,
        "updated_at": r["updated_at"].isoformat() if r.get("updated_at") else None,
        "events": [{"state": e["state"], "at": e["at"].isoformat()} for e in store.submission_events(conn, r["id"])],
        "round_entries": [
            {
                "entry_id": int(e["entry_id"]),
                "round_id": int(e["round_id"]),
                "round_ordinal": int(e["round_ordinal"]),
                "round_status": e["round_status"],
                "role": e["role"],
                "status": e["status"],
                "reason_code": e["reason_code"],
                "gpu_requested": e["gpu_requested"],
                "gpu_observed": e["gpu_observed"],
                "cpus_requested": e.get("cpus_requested"),
                "memory_mib_requested": e.get("memory_mib_requested"),
                "pricing_version": e.get("pricing_version"),
                "host_load_s": e["host_load_s"],
                "host_eval_s": e["host_eval_s"],
                "sandbox_wall_s": e["sandbox_wall_s"],
                "cost_usd": e["cost_usd"],
                "quality_score": e["quality_score"],
                "quality_breakdown": _quality_breakdown(e["per_label_metrics"] or {}, scoring_rule),
                "speed_score": e["speed_score"],
                "cost_score": e["cost_score"],
                "final_score": e["final_score"],
                "per_label_metrics": e["per_label_metrics"] or {},
                "failed_items": int(e["failed_items"] or 0),
                "settled_at": e["settled_at"].isoformat() if e["settled_at"] else None,
            }
            for e in entries
        ],
    }


@app.get("/v1/submissions/{sha256}")
def submission(sha256: str) -> Response:
    import config

    if not re.fullmatch(r"sha256:[0-9a-f]{64}", sha256):
        raise HTTPException(400, "expected sha256:<64 hex>")

    def _load() -> CacheResult:
        s = config.settings()
        with connect() as conn:
            subs = conn.execute(
                """
                SELECT id, campaign_id, hotkey, coldkey, uid, sha256, code_sha256, object_key, size_bytes,
                       commit_block, payment_block, payment_tx, fee_exempt, state, reason_code, reason_detail,
                       gpu, cpus, memory_mib, pin_repo, pin_revision, pin_public, revealed_at, created_at, updated_at
                FROM submissions WHERE sha256 = %s ORDER BY id
                """,
                (sha256,),
            ).fetchall()
            out = [_submission_detail_payload(conn, r) for r in subs]
            rejected = [{"hotkey": r["hotkey"], "commit_block": r["commit_block"], "campaign_id": r["campaign_id"],
                         "reason": r["reason"], "last_seen": r["last_seen"].isoformat()}
                        for r in store.rejections_for(conn, sha256)]
        if not out and not rejected:
            raise HTTPException(404, "not seen on chain yet")
        all_terminal = bool(out) and all(item["state"] in _TERMINAL_SUBMISSION_STATES for item in out)
        ttl_s = s.api_cache_ttl_live_s if all_terminal else s.api_cache_ttl_detail_s
        return CacheResult(
            payload={"sha256": sha256, "submissions": out, "rejections": rejected},
            ttl_s=ttl_s,
            cache_control=_public_cc(ttl_s),
        )

    return _cached(("submission", sha256), _load)


@app.get("/v1/campaigns/{campaign_id}/submissions/{sha256}")
def campaign_submission_detail(campaign_id: str, sha256: str) -> Response:
    """Campaign-scoped submission detail (single submission + campaign intake rejections)."""
    import config

    if not re.fullmatch(r"sha256:[0-9a-f]{64}", sha256):
        raise HTTPException(400, "expected sha256:<64 hex>")

    def _load() -> CacheResult:
        s = config.settings()
        with connect() as conn:
            camp = store.get_campaign(conn, campaign_id)
            if camp is None:
                raise HTTPException(404, "no such campaign")
            row = conn.execute(
                """
                SELECT id, campaign_id, hotkey, coldkey, uid, sha256, code_sha256, object_key, size_bytes,
                       commit_block, payment_block, payment_tx, fee_exempt, state, reason_code, reason_detail,
                       gpu, cpus, memory_mib, pin_repo, pin_revision, pin_public, revealed_at, created_at, updated_at
                FROM submissions
                WHERE campaign_id = %s AND sha256 = %s
                ORDER BY id DESC LIMIT 1
                """,
                (campaign_id, sha256),
            ).fetchone()
            sub_payload = _submission_detail_payload(conn, row, camp=camp) if row is not None else None
            rejected = [
                {"hotkey": r["hotkey"], "commit_block": r["commit_block"], "campaign_id": r["campaign_id"],
                 "reason": r["reason"], "last_seen": r["last_seen"].isoformat()}
                for r in store.rejections_for(conn, sha256)
                if r["campaign_id"] in (None, campaign_id)
            ]
        if sub_payload is None and not rejected:
            raise HTTPException(404, "no such submission in campaign")
        is_terminal = sub_payload is not None and sub_payload["state"] in _TERMINAL_SUBMISSION_STATES
        ttl_s = s.api_cache_ttl_live_s if is_terminal else s.api_cache_ttl_detail_s
        return CacheResult(
            payload={
                "campaign_id": campaign_id,
                "sha256": sha256,
                "submission": sub_payload,
                "rejections": rejected,
            },
            ttl_s=ttl_s,
            cache_control=_public_cc(ttl_s),
        )

    return _cached(("campaign_submission", campaign_id, sha256), _load)


@app.get("/v1/submissions/{sha256}/logs")
def submission_logs(sha256: str) -> Response:
    """The build and qualification logs, the only logs ever shown to miners.

    Neither sandbox has evaluation data mounted, so nothing here can carry it.
    Round sandbox output is never stored where this route can read it.
    """
    import config

    if not re.fullmatch(r"sha256:[0-9a-f]{64}", sha256):
        raise HTTPException(400, "expected sha256:<64 hex>")

    def _load() -> CacheResult:
        s = config.settings()
        with connect() as conn:
            rows = conn.execute("""SELECT s.id, l.kind, l.body FROM submissions s
                                   JOIN submission_logs l ON l.submission_id = s.id
                                   WHERE s.sha256 = %s AND l.kind IN ('build', 'qualification')
                                   ORDER BY s.id, l.kind""", (sha256,)).fetchall()
        if not rows:
            raise HTTPException(404, "no logs for that submission")
        kinds_by_sub: dict[int, set[str]] = {}
        for r in rows:
            kinds_by_sub.setdefault(int(r["id"]), set()).add(str(r["kind"]))
        all_complete = bool(kinds_by_sub) and all(
            {"build", "qualification"}.issubset(kinds) for kinds in kinds_by_sub.values()
        )
        ttl_s = s.api_cache_ttl_settled_s if all_complete else s.api_cache_ttl_live_s
        return CacheResult(
            payload={
                "sha256": sha256,
                "logs": [{"submission_id": r["id"], "kind": r["kind"], "body": r["body"]} for r in rows],
            },
            ttl_s=ttl_s,
            cache_control=_public_cc(ttl_s),
        )

    return _cached(("submission_logs", sha256), _load)


# ── emissions, leader, and reveal (R7) ──────────────────────────────────────

@app.get("/v1/weights")
def weights() -> Response:
    """Latest weight vector computed by the owner validator (copied by auditors)."""
    import config
    from weights.build import latest_weight_set

    def _load() -> CacheResult:
        s = config.settings()
        with connect() as conn:
            latest = latest_weight_set(conn)
        if latest is None:
            raise HTTPException(404, "no weight set computed yet")
        ttl_s = s.api_cache_ttl_short_s
        return CacheResult(payload=latest, ttl_s=ttl_s, cache_control=_public_cc(ttl_s))

    return _cached(("weights",), _load)


@app.get("/v1/campaigns/{campaign_id}/leader")
def campaign_leader(campaign_id: str) -> Response:
    """Current crown holder for a campaign, or leader=null when vacant."""
    import config
    from round.create import current_leader

    def _load() -> CacheResult:
        s = config.settings()
        ttl_s = s.api_cache_ttl_short_s
        with connect() as conn:
            camp = store.get_campaign(conn, campaign_id)
            if camp is None:
                raise HTTPException(404, "no such campaign")
            leader = current_leader(conn, campaign_id)
            if leader is None:
                return CacheResult(
                    payload={"campaign_id": campaign_id, "leader": None},
                    ttl_s=ttl_s,
                    cache_control=_public_cc(ttl_s),
                )
            sub = conn.execute(
                """
                SELECT id, sha256, code_sha256, revealed_at, pin_repo, pin_revision, pin_public
                FROM submissions
                WHERE id = %s
                """,
                (leader["submission_id"],),
            ).fetchone()
        revealed = bool(sub and sub["revealed_at"] is not None)
        payload = {
            "campaign_id": campaign_id,
            "leader": {
                "submission_id": int(leader["submission_id"]),
                "hotkey": leader["hotkey"],
                "round_id": leader["round_id"],
                "event": leader["event"],
                "won_at_block": int(leader["won_at_block"]),
                "is_seed_leader": bool(leader["is_seed_leader"]),
                "score": leader["score"],
                "quality": leader["quality"],
                "sha256": sub["sha256"] if sub else None,
                "code_sha256": sub["code_sha256"] if sub else None,
                "revealed": revealed,
                "revealed_at": sub["revealed_at"].isoformat() if revealed else None,
                "pin_repo": sub["pin_repo"] if revealed else None,
                "pin_revision": sub["pin_revision"] if revealed else None,
                "pin_public": bool(sub["pin_public"]) if revealed else False,
            },
        }
        return CacheResult(payload=payload, ttl_s=ttl_s, cache_control=_public_cc(ttl_s))

    return _cached(("campaign_leader", campaign_id), _load)


@app.get("/v1/campaigns/{campaign_id}/submissions/{sha256}/solution")
def submission_solution(
    campaign_id: str,
    sha256: str,
    raw: bool = False,
) -> Response:
    """Reveal status, presigned download, or raw verified stripped zip (when ?raw=1)."""
    import config
    from storage import s3
    from storage.visibility import RevealIntegrityError, reveal_eligibility, verify_stripped_zip

    if not re.fullmatch(r"sha256:[0-9a-f]{64}", sha256):
        raise HTTPException(400, "expected sha256:<64 hex>")

    filename = f"{sha256.removeprefix('sha256:')[:16]}.code.zip"

    if raw:
        with connect() as conn:
            camp = store.get_campaign(conn, campaign_id)
            if camp is None:
                raise HTTPException(404, "no such campaign")
            sub = conn.execute(
                """
                SELECT id FROM submissions
                WHERE campaign_id = %s AND sha256 = %s
                ORDER BY id DESC LIMIT 1
                """,
                (campaign_id, sha256),
            ).fetchone()
            if sub is None:
                raise HTTPException(404, "no such submission in campaign")
            elig = reveal_eligibility(conn, int(sub["id"]))
            if elig is None:
                raise HTTPException(404, "no such submission in campaign")
            limits = (camp["manifest"] or {}).get("limits", {})
            max_zip_mb = int(limits.get("max_solution_zip_mb", 64))
            max_unzipped_mb = int(limits.get("max_solution_unzipped_mb", 256))

        if not elig.already_revealed or not elig.public_object_key:
            raise HTTPException(403, "solution is not revealed yet")
        s = config.settings()
        try:
            data = s3.fetch_bounded(s, elig.public_object_key, max_zip_mb * 1_000_000)
            verify_stripped_zip(
                data,
                elig.code_sha256,
                max_zip_mb=max_zip_mb,
                max_unzipped_mb=max_unzipped_mb,
            )
        except RevealIntegrityError as exc:
            raise HTTPException(500, f"revealed artifact integrity check failed: {exc}") from None
        except Exception:
            raise HTTPException(503, "revealed solution storage unavailable") from None
        return Response(
            content=data,
            media_type="application/zip",
            headers={
                "Cache-Control": "no-store",
                "Content-Disposition": f'attachment; filename="{filename}"',
                "X-Radiant-Code-Sha256": elig.code_sha256,
            },
        )

    def _load() -> CacheResult:
        s = config.settings()
        with connect() as conn:
            camp = store.get_campaign(conn, campaign_id)
            if camp is None:
                raise HTTPException(404, "no such campaign")
            sub = conn.execute(
                """
                SELECT id FROM submissions
                WHERE campaign_id = %s AND sha256 = %s
                ORDER BY id DESC LIMIT 1
                """,
                (campaign_id, sha256),
            ).fetchone()
            if sub is None:
                raise HTTPException(404, "no such submission in campaign")
            elig = reveal_eligibility(conn, int(sub["id"]))
            if elig is None:
                raise HTTPException(404, "no such submission in campaign")

        download_url: str | None = None
        if elig.already_revealed and elig.public_object_key:
            try:
                download_url = s3.presign_get(
                    s,
                    elig.public_object_key,
                    expires_in=s.presign_expires_s,
                    filename=filename,
                )
            except Exception:
                download_url = None

        ttl_s = s.api_cache_ttl_detail_s
        if elig.already_revealed:
            if elig.public_object_key and download_url is None:
                # Never cache a transient S3 presign failure.
                ttl_s = 0
            elif ttl_s > 0:
                ttl_s = min(ttl_s, max(1, s.presign_expires_s // 2))
        elif elig.eligible_at is not None and ttl_s > 0:
            remaining_s = (elig.eligible_at - datetime.now(timezone.utc)).total_seconds()
            ttl_s = 0 if remaining_s <= 0 else min(ttl_s, int(remaining_s))

        payload = {
            "submission_id": elig.submission_id,
            "campaign_id": elig.campaign_id,
            "sha256": elig.sha256,
            "code_sha256": elig.code_sha256,
            "revealed": elig.already_revealed,
            "revealed_at": elig.revealed_at.isoformat() if elig.revealed_at else None,
            "eligible_at": elig.eligible_at.isoformat() if elig.eligible_at else None,
            "delay_s": elig.delay_s,
            "fast_reveal": elig.fast_reveal,
            "public_object_key": elig.public_object_key if elig.already_revealed else None,
            "download_url": download_url,
            "pin_repo": elig.pin_repo if elig.already_revealed else None,
            "pin_revision": elig.pin_revision if elig.already_revealed else None,
            "pin_public": elig.pin_public if elig.already_revealed else False,
        }
        # Keep HTTP Cache-Control no-store because download_url is a short-lived presigned URL.
        return CacheResult(payload=payload, ttl_s=ttl_s, cache_control="no-store")

    return _cached(("solution_meta", campaign_id, sha256), _load)


# ── round monitoring & scorecards ───────────────────────────────────────────

def _quality_breakdown(
    per_label_metrics: dict[str, Any],
    scoring_rule: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Summarize weighted AUROC and chance-adjusted F-beta quality factors across included labels."""
    included = [
        m for m in per_label_metrics.values()
        if isinstance(m, dict) and m.get("included", True)
    ]
    hybrid_rows = [m for m in included if "q_auroc" in m and "q_fbeta" in m]
    metric = (scoring_rule or {}).get("metric")
    if not hybrid_rows and metric != "auroc_fbeta":
        return None

    au_cfg = (scoring_rule or {}).get("auroc") or {}
    fb_cfg = (scoring_rule or {}).get("fbeta") or {}
    if hybrid_rows:
        w_sum = sum(float(m.get("weight", 1.0)) for m in hybrid_rows)

        def _wavg(key: str) -> float | None:
            if w_sum <= 0 or any(m.get(key) is None for m in hybrid_rows):
                return None
            return round(sum(float(m.get("weight", 1.0)) * float(m[key]) for m in hybrid_rows) / w_sum, 6)

        au_mean, au_q = _wavg("auroc"), _wavg("q_auroc")
        fb_mean, fb_adj, fb_q = _wavg("fbeta"), _wavg("adjusted_fbeta"), _wavg("q_fbeta")
    else:
        au_mean = au_q = fb_mean = fb_adj = fb_q = None

    auroc_out: dict[str, Any] = {
        "weight": au_cfg.get("weight"),
        "mean_raw": au_mean,
        "quality_score": au_q,
    }
    if au_cfg.get("max_fpr") is not None:
        auroc_out["max_fpr"] = au_cfg["max_fpr"]

    fbeta_out: dict[str, Any] = {
        "weight": fb_cfg.get("weight"),
        "beta": fb_cfg.get("beta"),
        "threshold": fb_cfg.get("threshold"),
        "mean_raw": fb_mean,
        "mean_adjusted": fb_adj,
        "quality_score": fb_q,
    }
    if fb_cfg.get("target_prevalence") is not None:
        fbeta_out["target_prevalence"] = fb_cfg["target_prevalence"]

    out: dict[str, Any] = {
        "metric": "auroc_fbeta",
        "auroc": auroc_out,
        "fbeta": fbeta_out,
    }
    if scoring_rule and scoring_rule.get("metric_aggregation") not in (None, "arithmetic"):
        out["metric_aggregation"] = scoring_rule["metric_aggregation"]
    if scoring_rule and scoring_rule.get("label_aggregation") not in (None, "arithmetic"):
        out["label_aggregation"] = scoring_rule["label_aggregation"]
    if scoring_rule and scoring_rule.get("healthy_negative_weight") is not None:
        out["healthy_negative_weight"] = scoring_rule["healthy_negative_weight"]
    return out


def _entry_public(
    row: dict[str, Any],
    *,
    scoring_rule: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize one round_entry without raw predictions or internal dataset tokens."""
    per_label = row["per_label_metrics"] or {}
    return {
        "entry_id": int(row["entry_id"]),
        "round_id": int(row["round_id"]),
        "submission_id": int(row["submission_id"]),
        "sha256": row["sha256"],
        "hotkey": row["hotkey"],
        "role": row["role"],
        "status": row["status"],
        "reason_code": row["reason_code"],
        "gpu_requested": row["gpu_requested"],
        "gpu_observed": row["gpu_observed"],
        "cpus_requested": row.get("cpus_requested"),
        "memory_mib_requested": row.get("memory_mib_requested"),
        "pricing_version": row.get("pricing_version"),
        "host_load_s": row["host_load_s"],
        "host_eval_s": row["host_eval_s"],
        "sandbox_wall_s": row["sandbox_wall_s"],
        "cost_usd": row["cost_usd"],
        "quality_score": row["quality_score"],
        "quality_breakdown": _quality_breakdown(per_label, scoring_rule),
        "speed_score": row["speed_score"],
        "cost_score": row["cost_score"],
        "final_score": row["final_score"],
        "per_label_metrics": per_label,
        "failed_items": int(row["failed_items"] or 0),
        "completed_at": row["completed_at"].isoformat() if row["completed_at"] else None,
    }


def _round_detail_payload(
    conn,
    r_row: dict[str, Any],
    *,
    camp: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if camp is None:
        camp = store.get_campaign(conn, r_row["campaign_id"])
    scoring_rule = (camp or {}).get("manifest", {}).get("scoring_rule")
    entries = conn.execute(
        """
        SELECT re.id AS entry_id, re.round_id, re.submission_id, s.sha256, s.hotkey,
               re.role, re.status, re.reason_code, re.gpu_requested, re.gpu_observed,
               re.cpus_requested, re.memory_mib_requested, re.pricing_version,
               re.host_load_s, re.host_eval_s, re.sandbox_wall_s, re.cost_usd,
               re.quality_score, re.speed_score, re.cost_score, re.final_score,
               re.per_label_metrics, re.failed_items, re.completed_at
        FROM round_entries re
        JOIN submissions s ON s.id = re.submission_id
        WHERE re.round_id = %s
        ORDER BY re.final_score DESC NULLS LAST, re.role ASC, re.id ASC
        """,
        (r_row["id"],),
    ).fetchall()
    return {
        "round_id": int(r_row["id"]),
        "campaign_id": r_row["campaign_id"],
        "round_ordinal": int(r_row["round_ordinal"]),
        "status": r_row["status"],
        "void_reason": r_row["void_reason"],
        "seed_block": int(r_row["seed_block"]),
        "leader_submission_id": r_row["leader_submission_id"],
        "winner_submission_id": r_row["winner_submission_id"],
        "leader_quality": r_row["leader_quality"],
        "overtaken": bool(r_row["overtaken"]),
        "eligible_labels": list(r_row["eligible_labels"] or []),
        "skipped_labels": list(r_row["skipped_labels"] or []),
        "started_at": r_row["started_at"].isoformat() if r_row["started_at"] else None,
        "heartbeat_at": r_row["heartbeat_at"].isoformat() if r_row["heartbeat_at"] else None,
        "settled_at": r_row["settled_at"].isoformat() if r_row["settled_at"] else None,
        "entries": [_entry_public(e, scoring_rule=scoring_rule) for e in entries],
    }


@app.get("/v1/campaigns/{campaign_id}/submissions")
def campaign_submissions(
    campaign_id: str,
    hotkey: str | None = None,
    state: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> Response:
    """List submissions in a campaign (newest first), filterable by hotkey or state."""
    import config

    lim = max(1, min(limit, 200))
    off = max(0, offset)

    def _load() -> CacheResult:
        s = config.settings()
        with connect() as conn:
            if store.get_campaign(conn, campaign_id) is None:
                raise HTTPException(404, "no such campaign")
            clauses = ["s.campaign_id = %s"]
            filter_params: list[Any] = [campaign_id]
            if hotkey:
                clauses.append("s.hotkey = %s")
                filter_params.append(hotkey)
            if state:
                clauses.append("s.state = %s")
                filter_params.append(state)
            where_sql = " AND ".join(clauses)
            total_row = conn.execute(
                f"SELECT count(*) AS n FROM submissions s WHERE {where_sql}",
                tuple(filter_params),
            ).fetchone()
            total = int(total_row["n"]) if total_row else 0
            rows = conn.execute(
                f"""
                SELECT s.id, s.hotkey, s.sha256, s.code_sha256, s.state, s.gpu, s.cpus, s.memory_mib,
                       s.commit_block, s.reason_code, s.revealed_at, s.created_at, s.updated_at,
                       le.round_id AS latest_round_id, le.final_score AS latest_score,
                       le.quality_score AS latest_quality
                FROM submissions s
                LEFT JOIN LATERAL (
                    SELECT re.round_id, re.final_score, re.quality_score
                    FROM round_entries re
                    WHERE re.submission_id = s.id
                    ORDER BY re.id DESC
                    LIMIT 1
                ) le ON true
                WHERE {where_sql}
                ORDER BY s.id DESC
                LIMIT %s OFFSET %s
                """,
                (*filter_params, lim, off),
            ).fetchall()
        payload = {
            "campaign_id": campaign_id,
            "total": total,
            "limit": lim,
            "offset": off,
            "submissions": [
                {
                    "submission_id": int(r["id"]),
                    "hotkey": r["hotkey"],
                    "sha256": r["sha256"],
                    "code_sha256": r["code_sha256"],
                    "state": r["state"],
                    "gpu": r["gpu"],
                    "cpus": r.get("cpus"),
                    "memory_mib": r.get("memory_mib"),
                    "commit_block": int(r["commit_block"]),
                    "reason_code": r["reason_code"],
                    "revealed": r["revealed_at"] is not None,
                    "latest_round_id": r["latest_round_id"],
                    "latest_score": r["latest_score"],
                    "latest_quality": r["latest_quality"],
                    "created_at": r["created_at"].isoformat(),
                    "updated_at": r["updated_at"].isoformat(),
                }
                for r in rows
            ],
        }
        ttl_s = s.api_cache_ttl_live_s
        return CacheResult(payload=payload, ttl_s=ttl_s, cache_control=_public_cc(ttl_s))

    return _cached(("campaign_submissions", campaign_id, hotkey or "", state or "", lim, off), _load)


@app.get("/v1/campaigns/{campaign_id}/rounds")
def campaign_rounds(
    campaign_id: str,
    limit: int = 20,
    offset: int = 0,
) -> Response:
    """List rounds for a campaign (newest first) along with queued challenger count."""
    import config

    lim = max(1, min(limit, 100))
    off = max(0, offset)

    def _load() -> CacheResult:
        s = config.settings()
        with connect() as conn:
            camp = store.get_campaign(conn, campaign_id)
            if camp is None:
                raise HTTPException(404, "no such campaign")
            queued_row = conn.execute(
                "SELECT count(*) AS n FROM submissions WHERE campaign_id = %s AND state = 'queued'",
                (campaign_id,),
            ).fetchone()
            total_row = conn.execute(
                "SELECT count(*) AS n FROM rounds WHERE campaign_id = %s",
                (campaign_id,),
            ).fetchone()
            total = int(total_row["n"]) if total_row else 0
            rows = conn.execute(
                """
                SELECT r.id, r.campaign_id, r.round_ordinal, r.status, r.void_reason, r.seed_block,
                       r.leader_submission_id, r.winner_submission_id, r.leader_quality, r.overtaken,
                       r.eligible_labels, r.skipped_labels, r.started_at, r.heartbeat_at, r.settled_at,
                       (SELECT count(*) FROM round_entries re WHERE re.round_id = r.id) AS entry_count
                FROM rounds r
                WHERE r.campaign_id = %s
                ORDER BY r.round_ordinal DESC
                LIMIT %s OFFSET %s
                """,
                (campaign_id, lim, off),
            ).fetchall()
        rounds_cfg = (camp["manifest"] or {}).get("rounds", {})
        round_size = int(rounds_cfg.get("round_size", 10))
        round_max_size = max(round_size, int(rounds_cfg.get("round_max_size", round_size)))
        payload = {
            "campaign_id": campaign_id,
            "total": total,
            "limit": lim,
            "offset": off,
            "round_size": round_size,
            "round_max_size": round_max_size,
            "round_max_wait_s": int(rounds_cfg.get("round_max_wait_s", 129_600)),
            "queued_challengers": int(queued_row["n"]) if queued_row else 0,
            "rounds": [
                {
                    "round_id": int(r["id"]),
                    "round_ordinal": int(r["round_ordinal"]),
                    "status": r["status"],
                    "void_reason": r["void_reason"],
                    "seed_block": int(r["seed_block"]),
                    "leader_submission_id": r["leader_submission_id"],
                    "winner_submission_id": r["winner_submission_id"],
                    "leader_quality": r["leader_quality"],
                    "overtaken": bool(r["overtaken"]),
                    "eligible_labels": list(r["eligible_labels"] or []),
                    "skipped_labels": list(r["skipped_labels"] or []),
                    "entry_count": int(r["entry_count"] or 0),
                    "started_at": r["started_at"].isoformat() if r["started_at"] else None,
                    "heartbeat_at": r["heartbeat_at"].isoformat() if r["heartbeat_at"] else None,
                    "settled_at": r["settled_at"].isoformat() if r["settled_at"] else None,
                }
                for r in rows
            ],
        }
        ttl_s = s.api_cache_ttl_live_s
        return CacheResult(payload=payload, ttl_s=ttl_s, cache_control=_public_cc(ttl_s))

    return _cached(("campaign_rounds", campaign_id, lim, off), _load)


@app.get("/v1/campaigns/{campaign_id}/rounds/latest")
def campaign_latest_round(campaign_id: str) -> Response:
    """Full scorecard for a campaign's most recent round."""
    import config

    def _load() -> CacheResult:
        s = config.settings()
        with connect() as conn:
            camp = store.get_campaign(conn, campaign_id)
            if camp is None:
                raise HTTPException(404, "no such campaign")
            r_row = conn.execute(
                """
                SELECT id, campaign_id, round_ordinal, status, void_reason, seed_block,
                       leader_submission_id, winner_submission_id, leader_quality, overtaken,
                       eligible_labels, skipped_labels, started_at, heartbeat_at, settled_at
                FROM rounds
                WHERE campaign_id = %s
                ORDER BY round_ordinal DESC
                LIMIT 1
                """,
                (campaign_id,),
            ).fetchone()
            if r_row is None:
                raise HTTPException(404, "no rounds yet for this campaign")
            payload = _round_detail_payload(conn, r_row, camp=camp)
        # /latest can point to a newly created round at any time, so always use the live TTL.
        ttl_s = s.api_cache_ttl_live_s
        return CacheResult(payload=payload, ttl_s=ttl_s, cache_control=_public_cc(ttl_s))

    return _cached(("round_latest", campaign_id), _load)


@app.get("/v1/campaigns/{campaign_id}/rounds/{round_ordinal}")
def campaign_round_by_ordinal(campaign_id: str, round_ordinal: int) -> Response:
    """Full scorecard for one campaign round addressed directly by its 1-based ordinal."""
    import config

    if round_ordinal < 1:
        raise HTTPException(404, "no such round")

    def _load() -> CacheResult:
        s = config.settings()
        with connect() as conn:
            camp = store.get_campaign(conn, campaign_id)
            if camp is None:
                raise HTTPException(404, "no such campaign")
            r_row = conn.execute(
                """
                SELECT id, campaign_id, round_ordinal, status, void_reason, seed_block,
                       leader_submission_id, winner_submission_id, leader_quality, overtaken,
                       eligible_labels, skipped_labels, started_at, heartbeat_at, settled_at
                FROM rounds
                WHERE campaign_id = %s AND round_ordinal = %s
                """,
                (campaign_id, round_ordinal),
            ).fetchone()
            if r_row is None:
                raise HTTPException(404, "no such round")
            payload = _round_detail_payload(conn, r_row, camp=camp)
        ttl_s = s.api_cache_ttl_settled_s if payload["status"] in _SETTLED_ROUND_STATES else s.api_cache_ttl_live_s
        return CacheResult(payload=payload, ttl_s=ttl_s, cache_control=_public_cc(ttl_s))

    return _cached(("round_ordinal", campaign_id, round_ordinal), _load)


@app.get("/v1/rounds/{round_id}")
def round_detail(round_id: int) -> Response:
    """Full scorecard for one round (entries sorted by final score)."""
    import config

    def _load() -> CacheResult:
        s = config.settings()
        with connect() as conn:
            r_row = conn.execute(
                """
                SELECT id, campaign_id, round_ordinal, status, void_reason, seed_block,
                       leader_submission_id, winner_submission_id, leader_quality, overtaken,
                       eligible_labels, skipped_labels, started_at, heartbeat_at, settled_at
                FROM rounds
                WHERE id = %s
                """,
                (round_id,),
            ).fetchone()
            if r_row is None:
                raise HTTPException(404, "no such round")
            payload = _round_detail_payload(conn, r_row)
        ttl_s = s.api_cache_ttl_settled_s if payload["status"] in _SETTLED_ROUND_STATES else s.api_cache_ttl_live_s
        return CacheResult(payload=payload, ttl_s=ttl_s, cache_control=_public_cc(ttl_s))

    return _cached(("round_id", round_id), _load)


@app.get("/v1/rounds/{round_id}/entries/{entry_id}/report")
def round_entry_report(round_id: int, entry_id: int) -> Response:
    """Detailed score, quality breakdown (AUROC + F-beta), per-label metrics, timings, cost, and hardware."""
    import config

    def _load() -> CacheResult:
        s = config.settings()
        with connect() as conn:
            row = conn.execute(
                """
                SELECT re.id AS entry_id, re.round_id, re.submission_id, s.sha256, s.hotkey,
                       re.role, re.status, re.reason_code, re.gpu_requested, re.gpu_observed,
                       re.cpus_requested, re.memory_mib_requested, re.pricing_version,
                       re.host_load_s, re.host_eval_s, re.sandbox_wall_s, re.cost_usd,
                       re.quality_score, re.speed_score, re.cost_score, re.final_score,
                       re.per_label_metrics, re.failed_items, re.completed_at,
                       r.campaign_id, r.round_ordinal, r.status AS round_status,
                       r.eligible_labels, r.skipped_labels, r.settled_at
                FROM round_entries re
                JOIN rounds r ON r.id = re.round_id
                JOIN submissions s ON s.id = re.submission_id
                WHERE re.round_id = %s AND re.id = %s
                """,
                (round_id, entry_id),
            ).fetchone()
            if row is None:
                raise HTTPException(404, "no such round entry")
            camp = store.get_campaign(conn, row["campaign_id"])
        scoring_rule = (camp or {}).get("manifest", {}).get("scoring_rule")
        out = _entry_public(row, scoring_rule=scoring_rule)
        out.update({
            "campaign_id": row["campaign_id"],
            "round_ordinal": int(row["round_ordinal"]),
            "round_status": row["round_status"],
            "eligible_labels": list(row["eligible_labels"] or []),
            "skipped_labels": list(row["skipped_labels"] or []),
            "settled_at": row["settled_at"].isoformat() if row["settled_at"] else None,
        })
        ttl_s = s.api_cache_ttl_settled_s if out["round_status"] in _SETTLED_ROUND_STATES else s.api_cache_ttl_live_s
        return CacheResult(payload=out, ttl_s=ttl_s, cache_control=_public_cc(ttl_s))

    return _cached(("entry_report", round_id, entry_id), _load)


@app.get("/v1/campaigns/{campaign_id}/leader-history")
def campaign_leader_history(
    campaign_id: str,
    limit: int = 50,
    before_id: int | None = None,
    max_id: int | None = None,
) -> Response:
    """Crown timeline for a campaign (newest first), with cursor pagination & snapshot cutoff.

    ``before_id`` pages backward through older rows (``lh.id < before_id``).
    ``max_id`` caps results at a weight-set snapshot cutoff (``lh.id <= max_id``).
    """
    import config

    lim = max(1, min(limit, 200))

    def _load() -> CacheResult:
        s = config.settings()
        with connect() as conn:
            if store.get_campaign(conn, campaign_id) is None:
                raise HTTPException(404, "no such campaign")
            clauses = ["lh.campaign_id = %s"]
            params: list[Any] = [campaign_id]
            if max_id is not None:
                clauses.append("lh.id <= %s")
                params.append(max_id)
            if before_id is not None:
                clauses.append("lh.id < %s")
                params.append(before_id)
            params.append(lim + 1)
            rows = conn.execute(
                f"""
                SELECT lh.id, lh.round_id, rd.round_ordinal, lh.submission_id, s.sha256, lh.hotkey,
                       lh.event, lh.won_at_block, lh.is_seed_leader, lh.score, lh.quality, lh.created_at
                FROM leader_history lh
                LEFT JOIN submissions s ON s.id = lh.submission_id
                LEFT JOIN rounds rd ON rd.id = lh.round_id
                WHERE {' AND '.join(clauses)}
                ORDER BY lh.id DESC
                LIMIT %s
                """,
                tuple(params),
            ).fetchall()
        has_more = len(rows) > lim
        page = rows[:lim]
        next_before_id = int(page[-1]["id"]) if (has_more and page) else None
        payload = {
            "campaign_id": campaign_id,
            "has_more": has_more,
            "next_before_id": next_before_id,
            "history": [
                {
                    "id": int(r["id"]),
                    "round_id": r["round_id"],
                    "round_ordinal": int(r["round_ordinal"]) if r.get("round_ordinal") is not None else None,
                    "submission_id": r["submission_id"],
                    "sha256": r["sha256"],
                    "hotkey": r["hotkey"],
                    "event": r["event"],
                    "won_at_block": int(r["won_at_block"]),
                    "is_seed_leader": bool(r["is_seed_leader"]),
                    "score": r["score"],
                    "quality": r["quality"],
                    "created_at": r["created_at"].isoformat(),
                }
                for r in page
            ],
        }
        ttl_s = s.api_cache_ttl_short_s
        return CacheResult(payload=payload, ttl_s=ttl_s, cache_control=_public_cc(ttl_s))

    return _cached(("leader_history", campaign_id, lim, before_id, max_id), _load)


@app.get("/v1/campaigns/{campaign_id}/score-progress")
def campaign_score_progress(campaign_id: str, limit: int = 200) -> Response:
    """Chronological per-round leader and entry scores for frontend score-progress charts."""
    import config

    lim = max(1, min(limit, 500))

    def _load() -> CacheResult:
        s = config.settings()
        with connect() as conn:
            if store.get_campaign(conn, campaign_id) is None:
                raise HTTPException(404, "no such campaign")
            round_rows = conn.execute(
                """
                SELECT id, round_ordinal, status, overtaken, leader_submission_id,
                       winner_submission_id, leader_quality, settled_at
                FROM rounds
                WHERE campaign_id = %s
                ORDER BY round_ordinal DESC
                LIMIT %s
                """,
                (campaign_id, lim),
            ).fetchall()
            round_ids = [int(r["id"]) for r in round_rows]
            entries_by_round: dict[int, list[dict[str, Any]]] = {rid: [] for rid in round_ids}
            if round_ids:
                entry_rows = conn.execute(
                    """
                    SELECT re.id AS entry_id, re.round_id, re.submission_id, s.hotkey,
                           re.role, re.status, re.final_score, re.quality_score
                    FROM round_entries re
                    JOIN submissions s ON s.id = re.submission_id
                    WHERE re.round_id = ANY(%s)
                    ORDER BY re.final_score DESC NULLS LAST, re.role ASC, re.id ASC
                    """,
                    (round_ids,),
                ).fetchall()
                for e in entry_rows:
                    rid = int(e["round_id"])
                    if rid in entries_by_round:
                        entries_by_round[rid].append({
                            "entry_id": int(e["entry_id"]),
                            "submission_id": int(e["submission_id"]),
                            "hotkey": e["hotkey"],
                            "role": e["role"],
                            "status": e["status"],
                            "final_score": e["final_score"],
                            "quality_score": e["quality_score"],
                        })

        points: list[dict[str, Any]] = []
        has_running = False
        for r in reversed(round_rows):
            rid = int(r["id"])
            if r["status"] == "running":
                has_running = True
            ents = entries_by_round.get(rid, [])
            leader_score: float | None = None
            if r["status"] == "completed":
                winner_id = r["winner_submission_id"]
                if winner_id is not None:
                    win_entry = next((e for e in ents if e["submission_id"] == winner_id), None)
                    if win_entry is not None:
                        leader_score = win_entry["final_score"]
                if leader_score is None:
                    scored_vals = [e["final_score"] for e in ents if e["final_score"] is not None]
                    if scored_vals:
                        leader_score = max(scored_vals)
            points.append({
                "round_id": rid,
                "round_ordinal": int(r["round_ordinal"]),
                "status": r["status"],
                "overtaken": bool(r["overtaken"]),
                "leader_submission_id": r["leader_submission_id"],
                "winner_submission_id": r["winner_submission_id"],
                "leader_score": leader_score,
                "leader_quality": r["leader_quality"],
                "settled_at": r["settled_at"].isoformat() if r["settled_at"] else None,
                "entries": ents,
            })
        ttl_s = s.api_cache_ttl_live_s if has_running else s.api_cache_ttl_short_s
        return CacheResult(
            payload={"campaign_id": campaign_id, "points": points},
            ttl_s=ttl_s,
            cache_control=_public_cc(ttl_s),
        )

    return _cached(("score_progress", campaign_id, lim), _load)


# ── audit evidence (R7.5) ───────────────────────────────────────────────────

def _sanitize_evidence_predictions(
    raw_preds: Any,
    *,
    valid_opaque_ids: set[str],
    labels: tuple[str, ...],
    decimals: int,
) -> dict[str, dict[str, float] | None]:
    """Allowlist-filter stored predictions strictly to known opaque_item_ids and manifest labels."""
    if not isinstance(raw_preds, dict):
        return {}
    out: dict[str, dict[str, float] | None] = {}
    for oid, pred in raw_preds.items():
        if not isinstance(oid, str) or oid not in valid_opaque_ids:
            continue
        if pred is None or not isinstance(pred, dict):
            out[oid] = None
            continue
        cleaned: dict[str, float] = {}
        ok = True
        for lbl in labels:
            v = pred.get(lbl)
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                ok = False
                break
            fv = float(v)
            if not math.isfinite(fv) or not 0.0 <= fv <= 1.0:
                ok = False
                break
            cleaned[lbl] = round(fv, decimals)
        out[oid] = cleaned if ok else None
    return out


def _round_evidence_payload(
    conn,
    r_row: dict[str, Any],
    *,
    camp: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the sanitized, settled-only audit evidence bundle for one round."""
    if r_row["status"] != "completed":
        raise HTTPException(
            409,
            f"round evidence is only published for completed rounds (status={r_row['status']})",
            headers={"Cache-Control": "no-store"},
        )
    if camp is None:
        camp = store.get_campaign(conn, r_row["campaign_id"])
    if camp is None:
        raise HTTPException(404, "no such campaign")

    round_id = int(r_row["id"])
    manifest = camp["manifest"] or {}
    labels = tuple(str(lbl) for lbl in (manifest.get("labels") or ()))
    scoring_rule = manifest.get("scoring_rule") or {}
    decimals = int((manifest.get("harness") or {}).get("prediction_decimals", 3))
    overtake_epsilon = float(scoring_rule.get("overtake_epsilon", 0.01))
    raw_min_pauroc_gain = scoring_rule.get("min_overtake_pauroc_gain")
    min_overtake_pauroc_gain = float(raw_min_pauroc_gain) if raw_min_pauroc_gain is not None else 0.0

    # Query the settled-only SQL view (radiant_api has no grant on raw round_data_items).
    item_rows = conn.execute(
        """
        SELECT item_index, opaque_item_id, labels_json
        FROM round_evidence_items
        WHERE round_id = %s
        ORDER BY item_index ASC
        """,
        (round_id,),
    ).fetchall()

    entry_rows = conn.execute(
        """
        SELECT re.id AS entry_id, re.round_id, re.submission_id, s.sha256, s.hotkey,
               s.commit_block, re.role, re.status, re.reason_code, re.gpu_requested,
               re.gpu_observed, re.cpus_requested, re.memory_mib_requested, re.pricing_version,
               re.host_load_s, re.host_eval_s, re.sandbox_wall_s,
               re.cost_usd, re.quality_score, re.speed_score, re.cost_score,
               re.final_score, re.per_label_metrics, re.failed_items,
               re.predictions_json, re.completed_at
        FROM round_entries re
        JOIN submissions s ON s.id = re.submission_id
        WHERE re.round_id = %s
        ORDER BY re.final_score DESC NULLS LAST, re.role ASC, re.id ASC
        """,
        (round_id,),
    ).fetchall()

    items: list[dict[str, Any]] = []
    valid_opaque_ids: set[str] = set()
    for it in item_rows:
        oid = str(it["opaque_item_id"])
        valid_opaque_ids.add(oid)
        raw_labels = it["labels_json"] or {}
        items.append({
            "opaque_item_id": oid,
            "labels": {lbl: (1 if raw_labels.get(lbl) else 0) for lbl in labels},
        })

    entries_out: list[dict[str, Any]] = []
    for e in entry_rows:
        pub = _entry_public(e, scoring_rule=scoring_rule)
        pub["commit_block"] = int(e["commit_block"])
        if e["status"] == "scored":
            pub["predictions"] = _sanitize_evidence_predictions(
                e["predictions_json"],
                valid_opaque_ids=valid_opaque_ids,
                labels=labels,
                decimals=decimals,
            )
        else:
            pub["predictions"] = {}
        entries_out.append(pub)

    out: dict[str, Any] = {
        "evidence_version": 1,
        "round_id": round_id,
        "campaign_id": r_row["campaign_id"],
        "round_ordinal": int(r_row["round_ordinal"]),
        "status": r_row["status"],
        "seed_block": int(r_row["seed_block"]),
        "manifest_hash": camp["manifest_hash"],
        "labels": list(labels),
        "prediction_decimals": decimals,
        "overtake_epsilon": overtake_epsilon,
        "scoring_rule": scoring_rule,
        "leader_submission_id": r_row["leader_submission_id"],
        "winner_submission_id": r_row["winner_submission_id"],
        "leader_quality": r_row["leader_quality"],
        "overtaken": bool(r_row["overtaken"]),
        "eligible_labels": list(r_row["eligible_labels"] or []),
        "skipped_labels": list(r_row["skipped_labels"] or []),
        "started_at": r_row["started_at"].isoformat() if r_row["started_at"] else None,
        "settled_at": r_row["settled_at"].isoformat() if r_row["settled_at"] else None,
        "items": items,
        "entries": entries_out,
    }
    if min_overtake_pauroc_gain > 0.0:
        out["min_overtake_pauroc_gain"] = min_overtake_pauroc_gain
    return out


@app.get("/v1/campaigns/{campaign_id}/rounds/{round_ordinal}/evidence")
def campaign_round_evidence(campaign_id: str, round_ordinal: int) -> Response:
    """1-hop campaign-scoped per-item audit evidence for a settled (completed) round.

    Mirrors ``GET /v1/rounds/{round_id}/evidence`` while addressing the round by
    ``(campaign_id, round_ordinal)`` so both the dashboard audit explorer and
    auditor validators fetch settled round evidence from the same 1-hop route.
    """
    import config

    if round_ordinal < 1:
        raise HTTPException(404, "no such round")

    def _load() -> CacheResult:
        s = config.settings()
        with connect() as conn:
            camp = store.get_campaign(conn, campaign_id)
            if camp is None:
                raise HTTPException(404, "no such campaign")
            r_row = conn.execute(
                """
                SELECT id, campaign_id, round_ordinal, status, void_reason, seed_block,
                       leader_submission_id, winner_submission_id, leader_quality, overtaken,
                       eligible_labels, skipped_labels, started_at, settled_at
                FROM rounds
                WHERE campaign_id = %s AND round_ordinal = %s
                """,
                (campaign_id, round_ordinal),
            ).fetchone()
            if r_row is None:
                raise HTTPException(404, "no such round")
            payload = _round_evidence_payload(conn, r_row, camp=camp)
        return CacheResult(
            payload=payload,
            ttl_s=s.api_cache_ttl_settled_s,
            cache_control="public, max-age=30",
        )

    return _cached(("campaign_round_evidence", campaign_id, round_ordinal), _load)


@app.get("/v1/rounds/{round_id}/evidence")
def round_evidence(round_id: int) -> Response:
    """Per-item audit evidence for a settled (completed) round.

    Publishes ONLY opaque_item_id, true binary labels, 3-decimal rounded
    predictions, and the scoring rule / quality breakdown so external auditors
    can reproduce every score and crown decision bit-for-bit. Never exposes
    pixels, image/pixel hashes, DataHive filenames, volume tokens, clinical
    findings, or any data from running/void rounds.
    """
    import config

    def _load() -> CacheResult:
        s = config.settings()
        with connect() as conn:
            r_row = conn.execute(
                """
                SELECT id, campaign_id, round_ordinal, status, void_reason, seed_block,
                       leader_submission_id, winner_submission_id, leader_quality, overtaken,
                       eligible_labels, skipped_labels, started_at, settled_at
                FROM rounds
                WHERE id = %s
                """,
                (round_id,),
            ).fetchone()
            if r_row is None:
                raise HTTPException(404, "no such round")
            payload = _round_evidence_payload(conn, r_row)
        # Settled round evidence is immutable: cache in-process for api_cache_ttl_settled_s
        # while preserving the R7.5 public HTTP Cache-Control policy (max-age=30).
        return CacheResult(
            payload=payload,
            ttl_s=s.api_cache_ttl_settled_s,
            cache_control="public, max-age=30",
        )

    return _cached(("round_evidence", round_id), _load)
