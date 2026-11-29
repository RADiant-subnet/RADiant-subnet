"""Public API behind Caddy.

R3 adds:
    POST /v1/uploads/solution      hotkey-signed request -> presigned PUT
    GET  /v1/submissions/{sha256}  state, events and any intake rejections
    GET  /v1/submissions/{sha256}/logs   build and qualification logs (R4)

R1 routes:
    GET /health                    database reachable, migrations applied
    GET /v1/info                   network, netuid and supported SDK versions
    GET /v1/campaigns              every non-draft campaign (drafts with ?include_drafts=1)
    GET /v1/campaigns/{id}         manifest, hash, fee history, reveal policy

The API container holds only Postgres and bucket credentials: no Modal,
Hugging Face, DataHive or wallet keys. Live data is served with no-store.
"""

from __future__ import annotations

from typing import Any

import re

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field

from campaign import store
from db.connection import connect

app = FastAPI(title="RADiant API", version="0.1.0", docs_url=None, redoc_url=None)


def _public(row: dict[str, Any]) -> dict[str, Any]:
    history = row["submission_fee_history"]
    return {
        "campaign_id": row["id"],
        "title": row["title"],
        "status": row["status"],
        "manifest_hash": row["manifest_hash"],
        "manifest": row["manifest"],
        "labels": row["manifest"]["labels"],
        "allowed_gpus": row["manifest"]["hardware"]["allowed_gpus"],
        "submission_fee": {k: history[-1][k] for k in ("amount_tao", "recipient")},
        "submission_fee_history": history,
        "visibility": row["visibility"],
        "created_at": row["created_at"].isoformat(),
        "updated_at": row["updated_at"].isoformat(),
    }


@app.get("/health")
def health(response: Response) -> dict[str, Any]:
    response.headers["Cache-Control"] = "no-store"
    try:
        with connect() as conn:
            n = conn.execute("SELECT count(*) AS n FROM schema_migrations").fetchone()["n"]
    except Exception as exc:
        raise HTTPException(503, f"database unavailable: {type(exc).__name__}") from None
    return {"ok": True, "migrations": n}


@app.get("/v1/info")
def info(response: Response) -> dict[str, Any]:
    """Which chain this validator runs on, so the SDK can refuse to pay on the wrong one (R3)."""
    import config
    from radiant_sdk import SDK_VERSION

    response.headers["Cache-Control"] = "no-store"
    s = config.settings()
    return {"network": s.network, "netuid": s.netuid, "sdk_versions": [SDK_VERSION], "fee_currency":
            "testTAO" if s.network == "test" else "TAO"}


@app.get("/v1/campaigns")
def campaigns(response: Response, include_drafts: bool = False) -> list[dict[str, Any]]:
    response.headers["Cache-Control"] = "no-store"
    with connect() as conn:
        rows = store.list_campaigns(conn)
    return [_public(r) for r in rows if include_drafts or r["status"] != "draft"]


@app.get("/v1/campaigns/{campaign_id}")
def campaign(campaign_id: str, response: Response) -> dict[str, Any]:
    response.headers["Cache-Control"] = "no-store"
    with connect() as conn:
        row = store.get_campaign(conn, campaign_id)
    if row is None:
        raise HTTPException(404, "no such campaign")
    return _public(row)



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
        if row["status"] != "open":
            raise HTTPException(400, "campaign is not open")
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


@app.get("/v1/submissions/{sha256}")
def submission(sha256: str, response: Response) -> dict[str, Any]:
    response.headers["Cache-Control"] = "no-store"
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", sha256):
        raise HTTPException(400, "expected sha256:<64 hex>")
    with connect() as conn:
        subs = store.find_submissions(conn, sha256)
        out = [{"submission_id": r["id"], "campaign_id": r["campaign_id"], "hotkey": r["hotkey"],
                "state": r["state"], "commit_block": r["commit_block"],
                "reason_code": r.get("reason_code"), "reason_detail": r.get("reason_detail"),
                "pin_repo": r.get("pin_repo"),
                "payment": None if r["payment_block"] is None else f"{r['payment_block']}-{r['payment_tx']}",
                "events": [{"state": e["state"], "at": e["at"].isoformat()} for e in store.submission_events(conn, r["id"])]}
               for r in subs]
        rejected = [{"hotkey": r["hotkey"], "commit_block": r["commit_block"], "campaign_id": r["campaign_id"],
                     "reason": r["reason"], "last_seen": r["last_seen"].isoformat()}
                    for r in store.rejections_for(conn, sha256)]
    if not out and not rejected:
        raise HTTPException(404, "not seen on chain yet")
    return {"sha256": sha256, "submissions": out, "rejections": rejected}


@app.get("/v1/submissions/{sha256}/logs")
def submission_logs(sha256: str, response: Response) -> dict[str, Any]:
    """The build and qualification logs, the only logs ever shown to miners.

    Neither sandbox has evaluation data mounted, so nothing here can carry it.
    Round sandbox output is never stored where this route can read it.
    """
    response.headers["Cache-Control"] = "no-store"
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", sha256):
        raise HTTPException(400, "expected sha256:<64 hex>")
    with connect() as conn:
        rows = conn.execute("""SELECT s.id, l.kind, l.body FROM submissions s
                               JOIN submission_logs l ON l.submission_id = s.id
                               WHERE s.sha256 = %s AND l.kind IN ('build', 'qualification')
                               ORDER BY s.id, l.kind""", (sha256,)).fetchall()
    if not rows:
        raise HTTPException(404, "no logs for that submission")
    return {"sha256": sha256, "logs": [{"submission_id": r["id"], "kind": r["kind"], "body": r["body"]} for r in rows]}


# ── emissions, leader, and reveal (R7) ──────────────────────────────────────

@app.get("/v1/weights")
def weights(response: Response) -> dict[str, Any]:
    """Latest weight vector computed by the owner validator (copied by auditors)."""
    from weights.build import latest_weight_set

    response.headers["Cache-Control"] = "no-store"
    with connect() as conn:
        latest = latest_weight_set(conn)
    if latest is None:
        raise HTTPException(404, "no weight set computed yet")
    return latest


@app.get("/v1/campaigns/{campaign_id}/leader")
def campaign_leader(campaign_id: str, response: Response) -> dict[str, Any]:
    """Current crown holder for a campaign, or leader=null when vacant."""
    from round.create import current_leader

    response.headers["Cache-Control"] = "no-store"
    with connect() as conn:
        camp = store.get_campaign(conn, campaign_id)
        if camp is None:
            raise HTTPException(404, "no such campaign")
        leader = current_leader(conn, campaign_id)
        if leader is None:
            return {"campaign_id": campaign_id, "leader": None}
        sub = conn.execute(
            """
            SELECT id, sha256, code_sha256, revealed_at, pin_repo, pin_revision, pin_public
            FROM submissions
            WHERE id = %s
            """,
            (leader["submission_id"],),
        ).fetchone()
    revealed = bool(sub and sub["revealed_at"] is not None)
    return {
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


@app.get("/v1/campaigns/{campaign_id}/submissions/{sha256}/solution")
def submission_solution(
    campaign_id: str,
    sha256: str,
    response: Response,
    raw: bool = False,
) -> Any:
    """Reveal status, presigned download, or raw verified stripped zip (when ?raw=1)."""
    import config
    from storage import s3
    from storage.visibility import RevealIntegrityError, reveal_eligibility, verify_stripped_zip

    response.headers["Cache-Control"] = "no-store"
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", sha256):
        raise HTTPException(400, "expected sha256:<64 hex>")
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

    s = config.settings()
    filename = f"{sha256.removeprefix('sha256:')[:16]}.code.zip"

    if raw:
        if not elig.already_revealed or not elig.public_object_key:
            raise HTTPException(403, "solution is not revealed yet")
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

    return {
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
