"""Local DataHive API v1 stand-in backed by the Demo API (or local fixtures).

Implements the full OpenAPI v1 contract (docs/datahive-api-v1.openapi.yaml) so
R5, R6, and R7 run end-to-end against real chest X-rays before DataHive's
staging API is ready:

  GET  /api/files
  GET  /api/files/{filename}/url
  GET  /api/_blob/{token}          (presigned link target; no x-api-key required)
  GET  /api/metadata/{filename}
  GET  /api/dates
  GET  /api/usage?from=...&to=...
  POST /api/feedback
  POST /api/reset
  POST /api/_test/plant_event      (stand-in test hook for breach-audit testing)
"""

from __future__ import annotations

import contextlib
import hashlib
import secrets
import socket
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Iterator

import uvicorn
from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel

from .datahive_client import DataHiveClient

AGREED_CONDITIONS = frozenset({"normal", "pneumonia", "tuberculosis", "silicosis", "fibrosis"})
_MAX_USAGE_SPAN_S = 31 * 86400
_MAX_USAGE_EVENTS = 10_000
_MAX_FEEDBACK_ITEMS = 1_000
_MAX_FEEDBACK_REASON_LEN = 500
_MAX_FEEDBACK_BODY_BYTES = 1024 * 1024


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_iso(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(timezone.utc)


def _parse_iso_with_offset(ts: str) -> datetime:
    dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError("UTC offset is required")
    return dt.astimezone(timezone.utc)


@dataclass
class StandInRecord:
    filename: str
    png_bytes: bytes
    findings: list[dict[str, Any]]
    date: str = "2026-11-27"
    country: str = "ZA"
    sex: str = "U"
    radiologist_conclusion: str = ""
    acquisition_date: str | None = None
    sha256: str = field(init=False)

    def __post_init__(self) -> None:
        self.sha256 = hashlib.sha256(self.png_bytes).hexdigest()

    def file_entry(self) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "filename": self.filename,
            "date": self.date,
            "country": self.country,
            "sex": self.sex,
            "size_bytes": len(self.png_bytes),
            "sha256": self.sha256,
            "findings": self.findings,
        }
        if self.acquisition_date is not None:
            entry["acquisition_date"] = self.acquisition_date
        return entry


class StandInStore:
    """In-memory state backing the DataHive v1 stand-in server."""

    def __init__(
        self,
        records: list[StandInRecord],
        *,
        api_key: str = "standin-secret",
        daily_limit: int = 2000,
        retry_window_s: int = 3600,
        link_ttl_s: int = 900,
        allowed_conditions: frozenset[str] | None = None,
    ) -> None:
        self.records: dict[str, StandInRecord] = {r.filename: r for r in sorted(records, key=lambda x: x.filename)}
        self.api_key = api_key
        self.daily_limit = daily_limit
        self.retry_window_s = retry_window_s
        self.link_ttl_s = link_ttl_s
        self.allowed_conditions = allowed_conditions
        self._lock = threading.Lock()
        self.served_at: dict[str, datetime] = {}
        self.tokens: dict[str, tuple[str, datetime]] = {}
        self.events: list[dict[str, Any]] = []
        self.feedback: list[dict[str, Any]] = []

    @classmethod
    def from_demo_api(
        cls,
        demo_base_url: str,
        demo_api_key: str,
        *,
        standin_api_key: str = "standin-secret",
        workers: int = 8,
        limit: int | None = None,
    ) -> "StandInStore":
        """Load the live Demo API's chest X-rays + metadata into a v1 stand-in store."""
        base_client = DataHiveClient(demo_base_url, demo_api_key, mode="demo", timeout_s=120.0)
        raw_list = base_client._request("GET", "/files").json()
        raw_files = raw_list if isinstance(raw_list, list) else raw_list.get("files", [])
        names = sorted(f if isinstance(f, str) else f["filename"] for f in raw_files)
        if limit is not None:
            names = names[:limit]

        def _load_one(name: str) -> StandInRecord:
            c = base_client.clone()
            dl = c.download_image(name)
            meta = c.get_metadata(name)
            return StandInRecord(
                filename=name,
                png_bytes=dl.data,
                findings=meta.get("findings", []),
                date=meta.get("date", _utc_now().strftime("%Y-%m-%d")),
                country=meta.get("country", "ZA"),
                sex=meta.get("sex", "U"),
                radiologist_conclusion=meta.get("radiologist_conclusion", ""),
            )

        with ThreadPoolExecutor(max_workers=min(workers, max(1, len(names)))) as pool:
            records = list(pool.map(_load_one, names))
        return cls(records, api_key=standin_api_key)

    def record_event(
        self,
        event_type: str,
        ip: str,
        filename: str | None = None,
        at: datetime | None = None,
        *,
        status: int | None = None,
    ) -> dict[str, Any]:
        ev: dict[str, Any] = {"at": _iso(at or _utc_now()), "type": event_type, "filename": filename, "ip": ip}
        if status is not None:
            ev["status"] = status
        with self._lock:
            self.events.append(ev)
        return ev

    def reset(self) -> None:
        with self._lock:
            self.served_at.clear()
            self.tokens.clear()
            self.feedback.clear()


class _FeedbackItem(BaseModel):
    filename: str
    status: str
    reason: str | None = None


class _FeedbackBody(BaseModel):
    files: list[_FeedbackItem]


class _PlantEventBody(BaseModel):
    type: str
    filename: str | None = None
    ip: str
    at: str | None = None
    status: int | None = None


def _resolve_request_id(raw: str | None) -> str:
    if raw:
        candidate = raw.strip()
        try:
            uuid.UUID(candidate)
            return candidate
        except ValueError:
            pass
    return str(uuid.uuid4())


def _reject_unknown_params(req: Request, allowed: frozenset[str]) -> None:
    unknown = [k for k in req.query_params.keys() if k not in allowed]
    if unknown:
        raise HTTPException(400, detail="Unknown query parameter.")


def build_standin_app(store: StandInStore) -> FastAPI:
    app = FastAPI(title="DataHive v1 Stand-In", version="1.0.0-draft.3")

    def _client_ip(req: Request) -> str:
        return req.client.host if req.client else "127.0.0.1"

    @app.middleware("http")
    async def _attach_headers(req: Request, call_next):
        rid = _resolve_request_id(req.headers.get("X-Request-Id"))
        req.state.request_id = rid
        if req.method == "POST" and req.url.path == "/api/feedback":
            raw_body = await req.body()
            if len(raw_body) > _MAX_FEEDBACK_BODY_BYTES:
                ip = _client_ip(req)
                if req.headers.get("x-api-key") != store.api_key:
                    store.record_event("auth_failed", ip, None, status=401)
                    return JSONResponse(
                        status_code=401,
                        content={"error": "Missing or invalid API key."},
                        headers={"X-Request-Id": rid, "Cache-Control": "no-store"},
                    )
                store.record_event("feedback_sent", ip, None, status=400)
                return JSONResponse(
                    status_code=400,
                    content={"error": "Request body too large."},
                    headers={"X-Request-Id": rid, "Cache-Control": "no-store"},
                )
        resp = await call_next(req)
        resp.headers["X-Request-Id"] = rid
        resp.headers.setdefault("Cache-Control", "no-store")
        return resp

    @app.exception_handler(HTTPException)
    async def _http_error_handler(req: Request, exc: HTTPException):
        rid = getattr(req.state, "request_id", None) or _resolve_request_id(req.headers.get("X-Request-Id"))
        headers = dict(exc.headers or {})
        headers["X-Request-Id"] = rid
        headers.setdefault("Cache-Control", "no-store")
        return JSONResponse(status_code=exc.status_code, content={"error": str(exc.detail)}, headers=headers)

    @app.exception_handler(RequestValidationError)
    async def _validation_error_handler(req: Request, exc: RequestValidationError):
        rid = getattr(req.state, "request_id", None) or _resolve_request_id(req.headers.get("X-Request-Id"))
        headers = {"X-Request-Id": rid, "Cache-Control": "no-store"}
        ip = _client_ip(req)
        if req.url.path.startswith("/api/") and not req.url.path.startswith("/api/_blob/"):
            if req.headers.get("x-api-key") != store.api_key:
                store.record_event("auth_failed", ip, None, status=401)
                return JSONResponse(status_code=401, content={"error": "Missing or invalid API key."}, headers=headers)
        errors = exc.errors()
        detail = "Invalid request body."
        if errors:
            loc = errors[0].get("loc") or ()
            if len(loc) >= 2 and loc[0] == "query":
                detail = f"Invalid query parameter: {loc[1]}."
            elif len(loc) >= 3 and loc[0] == "body" and loc[1] == "files" and isinstance(loc[2], int):
                field_name = f" {loc[3]}" if len(loc) >= 4 else ""
                detail = f"files[{loc[2]}]: invalid or missing{field_name}."
        return JSONResponse(status_code=400, content={"error": detail}, headers=headers)

    def _auth(req: Request, x_api_key: str | None) -> str:
        ip = _client_ip(req)
        if not x_api_key or x_api_key != store.api_key:
            store.record_event("auth_failed", ip, None, status=401)
            raise HTTPException(401, detail="Missing or invalid API key.")
        return ip

    @app.get("/api/files")
    def list_files(
        req: Request,
        date: str | None = None,
        condition: str | None = None,
        country: str | None = None,
        page: int = Query(1, ge=1),
        page_size: int = Query(500, ge=1, le=1000),
        x_api_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        ip = _auth(req, x_api_key)
        _reject_unknown_params(req, frozenset({"date", "condition", "country", "page", "page_size"}))
        if condition is not None:
            cl = condition.strip().lower()
            if store.allowed_conditions is not None and cl not in store.allowed_conditions:
                store.record_event("listed", ip, None, status=400)
                raise HTTPException(400, detail="Unknown condition.")
        store.record_event("listed", ip, None, status=200)
        with store._lock:
            candidates = [r for name, r in store.records.items() if name not in store.served_at]
        if date:
            candidates = [r for r in candidates if r.date == date]
        if country:
            candidates = [r for r in candidates if r.country == country]
        if condition:
            cl = condition.strip().lower()
            candidates = [
                r for r in candidates
                if any(str(f.get("condition", "")).strip().lower() == cl for f in r.findings)
            ]
        candidates.sort(key=lambda r: r.filename)
        total = len(candidates)
        start = (page - 1) * page_size
        page_items = [r.file_entry() for r in candidates[start:start + page_size]]
        return {"page": page, "page_size": page_size, "total": total, "files": page_items}

    @app.get("/api/files/{filename}/url")
    def get_file_url(
        filename: str,
        req: Request,
        x_api_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        ip = _auth(req, x_api_key)
        _reject_unknown_params(req, frozenset())
        now = _utc_now()
        err: tuple[int, str, dict[str, str] | None] | None = None
        token = ""
        expires = now
        sha256 = ""
        with store._lock:
            rec = store.records.get(filename)
            if rec is None:
                err = (404, "File not found.", None)
            else:
                first_served = store.served_at.get(filename)
                if first_served is not None:
                    if (now - first_served).total_seconds() > store.retry_window_s:
                        err = (409, "Download window has expired.", None)
                else:
                    if len(store.served_at) >= store.daily_limit:
                        next_midnight = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
                        retry_after = max(1, int((next_midnight - now).total_seconds()))
                        err = (429, "Daily download limit reached.", {"Retry-After": str(retry_after)})
                    else:
                        store.served_at[filename] = now
                if err is None:
                    token = secrets.token_hex(16)
                    expires = now + timedelta(seconds=store.link_ttl_s)
                    store.tokens[token] = (filename, expires)
                    sha256 = rec.sha256
        if err is not None:
            status_code, detail, headers = err
            store.record_event("url_issued", ip, filename, at=now, status=status_code)
            raise HTTPException(status_code, detail=detail, headers=headers)
        store.record_event("url_issued", ip, filename, at=now, status=200)
        base = str(req.base_url).rstrip("/")
        return {
            "filename": filename,
            "url": f"{base}/api/_blob/{token}",
            "expires_at": _iso(expires),
            "sha256": sha256,
        }

    @app.get("/api/_blob/{token}")
    def download_blob(token: str, req: Request) -> Response:
        ip = _client_ip(req)
        now = _utc_now()
        with store._lock:
            entry = store.tokens.get(token)
            if entry is None:
                raise HTTPException(404, detail="unknown download token")
            filename, expires = entry
            if now > expires:
                raise HTTPException(403, detail="download link expired")
            rec = store.records[filename]
        store.record_event("downloaded", ip, filename, at=now)
        return Response(content=rec.png_bytes, media_type="image/png")

    @app.get("/api/metadata/{filename}")
    def get_metadata(
        filename: str,
        req: Request,
        x_api_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        ip = _auth(req, x_api_key)
        _reject_unknown_params(req, frozenset())
        rec = store.records.get(filename)
        if rec is None:
            store.record_event("metadata_read", ip, filename, status=404)
            raise HTTPException(404, detail="File not found.")
        store.record_event("metadata_read", ip, filename, status=200)
        return {
            "image_file": rec.filename,
            "findings": rec.findings,
            "radiologist_conclusion": rec.radiologist_conclusion,
        }

    @app.get("/api/dates")
    def list_dates(req: Request, x_api_key: str | None = Header(default=None)) -> list[dict[str, Any]]:
        ip = _auth(req, x_api_key)
        _reject_unknown_params(req, frozenset())
        store.record_event("dates_listed", ip, None, status=200)
        counts: dict[str, int] = {}
        with store._lock:
            for name, r in store.records.items():
                if name not in store.served_at:
                    counts[r.date] = counts.get(r.date, 0) + 1
        return [{"date": d, "available": counts[d]} for d in sorted(counts)]

    @app.get("/api/usage")
    def get_usage(
        req: Request,
        from_ts: str | None = Query(default=None, alias="from"),
        to_ts: str | None = Query(default=None, alias="to"),
        x_api_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        ip = _auth(req, x_api_key)
        _reject_unknown_params(req, frozenset({"from", "to"}))
        if (from_ts is None) != (to_ts is None):
            store.record_event("usage_read", ip, None, status=400)
            raise HTTPException(400, detail="from and to must be given together.")
        now = _utc_now()
        resets = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        with store._lock:
            used = len(store.served_at)
            all_events = list(store.events)
        out: dict[str, Any] = {
            "daily_limit": store.daily_limit,
            "used_today": used,
            "remaining_today": max(0, store.daily_limit - used),
            "resets_at": _iso(resets),
        }
        if from_ts is not None and to_ts is not None:
            try:
                dt_from, dt_to = _parse_iso_with_offset(from_ts), _parse_iso_with_offset(to_ts)
            except ValueError:
                store.record_event("usage_read", ip, None, status=400)
                raise HTTPException(400, detail="Invalid query parameter: from/to.") from None
            if dt_from >= dt_to or (dt_to - dt_from).total_seconds() > _MAX_USAGE_SPAN_S:
                store.record_event("usage_read", ip, None, status=400)
                raise HTTPException(400, detail="Invalid query parameter: from/to.")
            matched = [e for e in all_events if dt_from <= _parse_iso(e["at"]) < dt_to]
            if len(matched) > _MAX_USAGE_EVENTS:
                store.record_event("usage_read", ip, None, status=400)
                raise HTTPException(400, detail="Too many events in interval; ask for a smaller interval.")
            out["events"] = matched
        store.record_event("usage_read", ip, None, status=200)
        return out

    @app.post("/api/feedback")
    def post_feedback(
        body: _FeedbackBody,
        req: Request,
        x_api_key: str | None = Header(default=None),
    ) -> dict[str, int]:
        ip = _auth(req, x_api_key)
        _reject_unknown_params(req, frozenset())
        if not body.files or len(body.files) > _MAX_FEEDBACK_ITEMS:
            store.record_event("feedback_sent", ip, None, status=400)
            raise HTTPException(400, detail="Invalid request body.")
        err_detail: str | None = None
        validated: list[dict[str, Any]] = []
        with store._lock:
            seen: set[str] = set()
            for idx, item in enumerate(body.files):
                if item.status not in ("used", "unused", "invalid"):
                    err_detail = f"files[{idx}]: invalid status: {item.status}"
                    break
                if item.filename in seen:
                    err_detail = f"files[{idx}]: duplicate filename."
                    break
                seen.add(item.filename)
                if item.filename not in store.served_at:
                    err_detail = f"files[{idx}]: filename not served to this client: {item.filename}"
                    break
                if item.status == "invalid":
                    raw_reason = item.reason or ""
                    if not raw_reason.strip():
                        err_detail = f"files[{idx}]: reason is required when status is invalid."
                        break
                    if len(raw_reason) > _MAX_FEEDBACK_REASON_LEN:
                        err_detail = f"files[{idx}]: reason exceeds {_MAX_FEEDBACK_REASON_LEN} characters."
                        break
                validated.append(item.model_dump())
            if err_detail is None:
                store.feedback.extend(validated)
        if err_detail is not None:
            store.record_event("feedback_sent", ip, None, status=400)
            raise HTTPException(400, detail=err_detail)
        store.record_event("feedback_sent", ip, None, status=200)
        return {"accepted": len(validated)}

    @app.post("/api/reset")
    def reset_served(req: Request, x_api_key: str | None = Header(default=None)) -> dict[str, bool]:
        ip = _auth(req, x_api_key)
        _reject_unknown_params(req, frozenset())
        store.reset()
        store.record_event("reset", ip, None, status=200)
        return {"reset": True}

    @app.post("/api/_test/plant_event")
    def plant_event(
        body: _PlantEventBody,
        req: Request,
        x_api_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _auth(req, x_api_key)
        at_dt = _parse_iso(body.at) if body.at else _utc_now()
        return store.record_event(body.type, body.ip, body.filename, at=at_dt, status=body.status)

    return app


@contextlib.contextmanager
def running_standin(store: StandInStore) -> Iterator[str]:
    """Run the stand-in FastAPI server on an ephemeral localhost port and yield its ``/api`` base URL."""
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    app = build_standin_app(store)
    cfg = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(cfg)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10.0
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.05)
    if not server.started:
        raise RuntimeError("DataHive stand-in server failed to start")
    try:
        yield f"http://127.0.0.1:{port}/api"
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)
