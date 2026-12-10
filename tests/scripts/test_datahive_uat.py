"""Unit tests for scripts/datahive_uat.py."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import secrets
import socket
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pytest
import uvicorn
from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse, Response
from PIL import Image
from pydantic import BaseModel

from scripts import datahive_uat


def _make_16bit_png(val: int = 1234) -> bytes:
    arr = np.full((16, 16), val, dtype=np.uint16)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


class _FeedbackItem(BaseModel):
    filename: str
    status: str
    reason: str | None = None


class _FeedbackBody(BaseModel):
    files: list[_FeedbackItem]


@contextlib.contextmanager
def _running_draft3_mock(*, api_key: str = "test-secret") -> Iterator[tuple[str, dict[str, Any]]]:
    """Minimal in-memory 1.0.0-draft.3 DataHive server for testing datahive_uat end-to-end."""
    png0 = _make_16bit_png(100)
    png1 = _make_16bit_png(200)
    records = {
        "1.2.840.1.png": {
            "filename": "1.2.840.1.png",
            "date": "2026-12-09",
            "acquisition_date": "2026-12-01",
            "country": "ZA",
            "sex": "F",
            "png": png0,
            "sha256": hashlib.sha256(png0).hexdigest(),
            "findings": [
                {
                    "condition": "tuberculosis",
                    "descriptors": ["cavitation"],
                    "laterality": "right",
                    "location": "upper zone",
                    "certainty": "probable",
                }
            ],
            "radiologist_conclusion": "Right upper zone cavitation.",
        },
        "1.2.840.2.png": {
            "filename": "1.2.840.2.png",
            "date": "2026-12-09",
            "acquisition_date": "2026-12-02",
            "country": "ZA",
            "sex": "M",
            "png": png1,
            "sha256": hashlib.sha256(png1).hexdigest(),
            "findings": [
                {
                    "condition": "normal",
                    "descriptors": [],
                    "laterality": None,
                    "location": None,
                    "certainty": "definite",
                }
            ],
            "radiologist_conclusion": "No active cardiopulmonary disease.",
        },
    }
    state: dict[str, Any] = {
        "served_at": {},
        "expired_files": {"1.2.840.999.png"},
        "tokens": {},
        "events": [],
        "feedback": [],
    }
    agreed = frozenset({"normal", "pneumonia", "tuberculosis", "silicosis", "fibrosis"})

    app = FastAPI()

    @app.middleware("http")
    async def _hdrs(req: Request, call_next):
        rid = str(uuid.uuid4())
        req.state.rid = rid
        resp = await call_next(req)
        resp.headers["X-Request-Id"] = rid
        resp.headers["Cache-Control"] = "no-store"
        return resp

    @app.exception_handler(HTTPException)
    async def _err(req: Request, exc: HTTPException):
        rid = getattr(req.state, "rid", str(uuid.uuid4()))
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": str(exc.detail)},
            headers={"X-Request-Id": rid, "Cache-Control": "no-store"},
        )

    def _auth(x_api_key: str | None) -> None:
        if x_api_key != api_key:
            state["events"].append(
                {"at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "type": "auth_failed", "status": 401, "filename": None, "ip": "127.0.0.1"}
            )
            raise HTTPException(401, detail="Missing or invalid API key.")

    @app.get("/api/dates")
    def dates(x_api_key: str | None = Header(default=None)):
        _auth(x_api_key)
        state["events"].append(
            {"at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "type": "dates_listed", "status": 200, "filename": None, "ip": "127.0.0.1"}
        )
        avail = sum(1 for fn in records if fn not in state["served_at"])
        return [{"date": "2026-12-09", "available": avail}]

    @app.get("/api/files")
    def files(
        req: Request,
        date: str | None = None,
        condition: str | None = None,
        country: str | None = None,
        page: int = Query(1, ge=1),
        page_size: int = Query(500, ge=1, le=1000),
        x_api_key: str | None = Header(default=None),
    ):
        _auth(x_api_key)
        allowed = {"date", "condition", "country", "page", "page_size"}
        if any(k not in allowed for k in req.query_params):
            raise HTTPException(400, detail="Unknown query parameter.")
        if condition is not None and condition.strip().lower() not in agreed:
            raise HTTPException(400, detail="Unknown condition.")
        state["events"].append(
            {"at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "type": "listed", "status": 200, "filename": None, "ip": "127.0.0.1"}
        )
        items = [r for fn, r in sorted(records.items()) if fn not in state["served_at"]]
        if date:
            items = [r for r in items if r["date"] == date]
        if country:
            items = [r for r in items if r["country"] == country]
        if condition:
            cl = condition.strip().lower()
            items = [r for r in items if any(f["condition"].lower() == cl for f in r["findings"])]
        total = len(items)
        start = (page - 1) * page_size
        out = [
            {
                "filename": r["filename"],
                "date": r["date"],
                "acquisition_date": r["acquisition_date"],
                "country": r["country"],
                "sex": r["sex"],
                "size_bytes": len(r["png"]),
                "sha256": r["sha256"],
                "findings": r["findings"],
            }
            for r in items[start : start + page_size]
        ]
        return {"page": page, "page_size": page_size, "total": total, "files": out}

    @app.get("/api/metadata/{filename}")
    def metadata(filename: str, x_api_key: str | None = Header(default=None)):
        _auth(x_api_key)
        rec = records.get(filename)
        if not rec:
            raise HTTPException(404, detail="File not found.")
        return {
            "image_file": rec["filename"],
            "findings": rec["findings"],
            "radiologist_conclusion": rec["radiologist_conclusion"],
        }

    @app.get("/api/files/{filename}/url")
    def file_url(filename: str, req: Request, x_api_key: str | None = Header(default=None)):
        _auth(x_api_key)
        if filename in state["expired_files"]:
            raise HTTPException(409, detail="Download window has expired.")
        rec = records.get(filename)
        if not rec:
            raise HTTPException(404, detail="File not found.")
        now = datetime.now(timezone.utc)
        if filename not in state["served_at"]:
            state["served_at"][filename] = now
        tok = secrets.token_hex(8)
        state["tokens"][tok] = filename
        state["events"].append(
            {"at": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "type": "url_issued", "status": 200, "filename": filename, "ip": "127.0.0.1"}
        )
        base = str(req.base_url).rstrip("/")
        return {
            "filename": filename,
            "url": f"{base}/blob/{tok}.png?sv=2026&sig=topsecret",
            "expires_at": (now + timedelta(minutes=15)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "sha256": rec["sha256"],
        }

    @app.get("/blob/{tok}.png")
    def blob(tok: str, req: Request):
        assert "x-api-key" not in req.headers
        fn = state["tokens"].get(tok)
        if not fn:
            raise HTTPException(404, detail="Not found.")
        state["events"].append(
            {"at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "type": "downloaded", "filename": fn, "ip": "127.0.0.1"}
        )
        return Response(content=records[fn]["png"], media_type="image/png")

    @app.get("/api/usage")
    def usage(
        from_ts: str | None = Query(default=None, alias="from"),
        to_ts: str | None = Query(default=None, alias="to"),
        x_api_key: str | None = Header(default=None),
    ):
        _auth(x_api_key)
        used = len(state["served_at"])
        out: dict[str, Any] = {
            "daily_limit": 2000,
            "used_today": used,
            "remaining_today": 2000 - used,
            "resets_at": (datetime.now(timezone.utc) + timedelta(days=1)).strftime("%Y-%m-%dT00:00:00Z"),
        }
        if from_ts and to_ts:
            out["events"] = list(state["events"])
        return out

    @app.post("/api/feedback")
    def feedback(body: _FeedbackBody, x_api_key: str | None = Header(default=None)):
        _auth(x_api_key)
        for i, item in enumerate(body.files):
            if item.filename not in state["served_at"]:
                raise HTTPException(400, detail=f"files[{i}]: filename not served to this client: {item.filename}")
            if item.status == "invalid" and not (item.reason or "").strip():
                raise HTTPException(400, detail=f"files[{i}]: reason is required when status is invalid.")
        state["feedback"].extend(it.model_dump() for it in body.files)
        return {"accepted": len(body.files)}

    @app.post("/api/reset")
    def reset(x_api_key: str | None = Header(default=None)):
        _auth(x_api_key)
        state["served_at"].clear()
        state["tokens"].clear()
        return {"reset": True}

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10.0
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.05)
    assert server.started
    try:
        yield f"http://127.0.0.1:{port}/api", state
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


def test_uat_full_happy_path_and_reports(tmp_path: Path, monkeypatch):
    md_out = tmp_path / "uat.md"
    json_out = tmp_path / "uat.json"
    with _running_draft3_mock() as (base_url, state):
        monkeypatch.setenv("DATAHIVE_API_KEY", "test-secret")
        rc = datahive_uat.main(
            [
                "--base",
                base_url,
                "--check-expired",
                "1.2.840.999.png",
                "--out",
                str(md_out),
                "--json-out",
                str(json_out),
            ]
        )
        assert rc == 0
        # Served image was reset back to available
        assert state["served_at"] == {}

    md_text = md_out.read_text(encoding="utf-8")
    assert "| 1.1 |" in md_text
    assert "| 3.2 |" in md_text
    assert "| 3.6 |" in md_text
    assert "| 5.1 |" in md_text
    assert "0 failed" in md_text
    assert "topsecret" not in md_text
    assert "<redacted>" in md_text

    parsed = json.loads(json_out.read_text(encoding="utf-8"))
    by_id = {r["step_id"]: r for r in parsed["results"]}
    assert by_id["3.2"]["status"] == "PASS"
    assert by_id["3.2"]["output"]["png"]["dtype"] == "uint16"
    assert by_id["3.2"]["output"]["png"]["shape"] == [16, 16]
    assert by_id["3.6"]["status"] == "PASS"
    assert by_id["5.1"]["status"] == "PASS"
    assert "topsecret" not in json_out.read_text(encoding="utf-8")


def test_uat_read_only_serves_nothing(monkeypatch):
    with _running_draft3_mock() as (base_url, state):
        monkeypatch.setenv("DATAHIVE_API_KEY", "test-secret")
        rc = datahive_uat.main(["--base", base_url, "--read-only"])
        assert rc == 0
        assert state["served_at"] == {}
        assert state["feedback"] == []


@pytest.mark.parametrize(
    "base,is_prod",
    [
        ("https://api.example.invalid/api", True),
        ("https://fastgateway.example.invalid/api", True),
        ("https://api-stg.example.invalid/api", False),
        ("https://staging.example.invalid/api", False),
        ("http://127.0.0.1:8000/api", False),
    ],
)
def test_looks_like_production(base: str, is_prod: bool):
    assert datahive_uat.looks_like_production(base) is is_prod


def test_production_guard_blocks_mutating_run(monkeypatch):
    monkeypatch.setenv("DATAHIVE_API_KEY", "test-secret")
    rc = datahive_uat.main(["--base", "https://api.example.invalid/api"])
    assert rc == 2


def test_ipv4_adapter_forces_af_inet(monkeypatch):
    seen: list[int] = []

    def fake_getaddrinfo(_host, _port, family=0, *_a):
        seen.append(family)
        raise OSError("stop")

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    with pytest.raises(OSError, match="stop"):
        datahive_uat._create_ipv4_connection(("api-stg.example.invalid", 443))
    assert seen == [socket.AF_INET]
