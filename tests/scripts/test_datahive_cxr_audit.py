"""Unit tests for scripts/datahive_cxr_audit.py."""

from __future__ import annotations

import io
import json
import stat
import threading
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, PngImagePlugin

from data import standin
from scripts import datahive_cxr_audit as audit

TESTNET_MANIFEST = Path("campaign/fixtures/testnet-cxr-002.json")
LABELS = ("tuberculosis", "silicosis", "pneumonia", "fibrosis")


def _make_16bit_cxr(
    *,
    width: int = 512,
    height: int = 512,
    seed: int = 0,
    inverted: bool = False,
    blank: bool = False,
    text_meta: dict[str, str] | None = None,
) -> bytes:
    if blank:
        arr = np.full((height, width), 1000, dtype=np.uint16)
    else:
        y = np.linspace(-1.0, 1.0, height, dtype=np.float32)[:, None]
        x = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
        r2 = x * x + y * y
        # Dark outer border, brighter lung/thorax interior (normal MONOCHROME2 CXR polarity)
        base = np.clip(1.0 - r2, 0.0, 1.0) * 50000.0 + float((seed % 17) * 100)
        if inverted:
            base = 65000.0 - base
        arr = np.clip(base, 0.0, 65535.0).astype(np.uint16)

    im = Image.fromarray(arr)
    buf = io.BytesIO()
    pnginfo = None
    if text_meta:
        pnginfo = PngImagePlugin.PngInfo()
        for k, v in text_meta.items():
            pnginfo.add_text(k, v)
    im.save(buf, format="PNG", pnginfo=pnginfo)
    return buf.getvalue()


def _make_record(
    idx: int,
    conditions: list[str],
    *,
    png_bytes: bytes | None = None,
    certainty: str = "definite",
    country: str = "ZA",
    date: str = "2026-12-20",
) -> standin.StandInRecord:
    fname = f"1.2.840.{idx:05d}.png"
    if not conditions:
        findings = [{"condition": "normal", "descriptors": [], "laterality": None, "location": None, "certainty": "definite"}]
    else:
        findings = [
            {
                "condition": c,
                "descriptors": ["upper lobe"],
                "laterality": "bilateral",
                "location": "upper zone",
                "certainty": certainty,
            }
            for c in conditions
        ]
    return standin.StandInRecord(
        filename=fname,
        png_bytes=png_bytes if png_bytes is not None else _make_16bit_cxr(seed=idx),
        findings=findings,
        date=date,
        country=country,
    )


def _build_standin_records() -> list[standin.StandInRecord]:
    recs: list[standin.StandInRecord] = []
    idx = 1
    # 3 normal studies (one with tEXt metadata chunk)
    for j in range(3):
        meta = {"Software": "scanner-test"} if j == 0 else None
        recs.append(_make_record(idx, [], png_bytes=_make_16bit_cxr(seed=idx, text_meta=meta)))
        idx += 1
    # 2 isolated studies per manifest label
    for lbl in LABELS:
        for _ in range(2):
            recs.append(_make_record(idx, [lbl]))
            idx += 1
    # 2 distinct multi-label combos
    recs.append(_make_record(idx, ["tuberculosis", "silicosis"]))
    idx += 1
    recs.append(_make_record(idx, ["pneumonia", "fibrosis"]))
    idx += 1
    return recs


def test_select_audit_samples_covers_all_categories_and_is_deterministic():
    recs = _build_standin_records()
    entries = [
        {
            "filename": r.filename,
            "date": r.date,
            "country": r.country,
            "sex": r.sex,
            "size_bytes": len(r.png_bytes),
            "sha256": f"{i:064x}",
            "findings": r.findings,
        }
        for i, r in enumerate(recs)
    ]

    sel1, counts = audit.select_audit_samples(
        entries,
        labels=LABELS,
        positive_certainty=("definite", "probable", "possible"),
        per_category=1,
        seed=7,
    )
    sel2, _ = audit.select_audit_samples(
        entries,
        labels=LABELS,
        positive_certainty=("definite", "probable", "possible"),
        per_category=1,
        seed=7,
    )

    assert [s.entry["filename"] for s in sel1] == [s.entry["filename"] for s in sel2]
    assert [s.category for s in sel1] == ["normal", "tuberculosis", "silicosis", "pneumonia", "fibrosis", "multi_label"]
    assert len({s.entry["filename"] for s in sel1}) == 6
    assert counts["normal"] == 3
    assert counts["multi_label"] == 2


def test_quality_flags_detect_blank_inverted_low_res_and_ancillary_chunks():
    dummy_entry: dict[str, Any] = {
        "filename": "1.2.840.99999.png",
        "date": "2026-12-20",
        "country": "ZA",
        "sex": "M",
        "sha256": "a" * 64,
        "findings": [{"condition": "normal", "certainty": "definite"}],
    }
    study = audit.SelectedStudy(
        category="normal",
        entry=dummy_entry,
        labels={lbl: 0 for lbl in LABELS},
        cardinality=0,
        explicitly_normal=True,
    )

    blank_png = _make_16bit_cxr(width=256, height=256, blank=True, text_meta={"Comment": "leaked"})
    blank_res = audit.analyze_image(study, blank_png, actual_sha256="a" * 64, sha256_ok=True)
    assert blank_res.strip_ok is True
    assert blank_res.preview_png_b64 is not None
    assert "NEAR_BLANK" in blank_res.warnings
    assert any(w.startswith("LOW_RESOLUTION") for w in blank_res.warnings)
    assert any(w.startswith("HAS_ANCILLARY_METADATA(tEXt)") for w in blank_res.warnings)

    inv_png = _make_16bit_cxr(width=512, height=512, inverted=True)
    inv_res = audit.analyze_image(study, inv_png, actual_sha256="a" * 64, sha256_ok=True)
    assert "POSSIBLE_INVERTED_MONOCHROME1" in inv_res.warnings


def test_production_guards_block_unconfirmed_download_and_prod_reset(monkeypatch):
    monkeypatch.setenv("DATAHIVE_API_KEY", "k")
    # Unconfirmed download against production-looking host fails with exit 2
    rc = audit.main(
        [
            "--manifest",
            str(TESTNET_MANIFEST),
            "--base",
            "https://api.datahive-prod.example/api",
            "--per-category",
            "1",
        ]
    )
    assert rc == 2

    # --reset-after against production-looking host is always refused even with --i-know-this-is-production
    rc_reset = audit.main(
        [
            "--manifest",
            str(TESTNET_MANIFEST),
            "--base",
            "https://api.datahive-prod.example/api",
            "--i-know-this-is-production",
            "--reset-after",
        ]
    )
    assert rc_reset == 2


def test_dry_run_against_standin_serves_zero_images(monkeypatch):
    store = standin.StandInStore(_build_standin_records(), api_key="k")
    with standin.running_standin(store) as base_url:
        monkeypatch.setenv("DATAHIVE_API_KEY", "k")
        rc = audit.main(
            [
                "--manifest",
                str(TESTNET_MANIFEST),
                "--base",
                base_url,
                "--per-category",
                "1",
                "--dry-run",
            ]
        )
        assert rc == 0
        assert store.served_at == {}
        assert store.feedback == []


def test_live_standin_audit_generates_0600_html_gallery_feedback_and_reset(tmp_path: Path, monkeypatch):
    store = standin.StandInStore(_build_standin_records(), api_key="k")
    html_out = tmp_path / "cxr-audit.html"
    json_out = tmp_path / "cxr-audit.json"

    with standin.running_standin(store) as base_url:
        monkeypatch.setenv("DATAHIVE_API_KEY", "k")
        rc = audit.main(
            [
                "--manifest",
                str(TESTNET_MANIFEST),
                "--base",
                base_url,
                "--per-category",
                "1",
                "--html-out",
                str(html_out),
                "--json-out",
                str(json_out),
                "--reset-after",
            ]
        )
        assert rc == 0
        # --reset-after clears served_at & feedback on standin after audit completes
        assert store.served_at == {}
        assert any(ev["type"] == "feedback_sent" and ev["status"] == 200 for ev in store.events)
        assert any(ev["type"] == "reset" and ev["status"] == 200 for ev in store.events)

    assert html_out.is_file()
    mode = stat.S_IMODE(html_out.stat().st_mode)
    assert mode == 0o600
    html_text = html_out.read_text(encoding="utf-8")
    assert "data:image/png;base64," in html_text
    for cat in ("normal", "tuberculosis", "silicosis", "pneumonia", "fibrosis", "multi_label"):
        assert f'id="cat-{cat}"' in html_text

    report = json.loads(json_out.read_text(encoding="utf-8"))
    assert report["campaign_id"] == "testnet-cxr-002"
    assert len(report["items"]) == 6
    assert all(it["sha256_ok"] and it["strip_ok"] for it in report["items"])
    # Image bytes are excluded from JSON output
    assert all("preview_png_b64" not in it for it in report["items"])


def test_loopback_ram_server_serves_html_with_no_store_headers():
    server = audit.make_loopback_server("<html><body>cxr-ok</body></html>", port=0)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
            assert resp.status == 200
            assert resp.headers.get("Cache-Control") == "no-store"
            assert resp.headers.get("X-Content-Type-Options") == "nosniff"
            assert "default-src 'none'" in (resp.headers.get("Content-Security-Policy") or "")
            assert b"cxr-ok" in resp.read()
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=5)


def test_parse_dates_handles_comma_space_dedup_and_validation():
    assert audit.parse_dates(None) == []
    assert audit.parse_dates([]) == []
    assert audit.parse_dates(["2027-01-01"]) == ["2027-01-01"]
    assert audit.parse_dates(["2026-12-31, 2027-01-01", "2027-01-01", "2026-12-30"]) == [
        "2026-12-31",
        "2027-01-01",
        "2026-12-30",
    ]
    for bad in ("2027-1-1", "2027/01/01", "2027-02-30", "not-a-date"):
        with pytest.raises(ValueError, match="invalid date"):
            audit.parse_dates([bad])


def test_select_audit_samples_filters_by_dates():
    recs = [
        _make_record(1, [], date="2026-12-30"),
        _make_record(2, ["tuberculosis"], date="2026-12-30"),
        _make_record(3, [], date="2026-12-31"),
        _make_record(4, ["silicosis"], date="2026-12-31"),
        _make_record(5, ["pneumonia"], date="2027-01-01"),
        _make_record(6, ["tuberculosis", "fibrosis"], date="2027-01-01"),
    ]
    entries = [
        {
            "filename": r.filename,
            "date": r.date,
            "country": r.country,
            "sex": r.sex,
            "size_bytes": len(r.png_bytes),
            "sha256": f"{i:064x}",
            "findings": r.findings,
        }
        for i, r in enumerate(recs)
    ]

    sel_one, counts_one = audit.select_audit_samples(
        entries,
        labels=LABELS,
        positive_certainty=("definite", "probable", "possible"),
        dates=("2027-01-01",),
        per_category=2,
    )
    assert {s.entry["date"] for s in sel_one} == {"2027-01-01"}
    assert {s.entry["filename"] for s in sel_one} == {"1.2.840.00005.png", "1.2.840.00006.png"}
    assert counts_one["normal"] == 0
    assert counts_one["pneumonia"] == 1
    assert counts_one["multi_label"] == 1

    sel_two, _ = audit.select_audit_samples(
        entries,
        labels=LABELS,
        positive_certainty=("definite", "probable", "possible"),
        dates=("2026-12-31", "2027-01-01"),
        per_category=2,
    )
    assert {s.entry["date"] for s in sel_two} == {"2026-12-31", "2027-01-01"}
    assert all(s.entry["date"] != "2026-12-30" for s in sel_two)


def test_cli_dates_argument_filters_standin_queries_and_records_metadata(tmp_path: Path, monkeypatch):
    recs = [
        _make_record(1, [], date="2026-12-30"),
        _make_record(2, ["tuberculosis"], date="2026-12-30"),
        _make_record(3, [], date="2026-12-31"),
        _make_record(4, ["silicosis"], date="2026-12-31"),
        _make_record(5, ["pneumonia"], date="2027-01-01"),
        _make_record(6, ["fibrosis"], date="2027-01-01"),
    ]
    store = standin.StandInStore(recs, api_key="k")
    monkeypatch.setenv("DATAHIVE_API_KEY", "k")

    with standin.running_standin(store) as base_url:
        # 1. Single date via --dates
        html_1 = tmp_path / "one.html"
        json_1 = tmp_path / "one.json"
        rc1 = audit.main(
            [
                "--manifest",
                str(TESTNET_MANIFEST),
                "--base",
                base_url,
                "--dates",
                "2027-01-01",
                "--per-category",
                "2",
                "--html-out",
                str(html_1),
                "--json-out",
                str(json_1),
                "--reset-after",
            ]
        )
        assert rc1 == 0
        rep1 = json.loads(json_1.read_text(encoding="utf-8"))
        assert rep1["dates"] == ["2027-01-01"]
        assert {it["date"] for it in rep1["items"]} == {"2027-01-01"}
        assert {it["filename"] for it in rep1["items"]} == {"1.2.840.00005.png", "1.2.840.00006.png"}
        assert "Dates: <code>2027-01-01</code>" in html_1.read_text(encoding="utf-8")

        # 2. Multiple comma-separated dates via --dates
        json_2 = tmp_path / "two_comma.json"
        rc2 = audit.main(
            [
                "--manifest",
                str(TESTNET_MANIFEST),
                "--base",
                base_url,
                "--dates",
                "2026-12-31,2027-01-01",
                "--per-category",
                "2",
                "--json-out",
                str(json_2),
                "--reset-after",
            ]
        )
        assert rc2 == 0
        rep2 = json.loads(json_2.read_text(encoding="utf-8"))
        assert rep2["dates"] == ["2026-12-31", "2027-01-01"]
        assert {it["date"] for it in rep2["items"]} == {"2026-12-31", "2027-01-01"}

        # 3. Multiple space-separated dates + backwards-compatible --date alias
        json_3 = tmp_path / "two_space.json"
        rc3 = audit.main(
            [
                "--manifest",
                str(TESTNET_MANIFEST),
                "--base",
                base_url,
                "--date",
                "2026-12-31",
                "2027-01-01",
                "--per-category",
                "2",
                "--json-out",
                str(json_3),
                "--reset-after",
            ]
        )
        assert rc3 == 0
        rep3 = json.loads(json_3.read_text(encoding="utf-8"))
        assert rep3["dates"] == ["2026-12-31", "2027-01-01"]
        assert {it["date"] for it in rep3["items"]} == {"2026-12-31", "2027-01-01"}

        # 4. Invalid or empty --dates fails with exit code 2 without serving anything
        assert (
            audit.main(
                [
                    "--manifest",
                    str(TESTNET_MANIFEST),
                    "--base",
                    base_url,
                    "--dates",
                    "not-a-date",
                ]
            )
            == 2
        )
        assert (
            audit.main(
                [
                    "--manifest",
                    str(TESTNET_MANIFEST),
                    "--base",
                    base_url,
                    "--dates",
                    "",
                ]
            )
            == 2
        )
        assert store.served_at == {}
