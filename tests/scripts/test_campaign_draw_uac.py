"""Unit tests for scripts/campaign_draw_uac.py."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from data import standin
from scripts import campaign_draw_uac

TESTNET_MANIFEST = Path("campaign/fixtures/testnet-cxr-001.json")
LABELS = ("tuberculosis", "silicosis", "pneumonia", "fibrosis")


def _entry(idx: int, conditions: list[str], *, certainty: str = "definite", country: str = "ZA", date: str = "2026-12-09") -> dict[str, Any]:
    fname = f"1.2.840.{idx:05d}.png"
    sha = hashlib.sha256(fname.encode("utf-8")).hexdigest()
    if not conditions:
        findings = [{"condition": "normal", "descriptors": [], "laterality": None, "location": None, "certainty": "definite"}]
    else:
        findings = [
            {
                "condition": c,
                "descriptors": [],
                "laterality": "bilateral",
                "location": "upper zone",
                "certainty": certainty,
            }
            for c in conditions
        ]
    return {
        "filename": fname,
        "date": date,
        "country": country,
        "sex": "F",
        "size_bytes": 1024,
        "sha256": sha,
        "findings": findings,
    }


def _build_balanced_pool(*, normals: int, singles_per_label: int, pairs_per_combo: int) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    idx = 1
    for _ in range(normals):
        entries.append(_entry(idx, []))
        idx += 1
    for lbl in LABELS:
        for i in range(singles_per_label):
            cert = "probable" if i % 3 == 0 else "definite"
            entries.append(_entry(idx, [lbl], certainty=cert))
            idx += 1
    combos = [
        ["tuberculosis", "silicosis"],
        ["tuberculosis", "pneumonia"],
        ["silicosis", "fibrosis"],
        ["pneumonia", "fibrosis"],
    ]
    for combo in combos:
        for _ in range(pairs_per_combo):
            entries.append(_entry(idx, combo))
            idx += 1
    return entries


def test_campaign_draw_uac_offline_happy_path_and_reports(tmp_path: Path):
    # 440-study pool: 160 normals, 50 singles/label (200), 20 per pair (80) -> supports 3x100 rounds with min_normal_studies=35
    pool = _build_balanced_pool(normals=160, singles_per_label=50, pairs_per_combo=20)
    listing_path = tmp_path / "listing.json"
    listing_path.write_text(json.dumps({"files": pool}), encoding="utf-8")
    md_out = tmp_path / "uac.md"
    json_out = tmp_path / "uac.json"

    rc = campaign_draw_uac.main(
        [
            "--manifest",
            str(TESTNET_MANIFEST),
            "--listing-json",
            str(listing_path),
            "--simulate-rounds",
            "3",
            "--out",
            str(md_out),
            "--json-out",
            str(json_out),
        ]
    )
    assert rc == 0

    report = json.loads(json_out.read_text(encoding="utf-8"))
    assert report["passed"] is True
    by_gate = {g["gate_id"]: g for g in report["gates"]}
    for gid in ("C1", "C2", "C3", "C4", "C5", "C6", "C7"):
        assert by_gate[gid]["status"] == "PASS", by_gate[gid]

    assert len(report["simulated_rounds"]) == 3
    for r in report["simulated_rounds"]:
        assert r["drawn_count"] == 100
        assert r["skipped_labels"] == []
        comp = r["composition"]
        assert comp["explicitly_normal"] >= 15
        assert comp["single_condition"] >= 28  # >= 7 isolated singles per 4 labels
        assert comp["multi_condition"] >= 6

    md_text = md_out.read_text(encoding="utf-8")
    assert "READY FOR LAUNCH" in md_text
    assert "| C7 |" in md_text
    assert "(i) Explicitly normal" in md_text
    assert "(ii) Single-condition" in md_text
    assert "(iii) Multi-condition" in md_text


def test_campaign_draw_uac_live_standin_is_strictly_read_only(tmp_path: Path, monkeypatch):
    png_buf = io.BytesIO()
    Image.fromarray(np.full((8, 8), 100, dtype=np.uint16)).save(png_buf, format="PNG")
    png = png_buf.getvalue()

    pool = _build_balanced_pool(normals=40, singles_per_label=20, pairs_per_combo=8)
    # Give each StandInRecord unique PNG bytes so sha256s are unique
    recs = []
    for i, e in enumerate(pool):
        unique_png = png + f"{i:04d}".encode("ascii")
        recs.append(
            standin.StandInRecord(
                filename=e["filename"],
                png_bytes=unique_png,
                findings=e["findings"],
                date=e["date"],
                country=e["country"],
            )
        )
    store = standin.StandInStore(recs, api_key="k")
    saved_listing = tmp_path / "saved.json"

    with standin.running_standin(store) as base_url:
        monkeypatch.setenv("DATAHIVE_API_KEY", "k")
        rc = campaign_draw_uac.main(
            [
                "--manifest",
                str(TESTNET_MANIFEST),
                "--base",
                base_url,
                "--simulate-rounds",
                "1",
                "--save-listing-json",
                str(saved_listing),
            ]
        )
        assert rc == 0
        # Read-only guarantee: zero images served, zero feedback sent
        assert store.served_at == {}
        assert store.feedback == []
        assert len(json.loads(saved_listing.read_text(encoding="utf-8"))) == len(recs)


def test_campaign_draw_uac_fails_on_scarce_label_and_multi_round_exhaustion():
    raw_manifest = json.loads(TESTNET_MANIFEST.read_text(encoding="utf-8"))

    # 1) Pool has only 5 fibrosis positives (< min_positives=15) -> C3 and C6 fail
    scarce = _build_balanced_pool(normals=50, singles_per_label=20, pairs_per_combo=0)
    scarce = [e for e in scarce if e["findings"][0]["condition"] != "fibrosis"] + [
        _entry(9000 + i, ["fibrosis"]) for i in range(5)
    ]
    rep_scarce = campaign_draw_uac.run_campaign_draw_uac(raw_manifest, scarce, simulate_rounds=1)
    assert rep_scarce["passed"] is False
    gates = {g["gate_id"]: g["status"] for g in rep_scarce["gates"]}
    assert gates["C3"] == "FAIL"
    assert gates["C6"] == "FAIL"

    # 2) Pool supports 1 round (40 normals, 20/label) but not 3 disjoint rounds -> C6 PASS, C7 FAIL
    one_round = _build_balanced_pool(normals=40, singles_per_label=20, pairs_per_combo=5)
    rep_1r = campaign_draw_uac.run_campaign_draw_uac(raw_manifest, one_round, simulate_rounds=3)
    assert rep_1r["passed"] is False
    gates_1r = {g["gate_id"]: g["status"] for g in rep_1r["gates"]}
    assert gates_1r["C6"] == "PASS"
    assert gates_1r["C7"] == "FAIL"

    # 3) Pool with too few normals (< min_normal_studies=35) fails C4 and C6 (voids all labels)
    low_normal = _build_balanced_pool(normals=10, singles_per_label=30, pairs_per_combo=5)
    rep_ln = campaign_draw_uac.run_campaign_draw_uac(raw_manifest, low_normal, simulate_rounds=1)
    assert rep_ln["passed"] is False
    gates_ln = {g["gate_id"]: g["status"] for g in rep_ln["gates"]}
    assert gates_ln["C4"] == "FAIL"
    assert gates_ln["C6"] == "FAIL"
    assert rep_ln["simulated_rounds"][0]["eligible_labels"] == []


def test_campaign_draw_uac_multi_label_warn_vs_require():
    raw_manifest = json.loads(TESTNET_MANIFEST.read_text(encoding="utf-8"))
    no_multi = _build_balanced_pool(normals=40, singles_per_label=25, pairs_per_combo=0)

    # Default: C4 is WARN, overall passes
    rep_warn = campaign_draw_uac.run_campaign_draw_uac(raw_manifest, no_multi, simulate_rounds=1)
    gates_warn = {g["gate_id"]: g["status"] for g in rep_warn["gates"]}
    assert gates_warn["C4"] == "WARN"
    assert gates_warn["C6"] == "PASS"
    assert rep_warn["passed"] is True

    # --require-multi-label: C4 fails (and overall fails)
    rep_strict = campaign_draw_uac.run_campaign_draw_uac(
        raw_manifest,
        no_multi,
        simulate_rounds=1,
        require_multi_label=True,
    )
    gates_strict = {g["gate_id"]: g["status"] for g in rep_strict["gates"]}
    assert gates_strict["C4"] == "FAIL"
    assert rep_strict["passed"] is False


def test_normal_first_fill_mode_boosts_healthy_lungs_over_uniform():
    raw_manifest = json.loads(TESTNET_MANIFEST.read_text(encoding="utf-8"))
    pool = _build_balanced_pool(normals=80, singles_per_label=50, pairs_per_combo=20)
    rep_nf = campaign_draw_uac.run_campaign_draw_uac(
        raw_manifest, pool, simulate_rounds=1, normal_reserve_share=0.4, fill_mode="normal_first", min_normal_studies=35
    )
    rep_uni = campaign_draw_uac.run_campaign_draw_uac(
        raw_manifest, pool, simulate_rounds=1, normal_reserve_share=0.15, fill_mode="uniform", min_normal_studies=0
    )
    n_nf = rep_nf["simulated_rounds"][0]["composition"]["explicitly_normal"]
    n_uni = rep_uni["simulated_rounds"][0]["composition"]["explicitly_normal"]
    assert n_nf >= 40
    assert n_nf > n_uni
