"""Unit & integration tests for scripts/r8_1_gate.py."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image

from data import round_volume, standin
from db import migrate as db_migrate
from db.connection import connect
from scripts import r8_1_gate
from scripts.r0.report import GateResult, GateStatus

TESTNET_MANIFEST = Path("campaign/fixtures/testnet-cxr-001.json")
LABELS = ("tuberculosis", "silicosis", "pneumonia", "fibrosis")


def _build_standin_store(*, normals: int = 30, singles_per_label: int = 12, pairs_per_combo: int = 5) -> standin.StandInStore:
    png_buf = io.BytesIO()
    Image.fromarray(np.full((8, 8), 120, dtype=np.uint16)).save(png_buf, format="PNG")
    base_png = png_buf.getvalue()

    recs: list[standin.StandInRecord] = []
    idx = 1

    def _add(conds: list[str], cert: str = "definite") -> None:
        nonlocal idx
        fname = f"1.2.840.{idx:05d}.png"
        # Embed index in an innocuous trailing comment chunk or distinct pixel value so sha256 is unique
        arr = np.full((8, 8), (idx % 60000) + 1, dtype=np.uint16)
        b = io.BytesIO()
        Image.fromarray(arr).save(b, format="PNG")
        findings = (
            [{"condition": "normal", "descriptors": [], "laterality": None, "location": None, "certainty": "definite"}]
            if not conds
            else [
                {"condition": c, "descriptors": [], "laterality": "bilateral", "location": "upper zone", "certainty": cert}
                for c in conds
            ]
        )
        recs.append(
            standin.StandInRecord(
                filename=fname,
                png_bytes=b.getvalue() if idx <= 200 else base_png,
                findings=findings,
                date="2026-12-10",
                country="ZA",
            )
        )
        idx += 1

    for _ in range(normals):
        _add([])
    for lbl in LABELS:
        for i in range(singles_per_label):
            _add([lbl], cert="probable" if i % 3 == 0 else "definite")
    for c1, c2 in (
        ("tuberculosis", "silicosis"),
        ("tuberculosis", "pneumonia"),
        ("silicosis", "fibrosis"),
        ("pneumonia", "fibrosis"),
    ):
        for _ in range(pairs_per_combo):
            _add([c1, c2])
    return standin.StandInStore(recs, api_key="k", daily_limit=2000)


def test_r8_1_gate_blocks_production_host_and_missing_config(monkeypatch):
    monkeypatch.delenv("DATAHIVE_API_BASE", raising=False)
    monkeypatch.delenv("DATAHIVE_API_KEY", raising=False)
    assert r8_1_gate.main([]) == 2

    monkeypatch.setenv("DATAHIVE_API_KEY", "test-key")
    assert r8_1_gate.main(["--base", "https://api.example.invalid/api"]) == 2


def test_r8_1_gate_short_circuits_on_stage1_probe_failure(tmp_path: Path):
    def _failing_r0(_args):
        return [
            GateResult("datahive_reachability", GateStatus.FAILED, "HTTP 403"),
            GateResult("datahive_fetch_time", GateStatus.BLOCKED, "blocked"),
            GateResult("datahive_rate_limits", GateStatus.BLOCKED, "blocked"),
        ]

    report = r8_1_gate.run_r8_1_gate(
        base_url="https://api-stg.example.invalid/api",
        api_key="k",
        manifest_path=TESTNET_MANIFEST,
        conn=None,
        scratch_root=tmp_path,
        r0_runner=_failing_r0,
    )
    assert report["passed"] is False
    assert [s["stage"] for s in report["stages"]] == ["1"]
    assert report["stages"][0]["status"] == "FAIL"


def test_r8_1_gate_short_circuits_on_stage2_draw_uac_failure(tmp_path: Path):
    # Tiny pool (only 4 images) cannot meet sample_size=20 -> Stage 2 fails cleanly
    store = _build_standin_store(normals=2, singles_per_label=0, pairs_per_combo=0)
    with standin.running_standin(store) as base_url:
        report = r8_1_gate.run_r8_1_gate(
            base_url=base_url,
            api_key="k",
            manifest_path=TESTNET_MANIFEST,
            conn=None,
            scratch_root=tmp_path,
            sample_size=20,
            min_positives=5,
            min_negatives=5,
            skip_probe=True,
        )
    assert report["passed"] is False
    assert [s["stage"] for s in report["stages"]] == ["1", "2"]
    assert report["stages"][0]["status"] == "SKIP"
    assert report["stages"][1]["status"] == "FAIL"


def test_r8_1_render_markdown_includes_baseline_table():
    report = {
        "gate": "R8.1",
        "ran_at": "2026-12-10T17:00:00Z",
        "passed": True,
        "stages": [
            {"stage": "1", "title": "R0 DataHive probe", "status": "PASS", "detail": "ok", "metrics": {}},
            {
                "stage": "3",
                "title": "Full 100-study staging round E2E",
                "status": "PASS",
                "detail": "Q=0.6500",
                "metrics": {
                    "baseline_quality": 0.65,
                    "gpu_observed": "T4",
                    "host_load_s": 10.2,
                    "host_eval_s": 8.4,
                    "sandbox_wall_s": 19.0,
                    "cost_usd": 0.004,
                    "baseline_per_label": {
                        "tuberculosis": {
                            "included": True,
                            "positives": 18,
                            "negatives": 82,
                            "auroc": 0.78,
                            "q_auroc": 0.746,
                            "fbeta": 0.61,
                            "adjusted_fbeta": 0.25,
                            "q_fbeta": 0.33,
                            "q": 0.6628,
                        }
                    },
                },
            },
        ],
    }
    md = r8_1_gate.render_markdown_report(report)
    assert "**PASSED**" in md
    assert "Stage 3 Reference Miner Baseline on Staging" in md
    assert "| `tuberculosis` |" in md


def test_r8_1_dry_eval_fn_returns_valid_sandbox_outcome(tmp_path: Path):
    backend = round_volume.LocalDirVolumeBackend(tmp_path / "vols")
    vol_name = "radiant-test-vol"
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    tok_a = src_dir / "tok_a.npy"
    tok_b = src_dir / "tok_b.npy"
    tok_a.write_bytes(b"a")
    tok_b.write_bytes(b"b")
    backend.upload_files(vol_name, {"tok_a.npy": tok_a, "tok_b.npy": tok_b})

    eval_fn = r8_1_gate._make_dry_eval_fn(backend)
    outcome = eval_fn(volume_name=vol_name, gpu="L4", manifest={"labels": list(LABELS)})
    assert outcome.status == "scored"
    assert outcome.gpu_requested == "L4"
    assert outcome.gpu_observed == "L4"
    assert outcome.failed_items == 0
    assert set(outcome.predictions.keys()) == {"tok_a", "tok_b"}
    assert set(outcome.predictions["tok_a"].keys()) == set(LABELS)


def test_r8_1_stage1_forwards_concurrency_and_allow_production(tmp_path: Path):
    captured: list[object] = []

    def _capture_r0(args):
        captured.append(args)
        return [GateResult("datahive_reachability", GateStatus.FAILED, "stop")]

    r8_1_gate.run_r8_1_gate(
        base_url="https://api.example.invalid/api",
        api_key="k",
        manifest_path=TESTNET_MANIFEST,
        conn=None,
        scratch_root=tmp_path,
        fetch_concurrency=2,
        allow_production=True,
        r0_runner=_capture_r0,
    )
    assert len(captured) == 1
    assert captured[0].concurrency == 2
    assert captured[0].i_know_this_is_production is True


def test_r8_1_main_fails_gate_and_writes_report_when_temp_db_drop_fails(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("DATAHIVE_API_BASE", "https://api-stg.example.invalid/api")
    monkeypatch.setenv("DATAHIVE_API_KEY", "test-key")
    monkeypatch.setenv("RADIANT_DATABASE_URL", "postgresql://u:p@127.0.0.1/db")

    class _DummyConn:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(r8_1_gate, "_provision_dedicated_db", lambda _url, db: f"postgresql://u:p@127.0.0.1/{db}")
    monkeypatch.setattr(r8_1_gate, "connect", lambda *a, **k: _DummyConn())
    monkeypatch.setattr(
        r8_1_gate,
        "run_r8_1_gate",
        lambda **kw: {
            "gate": "R8.1",
            "ran_at": "2026-12-10T18:00:00Z",
            "passed": True,
            "stages": [{"stage": "5", "title": "Staging POST /reset", "status": "PASS", "detail": "reset=True", "metrics": {}}],
        },
    )

    def _fail_drop(_url, dbname):
        raise RuntimeError(f"cannot drop {dbname}")

    monkeypatch.setattr(r8_1_gate, "_drop_dedicated_db", _fail_drop)

    md_out = tmp_path / "r81.md"
    json_out = tmp_path / "r81.json"
    rc = r8_1_gate.main(["--out", str(md_out), "--json-out", str(json_out)])
    assert rc == 1
    assert "**FAILED**" in md_out.read_text(encoding="utf-8")
    assert "radiant_r81gate_" in md_out.read_text(encoding="utf-8")
    assert '"passed": false' in json_out.read_text(encoding="utf-8").lower()


def test_r8_1_gate_full_e2e_against_standin_and_postgres(db_url: str, tmp_path: Path):
    db_migrate.migrate(db_url)
    store = _build_standin_store(normals=28, singles_per_label=12, pairs_per_combo=4)

    def _passing_r0(_args):
        return [
            GateResult("datahive_reachability", GateStatus.PASSED, "ok"),
            GateResult("datahive_fetch_time", GateStatus.PASSED, "ok"),
            GateResult("datahive_rate_limits", GateStatus.PASSED, "ok"),
        ]

    with standin.running_standin(store) as base_url:
        with connect(db_url, autocommit=True) as conn:
            report = r8_1_gate.run_r8_1_gate(
                base_url=base_url,
                api_key="k",
                manifest_path=TESTNET_MANIFEST,
                conn=conn,
                scratch_root=tmp_path,
                egress_ip="127.0.0.1",
                sample_size=24,
                min_positives=3,
                min_negatives=5,
                simulate_rounds=2,
                dry_sandbox=True,
                r0_runner=_passing_r0,
            )
        assert report["passed"] is True, report
        by_stage = {s["stage"]: s for s in report["stages"]}
        assert [s["stage"] for s in report["stages"]] == ["1", "2", "3", "4", "5"]
        assert all(s["status"] == "PASS" for s in report["stages"])
        assert by_stage["3"]["metrics"]["draw_replay_exact"] is True
        assert by_stage["3"]["metrics"]["score_replay_exact"] is True
        assert by_stage["3"]["metrics"]["volume_deleted"] is True
        assert by_stage["3"]["metrics"]["feedback_accepted"] == 24
        assert by_stage["4"]["metrics"]["findings"] == []
        # Stage 5 POST /reset returned served images to available pool
        assert store.served_at == {}
