"""Unit tests for R5 live data fetch: adapter, draw, stand-in, client, round volume, and usage audit."""

from __future__ import annotations

import contextlib
import io
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, PngImagePlugin
from psycopg.types.json import Json

from data import adapter, draw, round_volume, standin, usage_audit
from data.datahive_client import ChecksumMismatchError, DataHiveClient, DataHiveError
from radiant_sdk import harness


def _make_16bit_png(arr: np.ndarray, text_chunks: dict[str, str] | None = None) -> bytes:
    img = Image.fromarray(arr.astype(np.uint16))
    info = PngImagePlugin.PngInfo()
    for k, v in (text_chunks or {}).items():
        info.add_text(k, v)
    buf = io.BytesIO()
    img.save(buf, format="PNG", pnginfo=info)
    return buf.getvalue()


def _sample_records(n: int = 12) -> list[standin.StandInRecord]:
    recs = []
    for i in range(n):
        arr = np.full((32, 32), 100 + i * 50, dtype=np.uint16)
        arr[0, 0] = i
        png = _make_16bit_png(
            arr,
            text_chunks={
                "PatientName": f"SECRET_PATIENT_{i}",
                "Diagnosis": "SECRET_LABEL=tuberculosis",
            },
        )
        findings: list[dict[str, Any]] = []
        if i % 3 == 0:
            findings.append({"condition": "tuberculosis", "descriptors": [], "laterality": "right",
                             "location": "upper", "certainty": "definite"})
        if i % 4 == 0:
            findings.append({"condition": "silicosis", "descriptors": [], "laterality": "bilateral",
                             "location": "upper", "certainty": "probable"})
        if i % 2 == 1:
            # possible must NOT count as positive under default positive_certainty
            findings.append({"condition": "pneumonia", "descriptors": [], "laterality": "left",
                             "location": "lower", "certainty": "possible"})
        if not findings:
            findings.append({"condition": "normal", "descriptors": [], "laterality": None,
                             "location": None, "certainty": "definite"})
        recs.append(
            standin.StandInRecord(
                filename=f"1.2.840.99999.1.{i:03d}.png",
                png_bytes=png,
                findings=findings,
                date="2026-11-27",
                country="ZA" if i < 10 else "US",
            )
        )
    return recs


# ── adapter tests ────────────────────────────────────────────────────────────


def test_label_extraction_certainty_and_inactive_rules():
    findings = [
        {"condition": "Tuberculosis", "certainty": "definite"},
        {"condition": "silicosis", "certainty": "probable"},
        {"condition": "pneumonia", "certainty": "possible"},  # excluded
        {"condition": "fibrosis", "certainty": "definite", "status": "previous"},  # excluded
        {"condition": "Normal", "certainty": "definite"},  # excluded
    ]
    labels = adapter.extract_labels(findings, ["tuberculosis", "silicosis", "pneumonia", "fibrosis"])
    assert labels == {"tuberculosis": 1, "silicosis": 1, "pneumonia": 0, "fibrosis": 0}

    # With testnet-cxr-002's positive_certainty (definite, probable, possible), active possible also maps to 1.
    labels_all_cert = adapter.extract_labels(
        findings,
        ["tuberculosis", "silicosis", "pneumonia", "fibrosis"],
        positive_certainty=("definite", "probable", "possible"),
    )
    assert labels_all_cert == {"tuberculosis": 1, "silicosis": 1, "pneumonia": 1, "fibrosis": 0}


def test_decode_strip_uint16_removes_all_png_metadata_and_preserves_pixels():
    arr = np.arange(64 * 48, dtype=np.uint16).reshape(64, 48) * 10
    raw_png = _make_16bit_png(
        arr,
        text_chunks={"Secret": "SECRET_LABEL=tuberculosis", "PatientID": "DO_NOT_LEAK_999"},
    )
    assert b"SECRET_LABEL" in raw_png and b"DO_NOT_LEAK_999" in raw_png

    pixels, npy_bytes = adapter.decode_strip_uint16(raw_png)
    assert pixels.dtype == np.uint16
    assert pixels.shape == (64, 48)
    assert np.array_equal(pixels, arr)
    # Zero metadata survives into the .npy bytes uploaded to the Modal Volume.
    assert b"SECRET_LABEL" not in npy_bytes
    assert b"DO_NOT_LEAK_999" not in npy_bytes
    assert b"tuberculosis" not in npy_bytes

    loaded = np.load(io.BytesIO(npy_bytes), allow_pickle=False)
    assert loaded.dtype == np.uint16 and np.array_equal(loaded, arr)


def test_decode_strip_uint16_rejects_corrupt_bytes():
    with pytest.raises(adapter.InvalidImageError):
        adapter.decode_strip_uint16(b"not a png at all")


def test_opaque_id_and_per_sandbox_shuffle_distinct_and_deterministic():
    oid1 = adapter.opaque_item_id("1.2.840.99999.1.001.png", "secret-a")
    oid2 = adapter.opaque_item_id("1.2.840.99999.1.001.png", "secret-b")
    assert oid1 != oid2 and len(oid1) == 64

    s1 = adapter.sandbox_order_seed("shuf-secret", draw_id=7, submission_id=1)
    s2 = adapter.sandbox_order_seed("shuf-secret", draw_id=7, submission_id=2)
    assert s1 != s2

    from radiant_sdk.coordinator import _shuffled_passes

    tokens = [f"{i:032x}" for i in range(20)]
    o1 = _shuffled_passes(tokens, s1, 1)[0]
    o1_again = _shuffled_passes(tokens, s1, 1)[0]
    o2 = _shuffled_passes(tokens, s2, 1)[0]
    assert o1 == o1_again
    assert o1 != o2
    assert set(o1) == set(tokens)


# ── draw tests ───────────────────────────────────────────────────────────────


def test_seeded_stratified_draw_reproducible_and_respects_quotas_and_exclusions():
    recs = _sample_records(12)
    listing = [r.file_entry() for r in recs]
    seed = draw.compute_draw_seed("0xdeadbeef1234", "testnet-cxr-01", 1)

    d1 = draw.select_round_studies(
        listing,
        manifest_labels=["tuberculosis", "silicosis", "pneumonia", "fibrosis"],
        draw_seed=seed,
        sample_size=8,
        min_positives=2,
        min_negatives=2,
        countries=["ZA"],
    )
    d2 = draw.select_round_studies(
        list(reversed(listing)),  # input order must not affect deterministic draw
        manifest_labels=["tuberculosis", "silicosis", "pneumonia", "fibrosis"],
        draw_seed=seed,
        sample_size=8,
        min_positives=2,
        min_negatives=2,
        countries=["ZA"],
    )
    assert [c.entry["filename"] for c in d1.candidates] == [c.entry["filename"] for c in d2.candidates]
    assert d1.listing_sha256 == d2.listing_sha256
    assert len(d1.candidates) == 8
    assert all(c.entry["country"] == "ZA" for c in d1.candidates)
    assert "tuberculosis" in d1.eligible_labels
    assert "silicosis" in d1.eligible_labels
    # pneumonia only had `possible` findings and fibrosis had none -> skipped
    assert "pneumonia" in d1.skipped_labels and "fibrosis" in d1.skipped_labels

    # Duplicate sha256 backstop excludes already-seen images.
    excluded_sha = d1.candidates[0].entry["sha256"]
    d3 = draw.select_round_studies(
        listing,
        manifest_labels=["tuberculosis", "silicosis"],
        draw_seed=seed,
        sample_size=8,
        min_positives=1,
        min_negatives=1,
        exclude_sha256s={excluded_sha},
    )
    assert all(c.entry["sha256"] != excluded_sha for c in d3.candidates)


# ── stand-in + client + round_volume + usage_audit tests ─────────────────────


class _FakeCur:
    def __init__(self, rows: list[dict[str, Any]]):
        self._rows = rows

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def fetchall(self):
        return list(self._rows)

    def __iter__(self):
        return iter(self._rows)


class _FakeDB:
    """In-memory stand-in for the R5 Postgres tables (no Docker required for unit tests)."""

    def __init__(self) -> None:
        self.draws: dict[int, dict[str, Any]] = {}
        self.items: list[dict[str, Any]] = []
        self.seen: set[str] = set()
        self.fetch_log: list[dict[str, Any]] = []
        self.alerts: list[dict[str, Any]] = []
        self._next_draw_id = 1

    def execute(self, sql: str, params=()):
        # All schema JSON columns are JSONB; passing psycopg's Json (type `json`) fails in
        # Postgres CASE/WHEN expressions with CannotCoerce ("could not convert type json to jsonb").
        for p in params:
            assert not isinstance(p, Json), f"use Jsonb instead of Json for JSONB columns in: {sql}"
        q = " ".join(sql.split())
        if q.startswith("INSERT INTO datahive_fetch_log"):
            raw_detail = params[3] if len(params) > 3 else {}
            self.fetch_log.append({
                "event_type": params[0],
                "filename": params[1],
                "draw_id": params[2],
                "detail": raw_detail.obj if hasattr(raw_detail, "obj") else raw_detail,
            })
            return _FakeCur([])
        if q.startswith("SELECT image_sha256 FROM seen_eval_images"):
            return _FakeCur([{"image_sha256": h} for h in self.seen])
        if q.startswith("INSERT INTO round_data_draws"):
            did = self._next_draw_id
            self._next_draw_id += 1
            def _unwrap(v):
                return v.obj if hasattr(v, "obj") else v
            is_deleted = "'deleted'" in q
            self.draws[did] = {
                "id": did,
                "draw_seed": params[4],
                "listing_json": _unwrap(params[6]),
                "volume_name": params[8],
                "volume_state": "deleted" if is_deleted else "pending",
                "eligible_labels": _unwrap(params[9]) if len(params) > 9 else [],
                "skipped_labels": _unwrap(params[10]) if len(params) > 10 else [],
                "draw_policy": params[11] if len(params) > 11 else None,
                "draw_policy_params": _unwrap(params[12]) if len(params) > 12 else None,
                "draw_inputs_json": _unwrap(params[13]) if len(params) > 13 else None,
            }
            return _FakeCur([{"id": did}])
        if q.startswith("INSERT INTO round_data_items"):
            self.items.append({
                "draw_id": params[0],
                "item_index": params[1],
                "filename": params[2],
                "opaque_item_id": params[3],
                "volume_token": params[4],
                "image_sha256": params[5],
                "labels_json": params[13].obj if hasattr(params[13], "obj") else params[13],
                "feedback_status": None,
            })
            return _FakeCur([])
        if q.startswith("INSERT INTO seen_eval_images"):
            if "FROM round_data_items WHERE draw_id = %s" in q:
                did = params[0]
                added = 0
                for it in self.items:
                    if it["draw_id"] == did and it["image_sha256"] not in self.seen:
                        self.seen.add(it["image_sha256"])
                        added += 1
                cur = _FakeCur([])
                cur.rowcount = added
                return cur
            self.seen.add(params[0])
            return _FakeCur([])
        if q.startswith("UPDATE round_data_draws SET volume_state = 'uploaded'"):
            if len(params) == 4:
                self.draws[params[3]]["volume_state"] = "uploaded"
                self.draws[params[3]]["eligible_labels"] = params[0].obj if hasattr(params[0], "obj") else params[0]
                self.draws[params[3]]["skipped_labels"] = params[1].obj if hasattr(params[1], "obj") else params[1]
                self.draws[params[3]]["feedback_invalid_json"] = params[2].obj if hasattr(params[2], "obj") else params[2]
            elif len(params) == 3:
                self.draws[params[2]]["volume_state"] = "uploaded"
                self.draws[params[2]]["eligible_labels"] = params[0].obj if hasattr(params[0], "obj") else params[0]
                self.draws[params[2]]["skipped_labels"] = params[1].obj if hasattr(params[1], "obj") else params[1]
            else:
                self.draws[params[0]]["volume_state"] = "uploaded"
            return _FakeCur([])
        if q.startswith("UPDATE round_data_draws SET volume_state = 'deleted'"):
            if len(params) == 4:
                did = params[3]
                self.draws[did]["volume_state"] = "deleted"
                if "volume_name = NULL" in q:
                    self.draws[did]["volume_name"] = None
                self.draws[did]["eligible_labels"] = params[0].obj if hasattr(params[0], "obj") else params[0]
                self.draws[did]["skipped_labels"] = params[1].obj if hasattr(params[1], "obj") else params[1]
                self.draws[did]["feedback_invalid_json"] = params[2].obj if hasattr(params[2], "obj") else params[2]
            elif len(params) == 3:
                did = params[2]
                self.draws[did]["volume_state"] = "deleted"
                if "volume_name = NULL" in q:
                    self.draws[did]["volume_name"] = None
                self.draws[did]["eligible_labels"] = params[0].obj if hasattr(params[0], "obj") else params[0]
                self.draws[did]["skipped_labels"] = params[1].obj if hasattr(params[1], "obj") else params[1]
            else:
                self.draws[params[0]]["volume_state"] = "deleted"
            return _FakeCur([])
        if q.startswith("UPDATE round_data_draws SET volume_state = 'failed'"):
            did = params[-1]
            self.draws[did]["volume_state"] = "failed"
            if "feedback_invalid_json" in q:
                if len(params) == 5:
                    self.draws[did]["eligible_labels"] = []
                    self.draws[did]["skipped_labels"] = params[0].obj if hasattr(params[0], "obj") else params[0]
                    if params[1]:
                        self.draws[did]["feedback_status"] = "unused"
                        self.draws[did]["feedback_invalid_json"] = params[3].obj if hasattr(params[3], "obj") else params[3]
                elif len(params) == 3:
                    self.draws[did]["eligible_labels"] = []
                    self.draws[did]["skipped_labels"] = params[0].obj if hasattr(params[0], "obj") else params[0]
                    self.draws[did]["feedback_status"] = "unused"
                    self.draws[did]["feedback_invalid_json"] = params[1].obj if hasattr(params[1], "obj") else params[1]
                elif len(params) == 4 and params[0]:
                    self.draws[did]["feedback_status"] = "unused"
                    self.draws[did]["feedback_invalid_json"] = params[2].obj if hasattr(params[2], "obj") else params[2]
            return _FakeCur([])
        if q.startswith("SELECT volume_name FROM round_data_draws"):
            row = self.draws.get(params[0])
            return _FakeCur([row] if row else [])
        if q.startswith("SELECT filename FROM round_data_items"):
            return _FakeCur([{"filename": it["filename"]} for it in self.items if it["draw_id"] == params[0]])
        if q.startswith("UPDATE round_data_items SET feedback_status"):
            for it in self.items:
                if it["draw_id"] == params[1]:
                    it["feedback_status"] = params[0]
            return _FakeCur([])
        if q.startswith("SELECT event_type, filename, at FROM datahive_fetch_log"):
            return _FakeCur(self.fetch_log)
        if q.startswith("INSERT INTO datahive_breach_alerts"):
            self.alerts.append({"findings_count": params[2], "findings_json": params[3].obj})
            return _FakeCur([])
        raise AssertionError(f"unhandled SQL in fake DB: {q}")


def test_standin_round_volume_and_breach_audit_end_to_end(tmp_path: Path):
    recs = _sample_records(10)
    store = standin.StandInStore(recs, api_key="test-key")
    manifest = {
        "labels": ["tuberculosis", "silicosis", "pneumonia", "fibrosis"],
        "data_pool": {"countries": [], "positive_certainty": ["definite", "probable"]},
        "rounds": {"round_sample_size": 6, "min_positives_per_label": 1, "min_negatives_per_label": 1},
    }

    with standin.running_standin(store) as base_url:
        # Bad key gets 401 and logs auth_failed.
        bad = DataHiveClient(base_url, "wrong-key", mode="spec", max_retries=0)
        with pytest.raises(DataHiveError) as exc_info:
            bad.list_files()
        assert exc_info.value.status == 401
        # Clear that intentional auth_failed before the clean run test.
        store.events.clear()

        client = DataHiveClient(base_url, "test-key", mode="spec")
        db = _FakeDB()
        backend = round_volume.LocalDirVolumeBackend(tmp_path / "volumes")
        scratch = tmp_path / "tmpfs-scratch"

        t_start = datetime.now(timezone.utc) - timedelta(seconds=5)
        prepared = round_volume.prepare_and_upload_round_volume(
            db,
            client,
            campaign_id="testnet-cxr-01",
            manifest=manifest,
            round_ordinal=1,
            seed_block=8544000,
            seed_block_hash="0xabc123456789",
            scratch_root=scratch,
            hmac_secret="hmac-secret-test",
            volume_backend=backend,
        )

        # 1. Local tmpfs scratch directory is immediately deleted after upload.
        assert not prepared.scratch_dir.exists()
        assert list(scratch.iterdir()) == []

        # 2. Volume contains ONLY random 32-hex metadata-free .png files — zero labels, zero DataHive IDs, zero PNG metadata.
        from radiant_sdk.png_codec import decode_png_uint16

        vol_files = backend.list_files(prepared.volume_name)
        assert len(vol_files) == 6
        vol_dir = tmp_path / "volumes" / prepared.volume_name
        for fname in vol_files:
            assert round_volume.VOLUME_FILE_RE.fullmatch(fname)
            assert "1.2.840" not in fname
            raw = (vol_dir / fname).read_bytes()
            assert b"SECRET_LABEL" not in raw and b"SECRET_PATIENT" not in raw
            arr = decode_png_uint16(raw)
            assert arr.dtype == np.uint16 and arr.shape == (32, 32)

        # 3. True labels live only in Postgres, and draw policy/params/inputs are persisted for exact replay.
        assert len(db.items) == 6
        assert all(set(it["labels_json"]) == set(manifest["labels"]) for it in db.items)
        draw_row = db.draws[prepared.draw_id]
        assert draw_row["draw_policy"] == draw.DRAW_POLICY_BALANCED
        assert draw_row["draw_policy_params"] == {
            "multi_label_share": draw.DEFAULT_MULTI_LABEL_SHARE,
            "single_label_share": draw.DEFAULT_SINGLE_LABEL_SHARE,
            "normal_reserve_share": draw.DEFAULT_NORMAL_RESERVE_SHARE,
            "skip_doomed_labels": True,
        }
        assert draw_row["draw_inputs_json"] == {
            "manifest_labels": manifest["labels"],
            "sample_size": 6,
            "min_positives": 1,
            "min_negatives": 1,
            "positive_certainty": ["definite", "probable"],
            "countries": [],
            "exclude_sha256s": [],
        }
        # Self-contained audit replay from stored draw row matches staged filenames even after seen_eval_images grew.
        replayed = draw.select_round_studies(
            draw_row["listing_json"],
            draw_seed=draw_row["draw_seed"],
            policy=draw_row["draw_policy"],
            **draw_row["draw_policy_params"],
            **draw_row["draw_inputs_json"],
        )
        assert [c.entry["filename"] for c in replayed.candidates] == [it["filename"] for it in db.items]

        # 4. Feedback & Volume teardown.
        fb = round_volume.report_round_feedback(db, client, prepared.draw_id, status="used")
        assert fb["accepted"] == 6
        round_volume.teardown_round_volume(db, prepared.draw_id, volume_backend=backend)
        assert not backend.volume_exists(prepared.volume_name)
        assert db.draws[prepared.draw_id]["volume_state"] == "deleted"

        # 5. Clean usage audit finds 0 breaches.
        t_end = datetime.now(timezone.utc) + timedelta(seconds=5)
        findings = usage_audit.run_usage_audit(
            db, client, window_from=t_start, window_to=t_end, expected_ip="127.0.0.1"
        )
        assert findings == []
        assert db.alerts == []

        # 6. Served images left /files (only 4 of 10 remain unserved).
        remaining = client.list_all_files()
        assert len(remaining) == 4

        # 7. Plant an unauthorized download from a foreign IP -> breach audit alerts!
        client._request(
            "POST",
            "/_test/plant_event",
            json_body={"type": "downloaded", "filename": recs[0].filename, "ip": "198.51.100.77"},
        )
        t_end2 = datetime.now(timezone.utc) + timedelta(seconds=5)
        breaches = usage_audit.run_usage_audit(
            db, client, window_from=t_start, window_to=t_end2, expected_ip="127.0.0.1"
        )
        codes = {b.code for b in breaches}
        assert "FOREIGN_IP" in codes
        assert "UNEXPECTED_DOWNLOAD" in codes
        assert len(db.alerts) == 1

        # 8. Reset clears served state so same block hash + listing gives identical draw.
        client.reset()
        assert len(client.list_all_files()) == 10


def test_assert_volume_is_label_free_rejects_metadata_files():
    tok = "a" * 32
    round_volume.assert_volume_is_label_free([f"{tok}.png"], {tok})
    with pytest.raises(RuntimeError, match="non-pixel"):
        round_volume.assert_volume_is_label_free([f"{tok}.png", "labels.json"], {tok})


def test_checksum_mismatch_rejected(tmp_path: Path):
    recs = _sample_records(1)
    store = standin.StandInStore(recs, api_key="k")
    with standin.running_standin(store) as base_url:
        client = DataHiveClient(base_url, "k", mode="spec")
        # Corrupt the record's reported sha256 in the stand-in to force a mismatch.
        recs[0].sha256 = "0" * 64
        with pytest.raises(ChecksumMismatchError):
            client.download_image(recs[0].filename)


def test_modal_volume_backend_enforces_v2(monkeypatch, tmp_path: Path):
    import sys
    import types

    calls: list[dict] = []

    class _FakeBatch:
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def put_file(self, _src, _dst):
            pass

    class _FakeVol:
        def batch_upload(self, force=False):
            return _FakeBatch()

        def listdir(self, _path, recursive=False):
            return [types.SimpleNamespace(path="/00000000000000000000000000000001.npy")]

    class _FakeVolumeCls:
        @staticmethod
        def from_name(name, **kw):
            calls.append({"name": name, **kw})
            return _FakeVol()

    fake_modal = types.ModuleType("modal")
    fake_modal.Volume = _FakeVolumeCls  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "modal", fake_modal)

    f = tmp_path / "00000000000000000000000000000001.npy"
    f.write_bytes(b"x")
    backend = round_volume.ModalVolumeBackend(environment_name="prod")
    assert backend.upload_files("v-test", {f.name: f}) == [f.name]
    assert backend.volume_exists("v-test") is True
    assert len(calls) == 3
    assert all(c.get("version") == 2 for c in calls)


def test_multilabel_packing_and_round_quota_warning():
    from campaign.models import round_warnings

    # 6 labels, min_positives=2, min_negatives=2, sample_size=6:
    # Disjoint single-label images alone could satisfy at most 3 labels (3*2=6),
    # whereas preferring co-occurring multi-label studies satisfies all 6 inside 6 images!
    labels = ["a", "b", "c", "d", "e", "f"]
    listing = []
    # 12 single-label decoy images (2 per label)
    for idx, lbl in enumerate(labels):
        for j in range(2):
            listing.append({
                "filename": f"single_{idx}_{j}.png",
                "sha256": f"{idx:02x}{j:02x}" + "0" * 60,
                "country": "ZA",
                "findings": [{"condition": lbl, "certainty": "definite"}],
            })
    # 6 co-occurring multi-label images (2x {a,b,c}, 2x {d,e,f}) + 2 normal negatives -> total 4 pos images cover all 6!
    combos = [("a", "b", "c"), ("a", "b", "c"), ("d", "e", "f"), ("d", "e", "f"), (), ()]
    for k, conds in enumerate(combos):
        listing.append({
            "filename": f"multi_{k}.png",
            "sha256": f"ff{k:02x}" + "1" * 60,
            "country": "ZA",
            "findings": [{"condition": c, "certainty": "definite"} for c in conds] or [{"condition": "normal", "certainty": "definite"}],
        })

    seed = draw.compute_draw_seed("0xdeadbeef", "multi-test", 1)
    sel1 = draw.select_round_studies(
        listing, manifest_labels=labels, draw_seed=seed, sample_size=6, min_positives=2, min_negatives=2
    )
    sel2 = draw.select_round_studies(
        listing, manifest_labels=labels, draw_seed=seed, sample_size=6, min_positives=2, min_negatives=2
    )
    assert sel1.candidates == sel2.candidates  # 100% deterministic
    assert set(sel1.eligible_labels) == set(labels)
    assert sel1.skipped_labels == ()

    # Manifest quota warning check
    assert round_warnings({"round_sample_size": 100, "min_positives_per_label": 20}, ["a", "b", "c", "d"]) == []
    warns = round_warnings({"round_sample_size": 100, "min_positives_per_label": 20}, labels)
    assert len(warns) == 1 and "exceeds round_sample_size" in warns[0]


def _make_listing_entry(idx: int, conds: tuple[str, ...]) -> dict[str, Any]:
    findings = (
        [{"condition": c, "certainty": "definite"} for c in conds]
        if conds
        else [{"condition": "normal", "certainty": "definite"}]
    )
    return {
        "filename": f"study_{idx:05d}.png",
        "sha256": f"{idx:064x}",
        "country": "ZA",
        "findings": findings,
    }


def _study_cardinality(cand: draw.DrawnCandidate) -> int:
    return sum(cand.labels.values())


def test_balanced_draw_4_labels_150_avoids_greedy_skimming():
    labels = ["tuberculosis", "silicosis", "pneumonia", "fibrosis"]
    listing: list[dict[str, Any]] = []
    idx = 0
    # 30 isolated single-label studies per condition (120)
    for lbl in labels:
        for _ in range(30):
            listing.append(_make_listing_entry(idx, (lbl,)))
            idx += 1
    # 20 two-label co-occurring studies + 15 four-label studies (bait that old greedy code skimmed 100%)
    pairs = [
        ("tuberculosis", "fibrosis"),
        ("tuberculosis", "silicosis"),
        ("pneumonia", "fibrosis"),
        ("silicosis", "pneumonia"),
    ]
    for pair in pairs:
        for _ in range(5):
            listing.append(_make_listing_entry(idx, pair))
            idx += 1
    for _ in range(15):
        listing.append(_make_listing_entry(idx, tuple(labels)))
        idx += 1
    # 100 healthy studies
    for _ in range(100):
        listing.append(_make_listing_entry(idx, ()))
        idx += 1

    seed = draw.compute_draw_seed("0x11223344", "testnet-cxr-01", 1)
    sel = draw.select_round_studies(
        listing,
        manifest_labels=labels,
        draw_seed=seed,
        sample_size=150,
        min_positives=15,
        min_negatives=20,
    )
    sel_rev = draw.select_round_studies(
        list(reversed(listing)),
        manifest_labels=labels,
        draw_seed=seed,
        sample_size=150,
        min_positives=15,
        min_negatives=20,
    )
    assert sel.candidates == sel_rev.candidates  # deterministic across input order
    assert len(sel.candidates) == 150
    assert set(sel.eligible_labels) == set(labels)
    assert sel.skipped_labels == ()

    # Every label has both isolated single-label positives (>=7) and co-occurring positives (>=3).
    for lbl in labels:
        single_pos = sum(1 for c in sel.candidates if c.labels[lbl] == 1 and _study_cardinality(c) == 1)
        multi_pos = sum(1 for c in sel.candidates if c.labels[lbl] == 1 and _study_cardinality(c) >= 2)
        assert single_pos >= 7, f"{lbl} got only {single_pos} single-label positives"
        assert multi_pos >= 3, f"{lbl} got only {multi_pos} multi-label positives"

    # Healthy studies are preserved, and 4-label bait is NOT greedily skimmed 100%.
    normals = sum(1 for c in sel.candidates if _study_cardinality(c) == 0)
    four_label = sum(1 for c in sel.candidates if _study_cardinality(c) == 4)
    assert normals >= 22
    assert four_label < 15


def test_balanced_draw_10_labels_150_spreads_cooccurrence_and_keeps_normals():
    labels = [f"cond_{i}" for i in range(10)]
    listing: list[dict[str, Any]] = []
    idx = 0
    # 20 isolated single-label studies per label (200)
    for lbl in labels:
        for _ in range(20):
            listing.append(_make_listing_entry(idx, (lbl,)))
            idx += 1
    # 40 two-label co-occurring studies spread across cyclic pairs
    for k in range(10):
        pair = (labels[k], labels[(k + 1) % 10])
        for _ in range(4):
            listing.append(_make_listing_entry(idx, pair))
            idx += 1
    # 20 three-label co-occurring studies
    for k in range(10):
        triple = (labels[k], labels[(k + 3) % 10], labels[(k + 6) % 10])
        for _ in range(2):
            listing.append(_make_listing_entry(idx, triple))
            idx += 1
    # 60 healthy studies
    for _ in range(60):
        listing.append(_make_listing_entry(idx, ()))
        idx += 1

    seed = draw.compute_draw_seed("0xabcdef01", "cxr-10-cond", 1)
    sel = draw.select_round_studies(
        listing,
        manifest_labels=labels,
        draw_seed=seed,
        sample_size=150,
        min_positives=15,
        min_negatives=20,
    )
    assert len(sel.candidates) == 150
    assert set(sel.eligible_labels) == set(labels)
    assert sel.skipped_labels == ()

    # Every single label (including rarest) gets isolated single-label positives AND co-occurring ones.
    for lbl in labels:
        single_pos = sum(1 for c in sel.candidates if c.labels[lbl] == 1 and _study_cardinality(c) == 1)
        multi_pos = sum(1 for c in sel.candidates if c.labels[lbl] == 1 and _study_cardinality(c) >= 2)
        assert single_pos >= 7, f"{lbl} got only {single_pos} single-label positives"
        assert multi_pos >= 3, f"{lbl} got only {multi_pos} multi-label positives"

    normals = sum(1 for c in sel.candidates if _study_cardinality(c) == 0)
    assert normals >= 22


def test_balanced_draw_fallbacks_when_subpopulations_missing():
    labels = ["tb", "silicosis", "pneumonia", "fibrosis"]
    seed = draw.compute_draw_seed("0x99887766", "fallback-test", 1)

    # 1. Zero healthy (all-zero) studies in DataHive -> all labels still eligible using other diseases as negatives.
    idx = 0
    no_normals: list[dict[str, Any]] = []
    for lbl in labels:
        for _ in range(25):
            no_normals.append(_make_listing_entry(idx, (lbl,)))
            idx += 1
    for _ in range(10):
        no_normals.append(_make_listing_entry(idx, ("tb", "fibrosis")))
        idx += 1
    sel_no_norm = draw.select_round_studies(
        no_normals, manifest_labels=labels, draw_seed=seed, sample_size=100, min_positives=15, min_negatives=20
    )
    assert len(sel_no_norm.candidates) == 100
    assert set(sel_no_norm.eligible_labels) == set(labels)

    # 2. Zero multi-label studies in DataHive -> cleanly degrades to uniform single-label + normals.
    idx = 0
    no_multi: list[dict[str, Any]] = []
    for lbl in labels:
        for _ in range(25):
            no_multi.append(_make_listing_entry(idx, (lbl,)))
            idx += 1
    for _ in range(50):
        no_multi.append(_make_listing_entry(idx, ()))
        idx += 1
    sel_no_multi = draw.select_round_studies(
        no_multi, manifest_labels=labels, draw_seed=seed, sample_size=100, min_positives=15, min_negatives=20
    )
    assert len(sel_no_multi.candidates) == 100
    assert set(sel_no_multi.eligible_labels) == set(labels)
    assert sum(1 for c in sel_no_multi.candidates if _study_cardinality(c) == 0) >= 15

    # 3. Zero single-label studies for silicosis (always co-occurs with tb) -> still eligible via Phase 1c fallback.
    idx = 0
    no_single_silicosis: list[dict[str, Any]] = []
    for lbl in ("tb", "pneumonia", "fibrosis"):
        for _ in range(25):
            no_single_silicosis.append(_make_listing_entry(idx, (lbl,)))
            idx += 1
    for _ in range(20):
        no_single_silicosis.append(_make_listing_entry(idx, ("tb", "silicosis")))
        idx += 1
    for _ in range(40):
        no_single_silicosis.append(_make_listing_entry(idx, ()))
        idx += 1
    sel_no_single = draw.select_round_studies(
        no_single_silicosis, manifest_labels=labels, draw_seed=seed, sample_size=100, min_positives=15, min_negatives=20
    )
    assert set(sel_no_single.eligible_labels) == set(labels)
    assert sel_no_single.label_counts["silicosis"]["pos"] >= 15

    # 3b. Zero single-label studies in the ENTIRE pool (every diseased study is multi-label) -> all labels eligible.
    idx = 0
    all_multi_pool: list[dict[str, Any]] = []
    for pair in (("tb", "silicosis"), ("pneumonia", "fibrosis"), ("tb", "pneumonia"), ("silicosis", "fibrosis")):
        for _ in range(15):
            all_multi_pool.append(_make_listing_entry(idx, pair))
            idx += 1
    for _ in range(40):
        all_multi_pool.append(_make_listing_entry(idx, ()))
        idx += 1
    sel_all_multi = draw.select_round_studies(
        all_multi_pool, manifest_labels=labels, draw_seed=seed, sample_size=100, min_positives=15, min_negatives=20
    )
    assert len(sel_all_multi.candidates) == 100
    assert set(sel_all_multi.eligible_labels) == set(labels)
    assert sum(1 for c in sel_all_multi.candidates if _study_cardinality(c) == 0) >= 15

    # 4. Scarce rare label (< min_positives total in pool) -> does not create phantom deficit for other labels.
    idx = 0
    scarce_pool: list[dict[str, Any]] = []
    for _ in range(4):  # only 4 silicosis studies exist (< 15)
        scarce_pool.append(_make_listing_entry(idx, ("silicosis",)))
        idx += 1
    for lbl in ("tb", "pneumonia", "fibrosis"):
        for _ in range(25):
            scarce_pool.append(_make_listing_entry(idx, (lbl,)))
            idx += 1
    for _ in range(10):
        scarce_pool.append(_make_listing_entry(idx, ("tb", "pneumonia", "fibrosis")))
        idx += 1
    for _ in range(40):
        scarce_pool.append(_make_listing_entry(idx, ()))
        idx += 1
    sel_scarce = draw.select_round_studies(
        scarce_pool, manifest_labels=labels, draw_seed=seed, sample_size=100, min_positives=15, min_negatives=20
    )
    assert set(sel_scarce.eligible_labels) == {"tb", "pneumonia", "fibrosis"}
    assert sel_scarce.skipped_labels == ("silicosis",)
    assert sel_scarce.label_counts["silicosis"]["pos"] == 4

    # 5. Strictly infeasible tight manifest with 0 multi-label studies (10 * 15 > 100)
    #    maximizes eligible labels (floor(100 / 15) = 6) rather than spreading slots thin.
    ten_labels = [f"c{i}" for i in range(10)]
    idx = 0
    infeasible_pool: list[dict[str, Any]] = []
    for lbl in ten_labels:
        for _ in range(20):
            infeasible_pool.append(_make_listing_entry(idx, (lbl,)))
            idx += 1
    sel_infeasible = draw.select_round_studies(
        infeasible_pool, manifest_labels=ten_labels, draw_seed=seed, sample_size=100, min_positives=15, min_negatives=20
    )
    assert len(sel_infeasible.candidates) == 100
    assert len(sel_infeasible.eligible_labels) == 6

    # 6. Share validation rejects out-of-range or overlapping shares.
    with pytest.raises(ValueError, match="multi_label_share"):
        draw.select_round_studies(no_multi, manifest_labels=labels, draw_seed=seed, sample_size=10, min_positives=2, min_negatives=2, multi_label_share=-0.1)
    with pytest.raises(ValueError, match="multi_label_share \\+ single_label_share"):
        draw.select_round_studies(no_multi, manifest_labels=labels, draw_seed=seed, sample_size=10, min_positives=2, min_negatives=2, multi_label_share=0.6, single_label_share=0.5)


def test_balanced_draw_preserves_negative_quotas_in_tight_draws():
    # Exact regression: filename-ordered {a}, {a,b}, {}, {b} with seed="0", sample_size=2, min_pos=min_neg=1.
    labels = ["a", "b"]
    listing = [
        _make_listing_entry(0, ("a",)),
        _make_listing_entry(1, ("a", "b")),
        _make_listing_entry(2, ()),
        _make_listing_entry(3, ("b",)),
    ]
    for seed_hex in ("0", "1", "2", "3", "4", "5", "6", "7"):
        sel = draw.select_round_studies(
            listing, manifest_labels=labels, draw_seed=seed_hex, sample_size=2, min_positives=1, min_negatives=1
        )
        assert len(sel.candidates) == 2
        assert set(sel.eligible_labels) == {"a", "b"}
        assert sel.skipped_labels == ()

    # Even without {b}, negative-quota deficit triggers packing {a,b} + {} so both labels stay eligible.
    listing_no_b = [
        _make_listing_entry(0, ("a",)),
        _make_listing_entry(1, ("a", "b")),
        _make_listing_entry(2, ()),
    ]
    for seed_hex in ("0", "1", "2", "3"):
        sel2 = draw.select_round_studies(
            listing_no_b, manifest_labels=labels, draw_seed=seed_hex, sample_size=2, min_positives=1, min_negatives=1
        )
        assert len(sel2.candidates) == 2
        assert set(sel2.eligible_labels) == {"a", "b"}
        assert sel2.skipped_labels == ()


def test_balanced_draw_isolated_target_takes_precedence_over_soft_normal_reserve():
    # Two labels, sample_size=16, min_positives=10, min_negatives=5 (default shares 0.20 / 0.50 / 0.15):
    # single_target=5 takes precedence over the 2-study soft normal reserve, yielding
    # 5 AB + 5 A-only + 5 B-only + 1 normal instead of 6 AB + 4 A-only + 4 B-only + 2 normal.
    labels = ["a", "b"]
    listing: list[dict[str, Any]] = []
    idx = 0
    for _ in range(10):
        listing.append(_make_listing_entry(idx, ("a", "b")))
        idx += 1
    for lbl in labels:
        for _ in range(10):
            listing.append(_make_listing_entry(idx, (lbl,)))
            idx += 1
    for _ in range(10):
        listing.append(_make_listing_entry(idx, ()))
        idx += 1

    sel = draw.select_round_studies(
        listing, manifest_labels=labels, draw_seed="0", sample_size=16, min_positives=10, min_negatives=5
    )
    assert len(sel.candidates) == 16
    assert set(sel.eligible_labels) == {"a", "b"}
    for lbl in labels:
        single_pos = sum(1 for c in sel.candidates if c.labels[lbl] == 1 and _study_cardinality(c) == 1)
        assert single_pos == 5
    assert sum(1 for c in sel.candidates if _study_cardinality(c) == 0) == 1


def test_balanced_draw_infeasible_multilabel_preserves_sequential_completion():
    # Exact regression: 3 AB + 3 CD, sample_size=4, min_positives=3, min_negatives=1.
    # All 4 labels cannot fit (max 8 label hits < 12 needed); sequential completion makes 2 eligible instead of 0.
    labels = ["a", "b", "c", "d"]
    listing = [
        _make_listing_entry(0, ("a", "b")),
        _make_listing_entry(1, ("a", "b")),
        _make_listing_entry(2, ("a", "b")),
        _make_listing_entry(3, ("c", "d")),
        _make_listing_entry(4, ("c", "d")),
        _make_listing_entry(5, ("c", "d")),
    ]
    sel = draw.select_round_studies(
        listing, manifest_labels=labels, draw_seed="0", sample_size=4, min_positives=3, min_negatives=1
    )
    assert len(sel.candidates) == 4
    assert len(sel.eligible_labels) == 2


def test_balanced_draw_preserves_isolated_floor_after_incidental_cooccurrence():
    # Exact regression: hub label 'a' reaches 15 positives incidentally during Phase 1a-ii
    # via 3 pairs with each of b..f; Phase 1b must still grant 'a' its 7 isolated singles when slots allow.
    labels = ["a", "b", "c", "d", "e", "f"]
    listing: list[dict[str, Any]] = []
    idx = 0
    for lbl in labels:
        for _ in range(30):
            listing.append(_make_listing_entry(idx, (lbl,)))
            idx += 1
    for partner in labels[1:]:
        for _ in range(10):
            listing.append(_make_listing_entry(idx, ("a", partner)))
            idx += 1
    for _ in range(1000):
        listing.append(_make_listing_entry(idx, ()))
        idx += 1

    sel = draw.select_round_studies(
        listing, manifest_labels=labels, draw_seed="0", sample_size=150, min_positives=15, min_negatives=20
    )
    assert len(sel.candidates) == 150
    assert set(sel.eligible_labels) == set(labels)
    for lbl in labels:
        single_pos = sum(1 for c in sel.candidates if c.labels[lbl] == 1 and _study_cardinality(c) == 1)
        multi_pos = sum(1 for c in sel.candidates if c.labels[lbl] == 1 and _study_cardinality(c) >= 2)
        assert single_pos >= 7, f"{lbl} got only {single_pos} single-label positives"
        assert multi_pos >= 3, f"{lbl} got only {multi_pos} multi-label positives"


def test_draw_policy_replay_legacy_greedy_v1_and_balanced_v2():
    labels = ["a", "b"]
    listing = [
        _make_listing_entry(0, ("a", "b")),
        _make_listing_entry(1, ("a", "b")),
        _make_listing_entry(2, ("a",)),
        _make_listing_entry(3, ("a",)),
        _make_listing_entry(4, ("b",)),
        _make_listing_entry(5, ("b",)),
        _make_listing_entry(6, ()),
        _make_listing_entry(7, ()),
    ]
    seed = draw.compute_draw_seed("0xfeedbeef", "replay-test", 1)

    legacy = draw.select_round_studies(
        listing,
        manifest_labels=labels,
        draw_seed=seed,
        sample_size=6,
        min_positives=2,
        min_negatives=2,
        policy=draw.DRAW_POLICY_LEGACY,
    )
    assert legacy.policy == "greedy-v1"
    assert legacy.policy_params == {}
    # Legacy greedy selector packs both co-occurring studies first.
    assert _study_cardinality(legacy.candidates[0]) == 2
    assert _study_cardinality(legacy.candidates[1]) == 2

    balanced = draw.select_round_studies(
        listing,
        manifest_labels=labels,
        draw_seed=seed,
        sample_size=6,
        min_positives=2,
        min_negatives=2,
    )
    assert balanced.policy == "balanced-v2"
    assert balanced.policy_params == {
        "multi_label_share": draw.DEFAULT_MULTI_LABEL_SHARE,
        "single_label_share": draw.DEFAULT_SINGLE_LABEL_SHARE,
        "normal_reserve_share": draw.DEFAULT_NORMAL_RESERVE_SHARE,
    }
    # Replaying balanced-v2 with stored policy + params reproduces bit-for-bit.
    replayed = draw.select_round_studies(
        listing,
        manifest_labels=labels,
        draw_seed=seed,
        sample_size=6,
        min_positives=2,
        min_negatives=2,
        policy=balanced.policy,
        **balanced.policy_params,
    )
    assert replayed.candidates == balanced.candidates

    with pytest.raises(ValueError, match="unsupported draw policy"):
        draw.select_round_studies(
            listing, manifest_labels=labels, draw_seed=seed, sample_size=6, min_positives=2, min_negatives=2, policy="v99"
        )


def test_hard_deficit_preserves_feasible_isolated_floors():
    # Exact regression: labels a..f, 8 slots, min_positives=2, single_target=1.
    # ABDE covers 4 unmet labels vs ABC's 3, but picking ABDE makes the 6 isolated singletons
    # impossible (c and f both still need a non-singleton positive in 1 slot). Must prefer ABC + DEF + 6 singles.
    labels = ["a", "b", "c", "d", "e", "f"]
    listing = [
        _make_listing_entry(0, ("a", "b", "d", "e")),
        _make_listing_entry(1, ("a", "b", "c")),
        _make_listing_entry(2, ("d", "e", "f")),
        _make_listing_entry(3, ("a",)),
        _make_listing_entry(4, ("b",)),
        _make_listing_entry(5, ("d",)),
        _make_listing_entry(6, ("e",)),
        _make_listing_entry(7, ("c",)),
        _make_listing_entry(8, ("c",)),
        _make_listing_entry(9, ("f",)),
        _make_listing_entry(10, ("f",)),
    ]
    for seed_hex in ("0", "1", "2", "3", "4"):
        sel = draw.select_round_studies(
            listing, manifest_labels=labels, draw_seed=seed_hex, sample_size=8, min_positives=2, min_negatives=1
        )
        assert len(sel.candidates) == 8
        assert set(sel.eligible_labels) == set(labels)
        for lbl in labels:
            single_pos = sum(1 for c in sel.candidates if c.labels[lbl] == 1 and _study_cardinality(c) == 1)
            assert single_pos >= 1, f"seed={seed_hex} {lbl} missed isolated floor"


def test_isolated_pick_credited_for_negative_quota_it_supplies():
    # Exact regression: labels a..d, sample_size=5, min_positives=2, min_negatives=1, seed="3".
    # Filename-ordered: ABC, ABD, A, BC, BC, BD, BD, {}.
    # After ABD and ABC, A supplies b's negative itself, leaving 2 slots for BC and BD.
    labels = ["a", "b", "c", "d"]
    listing = [
        _make_listing_entry(0, ("a", "b", "c")),
        _make_listing_entry(1, ("a", "b", "d")),
        _make_listing_entry(2, ("a",)),
        _make_listing_entry(3, ("b", "c")),
        _make_listing_entry(4, ("b", "c")),
        _make_listing_entry(5, ("b", "d")),
        _make_listing_entry(6, ("b", "d")),
        _make_listing_entry(7, ()),
    ]
    sel = draw.select_round_studies(
        listing, manifest_labels=labels, draw_seed="3", sample_size=5, min_positives=2, min_negatives=1
    )
    assert len(sel.candidates) == 5
    assert set(sel.eligible_labels) == set(labels)
    assert sum(1 for c in sel.candidates if c.labels["a"] == 1 and _study_cardinality(c) == 1) == 1


def test_tight_draw_checks_joint_completion_for_all_remaining_quotas():
    # Exact regression: labels a..e, sample_size=3, min_positives=1, min_negatives=1, seed="8".
    # Filename-ordered masks: BE, A, A, ABD, D, BE, ABC, AE, B, CD, C.
    # After ABC, ABD must be rejected because no single remaining study has e=1, a=0, b=0 simultaneously.
    labels = ["a", "b", "c", "d", "e"]
    masks = [
        ("b", "e"),
        ("a",),
        ("a",),
        ("a", "b", "d"),
        ("d",),
        ("b", "e"),
        ("a", "b", "c"),
        ("a", "e"),
        ("b",),
        ("c", "d"),
        ("c",),
    ]
    listing = [_make_listing_entry(i, m) for i, m in enumerate(masks)]
    for seed_hex in ("0", "1", "2", "3", "4", "5", "6", "7", "8", "9"):
        sel = draw.select_round_studies(
            listing, manifest_labels=labels, draw_seed=seed_hex, sample_size=3, min_positives=1, min_negatives=1
        )
        assert len(sel.candidates) == 3
        assert set(sel.eligible_labels) == set(labels), f"seed={seed_hex} skipped {sel.skipped_labels}"


def test_campaign_negative_reserve_prefers_explicitly_normal_studies():
    # Active findings outside campaign labels map to all-zero vectors; Step 2b should prefer
    # explicitly finding-free (normal) studies first when topping up the soft reserve.
    labels = ["tb", "fibrosis"]
    listing: list[dict[str, Any]] = []
    idx = 0
    for lbl in labels:
        for _ in range(10):
            listing.append(_make_listing_entry(idx, (lbl,)))
            idx += 1
    # 5 explicitly normal studies + 20 studies with an active non-campaign finding ("cardiomegaly")
    for _ in range(5):
        listing.append(_make_listing_entry(idx, ()))
        idx += 1
    for _ in range(20):
        listing.append(_make_listing_entry(idx, ("cardiomegaly",)))
        idx += 1

    sel = draw.select_round_studies(
        listing, manifest_labels=labels, draw_seed="0", sample_size=25, min_positives=5, min_negatives=5
    )
    normal_selected = sum(
        1
        for c in sel.candidates
        if any(f.get("condition") == "normal" for f in c.entry.get("findings", []))
    )
    # normal_reserve = round(25 * 0.15) = 4 -> all 4 reserved slots come from explicitly normal studies.
    assert normal_selected >= 4


def test_possible_findings_excluded_from_preferred_normal_pool_but_kept_in_fallback():
    # Exact regression: possible finding first in filename order, explicit normal second,
    # seed="0", zero quota minima, sample_size=1, normal_reserve_share=1.0 -> must pick explicit normal.
    listing = [
        {
            "filename": "study_00000.png",
            "sha256": "0" * 64,
            "country": "ZA",
            "findings": [{"condition": "pneumonia", "certainty": "possible"}],
        },
        {
            "filename": "study_00001.png",
            "sha256": "1" * 64,
            "country": "ZA",
            "findings": [{"condition": "normal", "certainty": "definite"}],
        },
    ]
    sel = draw.select_round_studies(
        listing,
        manifest_labels=["tuberculosis", "pneumonia"],
        draw_seed="0",
        sample_size=1,
        min_positives=0,
        min_negatives=0,
        normal_reserve_share=1.0,
    )
    assert [c.entry["filename"] for c in sel.candidates] == ["study_00001.png"]

    # When no explicit normal exists, possible-finding studies remain in the fallback campaign-negative pool.
    sel_fallback = draw.select_round_studies(
        [listing[0]],
        manifest_labels=["tuberculosis", "pneumonia"],
        draw_seed="0",
        sample_size=1,
        min_positives=0,
        min_negatives=1,
        normal_reserve_share=1.0,
    )
    assert [c.entry["filename"] for c in sel_fallback.candidates] == ["study_00000.png"]
    assert set(sel_fallback.eligible_labels) == {"tuberculosis", "pneumonia"}


def test_can_complete_quotas_returns_none_on_node_budget_exhaustion(monkeypatch):
    # A tight non-trivial state that hits the node cutoff must return None (unproven), NOT True.
    # Labels a..d (4), 2 slots, need pos=[1,1,1,1], neg=[1,1,1,1], masks={ab:1, cd:1, ac:1, bd:1}
    masks = {0b0011: 1, 0b1100: 1, 0b0101: 1, 0b1010: 1}
    assert draw._can_complete_quotas(4, [1, 1, 1, 1], [1, 1, 1, 1], 2, masks, max_nodes=0) is None
    assert draw._can_complete_quotas(4, [1, 1, 1, 1], [1, 1, 1, 1], 2, masks, max_nodes=16) is True

    # Ensure _filter_feasible_by_mask does not admit a candidate whose search returns None (unproven):
    # mock _can_complete_quotas so mask {a,b,d} returns None while {c,d} returns True.
    real_fn = draw._can_complete_quotas

    def _mock_unproven(num_labels, pos_needs, neg_needs, rem_slots, avail_masks, **kw):
        # If ABD (0b01011) was just picked after ABC (0b00111), simulate budget exhaustion (None).
        if rem_slots == 1 and pos_needs == [0, 0, 0, 0, 1] and neg_needs == [1, 1, 0, 0, 0]:
            return None
        return real_fn(num_labels, pos_needs, neg_needs, rem_slots, avail_masks, **kw)

    monkeypatch.setattr(draw, "_can_complete_quotas", _mock_unproven)
    labels = ["a", "b", "c", "d", "e"]
    masks_list = [
        ("b", "e"), ("a",), ("a",), ("a", "b", "d"), ("d",),
        ("b", "e"), ("a", "b", "c"), ("a", "e"), ("b",), ("c", "d"), ("c",),
    ]
    listing = [_make_listing_entry(i, m) for i, m in enumerate(masks_list)]
    sel = draw.select_round_studies(
        listing, manifest_labels=labels, draw_seed="8", sample_size=3, min_positives=1, min_negatives=1
    )
    assert set(sel.eligible_labels) == set(labels)


def test_round_volume_persists_intersecting_exclusions_and_overrides_for_replay(tmp_path: Path):
    recs = _sample_records(6)
    store = standin.StandInStore(recs, api_key="k")
    manifest = {
        "labels": ["tuberculosis", "silicosis"],
        "data_pool": {"countries": [], "positive_certainty": ["definite", "probable"]},
        "rounds": {"round_sample_size": 100, "min_positives_per_label": 15, "min_negatives_per_label": 20},
    }
    with standin.running_standin(store) as base_url:
        db = _FakeDB()
        # Pre-seed seen_eval_images with 1 hash from the listing AND 1 unrelated historical hash.
        pre_seen_in_listing = recs[0].sha256
        unrelated_old_hash = "f" * 64
        db.seen.add(pre_seen_in_listing)
        db.seen.add(unrelated_old_hash)

        client = DataHiveClient(base_url, "k", mode="spec")
        backend = round_volume.LocalDirVolumeBackend(tmp_path / "vols")
        prepared = round_volume.prepare_and_upload_round_volume(
            db,
            client,
            campaign_id="testnet-cxr-01",
            manifest=manifest,
            round_ordinal=1,
            seed_block=10,
            seed_block_hash="0x12345678",
            scratch_root=tmp_path / "scratch",
            hmac_secret="sec",
            sample_size_override=3,
            min_positives_override=1,
            min_negatives_override=1,
            volume_backend=backend,
        )
        draw_row = db.draws[prepared.draw_id]
        # Only the intersecting exclusion hash and the effective overrides are persisted (separate from policy_params).
        assert draw_row["draw_inputs_json"]["exclude_sha256s"] == [pre_seen_in_listing]
        assert unrelated_old_hash not in draw_row["draw_inputs_json"]["exclude_sha256s"]
        assert draw_row["draw_inputs_json"]["sample_size"] == 3
        assert draw_row["draw_inputs_json"]["min_positives"] == 1
        assert draw_row["draw_inputs_json"]["min_negatives"] == 1
        assert "sample_size" not in draw_row["draw_policy_params"]

        # Simulate later draws adding more hashes to seen_eval_images; replay using stored draw_inputs_json stays exact.
        db.seen.update(r.sha256 for r in recs)
        replayed = draw.select_round_studies(
            draw_row["listing_json"],
            draw_seed=draw_row["draw_seed"],
            policy=draw_row["draw_policy"],
            **draw_row["draw_policy_params"],
            **draw_row["draw_inputs_json"],
        )
        assert [c.entry["filename"] for c in replayed.candidates] == [it["filename"] for it in db.items]
        assert all(c.entry["sha256"] != pre_seen_in_listing for c in replayed.candidates)


def test_decode_strip_uint16_rejects_decompression_bomb(monkeypatch):
    arr = np.full((32, 32), 100, dtype=np.uint16)
    raw_png = _make_16bit_png(arr)
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 16)
    with pytest.raises(adapter.InvalidImageError, match="cannot decode PNG"):
        adapter.decode_strip_uint16(raw_png)


def test_download_image_retries_presigned_5xx_and_request_exception(monkeypatch):
    import requests as req_lib

    recs = _sample_records(1)
    store = standin.StandInStore(recs, api_key="k")
    monkeypatch.setattr("data.datahive_client.time.sleep", lambda _s: None)
    with standin.running_standin(store) as base_url:
        client = DataHiveClient(base_url, "k", mode="spec", max_retries=3)
        real_get = client._blob_session.get
        calls = {"n": 0, "urls": []}

        class _FakeResp:
            status_code = 503
            text = "storage overloaded"
            headers: dict[str, str] = {}
            content = b""

        def flaky_get(url, **kw):
            calls["n"] += 1
            calls["urls"].append(url)
            if calls["n"] == 1:
                return _FakeResp()
            if calls["n"] == 2:
                raise req_lib.ConnectionError("reset by peer")
            return real_get(url, **kw)

        monkeypatch.setattr(client._blob_session, "get", flaky_get)
        dl = client.download_image(recs[0].filename)
        assert dl.data == recs[0].png_bytes
        assert dl.attempts == 3
        assert len(set(calls["urls"])) == 3  # fresh presigned URL on every retry


def test_modal_volume_exists_only_swallows_not_found(monkeypatch):
    import sys
    import types

    class _NotFound(Exception):
        pass

    class _AuthErr(Exception):
        pass

    exc_to_raise: list[Exception] = [_NotFound("gone")]

    class _FakeVol:
        def listdir(self, _p):
            raise exc_to_raise[0]

    class _FakeVolumeCls:
        @staticmethod
        def from_name(name, **kw):
            return _FakeVol()

    fake_modal = types.ModuleType("modal")
    fake_modal.Volume = _FakeVolumeCls  # type: ignore[attr-defined]
    fake_modal.exception = types.SimpleNamespace(NotFoundError=_NotFound)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "modal", fake_modal)

    backend = round_volume.ModalVolumeBackend()
    assert backend.volume_exists("missing-vol") is False

    exc_to_raise[0] = _AuthErr("invalid token")
    with pytest.raises(_AuthErr):
        backend.volume_exists("unreachable-vol")


def test_round_volume_handles_per_image_network_error_and_logs_intents_first(tmp_path: Path):
    import requests as req_lib

    recs = _sample_records(4)
    store = standin.StandInStore(recs, api_key="k")
    manifest = {
        "labels": ["tuberculosis", "silicosis"],
        "data_pool": {"countries": [], "positive_certainty": ["definite", "probable"]},
        "rounds": {"round_sample_size": 4, "min_positives_per_label": 1, "min_negatives_per_label": 1},
    }
    with standin.running_standin(store) as base_url:
        db = _FakeDB()
        backend = round_volume.LocalDirVolumeBackend(tmp_path / "vols")
        intent_counts_seen_during_download: list[int] = []

        class _FlakyClient(DataHiveClient):
            def clone(self):
                return _FlakyClient(self.base_url, self.api_key, mode=self.mode, max_retries=0)

            def download_image(self, filename: str, *, expected_sha256: str | None = None):
                intent_counts_seen_during_download.append(
                    sum(1 for e in db.fetch_log if e["event_type"] == "downloaded")
                )
                if filename == recs[0].filename:
                    raise req_lib.Timeout("timed out")
                return super().download_image(filename, expected_sha256=expected_sha256)

        client = _FlakyClient(base_url, "k", mode="spec", max_retries=0)
        prepared = round_volume.prepare_and_upload_round_volume(
            db,
            client,
            campaign_id="testnet-cxr-01",
            manifest=manifest,
            round_ordinal=1,
            seed_block=1,
            seed_block_hash="0x1234",
            scratch_root=tmp_path / "scratch",
            hmac_secret="sec",
            volume_backend=backend,
        )
        # Intent rows for all 4 candidates were logged before downloads started.
        assert intent_counts_seen_during_download and all(c == 4 for c in intent_counts_seen_during_download)
        # The 1 timed-out image became invalid; the other 3 succeeded.
        assert prepared.item_count == 3
        assert len(prepared.invalid_files) == 1
        assert prepared.invalid_files[0]["filename"] == recs[0].filename


def test_round_volume_cleanup_deletes_volume_even_when_db_update_fails(tmp_path: Path):
    recs = _sample_records(2)
    store = standin.StandInStore(recs, api_key="k")
    manifest = {
        "labels": ["tuberculosis"],
        "data_pool": {"countries": [], "positive_certainty": ["definite", "probable"]},
        "rounds": {"round_sample_size": 2, "min_positives_per_label": 0, "min_negatives_per_label": 0},
    }
    order: list[str] = []

    class _FailingDB(_FakeDB):
        def execute(self, sql: str, params=()):
            q = " ".join(sql.split())
            if q.startswith("INSERT INTO round_data_items"):
                raise RuntimeError("db connection dropped")
            if q.startswith("UPDATE round_data_draws SET volume_state = 'failed'"):
                order.append("db_failed_update")
                raise RuntimeError("db still down")
            return super().execute(sql, params)

    class _TrackingBackend(round_volume.LocalDirVolumeBackend):
        def delete_volume(self, volume_name: str) -> None:
            order.append("delete_volume")
            super().delete_volume(volume_name)

    with standin.running_standin(store) as base_url:
        client = DataHiveClient(base_url, "k", mode="spec")
        db = _FailingDB()
        backend = _TrackingBackend(tmp_path / "vols")
        with pytest.raises(RuntimeError, match="db connection dropped"):
            round_volume.prepare_and_upload_round_volume(
                db,
                client,
                campaign_id="testnet-cxr-01",
                manifest=manifest,
                round_ordinal=1,
                seed_block=1,
                seed_block_hash="0x5678",
                scratch_root=tmp_path / "scratch",
                hmac_secret="sec",
                volume_backend=backend,
            )
        # delete_volume ran BEFORE the failing DB update and purged the uploaded volume.
        assert order == ["delete_volume", "db_failed_update"]
        assert list((tmp_path / "vols").iterdir()) == []


def test_decode_strip_rejects_decompression_bomb_warning(monkeypatch):
    import warnings
    from PIL import Image

    raw_png = _make_16bit_png(np.full((16, 16), 99, dtype=np.uint16))

    def _warn_open(*_a, **_kw):
        warnings.warn("Image size exceeds limit", Image.DecompressionBombWarning)
        raise AssertionError("warning should have been turned into an error")

    monkeypatch.setattr("data.adapter.Image.open", _warn_open)
    with pytest.raises(adapter.InvalidImageError, match="cannot decode PNG"):
        adapter.decode_strip_uint16(raw_png)


def test_datahive_client_enforces_https_on_base_and_presigned_hops(monkeypatch):
    import requests as req_lib

    with pytest.raises(ValueError, match="https://"):
        DataHiveClient("http://api.datahive.example/api", "secret-key")

    client = DataHiveClient("https://api.datahive.example/api", "secret-key", max_retries=0)
    monkeypatch.setattr(
        client,
        "get_file_url",
        lambda _fname: {"url": "http://storage.datahive.example/img.png", "sha256": None},
    )
    with pytest.raises(ValueError, match="https://"):
        client.download_image("img.png")

    # HTTPS presigned URL redirecting to HTTP is also rejected before following.
    class _RedirectResp:
        status_code = 302
        headers = {"Location": "http://storage.datahive.example/downgraded.png"}
        text = ""
        content = b""

    monkeypatch.setattr(
        client,
        "get_file_url",
        lambda _fname: {"url": "https://storage.datahive.example/img.png", "sha256": None},
    )
    monkeypatch.setattr(client._blob_session, "get", lambda _url, **_kw: _RedirectResp())
    with pytest.raises(ValueError, match="https://"):
        client.download_image("img.png")


def test_datahive_client_rejects_conflicting_listing_and_url_sha256(monkeypatch):
    client = DataHiveClient("https://api.datahive.example/api", "secret-key", max_retries=0)
    monkeypatch.setattr(
        client,
        "get_file_url",
        lambda _fname: {"url": "https://storage.datahive.example/img.png", "sha256": "b" * 64},
    )
    with pytest.raises(ChecksumMismatchError, match="conflicts with listing sha256"):
        client.download_image("img.png", expected_sha256="a" * 64)


def test_round_volume_recomputes_eligible_labels_and_persists_all_invalid_feedback(tmp_path: Path):
    # 4 images: 2 TB positives + 2 negatives; min_positives=2 -> if 1 TB positive fails download,
    # TB drops to 1 positive (< 2) and must move from eligible_labels to skipped_labels!
    recs = [
        standin.StandInRecord("pos0.png", _make_16bit_png(np.full((16, 16), 10, dtype=np.uint16)), [{"condition": "tuberculosis", "certainty": "definite"}]),
        standin.StandInRecord("pos1.png", _make_16bit_png(np.full((16, 16), 20, dtype=np.uint16)), [{"condition": "tuberculosis", "certainty": "definite"}]),
        standin.StandInRecord("neg0.png", _make_16bit_png(np.full((16, 16), 30, dtype=np.uint16)), [{"condition": "normal", "certainty": "definite"}]),
        standin.StandInRecord("neg1.png", _make_16bit_png(np.full((16, 16), 40, dtype=np.uint16)), [{"condition": "normal", "certainty": "definite"}]),
    ]
    store = standin.StandInStore(recs, api_key="k")
    manifest = {
        "labels": ["tuberculosis"],
        "data_pool": {"countries": [], "positive_certainty": ["definite", "probable"]},
        "rounds": {"round_sample_size": 4, "min_positives_per_label": 2, "min_negatives_per_label": 1},
    }

    with standin.running_standin(store) as base_url:
        db = _FakeDB()
        backend = round_volume.LocalDirVolumeBackend(tmp_path / "vols1")

        class _DropOnePos(DataHiveClient):
            def clone(self):
                return _DropOnePos(self.base_url, self.api_key, mode=self.mode, max_retries=0)

            def download_image(self, filename: str, *, expected_sha256: str | None = None):
                if filename == "pos0.png":
                    raise DataHiveError(500, "corrupt upstream")
                return super().download_image(filename, expected_sha256=expected_sha256)

        prepared = round_volume.prepare_and_upload_round_volume(
            db,
            _DropOnePos(base_url, "k", mode="spec", max_retries=0),
            campaign_id="testnet-cxr-01",
            manifest=manifest,
            round_ordinal=1,
            seed_block=1,
            seed_block_hash="0xaaaa",
            scratch_root=tmp_path / "scratch1",
            hmac_secret="sec",
            volume_backend=backend,
        )
        assert prepared.eligible_labels == ()
        assert prepared.skipped_labels == ("tuberculosis",)
        assert prepared.volume_name == ""
        assert prepared.volume_files == ()
        assert db.draws[prepared.draw_id]["eligible_labels"] == []
        assert db.draws[prepared.draw_id]["skipped_labels"] == ["tuberculosis"]
        assert db.draws[prepared.draw_id]["volume_state"] == "deleted"
        assert db.draws[prepared.draw_id]["volume_name"] is None
        # P2-1: invalid_files must be persisted atomically at draw commit so a mid-round crash
        # never drops corrupt/transient-5xx files from DataHive /feedback.
        assert db.draws[prepared.draw_id]["feedback_invalid_json"] == [
            {"filename": "pos0.png", "status": "unused"}
        ]
        # Post-decode void must neither upload a Modal Volume nor blacklist unseen valid images.
        assert list((tmp_path / "vols1").iterdir()) == []
        assert db.seen == set()
        assert len(db.items) == 3

        # When ALL images fail download/decode, invalid_files are persisted on round_data_draws for retry!
        store.reset()
        db2 = _FakeDB()
        backend2 = round_volume.LocalDirVolumeBackend(tmp_path / "vols2")

        class _DropAll(DataHiveClient):
            def clone(self):
                return _DropAll(self.base_url, self.api_key, mode=self.mode, max_retries=0)

            def download_image(self, filename: str, *, expected_sha256: str | None = None):
                raise DataHiveError(500, "broken png")

        with pytest.raises(RuntimeError, match="downloaded images were invalid"):
            round_volume.prepare_and_upload_round_volume(
                db2,
                _DropAll(base_url, "k", mode="spec", max_retries=0),
                campaign_id="testnet-cxr-01",
                manifest=manifest,
                round_ordinal=2,
                seed_block=2,
                seed_block_hash="0xbbbb",
                scratch_root=tmp_path / "scratch2",
                hmac_secret="sec",
                volume_backend=backend2,
            )
        assert db2.draws[1]["volume_state"] == "failed"
        assert db2.draws[1]["feedback_status"] == "unused"
        assert len(db2.draws[1]["feedback_invalid_json"]) == 4

        # When a concurrent reaper tears down the draw (volume_state='deleted') before
        # upload commit, round_data_items rolls back AND a separate recovery transaction
        # persists the finalized per-file unused payload while keeping volume_state='deleted'.
        store.reset()

        class _ReapedDrawDB(_FakeDB):
            def __init__(self) -> None:
                super().__init__()
                self._snapshot: list[dict[str, Any]] | None = None

            @contextlib.contextmanager
            def transaction(self):
                self._snapshot = list(self.items)
                try:
                    yield
                except Exception:
                    self.items = self._snapshot
                    raise

            def execute(self, sql: str, params=()):
                q = " ".join(sql.split())
                if q.startswith("UPDATE round_data_draws SET volume_state = 'uploaded'"):
                    did = params[-1]
                    # Simulate concurrent reaper having already marked draw deleted.
                    self.draws[did]["volume_state"] = "deleted"
                    cur = _FakeCur([])
                    cur.rowcount = 0
                    return cur
                if q.startswith("UPDATE round_data_draws SET feedback_status = 'unused', feedback_invalid_json = %s"):
                    raw_fb, did = params
                    self.draws[did]["feedback_status"] = "unused"
                    self.draws[did]["feedback_invalid_json"] = raw_fb.obj if hasattr(raw_fb, "obj") else raw_fb
                    return _FakeCur([])
                return super().execute(sql, params)

        db3 = _ReapedDrawDB()
        backend3 = round_volume.LocalDirVolumeBackend(tmp_path / "vols3")
        with pytest.raises(RuntimeError, match="torn down before volume upload committed"):
            round_volume.prepare_and_upload_round_volume(
                db3,
                DataHiveClient(base_url, "k", mode="spec", max_retries=0),
                campaign_id="testnet-cxr-01",
                manifest=manifest,
                round_ordinal=3,
                seed_block=3,
                seed_block_hash="0xcccc",
                scratch_root=tmp_path / "scratch3",
                hmac_secret="sec",
                volume_backend=backend3,
            )
        assert db3.items == []  # happy-path transaction rolled back
        assert db3.draws[1]["volume_state"] == "deleted"  # reaper's deleted state preserved
        assert db3.draws[1]["feedback_status"] == "unused"
        assert len(db3.draws[1]["feedback_invalid_json"]) == 4
        assert all(item["status"] == "unused" for item in db3.draws[1]["feedback_invalid_json"])


def test_prepare_round_logs_partial_listing_attempts_for_usage_audit(tmp_path: Path):
    recs = _sample_records(6)
    store = standin.StandInStore(recs, api_key="k")
    manifest = {
        "labels": ["tuberculosis", "silicosis", "pneumonia", "fibrosis"],
        "data_pool": {"countries": [], "positive_certainty": ["definite", "probable"]},
        "rounds": {"round_sample_size": 4, "min_positives_per_label": 1, "min_negatives_per_label": 1},
    }

    with standin.running_standin(store) as base_url:
        t_start = datetime.now(timezone.utc) - timedelta(seconds=5)

        class _AbortOnPage2Client(DataHiveClient):
            def list_all_files(self, *, date=None, condition=None, country=None, page_size=500):
                return super().list_all_files(date=date, condition=condition, country=country, page_size=2)

            def list_files(self, *, date=None, condition=None, country=None, page=1, page_size=500):
                if page == 2:
                    raise DataHiveError(503, "transient error on page 2")
                return super().list_files(date=date, condition=condition, country=country, page=page, page_size=page_size)

        db = _FakeDB()
        client = _AbortOnPage2Client(base_url, "k", mode="spec", max_retries=0)
        with pytest.raises(DataHiveError, match="transient error on page 2"):
            round_volume.prepare_and_upload_round_volume(
                db,
                client,
                campaign_id="testnet-cxr-01",
                manifest=manifest,
                round_ordinal=1,
                seed_block=1,
                seed_block_hash="0xdddd",
                scratch_root=tmp_path / "scratch-partial",
                hmac_secret="sec",
                volume_backend=round_volume.LocalDirVolumeBackend(tmp_path / "vols-partial"),
            )

        listed_rows = [r for r in db.fetch_log if r["event_type"] == "listed"]
        assert len(listed_rows) == 1
        assert listed_rows[0]["detail"]["aborted"] is True

        t_end = datetime.now(timezone.utc) + timedelta(seconds=5)
        findings = usage_audit.run_usage_audit(
            db,
            DataHiveClient(base_url, "k", mode="spec", max_retries=0),
            window_from=t_start,
            window_to=t_end,
            expected_ip="127.0.0.1",
        )
        assert findings == []
        assert db.alerts == []


def test_min_normal_studies_hard_floor_reserves_slots_and_voids_zero_normal_pool(tmp_path: Path):
    labels = ["tuberculosis", "silicosis", "pneumonia", "fibrosis"]

    def _mk(i: int, conds: list[str]) -> dict:
        return {
            "filename": f"img_{i:04d}.png",
            "sha256": f"{i:064x}",
            "country": "US",
            "date": "2026-12-16",
            "findings": [{"condition": c, "certainty": "definite", "status": "active"} for c in conds],
        }

    # 1) Zero-normal pool MUST void all labels (eligible_labels == ()) when min_normal_studies=35.
    no_norm_listing = []
    idx = 0
    for lbl in labels:
        for _ in range(30):
            no_norm_listing.append(_mk(idx, [lbl]))
            idx += 1
    sel_zero = draw.select_round_studies(
        no_norm_listing,
        manifest_labels=labels,
        draw_seed="a" * 64,
        sample_size=100,
        min_positives=15,
        min_negatives=50,
        normal_reserve_share=0.4,
        fill_mode="normal_first",
        min_normal_studies=35,
    )
    assert sel_zero.eligible_labels == ()
    assert sel_zero.skipped_labels == tuple(labels)
    assert sel_zero.policy_params["min_normal_studies"] == 35

    # 2) Tight pool where disjoint positives (4*15=60) + min_normal_studies=45 > 100,
    #    requiring multi-label packing so >= 45 normal studies are still seated.
    tight_listing = [_mk(i, ["normal"]) for i in range(50)]
    idx = 50
    for lbl in labels:
        for _ in range(25):
            tight_listing.append(_mk(idx, [lbl]))
            idx += 1
    for c1, c2 in (("tuberculosis", "silicosis"), ("pneumonia", "fibrosis")):
        for _ in range(20):
            tight_listing.append(_mk(idx, [c1, c2]))
            idx += 1
    sel_tight = draw.select_round_studies(
        tight_listing,
        manifest_labels=labels,
        draw_seed="b" * 64,
        sample_size=100,
        min_positives=15,
        min_negatives=50,
        normal_reserve_share=0.4,
        fill_mode="normal_first",
        min_normal_studies=45,
    )
    chosen_normals = sum(1 for c in sel_tight.candidates if all(c.labels[l] == 0 for l in labels))
    assert chosen_normals >= 45
    assert sel_tight.eligible_labels == tuple(labels)

    # Replay using stored policy_params stays bit-for-bit identical.
    replayed = draw.select_round_studies(
        tight_listing,
        manifest_labels=labels,
        draw_seed="b" * 64,
        sample_size=100,
        min_positives=15,
        min_negatives=50,
        policy=sel_tight.policy,
        **sel_tight.policy_params,
    )
    assert [c.entry["filename"] for c in replayed.candidates] == [c.entry["filename"] for c in sel_tight.candidates]

    # 3) Post-decode enforcement in round_volume: if normal scans fail decode and drop below
    #    min_normal_studies, eligible_labels must recompute to ().
    recs = [
        standin.StandInRecord(
            filename="pos_tb.png",
            png_bytes=_make_16bit_png(np.full((8, 8), 10, dtype=np.uint16)),
            findings=[{"condition": "tuberculosis", "certainty": "definite", "status": "active"}],
        ),
        standin.StandInRecord(
            filename="norm_good.png",
            png_bytes=_make_16bit_png(np.full((8, 8), 20, dtype=np.uint16)),
            findings=[{"condition": "normal", "certainty": "definite", "status": "active"}],
        ),
        standin.StandInRecord(
            filename="norm_corrupt.png",
            png_bytes=b"not-a-valid-png",
            findings=[{"condition": "normal", "certainty": "definite", "status": "active"}],
        ),
    ]
    store = standin.StandInStore(recs, api_key="k")
    mf = {
        "labels": ["tuberculosis"],
        "data_pool": {"countries": [], "positive_certainty": ["definite", "probable"]},
        "rounds": {
            "round_sample_size": 3,
            "min_positives_per_label": 1,
            "min_negatives_per_label": 1,
            "sampling": {"policy": "balanced-v2", "fill_mode": "normal_first", "min_normal_studies": 2},
        },
    }
    with standin.running_standin(store) as base_url:
        db = _FakeDB()
        prepared = round_volume.prepare_and_upload_round_volume(
            db,
            DataHiveClient(base_url, "k", mode="spec"),
            campaign_id="testnet-cxr-01",
            manifest=mf,
            round_ordinal=1,
            seed_block=5,
            seed_block_hash="0xeeee",
            scratch_root=tmp_path / "scratch-norm-floor",
            hmac_secret="sec",
            volume_backend=round_volume.LocalDirVolumeBackend(tmp_path / "vols-norm-floor"),
        )
        assert prepared.item_count == 2
        assert prepared.eligible_labels == ()
        assert prepared.skipped_labels == ("tuberculosis",)
        assert prepared.volume_name == ""
        assert prepared.volume_files == ()
        assert db.draws[prepared.draw_id]["volume_state"] == "deleted"
        assert db.draws[prepared.draw_id]["volume_name"] is None
        assert len(db.draws[prepared.draw_id]["feedback_invalid_json"]) == 1
        assert db.draws[prepared.draw_id]["feedback_invalid_json"][0]["filename"] == "norm_corrupt.png"
        assert db.draws[prepared.draw_id]["feedback_invalid_json"][0]["status"] == "invalid"
        assert db.seen == set()
        assert list((tmp_path / "vols-norm-floor").iterdir()) == []


def test_void_round_preserves_unseen_pool_pre_download_and_post_decode(tmp_path: Path):
    """H-1 regression: pre-download and post-decode no-eligible-labels voids must not
    download unnecessarily, upload Modal Volumes, or permanently blacklist images in
    seen_eval_images — allowing the same valid studies to be drawn once the pool recovers."""
    pos_rec = standin.StandInRecord(
        filename="pos_tb.png",
        png_bytes=_make_16bit_png(np.full((8, 8), 10, dtype=np.uint16)),
        findings=[{"condition": "tuberculosis", "certainty": "definite", "status": "active"}],
    )
    norm1_rec = standin.StandInRecord(
        filename="norm_1.png",
        png_bytes=_make_16bit_png(np.full((8, 8), 20, dtype=np.uint16)),
        findings=[{"condition": "normal", "certainty": "definite", "status": "active"}],
    )
    norm2_rec = standin.StandInRecord(
        filename="norm_2.png",
        png_bytes=_make_16bit_png(np.full((8, 8), 30, dtype=np.uint16)),
        findings=[{"condition": "normal", "certainty": "definite", "status": "active"}],
    )
    corrupt_norm_rec = standin.StandInRecord(
        filename="norm_corrupt.png",
        png_bytes=b"not-a-valid-png",
        findings=[{"condition": "normal", "certainty": "definite", "status": "active"}],
    )
    mf = {
        "labels": ["tuberculosis"],
        "data_pool": {"countries": [], "positive_certainty": ["definite", "probable"]},
        "rounds": {
            "round_sample_size": 3,
            "min_positives_per_label": 1,
            "min_negatives_per_label": 1,
            "sampling": {"policy": "balanced-v2", "fill_mode": "normal_first", "min_normal_studies": 2},
        },
    }

    # 1) Pre-download void: only 1 normal available (< min_normal_studies=2).
    #    Must perform 0 image downloads, 0 Modal uploads, 0 seen_eval_images inserts, 0 round_data_items.
    db = _FakeDB()
    backend = round_volume.LocalDirVolumeBackend(tmp_path / "vols-pre")
    store_short = standin.StandInStore([pos_rec, norm1_rec], api_key="k")
    download_calls = 0

    class _CountingClient(DataHiveClient):
        def clone(self):
            return _CountingClient(self.base_url, self.api_key, mode=self.mode, max_retries=0)

        def download_image(self, filename: str, *, expected_sha256: str | None = None):
            nonlocal download_calls
            download_calls += 1
            return super().download_image(filename, expected_sha256=expected_sha256)

    with standin.running_standin(store_short) as base_url:
        prep_pre = round_volume.prepare_and_upload_round_volume(
            db,
            _CountingClient(base_url, "k", mode="spec", max_retries=0),
            campaign_id="testnet-cxr-02",
            manifest=mf,
            round_ordinal=1,
            seed_block=10,
            seed_block_hash="0x1111",
            scratch_root=tmp_path / "scratch-pre",
            hmac_secret="sec",
            volume_backend=backend,
        )
        assert download_calls == 0
        assert prep_pre.eligible_labels == ()
        assert prep_pre.skipped_labels == ("tuberculosis",)
        assert prep_pre.item_count == 0
        assert prep_pre.invalid_files == ()
        assert prep_pre.volume_name == ""
        assert prep_pre.volume_files == ()
        assert not prep_pre.scratch_dir.exists()
        assert db.items == []
        assert db.seen == set()
        assert db.draws[prep_pre.draw_id]["volume_state"] == "deleted"
        assert db.draws[prep_pre.draw_id]["volume_name"] is None
        assert list((tmp_path / "vols-pre").iterdir()) == []
        assert [e["event_type"] for e in db.fetch_log] == ["listed"]
        # teardown_round_volume is a clean no-op when volume_name is NULL.
        assert round_volume.teardown_round_volume(db, prep_pre.draw_id, volume_backend=backend) == ""

    # 2) Post-decode void: 2 normals listed, 1 corrupt -> drops below min_normal_studies=2.
    #    Valid downloaded items stay out of seen_eval_images and are returned via /feedback unused.
    store_corrupt = standin.StandInStore([pos_rec, norm1_rec, corrupt_norm_rec], api_key="k")
    with standin.running_standin(store_corrupt) as base_url:
        client_corrupt = DataHiveClient(base_url, "k", mode="spec", max_retries=0)
        prep_post = round_volume.prepare_and_upload_round_volume(
            db,
            client_corrupt,
            campaign_id="testnet-cxr-02",
            manifest=mf,
            round_ordinal=2,
            seed_block=11,
            seed_block_hash="0x2222",
            scratch_root=tmp_path / "scratch-post",
            hmac_secret="sec",
            volume_backend=backend,
        )
        assert prep_post.eligible_labels == ()
        assert prep_post.item_count == 2
        assert len(prep_post.invalid_files) == 1
        assert prep_post.invalid_files[0]["filename"] == "norm_corrupt.png"
        assert prep_post.volume_name == ""
        assert prep_post.volume_files == ()
        assert db.draws[prep_post.draw_id]["volume_state"] == "deleted"
        assert db.draws[prep_post.draw_id]["volume_name"] is None
        assert db.seen == set()
        assert list((tmp_path / "vols-pre").iterdir()) == []

        fb = round_volume.report_round_feedback(
            db, client_corrupt, prep_post.draw_id, status="unused", invalid_files=prep_post.invalid_files
        )
        assert fb["accepted"] == 3
        # Valid studies reported 'unused' so DataHive returns them; corrupt study reported 'invalid'.
        assert {f["filename"]: f["status"] for f in store_corrupt.feedback} == {
            "pos_tb.png": "unused",
            "norm_1.png": "unused",
            "norm_corrupt.png": "invalid",
        }

    # 3) Once a 2nd clean normal arrives, round 3 reuses pos_tb.png and norm_1.png cleanly!
    store_ready = standin.StandInStore([pos_rec, norm1_rec, norm2_rec], api_key="k")
    with standin.running_standin(store_ready) as base_url:
        prep_ok = round_volume.prepare_and_upload_round_volume(
            db,
            DataHiveClient(base_url, "k", mode="spec", max_retries=0),
            campaign_id="testnet-cxr-02",
            manifest=mf,
            round_ordinal=3,
            seed_block=12,
            seed_block_hash="0x3333",
            scratch_root=tmp_path / "scratch-ok",
            hmac_secret="sec",
            volume_backend=backend,
        )
        assert prep_ok.eligible_labels == ("tuberculosis",)
        assert prep_ok.item_count == 3
        assert prep_ok.volume_name != ""
        assert backend.volume_exists(prep_ok.volume_name)
        # seen_eval_images is deferred until completed round settlement (not written at upload time).
        assert db.seen == set()
        inserted = round_volume.record_seen_eval_images(db, prep_ok.draw_id)
        assert inserted == 3
        assert len(db.seen) == 3
        # Idempotent on repeat call (ON CONFLICT DO NOTHING).
        assert round_volume.record_seen_eval_images(db, prep_ok.draw_id) == 0
        r3_filenames = {it["filename"] for it in db.items if it["draw_id"] == prep_ok.draw_id}
        assert r3_filenames == {"pos_tb.png", "norm_1.png", "norm_2.png"}


def test_prepare_round_volume_empty_pool_takes_pre_download_void_fast_path(tmp_path: Path) -> None:
    """When DataHive /files returns zero usable candidates, fast-path void cleanly instead of raising."""
    mf = {
        "labels": ["tuberculosis", "silicosis"],
        "data_pool": {"countries": [], "positive_certainty": ["definite", "probable"]},
        "rounds": {
            "round_sample_size": 3,
            "min_positives_per_label": 1,
            "min_negatives_per_label": 1,
            "sampling": {"policy": "balanced-v2", "fill_mode": "normal_first", "min_normal_studies": 2},
        },
    }
    db = _FakeDB()
    backend = round_volume.LocalDirVolumeBackend(tmp_path / "vols-empty")
    store = standin.StandInStore([], api_key="k")
    with standin.running_standin(store) as base_url:
        prep = round_volume.prepare_and_upload_round_volume(
            db,
            DataHiveClient(base_url, "k", mode="spec", max_retries=0),
            campaign_id="testnet-cxr-02",
            manifest=mf,
            round_ordinal=1,
            seed_block=10,
            seed_block_hash="0x1111",
            scratch_root=tmp_path / "scratch-empty",
            hmac_secret="sec",
            volume_backend=backend,
        )
        assert prep.eligible_labels == ()
        assert prep.skipped_labels == tuple(mf["labels"])
        assert prep.item_count == 0
        assert prep.volume_name == ""
        assert prep.volume_files == ()
        assert db.draws[prep.draw_id]["volume_state"] == "deleted"
        assert db.draws[prep.draw_id]["volume_name"] is None
        assert db.items == []
        assert db.seen == set()
        assert list((tmp_path / "vols-empty").iterdir()) == []


def test_draw_m6_skips_doomed_labels_in_steps_1c_and_2() -> None:
    """M-6 regression: doomed labels (pool cannot meet min_positives or min_negatives) must
    be skipped in Steps 1c and 2 so they never consume slots before normal-first fill."""
    listing: list[dict[str, Any]] = []
    # Label A viable (5 positives), Label B doomed (only 2 positives < min_positives=5), plus 15 normals.
    for i in range(5):
        listing.append({
            "filename": f"a_{i}.png",
            "findings": [{"condition": "tuberculosis", "certainty": "definite", "status": "active"}],
        })
    for i in range(2):
        listing.append({
            "filename": f"b_{i}.png",
            "findings": [{"condition": "silicosis", "certainty": "definite", "status": "active"}],
        })
    for i in range(15):
        listing.append({
            "filename": f"n_{i}.png",
            "findings": [{"condition": "normal", "certainty": "definite", "status": "active"}],
        })
    # Historical balanced-v2 replay (skip_doomed_labels=False default) preserves merge-base picks.
    sel_legacy = draw.select_round_studies(
        listing,
        manifest_labels=["tuberculosis", "silicosis"],
        draw_seed="a" * 64,
        sample_size=20,
        min_positives=5,
        min_negatives=5,
        policy="balanced-v2",
        fill_mode="normal_first",
        normal_reserve_share=0.4,
        min_normal_studies=10,
    )
    assert "skip_doomed_labels" not in sel_legacy.policy_params
    assert sum(1 for c in sel_legacy.candidates if c.entry["filename"].startswith("b_")) == 2

    # With skip_doomed_labels=True (and unweighted), 0 slots are wasted on doomed silicosis.
    sel = draw.select_round_studies(
        listing,
        manifest_labels=["tuberculosis", "silicosis"],
        draw_seed="a" * 64,
        sample_size=20,
        min_positives=5,
        min_negatives=5,
        policy="balanced-v2",
        fill_mode="normal_first",
        normal_reserve_share=0.4,
        min_normal_studies=10,
        skip_doomed_labels=True,
    )
    assert sel.eligible_labels == ("tuberculosis",)
    assert sel.policy_params.get("skip_doomed_labels") is True
    picked_names = {c.entry["filename"] for c in sel.candidates}
    assert not any(name.startswith("b_") for name in picked_names), picked_names

    # With skip_doomed_labels=True AND require_other_negatives=True (stratified weighting),
    # Step 2a reserves 1 silicosis study as tuberculosis's other-disease negative so the
    # feasible round stays eligible instead of voiding!
    sel_strat = draw.select_round_studies(
        listing,
        manifest_labels=["tuberculosis", "silicosis"],
        draw_seed="a" * 64,
        sample_size=20,
        min_positives=5,
        min_negatives=5,
        policy="balanced-v2",
        fill_mode="normal_first",
        normal_reserve_share=0.4,
        min_normal_studies=10,
        require_other_negatives=True,
        skip_doomed_labels=True,
    )
    assert sel_strat.eligible_labels == ("tuberculosis",)
    assert sel_strat.policy_params.get("require_other_negatives") is True
    assert sel_strat.policy_params.get("skip_doomed_labels") is True
    assert sum(1 for c in sel_strat.candidates if c.entry["filename"].startswith("b_")) == 1
    # Replay via persisted policy + policy_params reproduces bit-for-bit.
    sel_strat_replay = draw.select_round_studies(
        listing,
        manifest_labels=["tuberculosis", "silicosis"],
        draw_seed="a" * 64,
        sample_size=20,
        min_positives=5,
        min_negatives=5,
        policy=sel_strat.policy,
        **sel_strat.policy_params,
    )
    assert [c.entry["filename"] for c in sel_strat_replay.candidates] == [
        c.entry["filename"] for c in sel_strat.candidates
    ]

    # Legacy greedy-v1 also honors require_other_negatives=True and records it in policy_params.
    legacy_listing = [
        {"filename": "tb_0.png", "findings": [{"condition": "tuberculosis", "certainty": "definite", "status": "active"}]},
        {"filename": "n_0.png", "findings": [{"condition": "normal", "certainty": "definite", "status": "active"}]},
        {"filename": "n_1.png", "findings": [{"condition": "normal", "certainty": "definite", "status": "active"}]},
    ]
    sel_g1 = draw.select_round_studies(
        legacy_listing,
        manifest_labels=["tuberculosis", "silicosis"],
        draw_seed="b" * 64,
        sample_size=3,
        min_positives=1,
        min_negatives=2,
        policy="greedy-v1",
        require_other_negatives=True,
    )
    assert sel_g1.eligible_labels == ()
    assert sel_g1.policy_params == {"require_other_negatives": True}


def test_m7_stratified_negative_weight_requires_other_negatives_pre_and_post_decode(tmp_path: Path) -> None:
    """M-7 regression: on multi-label campaigns with healthy_negative_weight active, labels with
    n_other == 0 (no other-disease negatives) must not be marked eligible (prevents silent collapse
    to unweighted scoring), both at draw time and after post-decode rejections."""
    mf = {
        "labels": ["tuberculosis", "silicosis"],
        "data_pool": {"countries": [], "positive_certainty": ["definite", "probable"]},
        "scoring_rule": {"healthy_negative_weight": 0.55},
        "rounds": {
            "round_sample_size": 4,
            "min_positives_per_label": 1,
            "min_negatives_per_label": 2,
            "sampling": {"policy": "balanced-v2", "fill_mode": "normal_first", "min_normal_studies": 1},
        },
    }
    tb_rec = standin.StandInRecord(
        filename="tb_1.png",
        png_bytes=_make_16bit_png(np.full((8, 8), 100, dtype=np.uint16)),
        findings=[{"condition": "tuberculosis", "certainty": "definite", "status": "active"}],
    )
    norm1_rec = standin.StandInRecord(
        filename="norm_1.png",
        png_bytes=_make_16bit_png(np.full((8, 8), 200, dtype=np.uint16)),
        findings=[{"condition": "normal", "certainty": "definite", "status": "active"}],
    )
    norm2_rec = standin.StandInRecord(
        filename="norm_2.png",
        png_bytes=_make_16bit_png(np.full((8, 8), 300, dtype=np.uint16)),
        findings=[{"condition": "normal", "certainty": "definite", "status": "active"}],
    )
    corrupt_sil_rec = standin.StandInRecord(
        filename="sil_corrupt.png",
        png_bytes=b"not-a-valid-png",
        findings=[{"condition": "silicosis", "certainty": "definite", "status": "active"}],
    )

    # 1) Draw-time: zero silicosis studies -> tuberculosis has n_other == 0 -> pre-download void!
    db = _FakeDB()
    backend = round_volume.LocalDirVolumeBackend(tmp_path / "vols-m7")
    store_no_other = standin.StandInStore([tb_rec, norm1_rec, norm2_rec], api_key="k")
    with standin.running_standin(store_no_other) as base_url:
        prep_pre = round_volume.prepare_and_upload_round_volume(
            db,
            DataHiveClient(base_url, "k", mode="spec", max_retries=0),
            campaign_id="testnet-cxr-02",
            manifest=mf,
            round_ordinal=1,
            seed_block=10,
            seed_block_hash="0x1111",
            scratch_root=tmp_path / "scratch-m7-pre",
            hmac_secret="sec",
            volume_backend=backend,
        )
        assert prep_pre.eligible_labels == ()
        assert prep_pre.item_count == 0
        assert db.draws[prep_pre.draw_id]["volume_state"] == "deleted"

    # 2) Post-decode: lone silicosis study is corrupt -> tuberculosis loses its only other-disease negative!
    store_corrupt_other = standin.StandInStore([tb_rec, norm1_rec, norm2_rec, corrupt_sil_rec], api_key="k")
    with standin.running_standin(store_corrupt_other) as base_url:
        prep_post = round_volume.prepare_and_upload_round_volume(
            db,
            DataHiveClient(base_url, "k", mode="spec", max_retries=0),
            campaign_id="testnet-cxr-02",
            manifest=mf,
            round_ordinal=2,
            seed_block=11,
            seed_block_hash="0x2222",
            scratch_root=tmp_path / "scratch-m7-post",
            hmac_secret="sec",
            volume_backend=backend,
        )
        assert prep_post.eligible_labels == ()
        assert prep_post.item_count == 3
        assert db.draws[prep_post.draw_id]["volume_state"] == "deleted"


def test_m8_transient_5xx_blob_errors_reported_unused_and_served_filenames_recovered(tmp_path: Path) -> None:
    """M-8 regression:
    1) A served presigned URL whose blob download fails with HTTP 503 or requests.Timeout must
       be reported as status='unused' (never permanently quarantined as 'invalid').
    2) If an unexpected error aborts preparation after some URLs were served, served_filenames
       ensures every served file is persisted as 'unused' in recovery_feedback.
    """
    import hashlib
    from types import SimpleNamespace
    from data.datahive_client import DataHiveError

    mf = {
        "labels": ["tuberculosis"],
        "data_pool": {"countries": [], "positive_certainty": ["definite", "probable"]},
        "rounds": {
            "round_sample_size": 3,
            "min_positives_per_label": 1,
            "min_negatives_per_label": 1,
            "sampling": {"policy": "balanced-v2", "fill_mode": "normal_first", "min_normal_studies": 1},
        },
    }
    good_png = _make_16bit_png(np.full((8, 8), 100, dtype=np.uint16))
    good_sha = hashlib.sha256(good_png).hexdigest()
    listing = [
        {"filename": "tb_ok.png", "sha256": good_sha, "findings": [{"condition": "tuberculosis", "certainty": "definite", "status": "active"}]},
        {"filename": "norm_ok.png", "sha256": hashlib.sha256(_make_16bit_png(np.full((8, 8), 200, dtype=np.uint16))).hexdigest(), "findings": [{"condition": "normal", "certainty": "definite", "status": "active"}]},
        {"filename": "norm_503.png", "sha256": "c" * 64, "findings": [{"condition": "normal", "certainty": "definite", "status": "active"}]},
    ]
    norm_ok_png = _make_16bit_png(np.full((8, 8), 200, dtype=np.uint16))

    class _FakeTransientClient:
        mode = "spec"

        def __init__(self) -> None:
            self.last_url_served: bool | None = None
            self.last_url_http_attempts = 1
            self.last_blob_http_attempts = 1
            self.last_download_attempts = 1
            self.posted: list[list[dict[str, str]]] = []

        def clone(self):
            return _FakeTransientClient()

        def list_all_files(self, **_kw):
            return list(listing)

        def download_image(self, filename: str, expected_sha256: str | None = None):
            self.last_url_served = True
            if filename == "norm_503.png":
                raise DataHiveError(503, "CDN 503 temporary outage")
            data = good_png if filename == "tb_ok.png" else norm_ok_png
            return SimpleNamespace(data=data, sha256=hashlib.sha256(data).hexdigest())

        def post_feedback(self, payload):
            self.posted.append(list(payload))
            return {"accepted": len(payload)}

    db = _FakeDB()
    backend = round_volume.LocalDirVolumeBackend(tmp_path / "vols-m8")
    cli = _FakeTransientClient()
    prep = round_volume.prepare_and_upload_round_volume(
        db,
        cli,  # type: ignore[arg-type]
        campaign_id="testnet-cxr-02",
        manifest=mf,
        round_ordinal=1,
        seed_block=10,
        seed_block_hash="0x1111",
        scratch_root=tmp_path / "scratch-m8",
        hmac_secret="sec",
        volume_backend=backend,
    )
    assert prep.eligible_labels == ("tuberculosis",)
    assert prep.invalid_files == ({"filename": "norm_503.png", "status": "unused"},)
    fb = round_volume.report_round_feedback(db, cli, prep.draw_id, status="used", invalid_files=prep.invalid_files)  # type: ignore[arg-type]
    assert fb["accepted"] == 3
    by_name = {item["filename"]: item for item in cli.posted[0]}
    assert by_name["norm_503.png"] == {"filename": "norm_503.png", "status": "unused"}
    assert by_name["tb_ok.png"]["status"] == "used"
    assert by_name["norm_ok.png"]["status"] == "used"

    # 2) Unexpected exception (e.g. AttributeError on null /url JSON) escaping after
    #    last_url_served=True still records fname in served_filenames -> recovery_feedback!
    class _FakeAttrErrorClient(_FakeTransientClient):
        def clone(self):
            return _FakeAttrErrorClient()

        def download_image(self, filename: str, expected_sha256: str | None = None):
            self.last_url_served = True
            if filename == "norm_503.png":
                raise AttributeError("'NoneType' object has no attribute 'get'")
            data = good_png if filename == "tb_ok.png" else norm_ok_png
            return SimpleNamespace(data=data, sha256=hashlib.sha256(data).hexdigest())

    db2 = _FakeDB()
    cli2 = _FakeAttrErrorClient()
    with pytest.raises(AttributeError):
        round_volume.prepare_and_upload_round_volume(
            db2,
            cli2,  # type: ignore[arg-type]
            campaign_id="testnet-cxr-02",
            manifest=mf,
            round_ordinal=2,
            seed_block=11,
            seed_block_hash="0x2222",
            scratch_root=tmp_path / "scratch-m8-attr",
            hmac_secret="sec",
            volume_backend=backend,
        )
    rec = db2.draws[1]["feedback_invalid_json"]
    assert rec is not None
    rec_by_name = {item["filename"]: item["status"] for item in rec}
    assert rec_by_name["norm_503.png"] == "unused"


def test_round_volume_quota_overrides_apply_post_download(tmp_path: Path) -> None:
    """PR #94 CodeRabbit regression: min_positives_override / min_negatives_override / min_normals_override
    must govern post-download eligibility (used by scripts/r5_gate.py) instead of voiding against manifest quotas."""
    recs = [
        standin.StandInRecord("tb_1.png", _make_16bit_png(np.full((8, 8), 10, dtype=np.uint16)), [{"condition": "tuberculosis", "certainty": "definite"}]),
        standin.StandInRecord("norm_1.png", _make_16bit_png(np.full((8, 8), 20, dtype=np.uint16)), [{"condition": "normal", "certainty": "definite"}]),
    ]
    store = standin.StandInStore(recs, api_key="k")
    manifest = {
        "labels": ["tuberculosis", "silicosis", "pneumonia", "fibrosis"],
        "data_pool": {"countries": [], "positive_certainty": ["definite", "probable"]},
        "scoring_rule": {"name": "weighted_quality_speed_cost_v2", "min_crown_quality": 0.4},
        "rounds": {
            "round_sample_size": 100,
            "min_positives_per_label": 20,
            "min_negatives_per_label": 20,
            "sampling": {"policy": "balanced-v2", "fill_mode": "normal_first", "min_normal_studies": 35},
        },
    }
    with standin.running_standin(store) as base_url:
        db = _FakeDB()
        backend = round_volume.LocalDirVolumeBackend(tmp_path / "vols-override")
        prepared = round_volume.prepare_and_upload_round_volume(
            db,
            DataHiveClient(base_url, "k", mode="spec", max_retries=0),
            campaign_id="testnet-cxr-002",
            manifest=manifest,
            round_ordinal=1,
            seed_block=1,
            seed_block_hash="0xaaaa",
            scratch_root=tmp_path / "scratch-override",
            hmac_secret="sec",
            sample_size_override=2,
            min_positives_override=1,
            min_negatives_override=1,
            min_normals_override=0,
            volume_backend=backend,
        )
        assert prepared.eligible_labels == ("tuberculosis",)
        assert prepared.volume_name != ""
        assert db.draws[prepared.draw_id]["volume_state"] == "uploaded"



