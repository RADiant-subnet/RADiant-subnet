"""Unit tests for round_volume 1.0.0-draft.3 feedback safety and retry logging."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from data import round_volume, standin
from data.datahive_client import DataHiveClient, DataHiveError
from tests.data.test_datahive_r5 import _FakeDB, _make_16bit_png


def test_round_volume_omits_unserved_url_failures_from_invalid_feedback(tmp_path: Path):
    recs = [
        standin.StandInRecord("1.2.1.png", _make_16bit_png(np.full((16, 16), 10, dtype=np.uint16)), [{"condition": "tuberculosis", "certainty": "definite"}]),
        standin.StandInRecord("1.2.2.png", b"not-a-valid-png", [{"condition": "tuberculosis", "certainty": "definite"}]),
        standin.StandInRecord("1.2.3.png", _make_16bit_png(np.full((16, 16), 30, dtype=np.uint16)), [{"condition": "normal", "certainty": "definite"}]),
        standin.StandInRecord("1.2.4.png", _make_16bit_png(np.full((16, 16), 40, dtype=np.uint16)), [{"condition": "normal", "certainty": "definite"}]),
    ]
    store = standin.StandInStore(recs, api_key="k")
    manifest = {
        "labels": ["tuberculosis"],
        "data_pool": {"countries": [], "positive_certainty": ["definite", "probable"]},
        "rounds": {"round_sample_size": 4, "min_positives_per_label": 1, "min_negatives_per_label": 1},
    }

    with standin.running_standin(store) as base_url:
        class _FailOneUrl(DataHiveClient):
            def clone(self):
                return _FailOneUrl(self.base_url, self.api_key, mode=self.mode, max_retries=0)

            def get_file_url(self, filename: str):
                if filename == "1.2.4.png":
                    raise DataHiveError(404, '{"error":"File not found."}')
                return super().get_file_url(filename)

        db = _FakeDB()
        backend = round_volume.LocalDirVolumeBackend(tmp_path / "vols")
        prepared = round_volume.prepare_and_upload_round_volume(
            db,
            _FailOneUrl(base_url, "k", mode="spec", max_retries=0),
            campaign_id="testnet-cxr-01",
            manifest=manifest,
            round_ordinal=1,
            seed_block=1,
            seed_block_hash="0x1111",
            scratch_root=tmp_path / "scratch",
            hmac_secret="sec",
            volume_backend=backend,
        )
        assert prepared.item_count == 2
        assert [f["filename"] for f in prepared.invalid_files] == ["1.2.2.png"]
        assert prepared.invalid_files[0]["status"] == "invalid"
        assert prepared.invalid_files[0]["reason"]

        store.reset()
        db_unserved = _FakeDB()

        class _AllDailyLimit(DataHiveClient):
            def clone(self):
                return _AllDailyLimit(self.base_url, self.api_key, mode=self.mode, max_retries=0)

            def get_file_url(self, filename: str):
                raise DataHiveError(429, '{"error":"Daily download limit reached."}')

        with pytest.raises(RuntimeError, match="downloaded images were invalid"):
            round_volume.prepare_and_upload_round_volume(
                db_unserved,
                _AllDailyLimit(base_url, "k", mode="spec", max_retries=0),
                campaign_id="testnet-cxr-01",
                manifest=manifest,
                round_ordinal=2,
                seed_block=2,
                seed_block_hash="0x2222",
                scratch_root=tmp_path / "scratch2",
                hmac_secret="sec",
                volume_backend=round_volume.LocalDirVolumeBackend(tmp_path / "vols2"),
            )
        assert db_unserved.draws[1]["volume_state"] == "failed"
        assert db_unserved.draws[1].get("feedback_status") is None


def test_report_round_feedback_deduplicates_normalizes_reason_and_chunks():
    db = _FakeDB()
    db.items = [{"draw_id": 1, "filename": f"1.2.{i}.png"} for i in range(1005)]
    sent_batches: list[list[dict[str, str]]] = []

    class _FakeClient:
        def post_feedback(self, files):
            sent_batches.append(list(files))
            return {"accepted": len(files)}

    resp = round_volume.report_round_feedback(
        db,
        _FakeClient(),
        1,
        status="used",
        invalid_files=[
            {"filename": "1.2.0.png", "status": "invalid", "reason": "dup should be ignored"},
            {"filename": "1.2.9999.png", "status": "invalid", "reason": "   "},
            {"filename": "1.2.9998.png", "status": "invalid", "reason": "x" * 700},
            {"filename": "1.2.9998.png", "status": "invalid", "reason": "second dup"},
        ],
    )
    assert resp == {"accepted": 1007}
    assert [len(b) for b in sent_batches] == [1000, 7]
    by_name = {item["filename"]: item for b in sent_batches for item in b}
    assert by_name["1.2.0.png"] == {"filename": "1.2.0.png", "status": "used"}
    assert by_name["1.2.9999.png"] == {"filename": "1.2.9999.png", "status": "invalid", "reason": "invalid image"}
    assert len(by_name["1.2.9998.png"]["reason"]) == 500


def test_round_volume_uses_client_serve_phase_and_http_retry_counters(tmp_path: Path, monkeypatch):
    """Verify real DataHiveClient last_url_served & HTTP attempt counters end-to-end.

    - /url 200 followed by blob 403 -> served=True -> reported as invalid.
    - /url 503 exhausted -> served=False -> omitted from invalid_files.
    - /files 503 then 200 -> 2 listed rows recorded in datahive_fetch_log.
    """
    monkeypatch.setattr("data.datahive_client.time.sleep", lambda _s: None)
    recs = [
        standin.StandInRecord("1.2.1.png", _make_16bit_png(np.full((16, 16), 10, dtype=np.uint16)), [{"condition": "tuberculosis", "certainty": "definite"}]),
        standin.StandInRecord("1.2.2.png", _make_16bit_png(np.full((16, 16), 20, dtype=np.uint16)), [{"condition": "tuberculosis", "certainty": "definite"}]),
        standin.StandInRecord("1.2.3.png", _make_16bit_png(np.full((16, 16), 30, dtype=np.uint16)), [{"condition": "normal", "certainty": "definite"}]),
        standin.StandInRecord("1.2.4.png", _make_16bit_png(np.full((16, 16), 40, dtype=np.uint16)), [{"condition": "normal", "certainty": "definite"}]),
    ]
    store = standin.StandInStore(recs, api_key="k")
    manifest = {
        "labels": ["tuberculosis"],
        "data_pool": {"countries": [], "positive_certainty": ["definite", "probable"]},
        "rounds": {"round_sample_size": 4, "min_positives_per_label": 1, "min_negatives_per_label": 1},
    }

    with standin.running_standin(store) as base_url:
        list_calls = {"n": 0}

        class _FakeResp:
            def __init__(self, status_code: int, text: str) -> None:
                self.status_code = status_code
                self.text = text
                self.headers: dict[str, str] = {}
                self.content = b""

        class _PhaseClient(DataHiveClient):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                orig_req = self._session.request
                orig_blob_get = self._blob_session.get

                def _wrapped_req(method, url, **kw):
                    if url.endswith("/files"):
                        list_calls["n"] += 1
                        if list_calls["n"] == 1:
                            return _FakeResp(503, "transient listing error")
                    if url.endswith("/files/1.2.4.png/url"):
                        return _FakeResp(503, "url service down")
                    return orig_req(method, url, **kw)

                def _wrapped_blob_get(url, **kw):
                    if self._current_blob_for_403:
                        return _FakeResp(403, "storage ip denied")
                    return orig_blob_get(url, **kw)

                self._current_blob_for_403 = False
                self._session.request = _wrapped_req  # type: ignore[method-assign]
                self._blob_session.get = _wrapped_blob_get  # type: ignore[method-assign]

            def clone(self):
                return _PhaseClient(self.base_url, self.api_key, mode=self.mode, max_retries=self.max_retries)

            def download_image(self, filename: str, *, expected_sha256: str | None = None):
                self._current_blob_for_403 = filename == "1.2.2.png"
                return super().download_image(filename, expected_sha256=expected_sha256)

        db = _FakeDB()
        prepared = round_volume.prepare_and_upload_round_volume(
            db,
            _PhaseClient(base_url, "k", mode="spec", max_retries=1),
            campaign_id="testnet-cxr-01",
            manifest=manifest,
            round_ordinal=1,
            seed_block=1,
            seed_block_hash="0x3333",
            scratch_root=tmp_path / "scratch",
            hmac_secret="sec",
            volume_backend=round_volume.LocalDirVolumeBackend(tmp_path / "vols"),
        )
        # 1.2.2.png got /url 200 then blob 403 -> MUST be in invalid_files (served=True).
        # 1.2.4.png exhausted /url 503 -> MUST NOT be in invalid_files (served=False).
        assert prepared.item_count == 2
        assert [f["filename"] for f in prepared.invalid_files] == ["1.2.2.png"]
        # /files retried 503 -> 200 -> 2 listed entries logged in datahive_fetch_log.
        listed_logs = [e for e in db.fetch_log if e["event_type"] == "listed"]
        assert len(listed_logs) == 2
        # 1.2.4.png made 2 /url attempts (503 + 503) -> 2 url_issued rows logged.
        url_logs_4 = [e for e in db.fetch_log if e["event_type"] == "url_issued" and e["filename"] == "1.2.4.png"]
        assert len(url_logs_4) == 2
