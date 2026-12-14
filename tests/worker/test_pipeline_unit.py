"""Non-DB unit tests for worker/pipeline.py helpers, lease fencing, retries, and worker/__main__.py."""

from __future__ import annotations

import contextlib
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pytest

import config
from radiant_sdk import reasons as R
import worker.pipeline as pipeline_mod
from worker.pipeline import (
    Deps,
    Infra,
    LeaseLost,
    Run,
    _cached_weights_dir,
    _settle_infra,
    g6_duplicate,
    process,
    strip_stored_zip,
    update,
)


def test_cached_weights_dir_uses_repo_and_revision_without_hashing_weights(tmp_path: Path, monkeypatch):
    assert not hasattr(pipeline_mod, "weights_digest")
    rev = "a" * 40
    w = tmp_path / "hf" / "owner--repo" / rev
    w.mkdir(parents=True)
    # Create a large sparse file (1 GiB logical size) and verify _cached_weights_dir never reads it.
    big = w / "model.safetensors"
    with big.open("wb") as f:
        f.truncate(1024 * 1024 * 1024)
    (w / "config.json").write_text("{}")

    def _forbid_read_bytes(self):
        raise AssertionError("weights must never be read into memory")

    monkeypatch.setattr(Path, "read_bytes", _forbid_read_bytes)
    assert _cached_weights_dir(tmp_path, "owner/repo", rev) == w
    assert _cached_weights_dir(tmp_path, "owner/repo", "b" * 40) is None
    assert _cached_weights_dir(tmp_path, None, rev) is None

    # Fallback marker supports custom layouts under scratch/hf without hashing.
    custom = tmp_path / "hf" / "w"
    custom.mkdir(parents=True)
    (custom / "model.safetensors").write_text("ok")
    (tmp_path / ".weights_path").write_text("w")
    assert _cached_weights_dir(tmp_path, "other/repo", "c" * 40) == custom


def test_g6_duplicate_checks_repo_and_revision_without_weights_sha256(tmp_path: Path):
    lease = datetime(2026, 12, 4, 15, 0, tzinfo=timezone.utc)

    class _DupConn(_FakeConn):
        def execute(self, sql: str, params=()):
            self.queries.append((sql, tuple(params)))
            q = " ".join(sql.split())
            if q.startswith("SELECT commit_block"):
                return _FakeCur(row={"commit_block": 200, "weights_repo": "org/model", "weights_revision": "a" * 40})
            if q.startswith("SELECT id FROM submissions"):
                return _FakeCur(row=None)
            return super().execute(sql, params)

    conn = _DupConn(lease_owned=True, lease_val=lease)
    run = Run(
        sub={"id": 10, "campaign_id": "c1", "code_sha256": "sha256:abc"},
        campaign={},
        scratch=tmp_path,
        lease_until=lease,
    )
    g6_duplicate(conn, run)
    all_sql = "\n".join(sql for sql, _ in conn.queries)
    assert "weights_sha256" not in all_sql
    assert "weights_repo = %s" in all_sql
    assert "weights_revision = %s" in all_sql


class _FakeCur:
    def __init__(self, *, row=None, rowcount: int = 1):
        self._row = row
        self.rowcount = rowcount

    def fetchone(self):
        return self._row


class _FakeConn:
    def __init__(self, *, lease_owned: bool = True, lease_val=None):
        self.lease_owned = lease_owned
        self.lease_val = lease_val or datetime(2026, 12, 4, 15, 0, tzinfo=timezone.utc)
        self.queries: list[tuple[str, tuple]] = []

    @contextlib.contextmanager
    def transaction(self):
        yield

    def execute(self, sql: str, params=()):
        self.queries.append((sql, tuple(params)))
        q = " ".join(sql.split())
        if "RETURNING lease_until" in q:
            return _FakeCur(row={"lease_until": self.lease_val} if self.lease_owned else None,
                            rowcount=1 if self.lease_owned else 0)
        if q.startswith("SELECT 1 FROM submissions"):
            return _FakeCur(row={"?column?": 1} if self.lease_owned else None)
        if q.startswith("UPDATE submissions"):
            return _FakeCur(rowcount=1 if self.lease_owned else 0)
        return _FakeCur(rowcount=1)


def _dummy_deps(bucket: dict[str, bytes], *, fail_delete: bool = False) -> Deps:
    def _delete(k: str) -> None:
        if fail_delete:
            raise RuntimeError("S3 503 delete failed")
        bucket.pop(k, None)

    return Deps(
        head_size=lambda k: len(bucket[k]) if k in bucket else None,
        fetch=lambda k, n: bucket[k],
        put=lambda k, d: bucket.__setitem__(k, d),
        delete=_delete,
        fetch_weights=lambda *a: (Path("."), {}),
        build=lambda *a: None,
        qualify=lambda *a: {},
        pin=lambda *a: None,
    )


def test_update_and_settle_infra_fence_on_lease_and_backoff_metagraph_unsynced(tmp_path: Path):
    lease = datetime(2026, 12, 4, 15, 0, tzinfo=timezone.utc)
    conn = _FakeConn(lease_owned=False, lease_val=lease)
    with pytest.raises(LeaseLost):
        update(conn, 42, expected_lease=lease, gpu="T4")

    # METAGRAPH_UNSYNCED sets a future next_attempt_at and leaves infra_failures untouched.
    s = replace(config.settings(), infra_retry_after_s=120)
    conn_ok = _FakeConn(lease_owned=True, lease_val=lease)
    run = Run(sub={"id": 42, "infra_failures": 0}, campaign={}, scratch=tmp_path, lease_until=lease)
    assert _settle_infra(conn_ok, run, "METAGRAPH_UNSYNCED", "not synced", s) == "pending"
    sql, params = conn_ok.queries[-1]
    assert "next_attempt_at = now() + make_interval" in sql
    assert "infra_failures" not in sql
    assert "lease_until = %s" in sql
    assert params == (120, 42, lease)

    # If lease was lost before _settle_infra, LeaseLost is raised.
    conn_lost = _FakeConn(lease_owned=False, lease_val=lease)
    with pytest.raises(LeaseLost):
        _settle_infra(conn_lost, run, "METAGRAPH_UNSYNCED", "not synced", s)


def test_process_does_not_wipe_scratch_when_lease_is_lost(tmp_path: Path, monkeypatch):
    lease = datetime(2026, 12, 4, 15, 0, tzinfo=timezone.utc)
    conn = _FakeConn(lease_owned=True, lease_val=lease)
    s = replace(config.settings(), worker_scratch=str(tmp_path))
    scratch = tmp_path / "sub-7"
    scratch.mkdir(parents=True)
    sentinel = scratch / "replacement_weights.bin"
    sentinel.write_bytes(b"in-use-by-replacement")

    campaign = {"id": "c1", "status": "open", "manifest": {"limits": {
        "modal_build_timeout_s": 60, "model_load_timeout_s": 60, "eval_timeout_min_s": 60,
    }}}
    monkeypatch.setattr("worker.pipeline.store.get_campaign", lambda _c, _cid: campaign)

    def _lose_lease_then_reject(_conn, _run):
        conn.lease_owned = False
        raise R.SolutionRejected(R.NOT_REGISTERED, "gone")

    monkeypatch.setattr("worker.pipeline.g0_identity", _lose_lease_then_reject)
    sub = {"id": 7, "campaign_id": "c1", "state": "gating", "lease_until": lease,
           "object_key": "k.zip", "infra_failures": 0}
    assert process(conn, sub, _dummy_deps({}), s) == "lease_lost"
    assert sentinel.exists()  # replacement's scratch must NOT be deleted


def test_strip_stored_zip_retries_original_delete_after_stripped_key_saved(tmp_path: Path):
    lease = datetime(2026, 12, 4, 15, 0, tzinfo=timezone.utc)
    conn = _FakeConn(lease_owned=True, lease_val=lease)
    bucket = {"sub/orig.zip": b"with-env", "sub/orig.code.zip": b"no-env"}
    kept = tmp_path / "solution.zip"
    kept.write_bytes(b"with-env")
    run = Run(
        sub={"id": 9, "object_key": "sub/orig.zip", "stripped_object_key": "sub/orig.code.zip"},
        campaign={},
        scratch=tmp_path,
        lease_until=lease,
        files={},
    )

    # First retry fails on S3 delete -> raises Infra(STORAGE_UNAVAILABLE), blocking scoring.
    with pytest.raises(Infra) as exc:
        strip_stored_zip(conn, run, _dummy_deps(bucket, fail_delete=True))
    assert exc.value.code == R.STORAGE_UNAVAILABLE
    assert not kept.exists()  # local copy scrubbed immediately
    assert "sub/orig.zip" in bucket

    # Second retry succeeds -> original object with .env is deleted from bucket.
    strip_stored_zip(conn, run, _dummy_deps(bucket, fail_delete=False))
    assert "sub/orig.zip" not in bucket
    assert "sub/orig.code.zip" in bucket


def test_worker_main_bounds_drain_in_loop_and_full_drains_for_once(monkeypatch):
    import worker.__main__ as wmain

    limits_seen: list[int | None] = []
    sweeps = 0
    reaps = 0

    @contextlib.contextmanager
    def fake_connect(_url, autocommit=True):
        yield object()

    def fake_drain(_conn, _deps, _s, limit=None):
        limits_seen.append(limit)
        if limit is None:
            return [(1, "queued")]
        return [(i, "queued") for i in range(limit)] if len(limits_seen) == 1 else []

    def fake_sweep(_conn, _s):
        nonlocal sweeps
        sweeps += 1
        return []

    def fake_reap(_conn, _del):
        nonlocal reaps
        reaps += 1
        return []

    monkeypatch.setenv("RADIANT_DATABASE_URL", "postgresql://fake/db")
    monkeypatch.setattr(wmain, "connect", fake_connect)
    monkeypatch.setattr("worker.pipeline.real_deps", lambda _s: object())
    monkeypatch.setattr("worker.pipeline.drain", fake_drain)
    monkeypatch.setattr("storage.visibility.sweep_reveals", fake_sweep)
    monkeypatch.setattr("worker.reaper.reap", fake_reap)
    monkeypatch.setattr("worker.reaper.reap_infra_failed_archives", lambda *_a, **_k: [])

    # --once preserves full-drain (limit=None)
    assert wmain.main(["--once"]) == 0
    assert limits_seen == [None]
    assert sweeps == 1 and reaps == 1

    # Normal loop passes finite DRAIN_BATCH_LIMIT and runs sweep_reveals between batches.
    limits_seen.clear()
    sweeps = 0
    reaps = 0

    class _StopLoop(BaseException):
        pass

    def stop_on_sleep(_sec):
        raise _StopLoop()

    monkeypatch.setattr(wmain.time, "sleep", stop_on_sleep)
    with pytest.raises(_StopLoop):
        wmain.main([])
    # Batch 1 returned full batch -> ran maintenance and immediately ran batch 2 without sleeping;
    # Batch 2 returned empty -> ran maintenance and hit sleep.
    assert limits_seen == [wmain.DRAIN_BATCH_LIMIT, wmain.DRAIN_BATCH_LIMIT]
    assert sweeps == 2 and reaps == 1


def test_g8_qualify_skips_when_already_qualified_on_resume(tmp_path: Path) -> None:
    from worker import pipeline

    called = []
    base = _dummy_deps({})
    deps = Deps(**{**base.__dict__, "qualify": lambda *a: called.append(a)})
    run = Run(
        sub={"id": 42, "qualification": {"status": "passed", "load_total_s": 1.2}},
        campaign={"manifest": {}},
        scratch=tmp_path,
        lease_until="t1",
    )
    pipeline.g8_qualify(object(), run, deps, "im-1", {"gpu": "T4"})
    assert called == []


def test_g5_weights_metadata_only_writes_zero_weight_bytes_to_cvm_and_skips_when_image_built(tmp_path: Path) -> None:
    from worker import pipeline

    lease = datetime(2026, 12, 4, 15, 0, tzinfo=timezone.utc)
    conn = _FakeConn(lease_owned=True, lease_val=lease)
    meta = {
        "repo": "org/model",
        "revision": "a" * 40,
        "bytes": 1_500_000_000,
        "files": 2,
        "max_weights_mb": 2048,
        "expected_files": ["config.json", "model.safetensors"],
        "lfs_hashes": {"model.safetensors": "0" * 64},
    }
    calls = 0

    def fake_meta(env, max_mb, cache, formats):
        nonlocal calls
        calls += 1
        return None, meta

    base = _dummy_deps({})
    deps = Deps(**{**base.__dict__, "fetch_weights": fake_meta})
    run = Run(
        sub={"id": 99, "campaign_id": "c1"},
        campaign={"manifest": {"limits": {"max_weights_mb": 2048}, "gates": {"weights_formats": ["safetensors"]}}},
        scratch=tmp_path,
        lease_until=lease,
    )
    res = pipeline.g5_weights(conn, run, deps, {"HF_REPO_ID": "org/model", "HF_REVISION": "a" * 40, "HF_TOKEN": "hf_tok"})
    assert calls == 1
    assert isinstance(res, dict) and res["repo"] == "org/model" and res["_hf_token"] == "hf_tok"
    assert not (tmp_path / "hf").exists()  # zero weight files written to CVM scratch

    # Once image_id is saved (e.g. g8/g9 retry), g5 skips HF completely without needing scratch weights.
    run.sub["image_id"] = "im-already-built"
    res2 = pipeline.g5_weights(conn, run, deps, {})
    assert calls == 1 and res2 is None


def test_g8_qualify_persists_host_descriptor_cpus_and_batch_size(tmp_path: Path):
    lease = datetime(2026, 12, 4, 15, 0, tzinfo=timezone.utc)
    conn = _FakeConn(lease_owned=True, lease_val=lease)
    base = _dummy_deps({})
    # Simulate a qualification result that omits cpus and reports a conflicting batch_size.
    deps = Deps(**{
        **base.__dict__,
        "qualify": lambda image_id, desc, manifest, sink: {"status": "passed", "load_total_s": 4.2, "batch_size": 99},
    })
    run = Run(
        sub={"id": 77, "campaign_id": "c1"},
        campaign={"manifest": {}},
        scratch=tmp_path,
        lease_until=lease,
    )
    descriptor = {"gpu": "L40S", "cpus": 8, "batch_size": 3}
    pipeline_mod.g8_qualify(conn, run, deps, "im-77", descriptor)

    qual = run.sub["qualification"]
    assert qual["cpus"] == 8
    assert qual["batch_size"] == 3
    assert qual["load_total_s"] == 4.2
    update_queries = [(sql, params) for sql, params in conn.queries if "qualification = %s" in sql]
    assert len(update_queries) == 1
    persisted_jsonb = update_queries[0][1][0]
    assert persisted_jsonb.obj["cpus"] == 8
    assert persisted_jsonb.obj["batch_size"] == 3

    # Resuming a pre-fix row whose qualification lacks cpus backfills cpus/batch_size without re-running qualify.
    qualify_calls = 0

    def _forbid_qualify(*_a):
        nonlocal qualify_calls
        qualify_calls += 1
        return {}

    conn2 = _FakeConn(lease_owned=True, lease_val=lease)
    run2 = Run(
        sub={"id": 78, "campaign_id": "c1", "qualification": {"status": "passed", "load_total_s": 2.0, "batch_size": 5}},
        campaign={"manifest": {}},
        scratch=tmp_path,
        lease_until=lease,
    )
    deps2 = Deps(**{**base.__dict__, "qualify": _forbid_qualify})
    pipeline_mod.g8_qualify(conn2, run2, deps2, "im-78", {"gpu": "T4", "cpus": 2, "batch_size": 5})
    assert qualify_calls == 0
    assert run2.sub["qualification"]["cpus"] == 2
    assert run2.sub["qualification"]["batch_size"] == 5
    backfill_updates = [q for q in conn2.queries if "qualification = %s" in q[0]]
    assert len(backfill_updates) == 1


def test_modal_gate_pipeline_preserves_dashboard_events_with_zero_host_unzip(tmp_path: Path, monkeypatch):
    import hashlib
    import types
    import zipfile

    from build.modal_gate import GateInspectResult
    from worker.pipeline import CodeArchive, real_deps

    # Verify real_deps wires inspect_zip in production.
    assert real_deps(config.settings()).inspect_zip is not None

    lease = datetime(2026, 12, 13, 22, 0, tzinfo=timezone.utc)
    raw_zip = b"opaque-miner-zip-bytes"
    stripped_zip_bytes = b"opaque-stripped-code-zip-bytes"
    sha = "sha256:" + hashlib.sha256(raw_zip).hexdigest()
    csha = "sha256:" + "c" * 64
    orig_key = "radiant/private/campaigns/c1/solutions/hk/u1.zip"
    stripped_key = "radiant/private/campaigns/c1/solutions/hk/u1.code.zip"

    manifest = {
        "limits": {
            "max_solution_zip_mb": 10,
            "max_solution_unzipped_mb": 50,
            "max_weights_mb": 2048,
            "modal_build_timeout_s": 60,
            "model_load_timeout_s": 60,
            "eval_timeout_min_s": 60,
        },
        "gates": {"weights_formats": ["safetensors"], "obfuscation_rules": "radiant-v1"},
    }
    campaign = {"id": "c1", "status": "open", "manifest": manifest}

    class _PipelineConn(_FakeConn):
        def __init__(self):
            super().__init__(lease_owned=True, lease_val=lease)
            self.events: list[str] = []

        def execute(self, sql: str, params=()):
            q = " ".join(sql.split())
            if q.startswith("INSERT INTO submission_events"):
                self.events.append(params[1])
            if "FROM campaign_disqualifications" in q:
                return _FakeCur(row=None)
            if q.startswith("SELECT commit_block"):
                return _FakeCur(row={"commit_block": 100, "weights_repo": "org/m", "weights_revision": "a" * 40})
            if q.startswith("SELECT id FROM submissions"):
                return _FakeCur(row=None)
            return super().execute(sql, params)

    monkeypatch.setattr("worker.pipeline.store.get_campaign", lambda _c, _cid: campaign)
    monkeypatch.setattr("worker.pipeline.store.registration", lambda _c, _hk: (True, True))

    # Forbid ANY host-side zip inflation or re-zipping during gating.
    def _forbid(*_a, **_k):
        raise AssertionError("validator host must never decompress or repack miner zips")

    monkeypatch.setattr(pipeline_mod, "read_zip", _forbid)
    monkeypatch.setattr(pipeline_mod, "stripped_zip", _forbid)
    monkeypatch.setattr(zipfile, "ZipFile", _forbid)

    s = replace(config.settings(), worker_scratch=str(tmp_path / "scratch"))
    descriptor = {"gpu": "T4", "cpus": 2, "memory_mib": 4096, "batch_size": 1}

    # 1. Happy path: exact dashboard event sequence, CodeArchive passed to build, zero scratch extraction.
    bucket = {orig_key: raw_zip}
    build_inputs: list[object] = []

    def _inspect_ok(data, *, manifest, expected_sha256, expected_code_sha256, resumed=False):
        assert data == raw_zip and resumed is False
        return GateInspectResult(
            ok=True,
            stage="static_ok",
            files={"model.py": 10, ".env": 20, "radiant_solution.json": 50, "requirements.lock": 0},
            descriptor=descriptor,
            env={"HF_REPO_ID": "org/m", "HF_REVISION": "a" * 40, "HF_TOKEN": "hf_tok"},
            lock_text="",
            stripped_bytes=stripped_zip_bytes,
        )

    def _build(code_arg, weights_ref, timeout):
        build_inputs.append(code_arg)
        # Ensure zero files were written to scratch/solution.zip or scratch/code on the host.
        assert not (tmp_path / "scratch" / "sub-1" / "solution.zip").exists()
        assert not (tmp_path / "scratch" / "sub-1" / "code").exists()
        return types.SimpleNamespace(image_id="im-remote-1", log="built ok")

    deps = Deps(
        head_size=lambda k: len(bucket[k]) if k in bucket else None,
        fetch=lambda k, n: bucket[k],
        put=lambda k, d: bucket.__setitem__(k, d),
        delete=lambda k: bucket.pop(k, None),
        fetch_weights=lambda env, max_mb, _cache, formats: (None, {"repo": "org/m", "revision": "a" * 40, "bytes": 10}),
        build=_build,
        qualify=lambda image_id, desc, man, sink: {"status": "passed", "load_total_s": 1.0},
        pin=lambda image_id, cid, hk, sid: types.SimpleNamespace(repo="pins/r", revision="b" * 40, files={}),
        inspect_zip=_inspect_ok,
    )
    conn = _PipelineConn()
    sub = {
        "id": 1, "campaign_id": "c1", "hotkey": "hk", "state": "gating", "lease_until": lease,
        "sha256": sha, "code_sha256": csha, "object_key": orig_key, "infra_failures": 0,
    }
    assert process(conn, sub, deps, s) == "queued"
    assert conn.events == [
        "identity_ok", "fetched", "static_ok", "weights_ok", "unique",
        "built", "stripped", "qualified", "pinned", "queued",
    ]
    assert len(build_inputs) == 1 and isinstance(build_inputs[0], CodeArchive)
    assert build_inputs[0].zip_bytes == stripped_zip_bytes
    assert orig_key not in bucket and bucket[stripped_key] == stripped_zip_bytes

    # 2. g1 rejection (e.g. PATH_ESCAPE): no "fetched" event, original zip deleted, no .code.zip.
    bucket2 = {orig_key: raw_zip}
    conn2 = _PipelineConn()
    deps_g1_fail = Deps(**{
        **deps.__dict__,
        "head_size": lambda k: len(bucket2[k]) if k in bucket2 else None,
        "fetch": lambda k, n: bucket2[k],
        "put": lambda k, d: bucket2.__setitem__(k, d),
        "delete": lambda k: bucket2.pop(k, None),
        "inspect_zip": lambda *a, **k: GateInspectResult(
            ok=False, stage="g1", error_code=R.PATH_ESCAPE, error_detail="../../evil.py", stripped_bytes=None
        ),
    })
    assert process(conn2, dict(sub, id=2), deps_g1_fail, s) == "rejected"
    assert conn2.events == ["identity_ok", "rejected"]
    assert bucket2 == {}

    # 3. g2_g4 rejection (e.g. OBFUSCATED): emits "fetched" then "rejected" then "stripped" (replaces .env zip).
    bucket3 = {orig_key: raw_zip}
    conn3 = _PipelineConn()
    deps_g2_fail = Deps(**{
        **deps.__dict__,
        "head_size": lambda k: len(bucket3[k]) if k in bucket3 else None,
        "fetch": lambda k, n: bucket3[k],
        "put": lambda k, d: bucket3.__setitem__(k, d),
        "delete": lambda k: bucket3.pop(k, None),
        "inspect_zip": lambda *a, **k: GateInspectResult(
            ok=False, stage="g2_g4", error_code=R.OBFUSCATED, error_detail="exec()", stripped_bytes=stripped_zip_bytes
        ),
    })
    assert process(conn3, dict(sub, id=3), deps_g2_fail, s) == "rejected"
    assert conn3.events == ["identity_ok", "fetched", "rejected", "stripped"]
    assert orig_key not in bucket3 and bucket3[stripped_key] == stripped_zip_bytes

    # 4. Resumed retry after stripped_object_key + image_id saved: runs inspect_zip(resumed=True), skips static_ok/g7.
    bucket4 = {stripped_key: stripped_zip_bytes}
    conn4 = _PipelineConn()
    resumed_flags: list[bool] = []

    def _inspect_resumed(data, *, manifest, expected_sha256, expected_code_sha256, resumed=False):
        resumed_flags.append(resumed)
        return GateInspectResult(ok=True, stage="static_ok", files={"model.py": 10}, descriptor=descriptor)

    deps_resumed = Deps(**{
        **deps.__dict__,
        "head_size": lambda k: len(bucket4[k]) if k in bucket4 else None,
        "fetch": lambda k, n: bucket4[k],
        "put": lambda k, d: bucket4.__setitem__(k, d),
        "delete": lambda k: bucket4.pop(k, None),
        "inspect_zip": _inspect_resumed,
    })
    sub_resumed = {
        **sub,
        "id": 4,
        "stripped_object_key": stripped_key,
        "image_id": "im-already-built",
        "weights_repo": "org/m",
        "weights_revision": "a" * 40,
    }
    assert process(conn4, sub_resumed, deps_resumed, s) == "queued"
    assert resumed_flags == [True]
    assert conn4.events == ["identity_ok", "fetched", "unique", "qualified", "pinned", "queued"]

    # 5. Pre-start Modal outage during inspect_zip -> infra_failed / pending (not miner rejection).
    bucket5 = {orig_key: raw_zip}
    conn5 = _PipelineConn()
    deps_infra = Deps(**{
        **deps.__dict__,
        "head_size": lambda k: len(bucket5[k]) if k in bucket5 else None,
        "fetch": lambda k, n: bucket5[k],
        "inspect_zip": lambda *a, **k: (_ for _ in ()).throw(R.InfraUnavailable(R.SANDBOX_START_FAILED, "modal down")),
    })
    assert process(conn5, dict(sub, id=5), deps_infra, s) == "pending"
    assert conn5.events == ["identity_ok", "infra_failed"]
    assert orig_key in bucket5  # preserved for retry


def test_settings_max_modal_builds_parallel_default_and_validation() -> None:
    assert config.Settings.from_env({}).max_modal_builds_parallel == 5
    assert config.Settings.from_env({"RADIANT_MAX_MODAL_BUILDS_PARALLEL": "3"}).max_modal_builds_parallel == 3
    for bad in ("0", "-2", "abc"):
        with pytest.raises(ValueError):
            config.Settings.from_env({"RADIANT_MAX_MODAL_BUILDS_PARALLEL": bad})


def test_drain_parallel_respects_cap_limit_and_per_thread_connections(monkeypatch) -> None:
    import threading

    queue = [{"id": i} for i in range(1, 8)]
    coord_conn = object()
    lock = threading.Lock()
    active = 0
    peak_active = 0
    conn_seq = 0
    seen_conns: set[int] = set()
    first_wave = threading.Barrier(3, timeout=5)
    barrier_passed = False

    def fake_claim(conn):
        assert conn is coord_conn
        return queue.pop(0) if queue else None

    @contextlib.contextmanager
    def fake_connect():
        nonlocal conn_seq
        with lock:
            conn_seq += 1
            tok = conn_seq
        yield tok

    def fake_process(conn, sub, _deps, _s):
        nonlocal active, peak_active, barrier_passed
        assert conn is not coord_conn
        with lock:
            seen_conns.add(conn)
            active += 1
            peak_active = max(peak_active, active)
            should_wait = not barrier_passed and sub["id"] <= 3
        try:
            if should_wait:
                first_wave.wait()
                with lock:
                    barrier_passed = True
            return "queued"
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(pipeline_mod, "claim", fake_claim)
    monkeypatch.setattr(pipeline_mod, "process", fake_process)
    s = config.Settings.from_env({"RADIANT_MAX_MODAL_BUILDS_PARALLEL": "3"})

    done = pipeline_mod.drain(coord_conn, _dummy_deps({}), s, limit=6, connect_fn=fake_connect)

    assert sorted(done) == [(i, "queued") for i in range(1, 7)]
    assert [sub["id"] for sub in queue] == [7]
    assert peak_active == 3
    assert len(seen_conns) == 6


def test_drain_parallel_stops_claiming_on_should_stop_and_finishes_in_flight(monkeypatch) -> None:
    import threading

    queue = [{"id": i} for i in range(1, 6)]
    in_first_wave = threading.Barrier(2, timeout=5)
    release = threading.Event()
    stop = False

    def fake_claim(_conn):
        return queue.pop(0) if queue else None

    @contextlib.contextmanager
    def fake_connect():
        yield object()

    def fake_process(_conn, _sub, _deps, _s):
        nonlocal stop
        in_first_wave.wait()
        stop = True
        assert release.wait(timeout=5)
        return "queued"

    monkeypatch.setattr(pipeline_mod, "claim", fake_claim)
    monkeypatch.setattr(pipeline_mod, "process", fake_process)
    s = config.Settings.from_env({"RADIANT_MAX_MODAL_BUILDS_PARALLEL": "2"})

    def _release_soon() -> None:
        while not stop:
            threading.Event().wait(0.01)
        release.set()

    releaser = threading.Thread(target=_release_soon, daemon=True)
    releaser.start()
    done = pipeline_mod.drain(
        object(),
        _dummy_deps({}),
        s,
        should_stop=lambda: stop,
        connect_fn=fake_connect,
    )
    releaser.join(timeout=5)

    assert sorted(done) == [(1, "queued"), (2, "queued")]
    assert [sub["id"] for sub in queue] == [3, 4, 5]


def test_drain_parallel_isolates_worker_thread_connection_failure(monkeypatch) -> None:
    import threading

    queue = [{"id": 1}, {"id": 2}, {"id": 3}]
    lock = threading.Lock()
    conn_calls = 0

    def fake_claim(_conn):
        return queue.pop(0) if queue else None

    @contextlib.contextmanager
    def flaky_connect():
        nonlocal conn_calls
        with lock:
            conn_calls += 1
            n = conn_calls
        if n == 2:
            raise RuntimeError("transient db failure")
        yield object()

    monkeypatch.setattr(pipeline_mod, "claim", fake_claim)
    monkeypatch.setattr(pipeline_mod, "process", lambda _c, _sub, _d, _s: "queued")
    s = config.Settings.from_env({"RADIANT_MAX_MODAL_BUILDS_PARALLEL": "2"})

    done = pipeline_mod.drain(object(), _dummy_deps({}), s, connect_fn=flaky_connect)

    states = sorted(state for _, state in done)
    assert states == ["queued", "queued", "worker_error"]
    assert sorted(sid for sid, _ in done) == [1, 2, 3]


def test_worker_main_passes_connect_fn_and_scales_batch_limit(monkeypatch) -> None:
    import worker.__main__ as wmain

    seen: list[tuple[int | None, bool]] = []
    connect_calls = 0

    @contextlib.contextmanager
    def fake_connect(_url, autocommit=True):
        nonlocal connect_calls
        connect_calls += 1
        yield object()

    def fake_drain(_conn, _deps, _s, limit=None, *, should_stop=None, connect_fn=None):
        seen.append((limit, callable(connect_fn)))
        if connect_fn is not None:
            with connect_fn():
                pass
        return []

    monkeypatch.setenv("RADIANT_DATABASE_URL", "postgresql://fake/db")
    monkeypatch.setenv("RADIANT_MAX_MODAL_BUILDS_PARALLEL", "12")
    monkeypatch.setattr(wmain, "connect", fake_connect)
    monkeypatch.setattr("worker.pipeline.real_deps", lambda _s: object())
    monkeypatch.setattr("worker.pipeline.drain", fake_drain)
    monkeypatch.setattr("storage.visibility.sweep_reveals", lambda *_a, **_k: [])
    monkeypatch.setattr("worker.reaper.reap", lambda *_a, **_k: [])
    monkeypatch.setattr("worker.reaper.reap_infra_failed_archives", lambda *_a, **_k: [])

    class _StopLoop(BaseException):
        pass

    monkeypatch.setattr(wmain.time, "sleep", lambda _sec: (_ for _ in ()).throw(_StopLoop()))
    with pytest.raises(_StopLoop):
        wmain.main([])

    assert seen == [(12, True)]
    assert connect_calls == 2  # coordinator conn + connect_fn() invocation
