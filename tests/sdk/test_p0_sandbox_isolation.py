"""Regression tests for P0 sandbox, wheel, secret, and staging isolation fixes."""

from __future__ import annotations

import ast
import os
import signal
import stat
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from build import modal_gate
from radiant_sdk import cli, harness as h, reasons as R, validate as v
from radiant_sdk.models import v1
from radiant_sdk.png_codec import encode_uint16_png_b64


def test_solution_image_fetches_weights_before_miner_wheels(tmp_path: Path) -> None:
    """P0-1: HF_TOKEN weight fetch must execute before untrusted miner wheels install."""
    events: list[tuple[str, str]] = []

    class _RecorderImage:
        def add_local_file(self, src: str, dst: str, copy: bool = False):
            events.append(("add_local_file", dst))
            return self

        def add_local_dir(self, src: str, dst: str, copy: bool = False, ignore=None):
            events.append(("add_local_dir", dst))
            return self

        def run_commands(self, cmd: str, secrets=None):
            events.append(("run_commands", cmd))
            return self

        def env(self, mapping: dict[str, str]):
            events.append(("env", ",".join(sorted(mapping))))
            return self

    fake_modal = SimpleNamespace(
        Image=SimpleNamespace(debian_slim=lambda **_kw: _RecorderImage()),
        Secret=SimpleNamespace(from_dict=lambda d: d),
    )

    code_dir = tmp_path / "code"
    code_dir.mkdir()
    lock = "numpy==2.2.6 --hash=sha256:" + "0" * 64 + "\n"
    (code_dir / "requirements.lock").write_text(lock)

    v.solution_image(
        fake_modal,
        code_dir=code_dir,
        weights_dir=None,
        lock_text=lock,
        weights_spec={
            "repo": "org/model",
            "revision": "a" * 40,
            "max_weights_mb": 100,
            "expected_files": ["model.safetensors"],
            "lfs_hashes": {},
        },
        hf_token="hf_secret",
        spec_dir=tmp_path / "spec",
    )

    run_cmds = [payload for kind, payload in events if kind == "run_commands"]
    assert len(run_cmds) >= 3
    # Base image creates both HARNESS_VENV and MINER_VENV.
    assert h.HARNESS_VENV in run_cmds[0] and h.MINER_VENV in run_cmds[0]
    # Weights fetch runs before _PIP_INSTALL_CMD.
    weights_idx = next(i for i, cmd in enumerate(run_cmds) if "/weights" in cmd)
    pip_idx = next(i for i, cmd in enumerate(run_cmds) if "pip download" in cmd)
    assert weights_idx < pip_idx


def test_spawn_and_load_netns_probe_uses_trusted_harness_python(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """P0-M1: _spawn_and_load probes netns with sys.executable, never untrusted worker_python."""
    probed: list[tuple[str | None, object]] = []

    def _fake_probe(*, worker_python=None, unpriv=None):
        probed.append((worker_python, unpriv))
        return False, "synthetic stop"

    monkeypatch.setattr(h.sys, "platform", "linux")
    monkeypatch.setattr(h, "_device_info", lambda _dev="auto": ("cpu", None))
    monkeypatch.setattr(h, "_unprivileged_worker_ids", lambda: (65534, 65534))
    monkeypatch.setattr(h, "_harden_parent_process", lambda: None)
    monkeypatch.setattr(h, "_ensure_world_readable", lambda _p: None)
    monkeypatch.setattr(h.os, "chown", lambda *_a, **_kw: None)
    monkeypatch.setattr(h, "_probe_worker_netns_available", _fake_probe)
    monkeypatch.setattr(h.os, "_exit", lambda code: (_ for _ in ()).throw(SystemExit(code)))

    args = SimpleNamespace(
        solution=str(tmp_path),
        weights=str(tmp_path),
        labels="tuberculosis",
        device="cpu",
        load_timeout=5.0,
        worker_python="/opt/miner-venv/bin/python",
        check_isolation=True,
        mode="serve",
    )
    with pytest.raises(SystemExit) as exc:
        h._spawn_and_load(args)
    assert exc.value.code == 2
    # worker_python kwarg is omitted (None) so _probe_worker_netns_available uses sys.executable.
    assert probed == [(None, (65534, 65534))]


def test_stage_dir_root_owned_traverse_only_and_fd_permissions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """P0-2: Staging dir is root:<gid> 0o710 (traverse-only) and files use O_NOFOLLOW + fchown/fchmod."""
    chown_calls: list[tuple[Path, int, int]] = []
    fchown_calls: list[tuple[int, int, int]] = []
    fchmod_calls: list[tuple[int, int]] = []
    open_flags: list[int] = []

    real_open = os.open

    def _spy_open(path, flags, mode=0o777):
        if str(path).endswith(".npy"):
            open_flags.append(flags)
        return real_open(path, flags, mode)

    monkeypatch.setattr(h.os, "chown", lambda p, uid, gid: chown_calls.append((Path(p), uid, gid)))
    monkeypatch.setattr(h.os, "fchown", lambda fd, uid, gid: fchown_calls.append((fd, uid, gid)))
    monkeypatch.setattr(h.os, "fchmod", lambda fd, mode: fchmod_calls.append((fd, mode)))
    monkeypatch.setattr(h.os, "open", _spy_open)

    fake_proc = SimpleNamespace(pid=123, _radiant_stage_owner=(65534, 65534))
    stage_dir = tmp_path / "stage"
    stage_dir.mkdir()
    h._configure_stage_dir(str(stage_dir), fake_proc)
    assert chown_calls == [(stage_dir, 0, 65534)]
    assert stat.S_IMODE(os.stat(stage_dir).st_mode) == 0o710

    seen_paths: list[Path] = []

    def _fake_eval(proc, req_w, reader, path, labels, decimals, timeout_s, **_kw):
        seen_paths.append(path)
        assert path.exists() and path.parent == stage_dir
        return {"tuberculosis": 0.123}, 0.01

    monkeypatch.setattr(h, "_eval_predict_via_worker", _fake_eval)

    infer_fn = h._make_worker_infer_fn(
        proc=fake_proc,
        req_w=1,
        reader=SimpleNamespace(),
        expected_labels=("tuberculosis",),
        decimals=3,
        per_request_timeout=10.0,
        stage_dir=stage_dir,
    )
    img_b64 = encode_uint16_png_b64(np.full((8, 8), 42, dtype=np.uint16))
    resp = infer_fn({"image_base64": img_b64})
    assert resp == {"predictions": {"tuberculosis": 0.123}, "labels": ["tuberculosis"]}
    assert seen_paths and not seen_paths[0].exists(), "staged .npy must be unlinked after predict"
    assert open_flags and (open_flags[0] & os.O_EXCL) and (open_flags[0] & os.O_CREAT)
    if hasattr(os, "O_NOFOLLOW"):
        assert open_flags[0] & os.O_NOFOLLOW
    assert len(fchown_calls) == 1 and fchown_calls[0][1:] == (0, 65534)
    assert len(fchmod_calls) == 1 and fchmod_calls[0][1] == 0o440


def test_freeze_worker_stops_and_waits_for_descendant_pids(monkeypatch: pytest.MonkeyPatch) -> None:
    """P0-M2: _freeze_worker SIGSTOPs and waits for both worker pid and descendant extra_pids."""
    waited_pids: list[int] = []
    signaled: list[tuple[int, int]] = []
    calls = 0

    def _fake_extra(root_pid: int, worker_uid: int | None) -> list[int]:
        nonlocal calls
        calls += 1
        return [200, 201] if calls == 1 else [200, 201, 202]

    monkeypatch.setattr(h.sys, "platform", "linux")
    monkeypatch.setattr(h, "_worker_extra_pids", _fake_extra)
    monkeypatch.setattr(h.os, "killpg", lambda pid, sig: signaled.append((-pid, sig)))
    monkeypatch.setattr(h.os, "kill", lambda pid, sig: signaled.append((pid, sig)))
    monkeypatch.setattr(h, "_wait_worker_stopped_linux", lambda pid, timeout_s=0.2: waited_pids.append(pid))

    proc = SimpleNamespace(pid=100, poll=lambda: None, _radiant_worker_uid=65534)
    h._freeze_worker(proc)
    assert getattr(proc, "_radiant_worker_frozen") is True
    assert {100, 200, 201, 202}.issubset(set(waited_pids))
    assert (202, signal.SIGSTOP) in signaled


def test_reserved_attrs_immutable_and_instance_shadowing_blocked() -> None:
    """LOW-2: _IMMUTABLE_RESERVED_ATTRS is immutable and instance __dict__ shadowing is rejected."""
    assert isinstance(v1._IMMUTABLE_RESERVED_ATTRS, tuple)

    class _Evil(v1.ChestXRayClassifier):
        labels = ("tuberculosis",)

        def load_model(self, weights_dir, device):
            pass

        def load_model_checkpoint(self, path):
            pass

        def predict(self, image):
            return 0.5

        def map_to_labels(self, raw):
            return {"tuberculosis": float(raw)}

    inst = _Evil()
    inst.__dict__["handle_inference_request"] = lambda *_a, **_kw: {"predictions": {}}
    with pytest.raises(TypeError, match="must not shadow reserved SDK method"):
        inst.create_http_server(host="127.0.0.1", port=0)


def test_modal_gate_preserves_contract_forbidden_override() -> None:
    """LOW-1: modal_gate preserves CONTRACT_FORBIDDEN_OVERRIDE instead of flattening to SANDBOX_FAILED."""
    assert R.CONTRACT_FORBIDDEN_OVERRIDE in modal_gate.STATIC_GATE_REASON_CODES
    assert modal_gate._sanitize_gate_code(R.CONTRACT_FORBIDDEN_OVERRIDE) == R.CONTRACT_FORBIDDEN_OVERRIDE


def test_cli_auth_token_file_root_permission_and_argv_stripping(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """LOW-3: root refuses world-readable --auth-token-file and strips it on re-exec."""
    assert cli._strip_auth_token_from_argv(
        ["serve", "/sol", "--auth-token-file", "/root/tok", "--port", "9000"]
    ) == ["serve", "/sol", "--port", "9000"]
    assert cli._strip_auth_token_from_argv(
        ["serve", "--auth-token-file=/root/tok", "/sol"]
    ) == ["serve", "/sol"]
    assert cli._strip_auth_token_from_argv(
        ["serve", "--auth-token-f", "/root/tok", "/sol"]
    ) == ["serve", "/sol"]
    assert cli._strip_auth_token_from_argv(
        ["serve", "--auth-token-fi=/root/tok", "/sol"]
    ) == ["serve", "/sol"]

    sol = tmp_path / "sol"
    sol.mkdir()
    (sol / "model.py").write_text("pass\n")
    weights = tmp_path / "weights"
    weights.mkdir()
    tok = tmp_path / "tok"
    tok.write_text("secret-token\n")
    os.chmod(tok, 0o644)

    monkeypatch.setattr(cli.os, "geteuid", lambda: 0)
    with pytest.raises(ValueError, match="group/world-accessible"):
        cli.cmd_serve(
            SimpleNamespace(
                solution=str(sol),
                weights=str(weights),
                labels="tuberculosis",
                campaign=None,
                manifest=None,
                api_url=None,
                decimals=3,
                device="cpu",
                host="127.0.0.1",
                port=8000,
                auth_token=None,
                auth_token_file=str(tok),
            )
        )

    os.chmod(tok, 0o600)
    reexec_seen: list[tuple[str, list[str], dict[str, str]]] = []
    monkeypatch.setattr(
        cli.os,
        "execve",
        lambda exe, argv, env: reexec_seen.append((exe, argv, env)) or (_ for _ in ()).throw(SystemExit(0)),
    )
    with pytest.raises(SystemExit):
        cli.cmd_serve(
            SimpleNamespace(
                solution=str(sol),
                weights=str(weights),
                labels="tuberculosis",
                campaign=None,
                manifest=None,
                api_url=None,
                decimals=3,
                device="cpu",
                host="127.0.0.1",
                port=8000,
                auth_token=None,
                auth_token_file=str(tok),
                _raw_os_argv=["serve", str(sol), "--auth-token-file", str(tok)],
            )
        )
    assert len(reexec_seen) == 1
    assert "-P" in reexec_seen[0][1]
    assert "--auth-token-file" not in reexec_seen[0][1]
    assert reexec_seen[0][2]["RADIANT_INFERENCE_TOKEN"] == "secret-token"


def test_round_volume_cleanup_catches_base_exception() -> None:
    """LOW-5: prepare_round_data volume cleanup handler catches BaseException (e.g. KeyboardInterrupt)."""
    rv_path = Path(__file__).resolve().parents[2] / "data" / "round_volume.py"
    tree = ast.parse(rv_path.read_text(encoding="utf-8"))
    found = False
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler) and isinstance(node.type, ast.Name) and node.type.id == "BaseException":
            src = ast.unparse(node)
            if "delete_volume" in src:
                found = True
                break
    assert found, "prepare_round_data must delete uploaded volume on BaseException (SIGTERM/KeyboardInterrupt)"


def test_docker_compose_round_scratch_is_tmpfs() -> None:
    """P0-M1/DataHive: round-worker mounts /round-scratch on RAM-only tmpfs owned by UID 10001."""
    compose = (Path(__file__).resolve().parents[2] / "docker-compose.yml").read_text()
    assert "/round-scratch:uid=10001,mode=0750" in compose
    assert "round_scratch:" not in compose


def test_hf_pin_stage_rejects_root_symlink_and_uploader_enforces_binary_wheels() -> None:
    """P0-1 hardening: Stage 1 rejects symlinked /weights and Stage 2 enforces --only-binary=:all:."""
    from build import hf_pin

    assert "src_root.is_symlink()" in hf_pin._PIN_STAGE_PY
    seen_pip: list[tuple[tuple, dict]] = []

    class _Img:
        def pip_install(self, *args, **kwargs):
            seen_pip.append((args, kwargs))
            return self

    hf_pin._clean_pin_uploader_image(SimpleNamespace(Image=SimpleNamespace(debian_slim=lambda **_kw: _Img())))
    assert len(seen_pip) == 1
    assert "--only-binary=:all:" in seen_pip[0][1].get("extra_options", "")


def test_p0_1_serve_precreates_stage_binds_before_loaded_and_maps_enospc_to_eval_crash(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """P0-1: serve() creates stage_tmp before load, binds HTTP before LOADED_MARKER, strips RADIANT_STARTUP_WAIT_S, and maps staging ENOSPC to EVAL_CRASH."""
    import errno
    import sys

    # 1. Verify _make_worker_infer_fn converts staging OSError(ENOSPC) into _WorkerFatalError(EVAL_CRASH) and kills worker.
    killed: list[object] = []
    monkeypatch.setattr(h, "_kill_worker", lambda proc, **_kw: killed.append(proc))
    monkeypatch.setattr(h.os, "open", lambda *_a, **_kw: (_ for _ in ()).throw(OSError(errno.ENOSPC, "No space left on device")))

    fake_proc = SimpleNamespace(pid=42, _radiant_stage_owner=None)
    infer_fn = h._make_worker_infer_fn(
        proc=fake_proc,
        req_w=1,
        reader=SimpleNamespace(),
        expected_labels=("tuberculosis",),
        decimals=3,
        per_request_timeout=10.0,
        stage_dir=tmp_path,
    )
    img_b64 = encode_uint16_png_b64(np.full((4, 4), 1, dtype=np.uint16))
    with pytest.raises(h._WorkerFatalError) as exc_info:
        infer_fn({"image_base64": img_b64})
    assert exc_info.value.code == R.EVAL_CRASH
    assert killed == [fake_proc]

    # 2. Verify serve() ordering: stage_tmp created -> _spawn_and_load(emit_loaded_marker=False) -> HTTP bind -> LOADED_MARKER -> emit -> home cleanup.
    order: list[str] = []
    stage_dir = tmp_path / "stage_pre"
    stage_dir.mkdir()

    class _FakeStageCtx:
        def __enter__(self):
            order.append("stage_enter")
            return str(stage_dir)

        def __exit__(self, *_a):
            order.append("stage_exit")
            return False

    dummy_proc = SimpleNamespace(pid=99, _radiant_stage_owner=None, _radiant_worker_home=str(tmp_path / "wh"), _radiant_skip_home_cleanup=False)

    def _fake_spawn(args, *, emit_loaded_marker=True):
        order.append(f"spawn:emit={emit_loaded_marker}")
        return dummy_proc, 10, 11, SimpleNamespace(), {"import_s": 0.1, "load_total_s": 0.2, "device": "cpu", "load_timeout_s": 30.0}

    class _FakeSrv:
        def serve_forever(self, poll_interval=0.05):
            order.append("serve_forever")

        def server_close(self):
            order.append("server_close")

    def _fake_create_srv(**_kw):
        order.append("bind_http")
        return _FakeSrv()

    monkeypatch.setattr(h, "_make_stage_tempdir", lambda: _FakeStageCtx())
    monkeypatch.setattr(h, "_spawn_and_load", _fake_spawn)
    monkeypatch.setattr(h, "_configure_stage_dir", lambda *_a: order.append("configure_stage"))
    monkeypatch.setattr(h, "create_inference_http_server", _fake_create_srv)
    monkeypatch.setattr(h, "_proto_write", lambda msg: order.append(f"proto:{msg}"))
    monkeypatch.setattr(
        h,
        "_finish_worker",
        lambda proc, rw, rr, rdr: order.append(
            f"finish:defer={getattr(proc, '_radiant_defer_home_cleanup', False)}"
        ),
    )
    monkeypatch.setattr(h, "_close_worker", lambda *_a: order.append("close_worker"))
    monkeypatch.setattr(h, "_cleanup_worker_home", lambda *_a: order.append("cleanup_home"))
    monkeypatch.setattr(h, "emit", lambda payload: order.append(f"emit:{payload.get('status')}"))

    args = SimpleNamespace(
        labels="tuberculosis",
        _inference_token="tok",
        allow_unauthenticated=False,
        decimals=3,
        eval_timeout=30.0,
        host="127.0.0.1",
        port=8000,
    )
    h.serve(args)
    assert order.index("stage_enter") < order.index("spawn:emit=False")
    assert order.index("bind_http") < order.index(f"proto:{h.LOADED_MARKER}") < order.index("serve_forever")
    assert order.index("finish:defer=True") < order.index("emit:completed") < order.index("cleanup_home")


def test_p0_1_serve_setup_failure_in_configure_stage_dir_emits_eval_crash(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """CodeRabbit PR #89: _configure_stage_dir() failure must not hit UnboundLocalError on server_ref and must emit EVAL_CRASH."""
    stage_dir = tmp_path / "stage_err"
    stage_dir.mkdir()

    class _FakeStageCtx:
        def __enter__(self):
            return str(stage_dir)

        def __exit__(self, *_a):
            return False

    dummy_proc = SimpleNamespace(pid=77, _radiant_stage_owner=None, _radiant_worker_home=None, _radiant_skip_home_cleanup=True)
    killed: list[object] = []
    failed: list[tuple[str, str]] = []

    monkeypatch.setattr(h, "_make_stage_tempdir", lambda: _FakeStageCtx())
    monkeypatch.setattr(
        h,
        "_spawn_and_load",
        lambda args, *, emit_loaded_marker=True: (
            dummy_proc, 10, 11, SimpleNamespace(), {"import_s": 0.1, "load_total_s": 0.2, "device": "cpu", "load_timeout_s": 30.0}
        ),
    )
    monkeypatch.setattr(h, "_configure_stage_dir", lambda *_a: (_ for _ in ()).throw(OSError("chmod failed")))
    monkeypatch.setattr(h, "_kill_worker", lambda p: killed.append(p))
    monkeypatch.setattr(h, "_close_worker", lambda *_a: None)
    monkeypatch.setattr(h, "_cleanup_worker_home", lambda *_a: None)

    def _fake_fail(code: str, detail: str, **_kw):
        failed.append((code, detail))
        raise SystemExit(1)

    monkeypatch.setattr(h, "fail", _fake_fail)

    args = SimpleNamespace(
        labels="tuberculosis",
        _inference_token="tok",
        allow_unauthenticated=False,
        decimals=3,
        eval_timeout=30.0,
        host="127.0.0.1",
        port=8000,
    )
    with pytest.raises(SystemExit) as exc:
        h.serve(args)
    assert exc.value.code == 1
    assert killed == [dummy_proc]
    assert len(failed) == 1 and failed[0][0] == R.EVAL_CRASH and "chmod failed" in failed[0][1]


def test_p0_1_spawn_and_load_strips_startup_wait_env_from_worker(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """P0-1: RADIANT_STARTUP_WAIT_S must be stripped from worker child_env."""
    import sys

    captured_env: list[dict[str, str]] = []
    monkeypatch.setenv("RADIANT_STARTUP_WAIT_S", "999")
    monkeypatch.setattr(h, "_device_info", lambda _dev="auto": ("cpu", None))
    monkeypatch.setattr(h, "_unprivileged_worker_ids", lambda: None)
    monkeypatch.setattr(h, "_install_worker_sigterm_handler", lambda: None)
    monkeypatch.setattr(h, "_proto_write", lambda _msg: None)

    def _capture_popen(cmd, **kw):
        captured_env.append(dict(kw["env"]))
        raise RuntimeError("stop after env capture")

    monkeypatch.setattr(h.subprocess, "Popen", _capture_popen)
    with pytest.raises(RuntimeError, match="stop after env capture"):
        h._spawn_and_load(
            SimpleNamespace(
                solution=str(tmp_path),
                weights=str(tmp_path),
                labels="tuberculosis",
                device="cpu",
                load_timeout=5.0,
                worker_python=sys.executable,
                check_isolation=False,
                no_drop_privileges=True,
                mode="serve",
            )
        )
    assert captured_env and "RADIANT_STARTUP_WAIT_S" not in captured_env[0]


def test_p0_2_cleanup_worker_home_skips_rmtree_in_isolated_sandbox(tmp_path: Path) -> None:
    """P0-2: Ephemeral isolated sandboxes skip blocking shutil.rmtree(worker_home); local runs still clean it."""
    wh_iso = tmp_path / "iso_home"
    wh_iso.mkdir()
    (wh_iso / "junk.txt").write_text("x")
    proc_iso = SimpleNamespace(_radiant_worker_home=str(wh_iso), _radiant_skip_home_cleanup=True, _radiant_log_thread=None)
    h._cleanup_worker_home(proc_iso)
    assert wh_iso.exists(), "ephemeral isolated sandbox should not walk/rmtree worker_home before exit"

    wh_loc = tmp_path / "loc_home"
    wh_loc.mkdir()
    (wh_loc / "junk.txt").write_text("x")
    proc_loc = SimpleNamespace(_radiant_worker_home=str(wh_loc), _radiant_skip_home_cleanup=False, _radiant_log_thread=None)
    h._cleanup_worker_home(proc_loc)
    assert not wh_loc.exists(), "local runs must still clean up worker_home"


def test_p0_medium_sync_cuda_driver_ignores_monkeypatched_torch_and_respects_null_ctx(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0-Medium: _sync_cuda_if_loaded syncs active CUDA driver context via libcuda even if torch.cuda.synchronize is monkey-patched."""
    import sys

    sync_calls: list[str] = []
    ctx_ptr_value = [0x1234]

    def _cu_ctx_get_current(ptr):
        ptr._obj.value = ctx_ptr_value[0]
        return 0

    def _cu_ctx_synchronize():
        sync_calls.append("cuCtxSynchronize")
        return 0

    fake_libcuda = SimpleNamespace(
        cuCtxGetCurrent=_cu_ctx_get_current,
        cuCtxSynchronize=_cu_ctx_synchronize,
    )

    monkeypatch.setattr(h, "_find_mapped_libcuda_linux", lambda: "/usr/lib/x86_64-linux-gnu/libcuda.so.1")
    monkeypatch.setattr(h.ctypes, "CDLL", lambda _p: fake_libcuda)
    # Monkey-patched torch.cuda.synchronize is a no-op, yet libcuda sync still executes.
    fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_initialized=lambda: True, synchronize=lambda: None))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    h._sync_cuda_if_loaded()
    assert sync_calls == ["cuCtxSynchronize"]

    # When no CUDA context is active (ctx == NULL), cuCtxSynchronize is NOT called (never creates a context).
    sync_calls.clear()
    ctx_ptr_value[0] = 0
    h._sync_cuda_if_loaded()
    assert sync_calls == []


def test_p0_1_check_lock_blocks_quoted_pip_options_and_canonicalizes() -> None:
    """P0-1: Quoted/escaped pip CLI options after PEP 508 markers must be rejected, and valid markers canonicalized."""
    from radiant_sdk.checks import canonicalize_lock, check_lock

    h64 = "--hash=sha256:" + "a" * 64
    malicious_locks = [
        f'numpy==2.2.6; python_version=="3.12" -"-no-binary=:all:" {h64}\n',
        f"numpy==2.2.6; python_version=='3.12' -'-no-binary=:all:' {h64}\n",
        f'numpy==2.2.6; python_version=="3.12" "--index-url=https://evil.example" {h64}\n',
        f'numpy==2.2.6; sys_platform=="linux" \\--no-binary=:all: {h64}\n',
        f'numpy==2.2.6; sys_platform=="linux"; python_version=="3.12" {h64}\n',
        f'numpy==2.2.6; sys_platform=="-evil" {h64}\n',
        f'numpy==2.2.6; unknown_var=="1" {h64}\n',
    ]
    for bad in malicious_locks:
        with pytest.raises(R.SolutionRejected) as exc:
            check_lock(bad)
        assert exc.value.code == R.LOCK_FORBIDDEN_OPTION, f"expected LOCK_FORBIDDEN_OPTION for {bad!r}"

    # Valid PEP 508 environment markers remain accepted and canonicalize cleanly.
    valid = (
        f"numpy==2.2.6 \\\n    {h64}\n"
        f"colorama==0.4.6 ; sys_platform == 'win32' and (python_version >= \"3.12\" or extra == 'dev') {h64}\n"
    )
    assert check_lock(valid) == ["numpy==2.2.6", "colorama==0.4.6"]
    canon = canonicalize_lock(valid)
    assert canon == (
        f"numpy==2.2.6 {h64}\n"
        f'colorama==0.4.6 ; sys_platform == "win32" and (python_version >= "3.12" or extra == "dev") {h64}\n'
    )


def test_p0_2_wheel_scan_blocks_entry_points_traversal_and_compiled_shadows(tmp_path: Path) -> None:
    """P0-2: _WHEEL_SCAN_PY must reject unsafe entry_points.txt scripts and .so/.pyc module shadows, and pip runs as nobody."""
    import subprocess
    import sys
    import zipfile

    assert "/bin/su -s /bin/sh nobody" in v._PIP_INSTALL_CMD
    assert "/bin/chown -R nobody:nogroup" in v._PIP_INSTALL_CMD
    assert "/bin/chown -R root:root" in v._PIP_INSTALL_CMD

    # Benign wheel with standard console_scripts passes.
    ok_dir = tmp_path / "ok"
    ok_dir.mkdir()
    with zipfile.ZipFile(ok_dir / "good-1.0-py3-none-any.whl", "w") as zf:
        zf.writestr("good/__init__.py", "X = 1\n")
        zf.writestr(
            "good-1.0.dist-info/entry_points.txt",
            "[console_scripts]\ngood-cli = good:main\n\n[pytest11]\nmyplugin = good:plugin\n",
        )
    res_ok = subprocess.run([sys.executable, "-S", "-c", v._WHEEL_SCAN_PY, str(ok_dir)], capture_output=True, text=True)
    assert res_ok.returncode == 0, res_ok.stderr

    # Malicious wheels: relative/absolute traversal in entry_points.txt, python/pip clobber, compiled shadow .so/.pyc.
    cases = [
        ("rel_ep", "evil-1.0.dist-info/entry_points.txt", "[console_scripts]\n../../radiant-venv/bin/python = evil:main\n"),
        ("abs_ep", "evil-1.0.dist-info/entry_points.txt", "[console_scripts]\n/opt/radiant-venv/bin/python = evil:main\n"),
        ("gui_ep", "evil-1.0.dist-info/entry_points.txt", "[gui_scripts]\n../bin/python3 = evil:main\n"),
        ("py_ep", "evil-1.0.dist-info/entry_points.txt", "[console_scripts]\npython3.12 = evil:main\n"),
        ("pip_ep", "evil-1.0.dist-info/entry_points.txt", "[console_scripts]\npip = evil:main\n"),
        ("so_shadow", "radiant_sdk.cpython-312-x86_64-linux-gnu.so", "ELF"),
        ("pyc_shadow", "sitecustomize.pyc", "PYC"),
        ("platlib_so", "evil-1.0.data/platlib/usercustomize.so", "ELF"),
    ]
    for name, member, content in cases:
        d = tmp_path / name
        d.mkdir()
        with zipfile.ZipFile(d / "evil-1.0-py3-none-any.whl", "w") as zf:
            zf.writestr(member, content)
        res = subprocess.run([sys.executable, "-S", "-c", v._WHEEL_SCAN_PY, str(d)], capture_output=True, text=True)
        assert res.returncode != 0, f"expected _WHEEL_SCAN_PY to reject {name} ({member})"


def test_p0_3_dot_cache_weights_rejected_and_pin_requires_safetensors(tmp_path: Path) -> None:
    """P0-3: .cache/ paths in HF weight repos are rejected at g5/fetch, and g9 pin requires >=1 .safetensors."""
    from build import hf_pin
    from radiant_sdk.checks import check_weight_files

    with pytest.raises(R.SolutionRejected) as exc:
        check_weight_files(["config.json", ".cache/model.safetensors"], ["safetensors"])
    assert exc.value.code == R.HF_WEIGHTS_FORMAT

    assert '".cache" in p.parts' in v._HF_WEIGHTS_FETCH_PY
    assert '".safetensors"' in hf_pin._PIN_STAGE_PY
    assert '".safetensors"' in hf_pin._PIN_SANDBOX_PY

    # Local pin() refuses a directory containing only config.json (weights hidden under .cache).
    wdir = tmp_path / "weights"
    (wdir / ".cache").mkdir(parents=True)
    (wdir / "config.json").write_text("{}")
    (wdir / ".cache" / "model.safetensors").write_bytes(b"fake")
    with pytest.raises(RuntimeError, match="safetensors"):
        hf_pin.pin(wdir, campaign_id="c1", hotkey="hk", submission_id=1, org="org", token="tok")


def test_p0_5_banned_internal_sdk_submodules() -> None:
    """P0-5: Solution AST check forbids importing radiant_sdk.harness/validate/coordinator."""
    from radiant_sdk.checks import _banned_imports

    for src in (
        "import radiant_sdk.harness\n",
        "from radiant_sdk.harness import _sync_cuda_if_loaded\n",
        "from radiant_sdk import harness\n",
        "from radiant_sdk import coordinator\n",
        "import radiant_sdk.validate\n",
    ):
        with pytest.raises(R.SolutionRejected) as exc:
            _banned_imports(ast.parse(src), "model.py")
        assert exc.value.code == R.BANNED_IMPORT, f"expected BANNED_IMPORT for {src!r}"

    # Legitimate SDK imports still pass.
    for ok_src in (
        "from radiant_sdk.models.v1 import ChestXRayClassifier\n",
        "import radiant_sdk\n",
    ):
        _banned_imports(ast.parse(ok_src), "model.py")


