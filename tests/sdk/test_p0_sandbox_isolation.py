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

