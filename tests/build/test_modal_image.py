"""Unit tests for build/modal_image.py and secret redaction."""

from __future__ import annotations

import contextlib
import json
import os
import stat
import subprocess
import sys
import types

import pytest

from build.modal_image import (
    IMAGE_PREFIX,
    _child,
    _child_env,
    _read_modal_credentials,
    _tail,
    _write_modal_config,
    build_image,
)
from radiant_sdk import reasons as R
from radiant_sdk.redact import redact_text


def test_child_env_strips_worker_secrets():
    env = _child_env({
        "PATH": "/usr/bin",
        "MODAL_TOKEN_ID": "ak-1234567890",
        "MODAL_TOKEN_SECRET": "as-1234567890",
        "MODAL_CONFIG_PATH": "/tmp/modal.toml",
        "MODAL_PROFILE": "prod",
        "HF_PIN_TOKEN": "hf_secretsecretsecret",
        "RADIANT_S3_SECRET_KEY": "s3secret",
        "RADIANT_DATABASE_URL": "postgresql://radiant:pw@postgres:5432/radiant",
        "DATAHIVE_API_KEY": "dh-key",
    })
    assert env == {"PATH": "/usr/bin", "MODAL_CONFIG_PATH": "/tmp/modal.toml", "MODAL_PROFILE": "prod"}
    assert "MODAL_TOKEN_ID" not in env
    assert "MODAL_TOKEN_SECRET" not in env

    overridden = _child_env(
        {"PATH": "/usr/bin", "MODAL_CONFIG_PATH": "/old/modal.toml"},
        modal_config_path="/new/modal.toml",
    )
    assert overridden == {"PATH": "/usr/bin", "MODAL_CONFIG_PATH": "/new/modal.toml"}


def test_redact_text_scrubs_credentials():
    raw = (
        "db=postgresql://radiant:s3cr3t@postgres:5432/radiant "
        "hf=hf_abcdefghijklmnopqrstuvwxyz "
        "modal=ak-1234567890ab as-1234567890ab wk-1234567890ab "
        "MODAL_TOKEN_ID=custom_modal_id_val "
        "MODAL_TOKEN_SECRET=\"custom_modal_secret_val==\" "
        "{'MODAL_TOKEN_ID': 'dict_modal_id', 'MODAL_TOKEN_SECRET': 'dict_modal_secret'} "
        "MODAL_OAUTH_REFRESH_TOKEN=oauth_refresh_xyz "
        "token_id = \"toml_token_id_val\" "
        "token_secret = \"toml_token_secret_val\" "
        "hip=hip_1234567890 "
        "hdr=Bearer eyJhbGciOiJIUzI1NiJ9.payload "
        "sig=X-Amz-Signature=deadbeef0123"
    )
    out = redact_text(raw)
    for leaked in (
        "s3cr3t",
        "hf_abcdef",
        "ak-123456",
        "as-123456",
        "wk-123456",
        "custom_modal_id_val",
        "custom_modal_secret_val",
        "dict_modal_id",
        "dict_modal_secret",
        "oauth_refresh_xyz",
        "toml_token_id_val",
        "toml_token_secret_val",
        "hip_123456",
        "eyJhbG",
        "deadbeef0123",
    ):
        assert leaked not in out

    # Non-secret lines must not be corrupted across newlines or tokenizer IDs.
    safe = "MODAL_TOKEN_ID=\nNEXT_LINE=keep_me\npad_token_id = 0\neos_token_id = \"2\""
    assert redact_text(safe) == safe


def test_build_image_kills_timed_out_child_and_redacts_failure(tmp_path, monkeypatch):
    real_popen = subprocess.Popen

    def fake_popen(cmd, **kwargs):
        assert "HF_PIN_TOKEN" not in kwargs["env"]
        return real_popen([sys.executable, "-c", "import time; time.sleep(30)"],
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)

    monkeypatch.setenv("HF_PIN_TOKEN", "hf_topsecrettokentopsecret")
    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    with pytest.raises(R.SolutionRejected) as exc:
        build_image(tmp_path, tmp_path, timeout_s=0.3)
    assert exc.value.code == R.BUILD_TIMEOUT

    def failing_popen(cmd, **kwargs):
        return real_popen(
            [sys.executable, "-c", "print('err hf_topsecrettokentopsecret'); raise SystemExit(1)"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)

    monkeypatch.setattr(subprocess, "Popen", failing_popen)
    with pytest.raises(R.SolutionRejected) as exc2:
        build_image(tmp_path, tmp_path, timeout_s=10)
    assert exc2.value.code == R.BUILD_FAILED
    assert "hf_topsecret" not in exc2.value.detail

    def ok_popen(cmd, **kwargs):
        return real_popen(
            [sys.executable, "-c", f"print('step 1'); print('{IMAGE_PREFIX}im-abc123')"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)

    monkeypatch.setattr(subprocess, "Popen", ok_popen)
    built = build_image(tmp_path, tmp_path, timeout_s=10)
    assert built.image_id == "im-abc123" and "step 1" in built.log
    assert _tail("x" * 250_000).startswith("[earlier output trimmed]\n")

    from build.modal_image import INFRA_EXIT_CODE

    def infra_popen(cmd, **kwargs):
        return real_popen(
            [sys.executable, "-c", f"print('modal 503'); raise SystemExit({INFRA_EXIT_CODE})"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)

    monkeypatch.setattr(subprocess, "Popen", infra_popen)
    with pytest.raises(R.InfraUnavailable) as exc3:
        build_image(tmp_path, tmp_path, timeout_s=10)
    assert exc3.value.code == R.BUILD_INFRA_ERROR


def test_build_image_streams_bounded_output_and_preserves_image_id(tmp_path, monkeypatch):
    from build.modal_image import MAX_LOG_BYTES

    real_popen = subprocess.Popen
    script = (
        f"print('x' * {MAX_LOG_BYTES + 50_000})\n"
        f"print('{IMAGE_PREFIX}im-streamed123')\n"
        f"print('y' * {MAX_LOG_BYTES + 10_000})\n"
    )

    def noisy_popen(cmd, **kwargs):
        return real_popen(
            [sys.executable, "-c", script],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True,
        )

    monkeypatch.setattr(subprocess, "Popen", noisy_popen)
    built = build_image(tmp_path, tmp_path, timeout_s=10)
    assert built.image_id == "im-streamed123"
    assert built.log.startswith("[earlier output trimmed]\n")
    assert len(built.log) <= MAX_LOG_BYTES + len("[earlier output trimmed]\n")


def test_build_image_passes_modal_creds_via_temp_config_and_cleans_up(tmp_path, monkeypatch):
    real_popen = subprocess.Popen
    monkeypatch.setenv("MODAL_TOKEN_ID", "ak-parenttoken1234")
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "as-parentsecret5678")
    monkeypatch.setenv("MODAL_PROFILE", "validator-prof")

    seen: dict[str, object] = {}

    def ok_popen(cmd, **kwargs):
        env = kwargs["env"]
        assert "MODAL_TOKEN_ID" not in env
        assert "MODAL_TOKEN_SECRET" not in env
        cfg_path = env["MODAL_CONFIG_PATH"]
        seen["cfg_path"] = cfg_path
        seen["mode"] = stat.S_IMODE(os.stat(cfg_path).st_mode)
        seen["creds"] = _read_modal_credentials(cfg_path, env.get("MODAL_PROFILE"))
        return real_popen(
            [sys.executable, "-c", f"print('{IMAGE_PREFIX}im-cfg123')"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True,
        )

    monkeypatch.setattr(subprocess, "Popen", ok_popen)
    built = build_image(tmp_path, tmp_path, timeout_s=10)
    assert built.image_id == "im-cfg123"
    assert seen["mode"] == 0o600
    assert seen["creds"] == ("ak-parenttoken1234", "as-parentsecret5678")
    assert not os.path.exists(str(seen["cfg_path"]))

    # Temp config file is also deleted on timeout and on Popen errors.
    timeout_cfg: list[str] = []

    def timeout_popen(cmd, **kwargs):
        timeout_cfg.append(kwargs["env"]["MODAL_CONFIG_PATH"])
        return real_popen(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True,
        )

    monkeypatch.setattr(subprocess, "Popen", timeout_popen)
    with pytest.raises(R.SolutionRejected) as exc:
        build_image(tmp_path, tmp_path, timeout_s=0.3)
    assert exc.value.code == R.BUILD_TIMEOUT
    assert timeout_cfg and not os.path.exists(timeout_cfg[0])

    err_cfg: list[str] = []

    def boom_popen(cmd, **kwargs):
        err_cfg.append(kwargs["env"]["MODAL_CONFIG_PATH"])
        raise OSError("spawn failed")

    monkeypatch.setattr(subprocess, "Popen", boom_popen)
    with pytest.raises(OSError, match="spawn failed"):
        build_image(tmp_path, tmp_path, timeout_s=10)
    assert err_cfg and not os.path.exists(err_cfg[0])


def test_build_image_preserves_existing_modal_config_path_when_tokens_unset(tmp_path, monkeypatch):
    real_popen = subprocess.Popen
    monkeypatch.delenv("MODAL_TOKEN_ID", raising=False)
    monkeypatch.delenv("MODAL_TOKEN_SECRET", raising=False)
    existing_cfg = tmp_path / "existing.toml"
    existing_cfg.write_text('[default]\nactive = true\ntoken_id = "ak-existing1234"\ntoken_secret = "as-existing5678"\n')
    monkeypatch.setenv("MODAL_CONFIG_PATH", str(existing_cfg))

    seen_cfg: list[str] = []

    def ok_popen(cmd, **kwargs):
        seen_cfg.append(kwargs["env"]["MODAL_CONFIG_PATH"])
        return real_popen(
            [sys.executable, "-c", f"print('{IMAGE_PREFIX}im-existing123')"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True,
        )

    monkeypatch.setattr(subprocess, "Popen", ok_popen)
    built = build_image(tmp_path, tmp_path, timeout_s=10)
    assert built.image_id == "im-existing123"
    assert seen_cfg == [str(existing_cfg)]
    assert existing_cfg.exists()


def test_child_reads_credentials_from_modal_config_path(tmp_path, monkeypatch, capsys):
    code_dir = tmp_path / "code"
    weights_dir = tmp_path / "weights"
    code_dir.mkdir()
    weights_dir.mkdir()
    (code_dir / "requirements.lock").write_text("")
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps({
        "code_dir": str(code_dir),
        "weights_dir": str(weights_dir),
        "app_name": "radiant-validator",
        "environment": "test-env",
    }))

    cfg_path = _write_modal_config({
        "MODAL_TOKEN_ID": "ak-childtoken1234",
        "MODAL_TOKEN_SECRET": "as-childsecret5678",
        "MODAL_PROFILE": "custom-prof",
    })
    assert cfg_path is not None
    try:
        monkeypatch.delenv("MODAL_TOKEN_ID", raising=False)
        monkeypatch.delenv("MODAL_TOKEN_SECRET", raising=False)
        monkeypatch.setenv("MODAL_CONFIG_PATH", cfg_path)
        monkeypatch.setenv("MODAL_PROFILE", "custom-prof")

        calls: dict[str, object] = {}

        class FakeClient:
            def __enter__(self):
                calls["entered"] = True
                return self

            def __exit__(self, exc_type, exc, tb):
                calls["closed"] = True

        fake_client = FakeClient()

        class FakeClientCls:
            @staticmethod
            def from_credentials(token_id, token_secret):
                calls["creds"] = (token_id, token_secret)
                return fake_client

        class FakeAppCls:
            @staticmethod
            def lookup(name, *, client=None, create_if_missing=False, environment_name=None):
                calls["lookup"] = (name, client, create_if_missing, environment_name)
                return "fake-app"

        class FakeBuilt:
            object_id = "im-from-cfg-999"

        class FakeImage:
            def build(self, app):
                calls["build_app"] = app
                return FakeBuilt()

        fake_modal = types.ModuleType("modal")
        fake_modal.Client = FakeClientCls
        fake_modal.App = FakeAppCls
        fake_modal.enable_output = contextlib.nullcontext

        import radiant_sdk.validate as validate_mod

        monkeypatch.setitem(sys.modules, "modal", fake_modal)
        monkeypatch.setattr(validate_mod, "solution_image", lambda m, c, w, l: FakeImage())

        rc = _child(str(spec_path))
        assert rc == 0
        assert calls["creds"] == ("ak-childtoken1234", "as-childsecret5678")
        assert calls["entered"] is True
        assert calls["closed"] is True
        assert calls["lookup"] == ("radiant-validator", fake_client, True, "test-env")
        assert calls["build_app"] == "fake-app"
        assert f"{IMAGE_PREFIX}im-from-cfg-999" in capsys.readouterr().out
        assert "MODAL_TOKEN_ID" not in os.environ
        assert "MODAL_TOKEN_SECRET" not in os.environ
    finally:
        os.unlink(cfg_path)


def test_modal_sdk_reads_written_config_file_without_token_env():
    cfg_path = _write_modal_config({
        "MODAL_TOKEN_ID": "ak-sdkverify1234",
        "MODAL_TOKEN_SECRET": "as-sdkverify5678",
        "MODAL_PROFILE": "ci-profile",
    })
    assert cfg_path is not None
    try:
        env = _child_env(
            {"PATH": os.environ.get("PATH", ""), "HOME": "/nonexistent-home", "MODAL_PROFILE": "ci-profile"},
            modal_config_path=cfg_path,
        )
        assert "MODAL_TOKEN_ID" not in env
        assert "MODAL_TOKEN_SECRET" not in env
        out = subprocess.check_output(
            [
                sys.executable,
                "-c",
                "from modal.config import config; print(config['token_id'], config['token_secret'])",
            ],
            env=env,
            text=True,
        )
        assert out.strip() == "ak-sdkverify1234 as-sdkverify5678"
    finally:
        os.unlink(cfg_path)


def test_build_image_passes_remote_weights_spec_and_hf_token_in_mode_0600_spec_only(tmp_path, monkeypatch):
    real_popen = subprocess.Popen
    seen: dict[str, object] = {}

    def ok_popen(cmd, **kwargs):
        spec_path = cmd[-1]
        seen["env"] = dict(kwargs["env"])
        seen["spec_mode"] = stat.S_IMODE(os.stat(spec_path).st_mode)
        seen["spec"] = json.loads(open(spec_path).read())
        return real_popen(
            [sys.executable, "-c", f"print('{IMAGE_PREFIX}im-remote-hf')"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True,
        )

    monkeypatch.setattr(subprocess, "Popen", ok_popen)
    wspec = {
        "repo": "org/model",
        "revision": "a" * 40,
        "max_weights_mb": 2048,
        "expected_files": ["model.safetensors"],
        "lfs_hashes": {"model.safetensors": "1" * 64},
    }
    built = build_image(tmp_path, None, timeout_s=10, weights_spec=wspec, hf_token="hf_ephemeral_token_12345")
    assert built.image_id == "im-remote-hf"
    assert seen["spec_mode"] == 0o600
    assert "HF_TOKEN" not in seen["env"]
    assert seen["spec"]["weights_dir"] is None
    assert seen["spec"]["weights_spec"] == wspec
    assert seen["spec"]["hf_token"] == "hf_ephemeral_token_12345"
    assert str(seen["spec"]["hf_infra_marker"]).startswith("RADIANT_HF_INFRA_")


def test_build_image_maps_transient_hf_marker_to_infra_error_but_keeps_miner_failures_rejected(tmp_path, monkeypatch):
    real_popen = subprocess.Popen
    wspec = {
        "repo": "org/model",
        "revision": "a" * 40,
        "max_weights_mb": 2048,
        "expected_files": ["model.safetensors"],
        "lfs_hashes": {},
    }

    # 1. Transient HF outage inside Modal's remote image build emits the per-build marker -> BUILD_INFRA_ERROR.
    def hf_outage_popen(cmd, **kwargs):
        spec = json.loads(open(cmd[-1]).read())
        marker = spec["hf_infra_marker"]
        return real_popen(
            [sys.executable, "-c", f"import sys; print('{marker} hf http 503: Service Unavailable'); sys.exit(1)"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True,
        )

    monkeypatch.setattr(subprocess, "Popen", hf_outage_popen)
    with pytest.raises(R.InfraUnavailable) as ei:
        build_image(tmp_path, None, timeout_s=10, weights_spec=wspec, hf_token="hf_ephemeral_token_12345")
    assert ei.value.code == R.BUILD_INFRA_ERROR
    assert "RADIANT_HF_INFRA_" not in ei.value.detail
    assert "503" in ei.value.detail

    # 2. Genuine miner build failure (no marker, non-75 exit) stays BUILD_FAILED (rejected).
    def miner_fail_popen(cmd, **kwargs):
        return real_popen(
            [sys.executable, "-c", "import sys; print('ERROR: Invalid requirement hash'); sys.exit(1)"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True,
        )

    monkeypatch.setattr(subprocess, "Popen", miner_fail_popen)
    with pytest.raises(R.SolutionRejected) as er:
        build_image(tmp_path, None, timeout_s=10, weights_spec=wspec, hf_token="hf_ephemeral_token_12345")
    assert er.value.code == R.BUILD_FAILED


def test_child_forwards_remote_weights_spec_and_maps_marker_exception_to_infra_exit(tmp_path, monkeypatch):
    import types
    import radiant_sdk.validate as validate_mod
    from build.modal_image import INFRA_EXIT_CODE, _child

    code_dir = tmp_path / "code"
    code_dir.mkdir()
    (code_dir / "requirements.lock").write_text("")
    wspec = {
        "repo": "org/model",
        "revision": "b" * 40,
        "max_weights_mb": 512,
        "expected_files": ["model.safetensors"],
        "lfs_hashes": {"model.safetensors": "2" * 64},
    }
    captured: dict[str, object] = {}

    class _FakeBuilt:
        object_id = "im-child-remote"

    class _FakeImage:
        def build(self, _app):
            if captured.get("raise_marker"):
                raise RuntimeError(f"ImageBuildError: {captured['hf_infra_marker']} hf http 429")
            return _FakeBuilt()

    def _fake_solution_image(_modal, cdir, wdir, lock, *, weights_spec=None, hf_token="", hf_infra_marker="", spec_dir=None):
        captured["code_dir"] = cdir
        captured["weights_dir"] = wdir
        captured["weights_spec"] = weights_spec
        captured["hf_token"] = hf_token
        captured["hf_infra_marker"] = hf_infra_marker
        captured["spec_dir"] = spec_dir
        assert spec_dir is not None and spec_dir != cdir
        return _FakeImage()

    fake_modal = types.ModuleType("modal")
    fake_modal.App = types.SimpleNamespace(lookup=lambda *a, **k: object())  # type: ignore[attr-defined]
    fake_modal.enable_output = lambda: contextlib.nullcontext()  # type: ignore[attr-defined]
    monkeypatch.delenv("MODAL_CONFIG_PATH", raising=False)
    monkeypatch.setitem(sys.modules, "modal", fake_modal)
    monkeypatch.setattr(validate_mod, "solution_image", _fake_solution_image)

    spec_file = tmp_path / "spec.json"
    spec_file.write_text(json.dumps({
        "code_dir": str(code_dir),
        "weights_dir": None,
        "weights_spec": wspec,
        "hf_token": "hf_tok_remote_child",
        "hf_infra_marker": "RADIANT_HF_INFRA_deadbeef",
        "app_name": "radiant-validator",
        "environment": None,
    }))
    assert _child(str(spec_file)) == 0
    assert captured["weights_dir"] is None
    assert captured["weights_spec"] == wspec
    assert captured["hf_token"] == "hf_tok_remote_child"
    assert captured["hf_infra_marker"] == "RADIANT_HF_INFRA_deadbeef"

    captured["raise_marker"] = True
    assert _child(str(spec_file)) == INFRA_EXIT_CODE


def test_build_image_and_child_support_opaque_code_zip_bytes_without_code_dir(tmp_path, monkeypatch):
    import radiant_sdk.validate as validate_mod

    real_popen = subprocess.Popen
    seen: dict[str, object] = {}

    def ok_popen(cmd, **kwargs):
        spec = json.loads(open(cmd[-1]).read())
        seen["spec"] = spec
        seen["zip_exists_during_build"] = os.path.exists(spec["code_zip"])
        seen["zip_mode"] = stat.S_IMODE(os.stat(spec["code_zip"]).st_mode)
        seen["zip_bytes"] = open(spec["code_zip"], "rb").read()
        return real_popen(
            [sys.executable, "-c", f"print('{IMAGE_PREFIX}im-code-zip')"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True,
        )

    monkeypatch.setattr(subprocess, "Popen", ok_popen)
    csha = "sha256:" + "a" * 64
    built = build_image(
        None,
        None,
        timeout_s=10,
        weights_spec={
            "repo": "org/model",
            "revision": "b" * 40,
            "max_weights_mb": 512,
            "expected_files": ["model.safetensors"],
            "lfs_hashes": {},
        },
        code_zip_bytes=b"opaque-zip-payload",
        lock_text="numpy==2.2.6 --hash=sha256:" + "0" * 64 + "\n",
        expected_code_sha256=csha,
        max_zip_mb=10,
        max_unzipped_mb=50,
    )
    assert built.image_id == "im-code-zip"
    assert seen["zip_exists_during_build"] is True
    assert seen["zip_mode"] == 0o600
    assert seen["zip_bytes"] == b"opaque-zip-payload"
    assert seen["spec"]["code_dir"] is None
    assert seen["spec"]["expected_code_sha256"] == csha
    assert not os.path.exists(seen["spec"]["code_zip"])  # cleaned up in finally

    # Verify _child forwards code_zip + lock_text without needing code_dir.
    code_zip_path = tmp_path / "code.zip"
    code_zip_path.write_bytes(b"opaque-zip-payload")
    captured: dict[str, object] = {}

    class _FakeBuilt:
        object_id = "im-child-code-zip"

    class _FakeImage:
        def build(self, _app):
            return _FakeBuilt()

    def _fake_solution_image(
        _modal, cdir, wdir, lock, *,
        weights_spec=None, hf_token="", hf_infra_marker="", spec_dir=None,
        code_zip=None, expected_code_sha256="", max_zip_mb=64, max_unzipped_mb=256,
    ):
        captured.update(
            code_dir=cdir, weights_dir=wdir, lock=lock, weights_spec=weights_spec,
            code_zip=code_zip, expected_code_sha256=expected_code_sha256,
            max_zip_mb=max_zip_mb, max_unzipped_mb=max_unzipped_mb,
        )
        return _FakeImage()

    fake_modal = types.ModuleType("modal")
    fake_modal.App = types.SimpleNamespace(lookup=lambda *a, **k: object())  # type: ignore[attr-defined]
    fake_modal.enable_output = lambda: contextlib.nullcontext()  # type: ignore[attr-defined]
    monkeypatch.delenv("MODAL_CONFIG_PATH", raising=False)
    monkeypatch.setitem(sys.modules, "modal", fake_modal)
    monkeypatch.setattr(validate_mod, "solution_image", _fake_solution_image)

    spec_file = tmp_path / "spec.json"
    spec_file.write_text(json.dumps({
        "code_dir": None,
        "code_zip": str(code_zip_path),
        "lock_text": "numpy==2.2.6 --hash=sha256:" + "0" * 64 + "\n",
        "expected_code_sha256": csha,
        "max_zip_mb": 10,
        "max_unzipped_mb": 50,
        "weights_dir": None,
        "weights_spec": {
            "repo": "org/model",
            "revision": "b" * 40,
            "max_weights_mb": 512,
            "expected_files": ["model.safetensors"],
            "lfs_hashes": {},
        },
        "hf_token": "",
        "hf_infra_marker": "RADIANT_HF_INFRA_test",
        "app_name": "radiant-validator",
        "environment": None,
    }))
    assert _child(str(spec_file)) == 0
    assert captured["code_dir"] is None
    assert captured["code_zip"] == code_zip_path
    assert captured["expected_code_sha256"] == csha
    assert captured["max_zip_mb"] == 10 and captured["max_unzipped_mb"] == 50

    # Verify partial temp code zip is still cleaned up if writing fails mid-write.
    import tempfile

    created_paths: list[str] = []
    real_ntf = tempfile.NamedTemporaryFile

    class _FailingWriteFile:
        def __init__(self, inner):
            self._inner = inner
            self.name = inner.name

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *exc):
            return self._inner.__exit__(*exc)

        def write(self, _data):
            raise OSError("disk full")

    def _failing_ntf(*a, **k):
        f = real_ntf(*a, **k)
        if k.get("prefix") == "radiant-code-":
            created_paths.append(f.name)
            return _FailingWriteFile(f)
        return f

    monkeypatch.setattr(tempfile, "NamedTemporaryFile", _failing_ntf)
    with pytest.raises(OSError, match="disk full"):
        build_image(None, None, timeout_s=10, code_zip_bytes=b"abc")
    assert len(created_paths) == 1 and not os.path.exists(created_paths[0])


def test_build_image_preserves_full_redacted_log_on_failure_and_timeout(tmp_path, monkeypatch):
    real_popen = subprocess.Popen

    # 1. Failing build with >15 lines keeps full redacted log on exc.log while exc.detail stays concise.
    script = (
        "print('STEP 1: pip download failed with REAL_ROOT_CAUSE hf_secretvalue123456')\n"
        "for i in range(30):\n"
        "    print(f'trailing line {i}')\n"
        "raise SystemExit(1)\n"
    )

    def fail_popen(cmd, **kwargs):
        assert "-u" in cmd
        return real_popen(
            [sys.executable, "-u", "-c", script],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True,
        )

    monkeypatch.setattr(subprocess, "Popen", fail_popen)
    with pytest.raises(R.SolutionRejected) as exc:
        build_image(tmp_path, tmp_path, timeout_s=10)
    assert exc.value.code == R.BUILD_FAILED
    assert "REAL_ROOT_CAUSE" not in exc.value.detail  # concise tail only
    assert exc.value.log is not None
    assert "REAL_ROOT_CAUSE" in exc.value.log
    assert "trailing line 29" in exc.value.log
    assert "hf_secretvalue123456" not in exc.value.log
    assert "hf_secretvalue123456" not in exc.value.detail

    # 2. Timed-out build preserves partial streamed output (redacted) on exc.log.
    timeout_script = (
        "import time\n"
        "print('partial build step hf_timeoutsecret999', flush=True)\n"
        "time.sleep(30)\n"
    )

    def timeout_popen(cmd, **kwargs):
        return real_popen(
            [sys.executable, "-u", "-c", timeout_script],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True,
        )

    monkeypatch.setattr(subprocess, "Popen", timeout_popen)
    with pytest.raises(R.SolutionRejected) as exc_t:
        build_image(tmp_path, tmp_path, timeout_s=0.4)
    assert exc_t.value.code == R.BUILD_TIMEOUT
    assert exc_t.value.log is not None
    assert "partial build step" in exc_t.value.log
    assert "hf_timeoutsecret999" not in exc_t.value.log
    assert "image build exceeded" in exc_t.value.log


def test_child_handles_image_build_error_and_fetches_cached_layer_logs(tmp_path, monkeypatch, capsys):
    import types
    import radiant_sdk.validate as validate_mod
    from build.modal_image import INFRA_EXIT_CODE, _child

    code_dir = tmp_path / "code"
    code_dir.mkdir()
    (code_dir / "requirements.lock").write_text("")

    class ImageBuildError(Exception):
        pass

    state = {"stream": "", "fetched": [], "fetch_calls": 0}

    class _FakeLogs:
        def fetch(self, *, layers=1):
            assert layers == 1
            state["fetch_calls"] += 1
            return [types.SimpleNamespace(message=m) for m in state["fetched"]]

    class _FakeImage:
        logs = _FakeLogs()

        def build(self, _app):
            if state["stream"]:
                print(state["stream"], flush=True)
            raise ImageBuildError("Image build for im-fail123 failed.")

    fake_modal = types.ModuleType("modal")
    fake_modal.App = types.SimpleNamespace(lookup=lambda *a, **k: object())  # type: ignore[attr-defined]
    fake_modal.enable_output = lambda: contextlib.nullcontext()  # type: ignore[attr-defined]
    monkeypatch.delenv("MODAL_CONFIG_PATH", raising=False)
    monkeypatch.setitem(sys.modules, "modal", fake_modal)
    monkeypatch.setattr(validate_mod, "solution_image", lambda *a, **k: _FakeImage())

    spec_file = tmp_path / "spec.json"
    spec_file.write_text(json.dumps({
        "code_dir": str(code_dir),
        "weights_dir": str(tmp_path),
        "hf_infra_marker": "RADIANT_HF_INFRA_abc123",
        "app_name": "radiant-validator",
        "environment": None,
    }))

    # Case 1: Fresh failure already streamed logs -> exits 1 cleanly without traceback or duplicate fetch.
    state.update(stream="Step 1: pip error details\n", fetched=["should not fetch\n"], fetch_calls=0)
    assert _child(str(spec_file)) == 1
    out1 = capsys.readouterr().out
    assert "Step 1: pip error details" in out1
    assert "ImageBuildError: Image build for im-fail123 failed." in out1
    assert "Traceback" not in out1
    assert state["fetch_calls"] == 0

    # Case 2: Cached failure streamed nothing -> fetches failed layer logs cleanly.
    state.update(stream="", fetched=["Step 1: cached layer error\n"], fetch_calls=0)
    assert _child(str(spec_file)) == 1
    out2 = capsys.readouterr().out
    assert "Step 1: cached layer error" in out2
    assert "ImageBuildError: Image build for im-fail123 failed." in out2
    assert state["fetch_calls"] == 1

    # Case 3: Cached failure fetched logs contain hf_infra_marker -> maps to INFRA_EXIT_CODE.
    state.update(stream="", fetched=["RADIANT_HF_INFRA_abc123 hf http 503\n"], fetch_calls=0)
    assert _child(str(spec_file)) == INFRA_EXIT_CODE
    capsys.readouterr()
