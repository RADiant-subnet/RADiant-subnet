"""Unit tests for 3-phase per-submission Modal App attribution (unzip, build, eval)."""

from __future__ import annotations

import base64
import hashlib
import json
import sys
import threading
import types
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from modal._utils.name_utils import check_tag_dict, is_valid_object_name

import config
from build.hf_pin import pin_from_image
from build.modal_gate import (
    GATE_RECEIVED_MARKER,
    GATE_RESULT_PREFIX,
    GATE_STARTED_MARKER,
    GateInspectResult,
    _seal_blob,
    inspect_zip_in_modal,
)
from radiant_sdk.harness import LOADED_MARKER, RESULT_PREFIX, STARTED_MARKER
from sandbox import MODAL_APP_NAME_MAX, submission_app_name
from sandbox.modal_runner import run_round_entry
from worker.pipeline import Deps, Run, g1_integrity, g7_build, g8_qualify, real_deps

HOTKEY = "5GZ9S5qgBrHCMr3kdvQ8hXdpZqz9D4eW7xvYxpRQHoVUuGKi"


def _manifest(campaign_id: str = "testnet-cxr-001") -> dict:
    return {
        "campaign_id": campaign_id,
        "labels": ["tuberculosis"],
        "solution": {
            "base_class": "radiant_sdk.models.v1:ChestXRayClassifier",
            "sdk_version": "1.0.0",
        },
        "hardware": {
            "allowed_gpus": ["T4"],
            "max_cpus": 4,
            "max_memory_mib": 16384,
            "min_memory_mib": 1024,
        },
        "limits": {
            "max_solution_zip_mb": 10,
            "max_solution_unzipped_mb": 50,
            "max_weights_mb": 2048,
            "modal_build_timeout_s": 600,
            "model_load_timeout_s": 60,
            "eval_timeout_min_s": 60,
            "eval_timeout_per_megapixel_s": 1.0,
        },
        "harness": {"prediction_decimals": 4, "max_batch_size": 5},
        "scoring_rule": {"pricing_version": "modal-sandbox-v2"},
    }


def test_submission_app_name_produces_three_distinct_modal_apps_per_submission() -> None:
    unzip_app = submission_app_name("testnet-cxr-001", 42, "unzip")
    build_app = submission_app_name("testnet-cxr-001", 42, "build")
    eval_app = submission_app_name("testnet-cxr-001", 42, "eval")

    assert unzip_app == "radiant-testnet-cxr-001-s42-unzip"
    assert build_app == "radiant-testnet-cxr-001-s42-build"
    assert eval_app == "radiant-testnet-cxr-001-s42-eval"
    assert len({unzip_app, build_app, eval_app}) == 3
    for app_name in (unzip_app, build_app, eval_app):
        assert is_valid_object_name(app_name)

    for phase in ("unzip", "build", "eval"):
        long_name = submission_app_name("a" * 80, 123456, phase)
        assert len(long_name) <= MODAL_APP_NAME_MAX
        assert long_name.startswith("radiant-") and long_name.endswith(f"-s123456-{phase}")
        assert is_valid_object_name(long_name)

    sanitized = submission_app_name("cxr / beta 01!", 7, "unzip")
    assert sanitized == "radiant-cxr-beta-01-s7-unzip"
    assert is_valid_object_name(sanitized)

    with pytest.raises(ValueError):
        submission_app_name("testnet-cxr-001", -1, "build")
    with pytest.raises(ValueError):
        submission_app_name("testnet-cxr-001", True, "build")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        submission_app_name("testnet-cxr-001", 1, "unknown")
    with pytest.raises(ValueError):
        submission_app_name("---", 1, "eval")


def test_pipeline_gates_and_real_deps_route_unzip_build_and_eval_to_distinct_apps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.worker.test_pipeline_unit import _FakeConn, _dummy_deps

    lease = datetime(2026, 12, 13, 22, 0, tzinfo=timezone.utc)
    conn = _FakeConn(lease_owned=True, lease_val=lease)
    manifest = _manifest("testnet-cxr-001")
    raw_zip = b"PK\x03\x04dummy-zip-bytes"
    raw_sha = "sha256:" + hashlib.sha256(raw_zip).hexdigest()
    code_sha = "sha256:" + "a" * 64
    bucket = {
        "solutions/s42.zip": raw_zip,
        "solutions/s42.code.zip": raw_zip,
    }

    seen_unzip_calls: list[tuple[bool, str | None, int | None]] = []
    seen_build_apps: list[str | None] = []
    seen_qualify_calls: list[tuple[str | None, int | None]] = []

    def fake_inspect_zip(
        zip_bytes,
        *,
        manifest,
        expected_sha256,
        expected_code_sha256,
        resumed=False,
        app_name=None,
        submission_id=None,
    ):
        seen_unzip_calls.append((resumed, app_name, submission_id))
        return GateInspectResult(
            ok=True,
            stage="ok",
            files={"solution.py": 6},
            descriptor={"gpu": "T4", "cpus": 2, "memory_mib": 4096, "batch_size": 5},
            env={"HF_REPO_ID": "org/model", "HF_REVISION": "b" * 40},
            lock_text="",
            stripped_bytes=zip_bytes,
        )

    def fake_build(code_target, weights_ref, timeout, *, app_name=None):
        seen_build_apps.append(app_name)
        return SimpleNamespace(image_id="im-sub42", log="ok")

    def fake_qualify(image_id, descriptor, manifest_arg, sink, *, app_name=None, submission_id=None):
        seen_qualify_calls.append((app_name, submission_id))
        return {"status": "passed", "load_total_s": 1.1}

    base = _dummy_deps(bucket)
    deps = Deps(
        **{
            **base.__dict__,
            "inspect_zip": fake_inspect_zip,
            "build": fake_build,
            "qualify": fake_qualify,
        }
    )

    run = Run(
        sub={
            "id": 42,
            "campaign_id": "testnet-cxr-001",
            "hotkey": HOTKEY,
            "object_key": "solutions/s42.zip",
            "sha256": raw_sha,
            "code_sha256": code_sha,
        },
        campaign={"manifest": manifest},
        scratch=tmp_path,
        lease_until=lease,
    )
    g1_integrity(conn, run, deps)
    assert g7_build(conn, run, deps, None) == "im-sub42"
    g8_qualify(conn, run, deps, "im-sub42", {"gpu": "T4", "cpus": 2, "memory_mib": 4096, "batch_size": 5})

    # Resumed g1_integrity path also routes to the same per-submission unzip app.
    run_resumed = Run(
        sub={
            "id": 42,
            "campaign_id": "testnet-cxr-001",
            "hotkey": HOTKEY,
            "object_key": "solutions/s42.zip",
            "stripped_object_key": "solutions/s42.code.zip",
            "sha256": raw_sha,
            "code_sha256": code_sha,
        },
        campaign={"manifest": manifest},
        scratch=tmp_path,
        lease_until=lease,
    )
    g1_integrity(conn, run_resumed, deps)

    assert seen_unzip_calls == [
        (False, "radiant-testnet-cxr-001-s42-unzip", 42),
        (True, "radiant-testnet-cxr-001-s42-unzip", 42),
    ]
    assert seen_build_apps == ["radiant-testnet-cxr-001-s42-build"]
    assert seen_qualify_calls == [("radiant-testnet-cxr-001-s42-eval", 42)]

    # Verify real_deps forwards each phase's dedicated app_name to modal_gate, modal_image, modal_qualify, and hf_pin.
    gate_calls: list[dict] = []
    build_calls: list[dict] = []
    pin_calls: list[dict] = []
    qual_lookups: list[tuple[str, bool, str | None]] = []
    qual_create_tags: list[dict[str, str]] = []

    import build.hf_pin as hf_pin_mod
    import build.modal_gate as modal_gate_mod
    import build.modal_image as modal_image_mod

    monkeypatch.setattr(
        modal_gate_mod,
        "inspect_zip_in_modal",
        lambda zip_bytes, **kw: gate_calls.append(kw)
        or GateInspectResult(ok=True, stage="ok", stripped_bytes=zip_bytes),
    )
    monkeypatch.setattr(
        modal_image_mod,
        "build_image",
        lambda code, weights, timeout, **kw: build_calls.append(kw) or SimpleNamespace(image_id="im-real", log="ok"),
    )
    monkeypatch.setattr(
        hf_pin_mod,
        "pin_from_image",
        lambda image_id, **kw: pin_calls.append({"image_id": image_id, **kw})
        or SimpleNamespace(repo="org/r", revision="a" * 40, files={}),
    )

    class _FakeQualSandbox:
        def __init__(self, token: str) -> None:
            self._token = token
            self.returncode = 0
            self.stderr = iter(())

        @property
        def stdout(self):
            payload = json.dumps({"status": "passed", "load_total_s": 0.5, "predictions": {}})
            return iter([
                f"{self._token} {STARTED_MARKER}\n",
                f"{self._token} {LOADED_MARKER}\n",
                f"{self._token} {RESULT_PREFIX}{payload}\n",
            ])

        def wait(self, raise_on_termination: bool = False) -> None:
            pass

        def terminate(self) -> None:
            pass

    def _qual_create(*_args, **kw):
        qual_create_tags.append(dict(kw["tags"]))
        return _FakeQualSandbox((kw.get("env") or {}).get("RADIANT_PROTO_TOKEN", ""))

    fake_modal = types.ModuleType("modal")
    fake_modal.App = SimpleNamespace(
        lookup=lambda name, *, create_if_missing=False, environment_name=None: qual_lookups.append(
            (name, create_if_missing, environment_name)
        )
        or f"app:{name}"
    )
    fake_modal.Image = SimpleNamespace(from_id=lambda image_id: f"img:{image_id}")
    fake_modal.Sandbox = SimpleNamespace(create=_qual_create)
    monkeypatch.setitem(sys.modules, "modal", fake_modal)

    s = replace(config.settings(), modal_environment="staging", hf_pin_org="radiant-org", hf_pin_token="hf_tok")
    rdeps = real_deps(s)
    rdeps.inspect_zip(
        raw_zip,
        manifest=manifest,
        expected_sha256=raw_sha,
        expected_code_sha256=code_sha,
        resumed=False,
        app_name="radiant-testnet-cxr-001-s42-unzip",
        submission_id=42,
    )
    rdeps.build(tmp_path, None, 600.0, app_name="radiant-testnet-cxr-001-s42-build")
    qual_desc = {"gpu": "T4", "cpus": 2, "memory_mib": 4096, "batch_size": 5}
    rdeps.qualify(
        "im-real",
        qual_desc,
        manifest,
        [],
        app_name="radiant-testnet-cxr-001-s42-eval",
        submission_id=42,
    )
    # Standalone call without submission_id preserves purpose-only qualification tags.
    rdeps.qualify("im-real", qual_desc, manifest, [])
    rdeps.pin("im-real", "testnet-cxr-001", HOTKEY, 42)

    assert gate_calls[0]["app_name"] == "radiant-testnet-cxr-001-s42-unzip"
    assert gate_calls[0]["submission_id"] == 42
    assert gate_calls[0]["environment"] == "staging"
    assert build_calls == [{"app_name": "radiant-testnet-cxr-001-s42-build", "environment": "staging"}]
    assert qual_lookups == [
        ("radiant-testnet-cxr-001-s42-eval", True, "staging"),
        ("radiant-validator", True, "staging"),
    ]
    assert qual_create_tags == [
        {"purpose": "radiant-qualification", "campaign_id": "testnet-cxr-001", "submission_id": "42"},
        {"purpose": "radiant-qualification"},
    ]
    check_tag_dict(qual_create_tags[0])
    assert pin_calls[0]["app_name"] == "radiant-testnet-cxr-001-s42-build"


def test_inspect_zip_in_modal_uses_submission_unzip_app_and_tags_with_fallback() -> None:
    seen_lookups: list[tuple[str, bool, str | None]] = []
    seen_tags: list[dict[str, str]] = []

    class _FakeStdin:
        def __init__(self, buf: bytearray, eof_ev: threading.Event) -> None:
            self._buf = buf
            self._eof_ev = eof_ev

        def write(self, data: bytes) -> None:
            self._buf.extend(data)

        def drain(self) -> None:
            pass

        def write_eof(self) -> None:
            self._eof_ev.set()

    class _FakeGateSandbox:
        def __init__(self, token: str) -> None:
            self._token = token
            self._buf = bytearray()
            self._eof_ev = threading.Event()
            self.returncode = 0
            self.stdin = _FakeStdin(self._buf, self._eof_ev)
            self.stderr = iter(())

        @property
        def stdout(self):
            yield f"{self._token} {GATE_STARTED_MARKER}\n"
            assert self._eof_ev.wait(timeout=5.0), "host did not finish writing stdin header"
            header_line, _ = bytes(self._buf).split(b"\n", 1)
            header = json.loads(header_line.decode("utf-8"))
            response_key = base64.b64decode(header["response_key_b64"])
            yield f"{self._token} {GATE_RECEIVED_MARKER}\n"
            payload = json.dumps({
                "ok": True,
                "stage": "ok",
                "files": {"radiant_solution.json": 42},
                "descriptor": {
                    "base_class": "radiant_sdk.models.v1:ChestXRayClassifier",
                    "sdk_version": "1.0.0",
                    "gpu": "T4",
                    "cpus": 2,
                    "memory_mib": 4096,
                },
                "env": {},
                "stripped_sha256": None,
                "lock_sha256": None,
            }).encode("utf-8")
            sealed_b64 = base64.b64encode(_seal_blob(response_key, b"result", payload)).decode("ascii")
            yield f"{self._token} {GATE_RESULT_PREFIX}{sealed_b64}\n"

        def wait(self, raise_on_termination: bool = False) -> None:
            pass

        def terminate(self) -> None:
            pass

    class _FakeImage:
        @classmethod
        def debian_slim(cls, **_kw):
            return cls()

        def __getattr__(self, _name: str):
            return lambda *_a, **_kw: self

    def _lookup(name: str, *, create_if_missing: bool = False, environment_name=None):
        seen_lookups.append((name, create_if_missing, environment_name))
        return f"app:{name}"

    def _create(*_args, **kw):
        seen_tags.append(dict(kw["tags"]))
        return _FakeGateSandbox(kw["env"]["RADIANT_GATE_TOKEN"])

    fake_modal = types.SimpleNamespace(
        App=SimpleNamespace(lookup=_lookup),
        Image=_FakeImage,
        Sandbox=SimpleNamespace(create=_create),
    )

    manifest = _manifest("testnet-cxr-001")
    common = dict(
        zip_bytes=b"PK\x03\x04test",
        manifest=manifest,
        expected_sha256="sha256:" + "0" * 64,
        expected_code_sha256="sha256:" + "1" * 64,
        resumed=True,
        environment="prod",
        modal_mod=fake_modal,
    )

    res_sub = inspect_zip_in_modal(**common, submission_id=42)
    assert res_sub.ok is True
    assert seen_lookups[-1] == ("radiant-testnet-cxr-001-s42-unzip", True, "prod")
    assert seen_tags[-1] == {
        "purpose": "radiant-static-gate",
        "campaign_id": "testnet-cxr-001",
        "submission_id": "42",
    }
    check_tag_dict(seen_tags[-1])

    res_explicit = inspect_zip_in_modal(**common, submission_id=42, app_name="radiant-custom-s42-unzip")
    assert res_explicit.ok is True
    assert seen_lookups[-1] == ("radiant-custom-s42-unzip", True, "prod")

    res_fallback = inspect_zip_in_modal(**common)
    assert res_fallback.ok is True
    assert seen_lookups[-1] == ("radiant-validator", True, "prod")
    assert seen_tags[-1] == {"purpose": "radiant-static-gate"}


def test_pin_from_image_uses_submission_build_app_and_tags(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_lookup: list[tuple[str, bool, str | None]] = []
    seen_sandbox_kw: list[dict] = []
    seen_vol_created: list[tuple[str, bool, int, str | None]] = []
    seen_vol_deleted: list[tuple[str, str | None]] = []

    class _FakeStream:
        def __init__(self, text: str) -> None:
            self._text = text

        def read(self) -> str:
            return self._text

    class _FakeStageSandbox:
        returncode = 0
        stdout = _FakeStream('RADIANT_STAGED {"files": 1}\n')
        stderr = _FakeStream("")

        def wait(self, raise_on_termination: bool = False) -> None:
            pass

        def terminate(self) -> None:
            pass

    class _FakeUploadSandbox:
        returncode = 0
        stdout = _FakeStream(
            'RADIANT_PINNED {"files": {"model.safetensors": "abc"}, "repo": "org/repo", "revision": "'
            + "a" * 40
            + '"}\n'
        )
        stderr = _FakeStream("")

        def wait(self, raise_on_termination: bool = False) -> None:
            pass

        def terminate(self) -> None:
            pass

    class _FakeImage:
        def __init__(self, kind: str) -> None:
            self.kind = kind

        def run_commands(self, _cmd: str):
            return self

        def pip_install(self, *_args, **_kw):
            return self

    class _FakeVolume:
        def __init__(self, name: str, *, ro: bool = False) -> None:
            self.name = name
            self.ro = ro

        def read_only(self) -> "_FakeVolume":
            return _FakeVolume(self.name, ro=True)

    def _create_sb(*args, **kw):
        seen_sandbox_kw.append(kw)
        return _FakeStageSandbox() if len(seen_sandbox_kw) == 1 else _FakeUploadSandbox()

    fake_modal = types.ModuleType("modal")
    fake_modal.App = SimpleNamespace(
        lookup=lambda name, *, create_if_missing=False, environment_name=None: seen_lookup.append(
            (name, create_if_missing, environment_name)
        )
        or f"app:{name}"
    )
    fake_modal.Image = SimpleNamespace(
        from_id=lambda _id: _FakeImage(f"miner:{_id}"),
        debian_slim=lambda **_kw: _FakeImage("clean-debian"),
    )
    fake_modal.Secret = SimpleNamespace(from_dict=lambda d: d)
    fake_modal.Volume = SimpleNamespace(
        from_name=lambda name, *, create_if_missing=False, version=1, environment_name=None: (
            seen_vol_created.append((name, create_if_missing, version, environment_name))
            or _FakeVolume(name)
        ),
        objects=SimpleNamespace(
            delete=lambda name, *, allow_missing=False, environment_name=None: seen_vol_deleted.append(
                (name, allow_missing, environment_name)
            )
        ),
    )
    fake_modal.Sandbox = SimpleNamespace(create=_create_sb)
    monkeypatch.setitem(sys.modules, "modal", fake_modal)

    pinned = pin_from_image(
        "im-42",
        org="radiant-org",
        token="hf_secret",
        campaign_id="testnet-cxr-001",
        hotkey=HOTKEY,
        submission_id=42,
        environment="prod",
    )
    assert pinned.repo == "org/repo"
    assert seen_lookup == [("radiant-testnet-cxr-001-s42-build", True, "prod")]
    assert len(seen_sandbox_kw) == 2

    # Stage 1: miner image runs strictly offline with ZERO secrets.
    stage1_kw = seen_sandbox_kw[0]
    assert stage1_kw["app"] == "app:radiant-testnet-cxr-001-s42-build"
    assert stage1_kw["image"].kind == "miner:im-42"
    assert stage1_kw["block_network"] is True
    assert stage1_kw["secrets"] == []
    assert stage1_kw["include_oidc_identity_token"] is False
    assert stage1_kw["volumes"]["/pin_stage"].ro is False

    # Stage 2: clean validator-only image mounts staging volume read-only and holds HF_PIN_TOKEN.
    stage2_kw = seen_sandbox_kw[1]
    assert stage2_kw["app"] == "app:radiant-testnet-cxr-001-s42-build"
    assert stage2_kw["image"].kind == "clean-debian"
    assert stage2_kw["volumes"]["/weights"].ro is True
    assert stage2_kw["secrets"] == [{"HF_PIN_TOKEN": "hf_secret"}]
    assert stage2_kw["include_oidc_identity_token"] is False

    # Ephemeral staging volume is v2 and always cleaned up.
    assert len(seen_vol_created) == 1
    vol_name, created_missing, vol_ver, vol_env = seen_vol_created[0]
    assert vol_name.startswith("rad-pin-42-")
    assert created_missing is True and vol_ver == 2 and vol_env == "prod"
    assert seen_vol_deleted == [(vol_name, True, "prod")]

    assert stage1_kw["tags"] == {
        "purpose": "radiant-hf-pin",
        "campaign_id": "testnet-cxr-001",
        "submission_id": "42",
        "phase": "stage",
    }
    assert stage2_kw["tags"] == {
        "purpose": "radiant-hf-pin",
        "campaign_id": "testnet-cxr-001",
        "submission_id": "42",
    }
    check_tag_dict(stage1_kw["tags"])
    check_tag_dict(stage2_kw["tags"])


def test_run_round_entry_uses_submission_eval_app_and_tags_with_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_lookups: list[str] = []
    seen_tags: list[dict[str, str]] = []

    class _FakeRoundSandbox:
        def __init__(self, token: str, *, is_miner: bool) -> None:
            self._token = token
            self._is_miner = is_miner
            self.returncode = 0

        @property
        def stdout(self):
            if self._is_miner:
                payload = json.dumps({"status": "completed", "mode": "serve", "observed_gpu": "T4", "infer_s": 0.3})
                return iter([
                    f"{self._token} {STARTED_MARKER}\n",
                    f"{self._token} {LOADED_MARKER}\n",
                    f"{self._token} {RESULT_PREFIX}{payload}\n",
                ])
            payload = json.dumps({
                "status": "completed",
                "mode": "coordinator",
                "passes": 3,
                "predictions": {"tok1": {"tuberculosis": 0.5}},
                "failed_items": 0,
            })
            return iter([
                f"{self._token} {STARTED_MARKER}\n",
                f"{self._token} {RESULT_PREFIX}{payload}\n",
            ])

        def tunnels(self, timeout: float = 30.0):
            return {8000: SimpleNamespace(url="https://miner-app.modal.host")}

        def wait(self, raise_on_termination: bool = False) -> None:
            pass

        def terminate(self) -> None:
            pass

    class _FakeImage:
        def pip_install(self, *_a, **_kw):
            return self

        def add_local_python_source(self, *_a, **_kw):
            return self

    class _FakeVolume:
        def read_only(self):
            return self

    def _lookup(name: str, *, create_if_missing: bool = False, environment_name=None):
        seen_lookups.append(name)
        return f"app:{name}"

    def _create(*args, **kw):
        is_miner = "serve" in args
        if is_miner:
            seen_tags.append(dict(kw["tags"]))
        return _FakeRoundSandbox(kw["env"]["RADIANT_PROTO_TOKEN"], is_miner=is_miner)

    fake_modal = types.ModuleType("modal")
    fake_modal.App = SimpleNamespace(lookup=_lookup)
    fake_modal.Image = SimpleNamespace(from_id=lambda image_id: f"img:{image_id}", debian_slim=lambda **_kw: _FakeImage())
    fake_modal.Volume = SimpleNamespace(from_name=lambda *a, **kw: _FakeVolume())
    fake_modal.Sandbox = SimpleNamespace(create=_create)
    monkeypatch.setitem(sys.modules, "modal", fake_modal)

    manifest = _manifest("testnet-cxr-001")
    common = dict(
        image_id="im-42",
        volume_name="vol-1",
        gpu="T4",
        cpus=2,
        manifest=manifest,
        total_megapixels=1.0,
        order_seed="seed-1",
    )

    out_sub = run_round_entry(**common, submission_id=42)
    assert out_sub.status == "scored"
    assert seen_lookups[-1] == "radiant-testnet-cxr-001-s42-eval"
    assert len(seen_tags) == 3
    assert {t["pass"] for t in seen_tags} == {"1", "2", "3"}
    for t in seen_tags:
        assert {k: v for k, v in t.items() if k != "pass"} == {
            "purpose": "radiant-round",
            "campaign_id": "testnet-cxr-001",
            "submission_id": "42",
        }
        check_tag_dict(t)

    out_explicit = run_round_entry(**common, submission_id=42, app_name="radiant-custom-s42-eval")
    assert out_explicit.status == "scored"
    assert seen_lookups[-1] == "radiant-custom-s42-eval"

    out_fallback = run_round_entry(**common)
    assert out_fallback.status == "scored"
    assert seen_lookups[-1] == "radiant-round-eval"
    fallback_tags = seen_tags[-3:]
    assert {t["pass"] for t in fallback_tags} == {"1", "2", "3"}
    for t in fallback_tags:
        assert {k: v for k, v in t.items() if k != "pass"} == {
            "purpose": "radiant-round",
            "campaign_id": "testnet-cxr-001",
        }
        check_tag_dict(t)
