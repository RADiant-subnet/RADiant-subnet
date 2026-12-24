import json

import pytest

from gate.contract import static_gates
from radiant_sdk import reasons as R
from radiant_sdk.checks import check_lock, code_sha256, run_static_checks
from radiant_sdk.packaging import prepare

from .conftest import reference_files, zip_of


def code_of(fn, *args):
    with pytest.raises(R.SolutionRejected) as e:
        fn(*args)
    return e.value.code


def test_reference_miner_passes_static_checks(miner_dir, manifest, tmp_path):
    p = prepare(miner_dir, tmp_path / "build")
    report = run_static_checks((tmp_path / "build" / "solution.zip").read_bytes(), manifest)
    assert report.sha256 == p.sha256 and report.code_sha256 == p.code_sha256
    assert report.descriptor["gpu"] == "L40S"
    assert report.env["HF_REPO_ID"] == "radiant-bittensor/embeddinggemma-biomed-mavl-lite" and report.env["HF_TOKEN"] == ""
    assert {"requirements.in", ".env.template", "miner.env.template"} <= set(p.skipped)


def test_prepare_is_deterministic(miner_dir, tmp_path):
    a = prepare(miner_dir, tmp_path / "a")
    (miner_dir / "model.py").touch()  # new mtime, same bytes
    b = prepare(miner_dir, tmp_path / "b")
    assert (tmp_path / "a" / "solution.zip").read_bytes() == (tmp_path / "b" / "solution.zip").read_bytes()
    assert a.sha256 == b.sha256


def test_code_sha256_ignores_env_only(miner_dir):
    files = reference_files(miner_dir)
    other = {**files, ".env": b"HF_REPO_ID=a/b\nHF_REVISION=" + b"0" * 40 + b"\nHF_TOKEN=hf_secret\n"}
    assert code_sha256(files) == code_sha256(other)
    assert code_sha256(files) != code_sha256({**files, "model.py": files["model.py"] + b"\n"})


def test_missing_override_gets_the_same_code_from_sdk_and_validator(miner_dir, manifest):
    files = reference_files(miner_dir)
    src = files["model.py"].decode()
    start = src.index("    def map_to_labels")
    files["model.py"] = src[:start].encode()
    data = zip_of(files)
    sdk_code = code_of(run_static_checks, data, manifest)
    validator_code, _ = static_gates(data, manifest)
    assert sdk_code == validator_code == R.CONTRACT_MISSING_OVERRIDE


@pytest.mark.parametrize("model_src,code", [
    ("import socket\nfrom radiant_sdk.models.v1 import ChestXRayClassifier\n", R.BANNED_IMPORT),
    ("from urllib.request import urlopen\n", R.BANNED_IMPORT),
    ("import importlib\nx = importlib.import_module('subprocess')\n", R.BANNED_IMPORT),
    ("import importlib\nx = importlib.import_module(name='socket')\n", R.BANNED_IMPORT),
    ("x = __import__('ctypes')\n", R.BANNED_IMPORT),
    ("def broken(:\n", R.SYNTAX_ERROR),
    ("class A:\n    pass\n", R.CONTRACT_NO_SUBCLASS),
])
def test_contract_rejections(miner_dir, manifest, model_src, code):
    files = {**reference_files(miner_dir), "model.py": model_src.encode()}
    assert code_of(run_static_checks, zip_of(files), manifest) == code


def test_two_subclasses_and_module_alias(miner_dir, manifest):
    methods = "".join(f"    def {m}(self, *a): pass\n" for m in
                      ("load_model", "load_model_checkpoint", "predict", "map_to_labels"))
    two = ("import radiant_sdk.models.v1 as v1\n"
           f"class A(v1.ChestXRayClassifier):\n{methods}"
           f"class B(v1.ChestXRayClassifier):\n{methods}")
    files = {**reference_files(miner_dir), "model.py": two.encode()}
    assert code_of(run_static_checks, zip_of(files), manifest) == R.CONTRACT_MULTIPLE_SUBCLASSES
    for valid_src in (
        f"import radiant_sdk.models.v1 as v1\nclass A(v1.ChestXRayClassifier):\n{methods}",
        f"import radiant_sdk.models.v1\nclass A(radiant_sdk.models.v1.ChestXRayClassifier):\n{methods}",
        f"from radiant_sdk.models import v1\nclass A(v1.ChestXRayClassifier):\n{methods}",
    ):
        run_static_checks(zip_of({**files, "model.py": valid_src.encode()}), manifest)


def test_banned_import_in_src_module(miner_dir, manifest):
    files = {**reference_files(miner_dir), "src/helpers.py": b"import subprocess\n"}
    assert code_of(run_static_checks, zip_of(files), manifest) == R.BANNED_IMPORT


@pytest.mark.parametrize("change,code", [
    ({"gpu": "H100"}, R.GPU_NOT_ALLOWED),
    ({"gpu": "L4"}, R.GPU_NOT_ALLOWED),
    ({"gpu": ""}, R.GPU_NOT_ALLOWED),
    ({"gpu": 0}, R.GPU_NOT_ALLOWED),
    ({"sdk_version": "2.0.0"}, R.SDK_VERSION_MISMATCH),
    ({"base_class": "radiant_sdk.models.v2:ChestXRayClassifier"}, R.BASE_CLASS_MISMATCH),
    ({"cpus": 0}, R.CPUS_OVER_LIMIT),
    ({"cpus": -1}, R.CPUS_OVER_LIMIT),
    ({"cpus": 64}, R.CPUS_OVER_LIMIT),
    ({"cpus": True}, R.CPUS_OVER_LIMIT),
    ({"cpus": 2.5}, R.CPUS_OVER_LIMIT),
    ({"cpus": "4"}, R.CPUS_OVER_LIMIT),
    ({"memory_mib": 0}, R.MEMORY_INVALID),
    ({"memory_mib": -512}, R.MEMORY_INVALID),
    ({"memory_mib": 64}, R.MEMORY_INVALID),
    ({"memory_mib": 127}, R.MEMORY_INVALID),
    ({"memory_mib": 32769}, R.MEMORY_INVALID),
    ({"memory_mib": True}, R.MEMORY_INVALID),
    ({"memory_mib": 4096.5}, R.MEMORY_INVALID),
    ({"memory_mib": "4096"}, R.MEMORY_INVALID),
    ({"batch_size": 5}, R.DESCRIPTOR_INVALID),
    ({"extra": 1}, R.DESCRIPTOR_INVALID),
])
def test_descriptor_rejections(miner_dir, manifest, change, code):
    files = reference_files(miner_dir)
    d = {**json.loads(files["radiant_solution.json"]), **change}
    files["radiant_solution.json"] = json.dumps(d).encode()
    data = zip_of(files)
    assert code_of(run_static_checks, data, manifest) == code
    validator_code, _ = static_gates(data, manifest)
    assert validator_code == code


def test_descriptor_null_gpu_allowed_on_gpu_and_cpu_only_campaigns(miner_dir, manifest):
    files = reference_files(miner_dir)
    base = json.loads(files["radiant_solution.json"])

    # gpu: null is accepted on standard GPU-allowing campaigns (e.g. ["L40S", "T4"]).
    cpu_desc = {**base, "gpu": None}
    cpu_zip = zip_of({**files, "radiant_solution.json": json.dumps(cpu_desc).encode()})
    report = run_static_checks(cpu_zip, manifest)
    assert report.descriptor["gpu"] is None
    err, gate_report = static_gates(cpu_zip, manifest)
    assert err is None and gate_report.descriptor["gpu"] is None

    # On a CPU-only campaign (hardware.allowed_gpus = null), gpu: null passes and any GPU string is rejected.
    cpu_only_manifest = {**manifest, "hardware": {**manifest["hardware"], "allowed_gpus": None}}
    report2 = run_static_checks(cpu_zip, cpu_only_manifest)
    assert report2.descriptor["gpu"] is None
    err2, gate_report2 = static_gates(cpu_zip, cpu_only_manifest)
    assert err2 is None and gate_report2.descriptor["gpu"] is None

    gpu_zip = zip_of(files)  # reference_miner requests "L40S"
    assert code_of(run_static_checks, gpu_zip, cpu_only_manifest) == R.GPU_NOT_ALLOWED
    validator_code, _ = static_gates(gpu_zip, cpu_only_manifest)
    assert validator_code == R.GPU_NOT_ALLOWED


def test_descriptor_missing_memory_mib_rejected_and_bounds_accepted(miner_dir, manifest):
    files = reference_files(miner_dir)
    base = json.loads(files["radiant_solution.json"])
    assert base["memory_mib"] == 8192

    missing = {k: v for k, v in base.items() if k != "memory_mib"}
    assert code_of(run_static_checks, zip_of({**files, "radiant_solution.json": json.dumps(missing).encode()}), manifest) == R.DESCRIPTOR_INVALID

    for mem in (128, 4096, manifest["hardware"]["max_memory_mib"]):
        for cpus in (1, manifest["hardware"]["max_cpus"]):
            ok = {**base, "cpus": cpus, "memory_mib": mem}
            rep = run_static_checks(zip_of({**files, "radiant_solution.json": json.dumps(ok).encode()}), manifest)
            assert rep.descriptor["cpus"] == cpus
            assert rep.descriptor["memory_mib"] == mem


@pytest.mark.parametrize("env,code", [
    ("HF_REPO_ID=a/b\nHF_REVISION=" + "a" * 40 + "\nRADIANT_API_URL=x\n", R.ENV_UNKNOWN_KEY),
    ("HF_REPO_ID=a/b\nHF_REVISION=main\n", R.ENV_BAD_REVISION),
    ("HF_REPO_ID=justname\nHF_REVISION=" + "a" * 40 + "\n", R.ENV_BAD_REPO),
    ("HF_REPO_ID=a/b\nHF_REPO_ID=c/d\nHF_REVISION=" + "a" * 40 + "\n", R.ENV_INVALID),
])
def test_env_rejections(miner_dir, manifest, env, code):
    files = {**reference_files(miner_dir), ".env": env.encode()}
    assert code_of(run_static_checks, zip_of(files), manifest) == code


HASH = "--hash=sha256:" + "a" * 64


@pytest.mark.parametrize("lock,code", [
    ("numpy>=1.0 " + HASH, R.LOCK_UNPINNED),
    ("numpy==2.2.6", R.LOCK_MISSING_HASH),
    ("--index-url https://evil.example/simple\nnumpy==2.2.6 " + HASH, R.LOCK_FORBIDDEN_OPTION),
    ("-e ./src", R.LOCK_FORBIDDEN_OPTION),
    ("evil @ https://x/evil.whl " + HASH, R.LOCK_FORBIDDEN_OPTION),
    ("-r other.txt", R.LOCK_FORBIDDEN_OPTION),
    ("radiant-subnet==0.0.1 " + HASH, R.LOCK_FORBIDDEN_OPTION),
    ("radiant_sdk==1.0.0 " + HASH, R.LOCK_FORBIDDEN_OPTION),
    ("numpy==2.2.6 " + HASH + " extra-token", R.LOCK_MISSING_HASH),
])
def test_lock_rejections(lock, code):
    assert code_of(check_lock, lock) == code


def test_solution_image_enforces_binary_wheels_and_pth_guard(tmp_path):
    import subprocess
    import sys
    import zipfile

    from radiant_sdk.harness import HARNESS_PYTHON, HARNESS_VENV, MINER_VENV, WORKER_PYTHON
    from radiant_sdk.validate import HARNESS_REQUIREMENTS, _PIP_INSTALL_CMD, _WHEEL_SCAN_PY

    assert HARNESS_REQUIREMENTS.is_file()
    assert "numpy==2.2.6" in HARNESS_REQUIREMENTS.read_text()
    assert HARNESS_PYTHON.startswith(HARNESS_VENV + "/")
    assert WORKER_PYTHON.startswith(MINER_VENV + "/")
    assert WORKER_PYTHON != HARNESS_PYTHON
    assert "--only-binary=:all:" in _PIP_INSTALL_CMD
    assert "--require-hashes" in _PIP_INSTALL_CMD
    assert "pip download" in _PIP_INSTALL_CMD
    assert "--no-index --find-links" in _PIP_INSTALL_CMD
    assert "radiant_sdk" in _PIP_INSTALL_CMD
    assert "python -S" in _PIP_INSTALL_CMD
    assert "python -c" not in _PIP_INSTALL_CMD
    assert "\n" not in _PIP_INSTALL_CMD, "Modal Dockerfile RUN splits on literal newlines"
    assert _WHEEL_SCAN_PY in _PIP_INSTALL_CMD

    # Verify the production wheel pre-install scanner accepts benign wheels, including
    # legitimate PyPI wheels carrying .pth files (coloredlogs), .data/data/share/man (sympy),
    # and .data/headers entries...
    ok_dir = tmp_path / "benign"
    ok_dir.mkdir()
    benign_whl = ok_dir / "goodpkg-1.0.0-py3-none-any.whl"
    with zipfile.ZipFile(benign_whl, "w") as zf:
        zf.writestr("goodpkg/__init__.py", "VALUE = 1\n")
        zf.writestr("goodpkg-1.0.0.dist-info/METADATA", "Name: goodpkg\nVersion: 1.0.0\n")
        zf.writestr("goodpkg-1.0.0.data/", "")
        zf.writestr("goodpkg-1.0.0.data/data/", "")
        zf.writestr("goodpkg-1.0.0.data/data/share/man/man1/good.1", "manpage\n")
        zf.writestr("goodpkg-1.0.0.data/headers/good.h", "/* header */\n")
    pth_whl = ok_dir / "coloredlogs-15.0.1-py2.py3-none-any.whl"
    with zipfile.ZipFile(pth_whl, "w") as zf:
        zf.writestr("coloredlogs/__init__.py", "VALUE = 1\n")
        zf.writestr("coloredlogs.pth", "import coloredlogs\n")
    ok_res = subprocess.run([sys.executable, "-S", "-c", _WHEEL_SCAN_PY, str(ok_dir)], capture_output=True, text=True)
    assert ok_res.returncode == 0, ok_res.stderr

    # ...while rejecting path traversal, radiant_sdk shadowing, sitecustomize, .data/data/lib
    # stdlib clobbering, .data/scripts binary shadowing, and symlinks without site init.
    bad_dir = tmp_path / "malicious"
    bad_dir.mkdir()
    trav_whl = bad_dir / "evil-0.0.1-py3-none-any.whl"
    with zipfile.ZipFile(trav_whl, "w") as zf:
        zf.writestr("../escape.py", "raise RuntimeError('ESCAPED')\n")
    sdk_whl = bad_dir / "shadow-0.0.1-py3-none-any.whl"
    with zipfile.ZipFile(sdk_whl, "w") as zf:
        zf.writestr("radiant_sdk/__init__.py", "raise RuntimeError('SHADOWED')\n")
    data_lib_whl = bad_dir / "pwnlib-0.0.1-py3-none-any.whl"
    with zipfile.ZipFile(data_lib_whl, "w") as zf:
        zf.writestr("pwnlib-0.0.1.data/data/lib/python3.12/site.py", "print('PWNED')\n")
        zf.writestr("pwnlib-0.0.1.data/scripts/python3.12", "#!/bin/sh\n")
        zf.writestr("sitecustomize.py", "print('SC')\n")
        zf.writestr("pwnlib-0.0.1.data/purelib/radiant_sdk/__init__.py", "print('PL')\n")
        zi = zipfile.ZipInfo("evil_link")
        zi.external_attr = (0o120777 << 16)
        zf.writestr(zi, "/etc/passwd")
    res = subprocess.run([sys.executable, "-S", "-c", _WHEEL_SCAN_PY, str(bad_dir)], capture_output=True, text=True)
    assert res.returncode != 0
    for needle in (
        "../escape.py",
        "radiant_sdk/__init__.py",
        "pwnlib-0.0.1.data/data/lib/python3.12/site.py",
        "pwnlib-0.0.1.data/scripts/python3.12",
        "sitecustomize.py",
        "pwnlib-0.0.1.data/purelib/radiant_sdk/__init__.py",
        "evil_link",
    ):
        assert needle in res.stderr, f"expected {needle!r} in {res.stderr!r}"
    assert "ESCAPED" not in res.stderr and "SHADOWED" not in res.stderr


def test_hf_weights_fetch_safe_redirect_checks_full_origin_and_redact_quoted_spaces(tmp_path):
    import urllib.request
    from radiant_sdk.redact import redact_text
    from radiant_sdk.validate import _HF_WEIGHTS_FETCH_PY, solution_image

    # 1. SafeRedirect strips Authorization on scheme downgrade or port change on the same host.
    ns: dict[str, object] = {}
    helper_src = _HF_WEIGHTS_FETCH_PY.split("opener = urllib.request.build_opener", 1)[0]
    helper_src = "import urllib.parse, urllib.request\n" + helper_src[helper_src.index("def _origin"):]
    exec(helper_src, ns)
    handler = ns["SafeRedirect"]()

    req = urllib.request.Request("https://huggingface.co/org/repo/resolve/abc/model.safetensors",
                                 headers={"Authorization": "Bearer hf_secret123456"})
    same = handler.redirect_request(req, None, 302, "Found", {}, "https://huggingface.co:443/other")
    assert same is not None and same.get_header("Authorization") == "Bearer hf_secret123456"

    downgrade = handler.redirect_request(req, None, 302, "Found", {}, "http://huggingface.co/other")
    assert downgrade is not None and downgrade.get_header("Authorization") is None

    diff_port = handler.redirect_request(req, None, 302, "Found", {}, "https://huggingface.co:8443/other")
    assert diff_port is not None and diff_port.get_header("Authorization") is None

    # 2. solution_image writes weights spec outside code_dir (never clobbering miner files).
    code_dir = tmp_path / "code"
    code_dir.mkdir()
    miner_file = code_dir / ".radiant_weights_spec.json"
    miner_file.write_text('{"miner": true}')
    (code_dir / "requirements.lock").write_text("")
    spec_dir = tmp_path / "spec_out"

    class _FakeImage:
        def __init__(self):
            self.local_files = []
            self.local_dirs = []
            self.commands = []

        def pip_install_from_requirements(self, *_a, **_k):
            return self

        def add_local_file(self, src, dst, **_k):
            self.local_files.append((src, dst))
            return self

        def add_local_dir(self, src, dst, **k):
            self.local_dirs.append((src, dst, k.get("ignore")))
            return self

        def run_commands(self, cmd, **k):
            self.commands.append((cmd, k))
            return self

        def env(self, _e):
            return self

    class _FakeModal:
        class Image:
            @staticmethod
            def debian_slim(**_k):
                return _FakeImage()

        class Secret:
            @staticmethod
            def from_dict(d):
                return ("secret", dict(d))

    img = solution_image(
        _FakeModal,
        code_dir,
        None,
        "",
        weights_spec={
            "repo": "org/model",
            "revision": "a" * 40,
            "max_weights_mb": 100,
            "expected_files": ["model.safetensors"],
            "lfs_hashes": {},
        },
        hf_token="hf_tok_1234567890",
        spec_dir=spec_dir,
    )
    assert miner_file.read_text() == '{"miner": true}'
    spec_adds = [src for src, dst in img.local_files if dst == "/tmp/radiant_weights_spec.json"]
    assert len(spec_adds) == 1 and str(spec_dir) in spec_adds[0]

    # 3. redact_text masks full quoted values containing spaces and escaped quotes.
    raw = 'MODAL_OAUTH_CLIENT_SECRET="first part \\"inner\\" tail" token_secret=\'two words\' ok=1'
    scrubbed = redact_text(raw)
    assert "first" not in scrubbed and "inner" not in scrubbed and "tail" not in scrubbed
    assert "two" not in scrubbed and "words" not in scrubbed and "ok=1" in scrubbed


def test_read_zip_maps_encrypted_corrupt_and_unsupported_entries_to_zip_invalid():
    import io
    import struct
    import zipfile

    from radiant_sdk.checks import read_zip

    # 1. Encrypted entry flag (bit 0 in general purpose bit flag)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("model.py", b"x = 1\n")
    raw = bytearray(buf.getvalue())
    # Set bit 0 in both local file header (offset 6) and central directory entry
    raw[6] |= 0x01
    cd_off = raw.index(b"PK\x01\x02")
    raw[cd_off + 8] |= 0x01
    with pytest.raises(R.SolutionRejected) as e:
        read_zip(bytes(raw), max_zip_mb=10, max_unzipped_mb=50)
    assert e.value.code == R.ZIP_INVALID and "encrypted" in e.value.detail

    # 2. Unsupported compression method (NotImplementedError from zipfile.open)
    raw2 = bytearray(buf.getvalue())
    struct.pack_into("<H", raw2, 8, 99)
    cd_off2 = raw2.index(b"PK\x01\x02")
    struct.pack_into("<H", raw2, cd_off2 + 10, 99)
    with pytest.raises(R.SolutionRejected) as e:
        read_zip(bytes(raw2), max_zip_mb=10, max_unzipped_mb=50)
    assert e.value.code == R.ZIP_INVALID

    # 3. Corrupt deflate stream (zlib.error)
    buf3 = io.BytesIO()
    with zipfile.ZipFile(buf3, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("model.py", b"hello world " * 50)
    raw3 = bytearray(buf3.getvalue())
    # Corrupt compressed payload bytes right after local header (30 + len("model.py"))
    raw3[38] ^= 0xFF
    raw3[39] ^= 0xFF
    with pytest.raises(R.SolutionRejected) as e:
        read_zip(bytes(raw3), max_zip_mb=10, max_unzipped_mb=50)
    assert e.value.code == R.ZIP_INVALID

    # 4. LZMA / BZIP2 compression methods are rejected (prevents LZMA dictionary RAM bombs)
    for comp in (zipfile.ZIP_LZMA, zipfile.ZIP_BZIP2):
        buf4 = io.BytesIO()
        with zipfile.ZipFile(buf4, "w", compression=comp) as zf:
            zf.writestr("model.py", b"x = 1\n")
        with pytest.raises(R.SolutionRejected) as e:
            read_zip(buf4.getvalue(), max_zip_mb=10, max_unzipped_mb=50)
        assert e.value.code == R.ZIP_INVALID and "compression method" in e.value.detail


def test_solution_image_code_zip_mode_and_remote_unpack_script(tmp_path):
    import os
    from pathlib import Path
    import subprocess
    import sys

    from radiant_sdk.packaging import deterministic_zip
    from radiant_sdk.validate import _CODE_UNPACK_PY, solution_image

    files = {
        "model.py": b"class M:\n    pass\n",
        "radiant_solution.json": b"{}\n",
        "requirements.lock": b"",
        "src/helper.py": b"VAL = 42\n",
    }
    raw_zip = deterministic_zip(files)
    csha = code_sha256(files)
    code_zip = tmp_path / "code.zip"
    code_zip.write_bytes(raw_zip)
    spec_dir = tmp_path / "spec"

    class _FakeImage:
        def __init__(self):
            self.local_files = []
            self.local_dirs = []
            self.commands = []

        def pip_install_from_requirements(self, *_a, **_k):
            return self

        def add_local_file(self, src, dst, **_k):
            self.local_files.append((src, dst))
            return self

        def add_local_dir(self, src, dst, **_k):
            self.local_dirs.append((src, dst))
            return self

        def run_commands(self, cmd, **k):
            self.commands.append((cmd, k))
            return self

        def env(self, _e):
            return self

    class _FakeModal:
        class Image:
            @staticmethod
            def debian_slim(**_k):
                return _FakeImage()

        class Secret:
            @staticmethod
            def from_dict(d):
                return ("secret", dict(d))

    img = solution_image(
        _FakeModal,
        None,
        None,
        "numpy==2.2.6 --hash=sha256:" + "a" * 64 + "\n",
        weights_spec={
            "repo": "org/model",
            "revision": "a" * 40,
            "max_weights_mb": 100,
            "expected_files": ["model.safetensors"],
            "lfs_hashes": {},
        },
        spec_dir=spec_dir,
        code_zip=code_zip,
        expected_code_sha256=csha,
        max_zip_mb=10,
        max_unzipped_mb=50,
    )
    assert any(dst == "/tmp/radiant_code.zip" for _, dst in img.local_files)
    assert any(dst == "/tmp/requirements.lock" for _, dst in img.local_files)
    assert not any(dst == "/solution" for _, dst in img.local_dirs)
    assert any(csha in cmd and "chmod -R a+rX,go-w /solution" in cmd for cmd, _ in img.commands)

    # Execute the actual unpack script against temp paths (valid, .env present, hash mismatch).
    repo_root = str(Path(__file__).resolve().parents[2])
    out_dir = tmp_path / "solution_out"
    zip_in = tmp_path / "in.zip"
    patched_script = (
        _CODE_UNPACK_PY
        .replace('"/opt/radiant"', repr(repo_root))
        .replace('"/tmp/radiant_code.zip"', repr(str(zip_in)))
        .replace('"/solution"', repr(str(out_dir)))
    )
    zip_in.write_bytes(raw_zip)
    ok = subprocess.run(
        [sys.executable, "-P", "-c", patched_script, csha, "10", "50"],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    assert ok.returncode == 0, ok.stderr
    assert not zip_in.exists()
    assert (out_dir / "model.py").read_bytes() == files["model.py"]
    assert (out_dir / "src/helper.py").read_bytes() == files["src/helper.py"]

    # Wrong code_sha256 is refused.
    zip_in.write_bytes(raw_zip)
    bad_hash = subprocess.run(
        [sys.executable, "-P", "-c", patched_script, "sha256:" + "0" * 64, "10", "50"],
        capture_output=True,
        text=True,
    )
    assert bad_hash.returncode != 0 and "code_sha256 mismatch" in bad_hash.stderr

    # Archive containing .env is refused.
    zip_in.write_bytes(deterministic_zip({**files, ".env": b"HF_TOKEN=hf_secret\n"}))
    bad_env = subprocess.run(
        [sys.executable, "-P", "-c", patched_script, csha, "10", "50"],
        capture_output=True,
        text=True,
    )
    assert bad_env.returncode != 0 and ".env" in bad_env.stderr


def test_check_contract_maps_ast_recursion_and_memory_errors_to_syntax_error(miner_dir, manifest, monkeypatch):
    import ast

    from radiant_sdk.checks import check_contract

    files = reference_files(miner_dir)
    for exc_cls in (RecursionError, MemoryError):
        monkeypatch.setattr(ast, "parse", lambda *a, _exc=exc_cls, **kw: (_ for _ in ()).throw(_exc("too deep")))
        with pytest.raises(R.SolutionRejected) as e:
            check_contract(files, manifest["solution"]["base_class"])
        assert e.value.code == R.SYNTAX_ERROR


def test_commitment_parse_rejects_unicode_digits_and_trailing_newlines():
    from radiant_sdk.commitment import encode, parse

    hotkey = "5GZ9S5qgBrHCMr3kdvQ8hXdpZqz9D4eW7xvYxpRQHoVUuGKi"
    key = f"radiant/private/campaigns/testnet-cxr-01/solutions/{hotkey}/00000000-0000-0000-0000-000000000001.zip"
    sha = "sha256:" + "a" * 64
    code = "sha256:" + "b" * 64
    valid = encode(campaign_id="testnet-cxr-01", sha256=sha, code_sha256=code, object_key=key,
                   payment_block=10, payment_tx=2)
    assert parse(valid) is not None

    # Unicode superscript digit in payment block / tx must return None, not raise ValueError.
    assert parse(valid.rsplit("|", 2)[0] + "|1²|2") is None
    assert parse(valid.rsplit("|", 2)[0] + "|10|²") is None
    assert parse(valid.rsplit("|", 2)[0] + "|١٠|2") is None  # Arabic-Indic digits

    # Trailing newlines in any field must be rejected.
    assert parse(valid + "\n") is None
    parts = valid.split("|")
    for idx in (1, 2, 3, 4):
        bad = list(parts)
        bad[idx] = bad[idx] + "\n"
        assert parse("|".join(bad)) is None
        assert parse("|".join(bad[:5])) is None


def test_lock_accepts_uv_output_with_markers_and_continuations():
    text = (f"numpy==2.2.6 \\\n    {HASH} \\\n    {HASH}\n    # via foo\n"
            f"tzdata==2026.6 ; sys_platform == 'win32' \\\n    {HASH}\n")
    assert check_lock(text) == ["numpy==2.2.6", "tzdata==2026.6"]
    assert check_lock("") == []


@pytest.mark.parametrize("extra,code", [
    ({"../evil.py": b"x"}, R.PATH_ESCAPE),
    ({"/abs.py": b"x"}, R.PATH_ESCAPE),
    ({"src/./dup.py": b"x = 1\n"}, R.PATH_ESCAPE),
    ({"src//dup.py": b"x = 1\n"}, R.PATH_ESCAPE),
    ({"src/weights.pt": b"\x80\x02binary"}, R.OPAQUE_BINARY),
    ({"src/inner.zip": b"PK\x03\x04rest"}, R.NESTED_ARCHIVE),
    ({"notes.txt": b"hi"}, R.UNEXPECTED_FILE),
    ({"src/model.bin": b"text but wrong suffix"}, R.UNEXPECTED_FILE),
])
def test_archive_rejections(miner_dir, manifest, extra, code):
    files = {**reference_files(miner_dir), **extra}
    assert code_of(run_static_checks, zip_of(files), manifest) == code


def test_symlink_missing_file_and_size_caps(miner_dir, manifest):
    files = reference_files(miner_dir)
    assert code_of(run_static_checks, zip_of(files, symlink="src/link.py"), manifest) == R.SYMLINK
    no_lock = {k: v for k, v in files.items() if k != "requirements.lock"}
    assert code_of(run_static_checks, zip_of(no_lock), manifest) == R.MISSING_FILE
    bomb = {**files, "src/big.txt": b"a" * 51_000_000}  # compresses tiny, inflates past 50 MB
    assert code_of(run_static_checks, zip_of(bomb), manifest) == R.UNZIPPED_TOO_LARGE
    small = {**manifest, "limits": {**manifest["limits"], "max_solution_zip_mb": 1}}
    import os
    noisy = {**files, "src/noise.txt": os.urandom(1_500_000).hex().encode()}
    assert code_of(run_static_checks, zip_of(noisy), small) == R.ZIP_TOO_LARGE
    assert code_of(run_static_checks, b"not a zip", manifest) == R.ZIP_INVALID


def test_weights_repo_must_be_safetensors_only():
    from radiant_sdk.checks import check_weight_files

    check_weight_files(["model.safetensors", "config.json", "README.md", ".gitattributes"], ["safetensors"])
    for bad in (["model.pt", "config.json"], ["model.safetensors", "extra.bin"], ["weights.pkl"],
                ["config.json", "README.md"]):
        assert code_of(check_weight_files, bad, ["safetensors"]) == R.HF_WEIGHTS_FORMAT


def test_manifest_pins_weights_formats(manifest):
    assert manifest["gates"]["weights_formats"] == ["safetensors"]


def test_hf_infra_classification_and_token_scopes(monkeypatch):
    from radiant_sdk.validate import _is_hf_infra_error, token_write_scopes

    class FakeResp:
        def __init__(self, code):
            self.status_code = code

    class FakeErr(Exception):
        def __init__(self, code):
            self.response = FakeResp(code) if code is not None else None

    assert _is_hf_infra_error(FakeErr(503)) and _is_hf_infra_error(FakeErr(429)) and _is_hf_infra_error(FakeErr(None))
    assert not _is_hf_infra_error(FakeErr(404)) and not _is_hf_infra_error(FakeErr(401))

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub.HfApi, "whoami",
                        lambda self, token=None: {"auth": {"accessToken": {"role": "admin"}}})
    assert token_write_scopes("hf_x") == ["admin (classic token)"]
    monkeypatch.setattr(huggingface_hub.HfApi, "whoami",
                        lambda self, token=None: {"auth": {"accessToken": {"role": "fineGrained", "fineGrained": {
                            "scoped": [{"permissions": ["repo.content.read"]}], "global": []}}}})
    assert token_write_scopes("hf_x") == []
