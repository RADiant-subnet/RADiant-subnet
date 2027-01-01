"""Unit tests for scripts/reference_miner/publish_reference_weights.py HAI-DEF legal artifacts & update modes."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from radiant_sdk.checks import check_weight_files
from scripts.reference_miner import publish_reference_weights as prw


def test_write_legal_files_meets_hai_def_section_3_1_and_g5(tmp_path: Path) -> None:
    written = prw.write_legal_files(tmp_path)
    names = sorted(p.name for p in written)
    assert names == ["LICENSE", "NOTICE.txt", "README.md"]

    # Must pass gate g5 alongside a safetensors weight file
    check_weight_files([*names, "model.safetensors"], ["safetensors"])

    notice = (tmp_path / "NOTICE.txt").read_text(encoding="utf-8")
    assert prw.REQUIRED_HAI_DEF_NOTICE in notice
    assert notice.startswith(prw.REQUIRED_HAI_DEF_NOTICE)
    assert "chat_template.json" in notice

    lic = (tmp_path / "LICENSE").read_text(encoding="utf-8")
    assert prw.REQUIRED_HAI_DEF_NOTICE in lic
    assert "Section 1: DEFINITIONS" in lic
    assert "Section 3: DISTRIBUTION AND RESTRICTIONS" in lic
    assert "3.2 Use Restrictions" in lic
    assert "Section 4: ADDITIONAL PROVISIONS" in lic
    assert "4.7 General Legal Terms" in lic
    assert prw.HAI_DEF_PROHIBITED_USE_URL in lic
    assert "chat_template.json" in lic

    readme = (tmp_path / "README.md").read_text(encoding="utf-8")
    assert "license_link: LICENSE" in readme
    assert prw.REQUIRED_HAI_DEF_NOTICE in readme
    assert "Section 3.2 Use Restrictions" in readme
    assert prw.HAI_DEF_PROHIBITED_USE_URL in readme
    assert "chat_template.json" in readme


def test_update_legal_only_local_out_without_artifacts_dir(tmp_path: Path) -> None:
    out_dir = tmp_path / "legal"
    rc = prw.main(["--update-legal-only", "--out", str(out_dir)])
    assert rc == 0
    assert (out_dir / "LICENSE").is_file()
    assert (out_dir / "NOTICE.txt").is_file()
    assert (out_dir / "README.md").is_file()


def test_update_legal_only_refuses_public_repo_without_flag(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    uploaded: list[str] = []

    class _FakeHfApi:
        def __init__(self, token=None) -> None:
            self.token = token

        def repo_info(self, *, repo_id: str, repo_type: str):
            return types.SimpleNamespace(private=False)

        def list_repo_files(self, *, repo_id: str, repo_type: str, revision=None):
            return ["model.safetensors", "LICENSE", "NOTICE.txt", "README.md"]

        def upload_folder(self, *, repo_id: str, folder_path: str, commit_message: str):
            uploaded.append(folder_path)
            return types.SimpleNamespace(oid="a" * 40)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=_FakeHfApi))
    rc = prw.main(["--update-legal-only", "--repo", "radiant-bittensor/embeddinggemma-biomed-mavl-lite"])
    assert rc == 1
    assert uploaded == []


def test_update_legal_only_uploads_only_legal_files_when_public(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    uploaded_files: list[str] = []

    class _FakeHfApi:
        def __init__(self, token=None) -> None:
            self.token = token

        def repo_info(self, *, repo_id: str, repo_type: str):
            return types.SimpleNamespace(private=False)

        def list_repo_files(self, *, repo_id: str, repo_type: str, revision=None):
            return ["model.safetensors", "prototypes.safetensors", "LICENSE", "NOTICE.txt", "README.md"]

        def upload_folder(self, *, repo_id: str, folder_path: str, commit_message: str):
            uploaded_files.extend(sorted(p.name for p in Path(folder_path).iterdir() if p.is_file()))
            return types.SimpleNamespace(oid="b" * 40)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=_FakeHfApi))
    rc = prw.main(
        [
            "--update-legal-only",
            "--repo",
            "radiant-bittensor/embeddinggemma-biomed-mavl-lite",
            "--public",
        ]
    )
    assert rc == 0
    assert uploaded_files == ["LICENSE", "NOTICE.txt", "README.md"]
    out = capsys.readouterr().out
    assert "HF_REPO_ID=radiant-bittensor/embeddinggemma-biomed-mavl-lite" in out
    assert f"HF_REVISION={'b' * 40}" in out


def test_update_legal_only_with_dirty_out_dir_never_uploads_stray_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    dirty_dir = tmp_path / "dirty"
    dirty_dir.mkdir()
    (dirty_dir / "secret.env").write_text("HF_TOKEN=leaked\n", encoding="utf-8")
    uploaded_files: list[str] = []

    class _FakeHfApi:
        def __init__(self, token=None) -> None:
            self.token = token

        def repo_info(self, *, repo_id: str, repo_type: str):
            return types.SimpleNamespace(private=False)

        def list_repo_files(self, *, repo_id: str, repo_type: str, revision=None):
            return ["model.safetensors", "LICENSE", "NOTICE.txt", "README.md"]

        def upload_folder(self, *, repo_id: str, folder_path: str, commit_message: str):
            uploaded_files.extend(sorted(p.name for p in Path(folder_path).iterdir() if p.is_file()))
            return types.SimpleNamespace(oid="c" * 40)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=_FakeHfApi))
    rc = prw.main(
        [
            "--update-legal-only",
            "--out",
            str(dirty_dir),
            "--repo",
            "radiant-bittensor/embeddinggemma-biomed-mavl-lite",
            "--public",
        ]
    )
    assert rc == 0
    assert uploaded_files == ["LICENSE", "NOTICE.txt", "README.md"]
    assert (dirty_dir / "LICENSE").is_file()
    assert (dirty_dir / "NOTICE.txt").is_file()
    assert (dirty_dir / "README.md").is_file()


def test_update_artifacts_only_uploads_prototypes_and_legal_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    art_dir = tmp_path / "artifacts"
    art_dir.mkdir()
    (art_dir / "prototypes.safetensors").write_bytes(b"fake-safetensors")
    (art_dir / "mavl_config.json").write_text('{"labels":["tuberculosis","silicosis","pneumonia","fibrosis"]}\n')
    (art_dir / "unrelated_debug.log").write_text("do not upload\n")

    uploaded_files: list[str] = []

    class _FakeHfApi:
        def __init__(self, token=None) -> None:
            self.token = token

        def repo_info(self, *, repo_id: str, repo_type: str):
            return types.SimpleNamespace(private=False)

        def list_repo_files(self, *, repo_id: str, repo_type: str, revision=None):
            return [
                "model.safetensors",
                "prototypes.safetensors",
                "mavl_config.json",
                "LICENSE",
                "NOTICE.txt",
                "README.md",
            ]

        def upload_folder(self, *, repo_id: str, folder_path: str, commit_message: str):
            uploaded_files.extend(sorted(p.name for p in Path(folder_path).iterdir() if p.is_file()))
            return types.SimpleNamespace(oid="d" * 40)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=_FakeHfApi))
    rc = prw.main(
        [
            "--update-artifacts-only",
            "--artifacts-dir",
            str(art_dir),
            "--repo",
            "radiant-bittensor/embeddinggemma-biomed-mavl-lite",
            "--public",
        ]
    )
    assert rc == 0
    assert uploaded_files == ["LICENSE", "NOTICE.txt", "README.md", "mavl_config.json", "prototypes.safetensors"]
    out = capsys.readouterr().out
    assert f"HF_REVISION={'d' * 40}" in out


def test_update_artifacts_only_rejects_invalid_mavl_config(tmp_path: Path) -> None:
    art_dir = tmp_path / "bad_json"
    art_dir.mkdir()
    (art_dir / "prototypes.safetensors").write_bytes(b"fake")
    (art_dir / "mavl_config.json").write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid mavl_config.json"):
        prw.stage_artifacts_and_legal(tmp_path / "out1", art_dir)

    art_dir2 = tmp_path / "missing_labels"
    art_dir2.mkdir()
    (art_dir2 / "prototypes.safetensors").write_bytes(b"fake")
    (art_dir2 / "mavl_config.json").write_text('{"labels": []}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="'labels' must be a non-empty list"):
        prw.stage_artifacts_and_legal(tmp_path / "out2", art_dir2)


def test_readme_provenance_is_dynamic_and_not_hardcoded(tmp_path: Path) -> None:
    # --update-legal-only (no training_sources) must not claim fixed dataset split counts
    legal_dir = tmp_path / "legal_only"
    prw.write_legal_files(legal_dir)
    legal_readme = (legal_dir / "README.md").read_text(encoding="utf-8")
    assert "1,230" not in legal_readme
    assert "809" not in legal_readme
    assert "See `mavl_config.json`" in legal_readme

    # --update-artifacts-only renders declared training_sources from mavl_config.json
    art_dir = tmp_path / "custom_art"
    art_dir.mkdir()
    (art_dir / "prototypes.safetensors").write_bytes(b"fake")
    (art_dir / "mavl_config.json").write_text(
        '{"labels":["tuberculosis"],"training_sources":["Custom Public CXR (CC0)"]}\n',
        encoding="utf-8",
    )
    out_dir = tmp_path / "staged"
    prw.stage_artifacts_and_legal(out_dir, art_dir)
    staged_readme = (out_dir / "README.md").read_text(encoding="utf-8")
    assert "- Custom Public CXR (CC0)" in staged_readme
    assert "1,230" not in staged_readme


def test_train_prototypes_dhash_matches_8bit_and_16bit_png() -> None:
    import io

    import numpy as np
    from PIL import Image

    from scripts.reference_miner import train_prototypes as tp

    # Smooth non-uniform gradient + local structure
    yy, xx = np.mgrid[0:64, 0:64]
    arr8 = np.clip((xx * 3 + yy * 1 + ((xx * yy) % 29)), 0, 255).astype(np.uint8)
    img8 = Image.fromarray(arr8, mode="L")

    # Round-trip a real 16-bit grayscale PNG so Pillow opens it in mode "I;16"
    buf = io.BytesIO()
    Image.fromarray(arr8.astype(np.uint16) * 257).save(buf, format="PNG")
    buf.seek(0)
    img16 = Image.open(buf)
    assert img16.mode == "I;16"
    assert tp._dhash(img8) == tp._dhash(img16)


def test_train_prototypes_imports_at_shallow_modal_path() -> None:
    from scripts.reference_miner import train_prototypes as tp

    assert (tp._repo_root() / "campaign" / "fixtures" / "testnet-cxr-002.json").is_file()

    # Simulate Modal mounting the script directly at /root/train_prototypes.py (only 2 parents)
    src = Path(tp.__file__).read_text(encoding="utf-8")
    ns: dict[str, object] = {"__name__": "modal_shallow_train_prototypes", "__file__": "/root/train_prototypes.py"}
    exec(compile(src, "/root/train_prototypes.py", "exec"), ns)
    assert "train_and_audit" in ns
