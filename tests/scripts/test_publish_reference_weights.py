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
