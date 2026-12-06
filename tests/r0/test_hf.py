import argparse
import hashlib
import types
from pathlib import Path

import pytest

from build.hf_pin import pin_repo_name
from scripts.r0 import hf
from scripts.r0.report import GateStatus

HOTKEY = "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY"


def test_plan_example_name():
    assert pin_repo_name("cxr-tb-01", HOTKEY, 42) == f"rad-cxr-tb-01-{HOTKEY}-s42"


def test_24_char_campaign_with_48_char_hotkey_fits():
    name = pin_repo_name("c" * 24, HOTKEY, 9_999_999)
    assert len(name) <= 96


@pytest.mark.parametrize("campaign", ["c" * 25, "bad--id", "bad..id", "trailing-", "sp ace"])
def test_rejects_names_hf_would_refuse(campaign):
    with pytest.raises(ValueError):
        pin_repo_name(campaign, HOTKEY, 1)


def test_rejects_negative_submission_id():
    with pytest.raises(ValueError):
        pin_repo_name("c", HOTKEY, -1)


def _git_blob(data: bytes) -> str:
    return hashlib.sha1(f"blob {len(data)}\0".encode("ascii") + data).hexdigest()


def test_anonymous_can_read_distinguishes_denial_from_hub_errors():
    from huggingface_hub.utils import HfHubHTTPError, RepositoryNotFoundError

    def make_http_err(status):
        resp = types.SimpleNamespace(status_code=status, headers={}, text="err", request=None)
        return HfHubHTTPError(f"HTTP {status}", response=resp)

    class Api:
        def __init__(self, exc=None):
            self.exc = exc

        def model_info(self, repo_id, token=None):
            if self.exc:
                raise self.exc
            return types.SimpleNamespace(private=False)

    assert hf.anonymous_can_read(Api(), "u/r") is True
    assert hf.anonymous_can_read(Api(make_http_err(401)), "u/r") is False
    assert hf.anonymous_can_read(Api(make_http_err(403)), "u/r") is False
    assert hf.anonymous_can_read(Api(make_http_err(404)), "u/r") is False
    assert hf.anonymous_can_read(
        Api(RepositoryNotFoundError("not found", response=types.SimpleNamespace(status_code=404, headers={}, text="", request=None))),
        "u/r",
    ) is False
    with pytest.raises(HfHubHTTPError):
        hf.anonymous_can_read(Api(make_http_err(503)), "u/r")


def test_token_scope_includes_global_permissions_and_repo_restriction():
    class FakeApi:
        def __init__(self, payload):
            self.payload = payload

        def whoami(self, token):
            return self.payload

    # Global write permission must be included
    scope_global_write = hf.token_scope(FakeApi({
        "auth": {"accessToken": {
            "role": "fineGrained",
            "fineGrained": {
                "global": ["repo.write"],
                "scoped": [{"entity": {"type": "model", "name": "alice/m"}, "permissions": ["repo.content.read"]}],
            },
        }}
    }), "t")
    assert "repo.write" in scope_global_write["permissions"]

    # Strictly scoped to target repo passes
    scope_ok = hf.token_scope(FakeApi({
        "auth": {"accessToken": {
            "role": "fineGrained",
            "fineGrained": {
                "global": [],
                "scoped": [{"entity": {"type": "model", "name": "alice/m"}, "permissions": ["repo.content.read"]}],
            },
        }}
    }), "t")
    assert hf._scope_restricted_to_repo(scope_ok, "alice/m") == (True, [])

    # Extra repo grant fails
    scope_extra = hf.token_scope(FakeApi({
        "auth": {"accessToken": {
            "role": "fineGrained",
            "fineGrained": {
                "global": [],
                "scoped": [
                    {"entity": {"type": "model", "name": "alice/m"}, "permissions": ["repo.content.read"]},
                    {"entity": {"type": "model", "name": "alice/other"}, "permissions": ["repo.content.read"]},
                ],
            },
        }}
    }), "t")
    ok, unexpected = hf._scope_restricted_to_repo(scope_extra, "alice/m")
    assert not ok and "alice/other" in unexpected

    # Org-wide grant fails
    scope_org = hf.token_scope(FakeApi({
        "auth": {"accessToken": {
            "role": "fineGrained",
            "fineGrained": {
                "global": [],
                "scoped": [{"entity": {"type": "org", "name": "alice-org"}, "permissions": ["repo.content.read"]}],
            },
        }}
    }), "t")
    ok, unexpected = hf._scope_restricted_to_repo(scope_org, "alice/m")
    assert not ok and any("alice-org" in u for u in unexpected)


def test_quota_preserves_zero_storage_usage(monkeypatch):
    import requests

    class FakeResp:
        status_code = 200
        ok = True

        def json(self):
            return {"usedStorage": 0, "storageLimit": 100_000_000_000}

    monkeypatch.setattr(requests, "get", lambda *a, **kw: FakeResp())
    res = hf._quota("my-org", "tok")
    assert res.status is GateStatus.PASSED
    assert res.details["used_bytes"] == 0
    assert res.details["limit_bytes"] == 100_000_000_000


def test_hf_run_pin_gates_verification_and_cleanup(monkeypatch, capsys):
    import huggingface_hub
    from huggingface_hub.utils import HfHubHTTPError

    weight_bytes = b"weights-payload"
    weight_sha = hashlib.sha256(weight_bytes).hexdigest()
    config_bytes = b'{"model": "densenet"}'
    config_blob = _git_blob(config_bytes)

    def make_404():
        return HfHubHTTPError("404", response=types.SimpleNamespace(status_code=404, headers={}, text="", request=None))

    def setup_env():
        monkeypatch.setenv("HF_MINER_REPO", "miner/repo")
        monkeypatch.setenv("HF_MINER_TOKEN", "hf_minertoken12345678901234")
        monkeypatch.setenv("HF_PIN_ORG", "validator-org")
        monkeypatch.setenv("HF_PIN_TOKEN", "hf_pintoken123456789012345")

    setup_env()
    monkeypatch.setattr(hf, "_quota", lambda org, tok: hf.GateResult("hf_org_quota", GateStatus.PASSED, "ok"))

    def fake_snapshot_download(repo, revision, token, local_dir):
        Path(local_dir, "weights.bin").write_bytes(weight_bytes)
        Path(local_dir, "config.json").write_bytes(config_bytes)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)

    # Case 1: LFS hash mismatch blocks pin upload (create_repo never called)
    created_repos = []

    class MismatchApi:
        def model_info(self, repo_id, revision=None, files_metadata=False, token=None):
            if token is False:
                raise make_404()
            return types.SimpleNamespace(
                private=True,
                sha="abcdef1234567890",
                siblings=[
                    types.SimpleNamespace(rfilename="weights.bin", lfs=types.SimpleNamespace(sha256="0" * 64), blob_id=None),
                    types.SimpleNamespace(rfilename="config.json", lfs=None, blob_id=config_blob),
                ],
            )

        def whoami(self, token):
            return {"auth": {"accessToken": {
                "role": "fineGrained",
                "fineGrained": {
                    "global": [],
                    "scoped": [{"entity": {"type": "model", "name": "miner/repo"}, "permissions": ["repo.content.read"]}],
                },
            }}}

        def create_repo(self, *a, **kw):
            created_repos.append(a)

    monkeypatch.setattr(huggingface_hub, "HfApi", MismatchApi)
    res1 = {r.gate: r for r in hf.run(argparse.Namespace(keep=False))}
    assert res1["hf_private_download"].status is GateStatus.FAILED
    assert res1["hf_pin_upload"].status is GateStatus.BLOCKED
    assert created_repos == []

    # Case 2: Pin missing non-LFS file fails; cleanup failure reports pin_id
    class PinMissingAndDeleteFailApi(MismatchApi):
        def model_info(self, repo_id, revision=None, files_metadata=False, token=None):
            if token is False:
                raise make_404()
            if repo_id == "miner/repo":
                return types.SimpleNamespace(
                    private=True,
                    sha="abcdef1234567890",
                    siblings=[
                        types.SimpleNamespace(rfilename="weights.bin", lfs=types.SimpleNamespace(sha256=weight_sha), blob_id=None),
                        types.SimpleNamespace(rfilename="config.json", lfs=None, blob_id=config_blob),
                    ],
                )
            # Pin repo is missing config.json!
            return types.SimpleNamespace(
                private=True,
                sha="111111222222",
                siblings=[
                    types.SimpleNamespace(rfilename="weights.bin", lfs=types.SimpleNamespace(sha256=weight_sha), blob_id=None),
                ],
            )

        def create_repo(self, pin_id, **kw):
            pass

        def upload_folder(self, **kw):
            pass

        def delete_repo(self, pin_id, token=None):
            raise RuntimeError("delete denied")

    monkeypatch.setattr(huggingface_hub, "HfApi", PinMissingAndDeleteFailApi)
    res2 = {r.gate: r for r in hf.run(argparse.Namespace(keep=False))}
    assert res2["hf_private_download"].status is GateStatus.PASSED
    assert res2["hf_token_scope"].status is GateStatus.PASSED
    assert res2["hf_pin_upload"].status is GateStatus.FAILED
    assert res2["hf_pin_upload"].details["missing_files"] == ["config.json"]
    assert res2["hf_pin_upload"].details["cleanup_failed"] is True
    pin_id = res2["hf_pin_upload"].details["leftover_pin_repo"]
    assert pin_id.startswith("validator-org/rad-r0probe-")
    assert pin_id in res2["hf_pin_upload"].summary
    assert pin_id in capsys.readouterr().err

    # Case 3: Full match (LFS + non-LFS blob_id) passes and --keep skips delete
    deleted = []

    class FullMatchApi(PinMissingAndDeleteFailApi):
        def model_info(self, repo_id, revision=None, files_metadata=False, token=None):
            if token is False:
                raise make_404()
            return types.SimpleNamespace(
                private=True,
                sha="abcdef1234567890",
                siblings=[
                    types.SimpleNamespace(rfilename="weights.bin", lfs=types.SimpleNamespace(sha256=weight_sha), blob_id=None),
                    types.SimpleNamespace(rfilename="config.json", lfs=None, blob_id=config_blob),
                ],
            )

        def delete_repo(self, pin_id, token=None):
            deleted.append(pin_id)

    monkeypatch.setattr(huggingface_hub, "HfApi", FullMatchApi)
    res3 = {r.gate: r for r in hf.run(argparse.Namespace(keep=True))}
    assert res3["hf_pin_upload"].status is GateStatus.PASSED
    assert deleted == []

    # Case 4: Non-LFS blob_id mismatch fails hf_pin_upload
    class NonLfsMismatchApi(FullMatchApi):
        def model_info(self, repo_id, revision=None, files_metadata=False, token=None):
            if token is False:
                raise make_404()
            if repo_id != "miner/repo":
                return types.SimpleNamespace(
                    private=True,
                    sha="abcdef1234567890",
                    siblings=[
                        types.SimpleNamespace(rfilename="weights.bin", lfs=types.SimpleNamespace(sha256=weight_sha), blob_id=None),
                        types.SimpleNamespace(rfilename="config.json", lfs=None, blob_id="deadbeef" * 5),
                    ],
                )
            return super().model_info(repo_id, revision=revision, files_metadata=files_metadata, token=token)

    monkeypatch.setattr(huggingface_hub, "HfApi", NonLfsMismatchApi)
    res4 = {r.gate: r for r in hf.run(argparse.Namespace(keep=False))}
    assert res4["hf_pin_upload"].status is GateStatus.FAILED
    assert res4["hf_pin_upload"].details["mismatched_files"] == ["config.json"]

    # Case 5: Public repo (info.private=False) fails hf_private_download even if anon returned 404
    class PublicFlagApi(FullMatchApi):
        def model_info(self, repo_id, revision=None, files_metadata=False, token=None):
            if token is False:
                raise make_404()
            info = super().model_info(repo_id, revision=revision, files_metadata=files_metadata, token=token)
            info.private = False
            return info

    monkeypatch.setattr(huggingface_hub, "HfApi", PublicFlagApi)
    res5 = {r.gate: r for r in hf.run(argparse.Namespace(keep=False))}
    assert res5["hf_private_download"].status is GateStatus.FAILED
    assert res5["hf_pin_upload"].status is GateStatus.BLOCKED
