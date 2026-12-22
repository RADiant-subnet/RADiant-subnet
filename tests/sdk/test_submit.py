"""Unit tests for radiant_sdk.submit fee resolution and CLI edge cases."""

from __future__ import annotations

from pathlib import Path

import pytest

from radiant_sdk import cli
from radiant_sdk.submit import active_fee_at, submit


def test_active_fee_at_ignores_future_scheduled_changes():
    history = [
        {"amount_tao": "0.01", "recipient": "5OldRecipient", "effective_from_block": 0},
        {"amount_tao": "0.50", "recipient": "5FutureRecipient", "effective_from_block": 2000},
    ]
    assert active_fee_at(history, 1500) == {"amount_tao": "0.01", "recipient": "5OldRecipient"}
    assert active_fee_at(history, 2000) == {"amount_tao": "0.50", "recipient": "5FutureRecipient"}
    with pytest.raises(ValueError, match="no fee"):
        active_fee_at([{"amount_tao": "0.01", "recipient": "5A", "effective_from_block": 10}], 5)


def test_submit_rejects_mismatched_payment_ref_flags(tmp_path):
    zp = tmp_path / "solution.zip"
    zp.write_bytes(b"")
    with pytest.raises(ValueError, match="together"):
        submit(zp, "testnet-cxr-01", api_url="http://localhost:8080", network="test", netuid=706,
               wallet_name="w", wallet_hotkey="h", payment_block=100, payment_tx=None)
    with pytest.raises(ValueError, match="together"):
        submit(zp, "testnet-cxr-01", api_url="http://localhost:8080", network="test", netuid=706,
               wallet_name="w", wallet_hotkey="h", payment_block=None, payment_tx=3)


def test_miner_env_strips_surrounding_quotes(tmp_path, monkeypatch):
    env_file = tmp_path / "miner.env"
    env_file.write_text('RADIANT_API_URL="https://api.example.org"\nWALLET_NAME=\'my_wallet\'\n')
    monkeypatch.delenv("RADIANT_API_URL", raising=False)
    monkeypatch.delenv("WALLET_NAME", raising=False)
    cli._miner_env(str(env_file))
    import os

    assert os.environ["RADIANT_API_URL"] == "https://api.example.org"
    assert os.environ["WALLET_NAME"] == "my_wallet"


def test_cli_submit_requires_netuid_on_finney(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("RADIANT_NETUID", raising=False)
    zp = tmp_path / "solution.zip"
    zp.write_bytes(b"")
    code = cli.main(["submit", str(zp), "--campaign", "c1", "--network", "finney"])
    assert code == 2
    assert "RADIANT_NETUID" in capsys.readouterr().err


def test_check_upload_url_requires_https_for_remote_hosts():
    from radiant_sdk.submit import _check_upload_url

    assert _check_upload_url("https://s3.example.com/bucket/key?sig=1").startswith("https://")
    assert _check_upload_url("http://localhost:9000/bucket/key").startswith("http://localhost")
    assert _check_upload_url("http://127.0.0.1:9000/bucket/key").startswith("http://127.0.0.1")
    assert _check_upload_url("http://[::1]:9000/bucket/key").startswith("http://[::1]")
    for bad in ("http://s3.example.com/bucket/key", "http://10.0.0.1/key", "ftp://s3.example.com/key"):
        with pytest.raises(ValueError, match="https"):
            _check_upload_url(bad)


def test_submit_rejects_zip_replaced_after_check_receipt(tmp_path, monkeypatch):
    import hashlib
    from types import SimpleNamespace

    from radiant_sdk import submit as sub_mod

    zp = tmp_path / "solution.zip"
    zp.write_bytes(b"original-bytes")
    orig_sha = "sha256:" + hashlib.sha256(b"original-bytes").hexdigest()

    monkeypatch.setattr(sub_mod, "fetch_campaign", lambda cid, api_url=None: {
        "campaign_id": cid,
        "status": "open",
        "manifest_hash": "sha256:" + "0" * 64,
        "submission_fee_history": [
            {"amount_tao": "0", "recipient": "5F4F8jJ4SXSe7s3Yt1gybFPJm49xAX3zHr2xk4iz7RVZnxnR", "effective_from_block": 0}
        ],
        "manifest": {"limits": {"max_solution_zip_mb": 10, "max_solution_unzipped_mb": 50}},
    })
    monkeypatch.setattr(sub_mod, "check_receipt", lambda p, cid, mh: {"validated_at": "2026-01-01", "sha256": orig_sha})

    def mutating_http(method, url, body=None):
        # Simulate another `prepare` replacing solution.zip after check_receipt ran.
        zp.write_bytes(b"replaced-bytes")
        return {"network": "test", "netuid": 706}

    monkeypatch.setattr(sub_mod, "_http", mutating_http)
    import bittensor as bt

    monkeypatch.setattr(bt, "Subtensor", lambda network=None: SimpleNamespace(block=10))
    with pytest.raises(ValueError, match="zip changed"):
        submit(zp, "testnet-cxr-01", api_url="http://localhost:8080", network="test", netuid=706,
               wallet_name="w", wallet_hotkey="h", dry_run=True)


def test_resolve_api_url_precedence_and_validation(monkeypatch):
    from radiant_sdk import DEFAULT_API_URL
    from radiant_sdk.validate import resolve_api_url

    assert DEFAULT_API_URL == "https://api.joinradiant.app"

    monkeypatch.delenv("RADIANT_API_URL", raising=False)
    assert resolve_api_url() == DEFAULT_API_URL
    assert resolve_api_url(None) == DEFAULT_API_URL

    monkeypatch.setenv("RADIANT_API_URL", "   ")
    assert resolve_api_url() == DEFAULT_API_URL

    monkeypatch.setenv("RADIANT_API_URL", "https://custom.example.org/ ")
    assert resolve_api_url() == "https://custom.example.org"
    assert resolve_api_url("http://127.0.0.1:8080/") == "http://127.0.0.1:8080"

    for bad in ("http://api.joinradiant.app", "https://", "ftp://api.joinradiant.app"):
        with pytest.raises(ValueError, match="RADIANT_API_URL must be https"):
            resolve_api_url(bad)


def test_cli_status_and_rounds_default_to_production_api_url(tmp_path, monkeypatch, capsys):
    from radiant_sdk import DEFAULT_API_URL
    from radiant_sdk import submit as sub_mod

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("RADIANT_API_URL", raising=False)
    seen: list[str] = []

    def fake_http(method, url, body=None):
        seen.append(url)
        if "/rounds" in url:
            return {"campaign_id": "c1", "round_size": 10, "queued_challengers": 0, "rounds": []}
        return {"sha256": "sha256:" + "a" * 64, "submissions": [], "rejections": []}

    monkeypatch.setattr(sub_mod, "_http", fake_http)
    assert cli.main(["status", "a" * 64]) == 0
    assert cli.main(["rounds", "--campaign", "c1"]) == 0
    assert seen == [
        f"{DEFAULT_API_URL}/v1/submissions/sha256:{'a' * 64}",
        f"{DEFAULT_API_URL}/v1/campaigns/c1/rounds?limit=20",
    ]
    capsys.readouterr()


def test_fork_revealed_defaults_to_production_api_url_and_requires_https(tmp_path, monkeypatch):
    from radiant_sdk import DEFAULT_API_URL
    from radiant_sdk.packaging import fork_revealed

    monkeypatch.delenv("RADIANT_API_URL", raising=False)
    seen: list[str] = []

    def fake_json(url: str) -> dict:
        seen.append(url)
        return {"revealed": False}

    with pytest.raises(ValueError, match="not revealed yet"):
        fork_revealed("a" * 64, "c1", tmp_path / "out", fetch_json_fn=fake_json)
    assert seen == [f"{DEFAULT_API_URL}/v1/campaigns/c1/submissions/sha256:{'a' * 64}/solution"]

    with pytest.raises(ValueError, match="RADIANT_API_URL must be https"):
        fork_revealed("a" * 64, "c1", tmp_path / "out", api_url="http://api.joinradiant.app", fetch_json_fn=fake_json)


def test_miner_env_template_uses_default_api_url():
    from radiant_sdk import DEFAULT_API_URL

    tpl = Path(__file__).resolve().parents[2] / "radiant_sdk" / "reference_miner" / "miner.env.template"
    assert f"RADIANT_API_URL={DEFAULT_API_URL}" in tpl.read_text().splitlines()


def test_reused_payment_untrusted_historical_recipient_fails_before_upload_with_recovery_hint(tmp_path, monkeypatch):
    import hashlib
    from types import SimpleNamespace

    from radiant_sdk import submit as sub_mod

    zp = tmp_path / "solution.zip"
    zp.write_bytes(b"zip-bytes")
    sha = "sha256:" + hashlib.sha256(b"zip-bytes").hexdigest()
    old_recipient = "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY"
    new_recipient = "5F4F8jJ4SXSe7s3Yt1gybFPJm49xAX3zHr2xk4iz7RVZnxnR"

    monkeypatch.delenv("RADIANT_TRUSTED_FEE_RECIPIENTS", raising=False)
    monkeypatch.setattr(sub_mod, "fetch_campaign", lambda cid, api_url=None: {
        "campaign_id": cid,
        "status": "open",
        "manifest_hash": "sha256:" + "0" * 64,
        "submission_fee_history": [
            {"amount_tao": "0.02", "recipient": old_recipient, "effective_from_block": 0},
            {"amount_tao": "0.02", "recipient": new_recipient, "effective_from_block": 500},
        ],
        "manifest": {"limits": {"max_solution_zip_mb": 10, "max_solution_unzipped_mb": 50}},
    })
    monkeypatch.setattr(sub_mod, "check_receipt", lambda p, cid, mh: {"validated_at": "2026-01-01", "sha256": sha})

    calls: list[tuple[str, str]] = []

    def fake_http(method, url, body=None):
        calls.append((method, url))
        if method == "POST":
            pytest.fail("must refuse untrusted historical recipient before requesting upload URL")
        return {"network": "test", "netuid": 706}

    monkeypatch.setattr(sub_mod, "_http", fake_http)
    import bittensor as bt

    monkeypatch.setattr(bt, "Subtensor", lambda network=None: SimpleNamespace(block=600))
    with pytest.raises(ValueError, match=r"RADIANT_TRUSTED_FEE_RECIPIENTS.*--payment-block 123 --payment-tx 4"):
        submit(
            zp,
            "testnet-cxr-01",
            api_url="http://localhost:8080",
            network="test",
            netuid=706,
            wallet_name="w",
            wallet_hotkey="h",
            payment_block=123,
            payment_tx=4,
        )
    assert calls == [("GET", "http://localhost:8080/v1/info")]


def test_is_accepting_submissions_rules():
    from radiant_sdk.submit import is_accepting_submissions

    assert is_accepting_submissions({"status": "open"}) is True
    assert is_accepting_submissions({"status": "open", "accepting_submissions": True}) is True
    assert is_accepting_submissions({"status": "open", "accepting_submissions": False}) is False
    for status in ("draft", "submissions_closed", "closed", "archived", None):
        assert is_accepting_submissions({"status": status}) is False
        assert is_accepting_submissions({"status": status, "accepting_submissions": False}) is False
        assert is_accepting_submissions({"status": status, "accepting_submissions": True}) is False


def test_fetch_campaign_fresh_passes_query_and_no_cache_header(monkeypatch):
    from types import SimpleNamespace

    from radiant_sdk import validate as val_mod

    manifest = {"campaign_id": "c1"}
    mh = val_mod.manifest_hash(manifest)
    seen: list[tuple[str, dict | None]] = []

    def fake_get_checked(url, *, timeout=20, max_redirects=5, headers=None):
        seen.append((url, headers))
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {
                "campaign_id": "c1",
                "status": "submissions_closed",
                "accepting_submissions": False,
                "manifest": manifest,
                "manifest_hash": mh,
            },
        )

    monkeypatch.setattr(val_mod, "_get_checked", fake_get_checked)
    body = val_mod.fetch_campaign("c1", api_url="http://localhost:8080", fresh=True)
    assert body["status"] == "submissions_closed"
    assert seen == [("http://localhost:8080/v1/campaigns/c1?fresh=1", {"Cache-Control": "no-cache"})]


def _make_solution_zip(path: Path) -> tuple[bytes, str]:
    import hashlib
    import io
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("model.py", "print('ok')\n")
    data = buf.getvalue()
    path.write_bytes(data)
    return data, "sha256:" + hashlib.sha256(data).hexdigest()


def _campaign_payload(cid: str, *, status: str = "open", amount_tao: str = "0.02") -> dict:
    return {
        "campaign_id": cid,
        "status": status,
        "accepting_submissions": status == "open",
        "manifest_hash": "sha256:" + "0" * 64,
        "submission_fee_history": [
            {
                "amount_tao": amount_tao,
                "recipient": "5F4F8jJ4SXSe7s3Yt1gybFPJm49xAX3zHr2xk4iz7RVZnxnR",
                "effective_from_block": 0,
            }
        ],
        "manifest": {"limits": {"max_solution_zip_mb": 10, "max_solution_unzipped_mb": 50}},
    }


def test_submit_refuses_immediately_when_campaign_is_submissions_closed(tmp_path, monkeypatch):
    from radiant_sdk import submit as sub_mod

    zp = tmp_path / "solution.zip"
    _, sha = _make_solution_zip(zp)
    fresh_flags: list[bool] = []

    def fake_fetch(cid, api_url=None, fresh=False):
        fresh_flags.append(fresh)
        return _campaign_payload(cid, status="submissions_closed")

    monkeypatch.setattr(sub_mod, "fetch_campaign", fake_fetch)
    monkeypatch.setattr(sub_mod, "check_receipt", lambda p, cid, mh: pytest.fail("should fail before receipt check"))
    monkeypatch.setattr(sub_mod, "_http", lambda *a, **kw: pytest.fail("should fail before any API call"))

    with pytest.raises(ValueError, match=r"not accepting new submissions \(status=submissions_closed\).*nothing was uploaded or paid"):
        submit(zp, "testnet-cxr-01", api_url="http://localhost:8080", network="test", netuid=706,
               wallet_name="w", wallet_hotkey="h", dry_run=False)
    assert fresh_flags == [True]


@pytest.mark.parametrize("flip_after_prompt", [False, True])
def test_submit_checks_accepting_submissions_right_before_payment(tmp_path, monkeypatch, flip_after_prompt):
    """If a campaign moves to submissions_closed during upload or at the [y/N] prompt, no TAO is sent."""
    from types import SimpleNamespace

    import bittensor as bt

    from radiant_sdk import chainview
    from radiant_sdk import submit as sub_mod

    zp = tmp_path / "solution.zip"
    _, sha = _make_solution_zip(zp)

    # Sequence of campaign states seen across fresh fetches:
    # - flip_after_prompt=False (yes=True): open (initial) -> submissions_closed (pre-payment check)
    # - flip_after_prompt=True (yes=False): open (initial) -> open (pre-prompt) -> submissions_closed (post-prompt)
    states = ["open", "open", "submissions_closed"] if flip_after_prompt else ["open", "submissions_closed"]
    fetches: list[bool] = []

    def fake_fetch(cid, api_url=None, fresh=False):
        fetches.append(fresh)
        status = states[min(len(fetches) - 1, len(states) - 1)]
        return _campaign_payload(cid, status=status, amount_tao="0.05")

    monkeypatch.setattr(sub_mod, "fetch_campaign", fake_fetch)
    monkeypatch.setattr(sub_mod, "check_receipt", lambda p, cid, mh: {"validated_at": "2026-01-01", "sha256": sha})
    monkeypatch.setattr(chainview, "registered", lambda net, netuid, hk: True)

    def fake_http(method, url, body=None):
        if url.endswith("/v1/info"):
            return {"network": "test", "netuid": 706, "fee_currency": "testTAO"}
        if url.endswith("/v1/uploads/solution"):
            return {
                "object_key": "radiant/private/campaigns/testnet-cxr-01/solutions/"
                              "5GZ9S5qgBrHCMr3kdvQ8hXdpZqz9D4eW7xvYxpRQHoVUuGKi/"
                              "00000000-0000-0000-0000-000000000001.zip",
                "already_uploaded": True,
                "upload_url": "https://s3.example.com/u",
                "required_headers": {},
            }
        pytest.fail(f"unexpected HTTP call: {method} {url}")

    monkeypatch.setattr(sub_mod, "_http", fake_http)

    class _FakeHotkey:
        ss58_address = "5GZ9S5qgBrHCMr3kdvQ8hXdpZqz9D4eW7xvYxpRQHoVUuGKi"

        def sign(self, _msg):
            return b"\x00" * 64

    class _FakeSubtensor:
        block = 1000

        def execute(self, *_a, **_kw):
            pytest.fail("must NEVER execute bt.Transfer once campaign is submissions_closed")

    monkeypatch.setattr(bt, "Wallet", lambda **_kw: SimpleNamespace(hotkey=_FakeHotkey()))
    monkeypatch.setattr(bt, "Subtensor", lambda **_kw: _FakeSubtensor())
    if flip_after_prompt:
        monkeypatch.setattr("builtins.input", lambda: "y")

    with pytest.raises(ValueError, match=r"not accepting new submissions \(status=submissions_closed\); nothing was paid"):
        submit(
            zp,
            "testnet-cxr-01",
            api_url="http://localhost:8080",
            network="test",
            netuid=706,
            wallet_name="w",
            wallet_hotkey="h",
            yes=not flip_after_prompt,
        )
    assert fetches == [True] * len(states)


def test_submit_checks_accepting_submissions_before_commit_on_reused_payment(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import bittensor as bt

    from radiant_sdk import chainview
    from radiant_sdk import submit as sub_mod

    zp = tmp_path / "solution.zip"
    _, sha = _make_solution_zip(zp)
    states = ["open", "submissions_closed"]
    fetches: list[bool] = []

    def fake_fetch(cid, api_url=None, fresh=False):
        fetches.append(fresh)
        return _campaign_payload(cid, status=states[min(len(fetches) - 1, len(states) - 1)], amount_tao="0.05")

    monkeypatch.setattr(sub_mod, "fetch_campaign", fake_fetch)
    monkeypatch.setattr(sub_mod, "check_receipt", lambda p, cid, mh: {"validated_at": "2026-01-01", "sha256": sha})
    monkeypatch.setattr(chainview, "registered", lambda net, netuid, hk: True)

    def fake_http(method, url, body=None):
        if url.endswith("/v1/info"):
            return {"network": "test", "netuid": 706, "fee_currency": "testTAO"}
        return {
            "object_key": "radiant/private/campaigns/testnet-cxr-01/solutions/"
                          "5GZ9S5qgBrHCMr3kdvQ8hXdpZqz9D4eW7xvYxpRQHoVUuGKi/"
                          "00000000-0000-0000-0000-000000000001.zip",
            "already_uploaded": True,
            "upload_url": "https://s3.example.com/u",
            "required_headers": {},
        }

    monkeypatch.setattr(sub_mod, "_http", fake_http)

    class _FakeHotkey:
        ss58_address = "5GZ9S5qgBrHCMr3kdvQ8hXdpZqz9D4eW7xvYxpRQHoVUuGKi"

        def sign(self, _msg):
            return b"\x00" * 64

    class _FakeSubtensor:
        block = 1000

        def submit_call(self, *_a, **_kw):
            pytest.fail("must not commit when campaign closed before commit")

    monkeypatch.setattr(bt, "Wallet", lambda **_kw: SimpleNamespace(hotkey=_FakeHotkey()))
    monkeypatch.setattr(bt, "Subtensor", lambda **_kw: _FakeSubtensor())

    with pytest.raises(ValueError, match=r"not accepting new submissions \(status=submissions_closed\); nothing was committed"):
        submit(
            zp,
            "testnet-cxr-01",
            api_url="http://localhost:8080",
            network="test",
            netuid=706,
            wallet_name="w",
            wallet_hotkey="h",
            payment_block=900,
            payment_tx=2,
        )
    assert fetches == [True, True]


def test_check_fee_at_block_warns_but_allows_commit_if_submissions_closed_mid_transfer(monkeypatch, capsys):
    from radiant_sdk import submit as sub_mod

    monkeypatch.setattr(
        sub_mod,
        "fetch_campaign",
        lambda cid, api_url=None, fresh=False: _campaign_payload(cid, status="submissions_closed", amount_tao="0.05"),
    )
    paid = {"amount_tao": "0.05", "recipient": "5F4F8jJ4SXSe7s3Yt1gybFPJm49xAX3zHr2xk4iz7RVZnxnR"}
    # Already-settled transfer must still proceed to commitment so commit_block stays within proof-age window.
    sub_mod._check_fee_at_block("http://localhost:8080", "testnet-cxr-01", 1234, paid)
    err = capsys.readouterr().err
    assert "WARNING:" in err and "submissions_closed" in err and "proof-age window" in err

    # Underpayment still aborts before commitment.
    with pytest.raises(ValueError, match="does not meet the fee"):
        sub_mod._check_fee_at_block(
            "http://localhost:8080",
            "testnet-cxr-01",
            1234,
            {"amount_tao": "0.01", "recipient": paid["recipient"]},
        )


def _make_valid_solution_zip(tmp_path: Path) -> tuple[Path, dict]:
    from radiant_sdk.packaging import prepare

    sol = tmp_path / "sol"
    sol.mkdir(parents=True)
    (sol / "radiant_solution.json").write_text(
        '{"base_class":"radiant_sdk.models.v1:ChestXRayClassifier","sdk_version":"1.0.0",'
        '"gpu":null,"cpus":2,"memory_mib":2048}\n'
    )
    (sol / ".env").write_text(f"HF_REPO_ID=org/model\nHF_REVISION={'a' * 40}\nHF_TOKEN=\n")
    (sol / "requirements.lock").write_text("# none\n")
    (sol / "model.py").write_text(
        "from radiant_sdk.models.v1 import ChestXRayClassifier\n\n"
        "class M(ChestXRayClassifier):\n"
        "    def load_model(self, weights_dir, device): pass\n"
        "    def load_model_checkpoint(self, path): pass\n"
        "    def predict(self, image): return 0.5\n"
        "    def map_to_labels(self, raw): return {l: 0.5 for l in self.labels}\n"
    )
    out = prepare(sol, tmp_path / "build")
    manifest = {
        "campaign_id": "testnet-cxr-002",
        "labels": ["tuberculosis", "silicosis"],
        "solution": {"base_class": "radiant_sdk.models.v1:ChestXRayClassifier", "sdk_version": "1.0.0"},
        "hardware": {"allowed_gpus": ["L40S", "T4"], "max_cpus": 8, "max_memory_mib": 32768},
        "limits": {
            "max_solution_zip_mb": 10,
            "max_solution_unzipped_mb": 50,
            "max_weights_mb": 2048,
            "model_load_timeout_s": 60,
            "eval_timeout_min_s": 60,
            "eval_timeout_per_megapixel_s": 0.05,
        },
        "harness": {"input_dtype": "uint16", "prediction_decimals": 3},
        "gates": {"obfuscation_rules": "radiant-v1", "weights_formats": ["safetensors"]},
    }
    return Path(out.zip_path), manifest


def test_submit_rejects_skip_hf_without_skip_modal_validate(tmp_path, capsys):
    zp = tmp_path / "solution.zip"
    zp.write_bytes(b"")
    with pytest.raises(ValueError, match="--skip-hf can only be used with --skip-modal-validate"):
        submit(
            zp,
            "testnet-cxr-002",
            api_url="http://localhost:8080",
            network="test",
            netuid=706,
            wallet_name="w",
            wallet_hotkey="h",
            skip_hf=True,
        )
    assert cli.main(["submit", str(zp), "--campaign", "testnet-cxr-002", "--skip-hf"]) == 2
    assert "--skip-hf" in capsys.readouterr().err


def test_submit_skip_modal_validate_runs_static_and_hf_checks_without_receipt(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace

    import bittensor as bt

    from radiant_sdk import chainview
    from radiant_sdk import submit as sub_mod

    zp, manifest = _make_valid_solution_zip(tmp_path)
    hf_calls: list[tuple[dict, int, list]] = []

    def fake_campaign(cid, api_url=None, fresh=False):
        payload = _campaign_payload(cid, status="open", amount_tao="0.01")
        payload["manifest"] = manifest
        return payload

    def fake_hf_meta(env, max_mb, formats):
        hf_calls.append((dict(env), max_mb, list(formats)))
        return {"repo": env["HF_REPO_ID"], "revision": env["HF_REVISION"], "bytes": 4_000_000, "files": 2}

    monkeypatch.setattr(sub_mod, "fetch_campaign", fake_campaign)
    monkeypatch.setattr(sub_mod, "check_receipt", lambda *_a, **_k: pytest.fail("must not require receipt"))
    monkeypatch.setattr(sub_mod, "check_weights_metadata", fake_hf_meta)
    monkeypatch.setattr(sub_mod, "_http", lambda m, u, b=None: {"network": "test", "netuid": 706, "fee_currency": "testTAO"})
    monkeypatch.setattr(chainview, "registered", lambda net, netuid, hk: True)
    monkeypatch.setattr(bt, "Subtensor", lambda **_k: SimpleNamespace(block=100))
    monkeypatch.setattr(
        bt,
        "Wallet",
        lambda **_k: SimpleNamespace(hotkey=SimpleNamespace(ss58_address="5GZ9S5qgBrHCMr3kdvQ8hXdpZqz9D4eW7xvYxpRQHoVUuGKi")),
    )

    res = submit(
        zp,
        "testnet-cxr-002",
        api_url="http://localhost:8080",
        network="test",
        netuid=706,
        wallet_name="w",
        wallet_hotkey="h",
        dry_run=True,
        skip_modal_validate=True,
    )
    err = capsys.readouterr().err
    assert res["status"] == "dry_run"
    assert res["modal_validated"] is False
    assert len(hf_calls) == 1 and hf_calls[0][0]["HF_REPO_ID"] == "org/model"
    assert "NON-REFUNDABLE" in err and "/logs" in err

    # With skip_hf=True, HF metadata check is skipped while static checks still run.
    hf_calls.clear()
    res_no_hf = submit(
        zp,
        "testnet-cxr-002",
        api_url="http://localhost:8080",
        network="test",
        netuid=706,
        wallet_name="w",
        wallet_hotkey="h",
        dry_run=True,
        skip_modal_validate=True,
        skip_hf=True,
    )
    assert res_no_hf["status"] == "dry_run" and res_no_hf["modal_validated"] is False
    assert hf_calls == []


def test_submit_skip_modal_validate_blocks_invalid_zip_before_api_or_payment(tmp_path, monkeypatch):
    from radiant_sdk import reasons as R
    from radiant_sdk import submit as sub_mod

    zp = tmp_path / "bad.zip"
    _make_solution_zip(zp)  # missing required files (radiant_solution.json, .env, requirements.lock)

    def fake_campaign(cid, api_url=None, fresh=False):
        payload = _campaign_payload(cid, status="open", amount_tao="0.01")
        _, manifest = _make_valid_solution_zip(tmp_path / "ref")
        payload["manifest"] = manifest
        return payload

    monkeypatch.setattr(sub_mod, "fetch_campaign", fake_campaign)
    monkeypatch.setattr(sub_mod, "_http", lambda *_a, **_k: pytest.fail("must fail static checks before any API call"))

    with pytest.raises(R.SolutionRejected) as exc:
        submit(
            zp,
            "testnet-cxr-002",
            api_url="http://localhost:8080",
            network="test",
            netuid=706,
            wallet_name="w",
            wallet_hotkey="h",
            skip_modal_validate=True,
        )
    assert exc.value.code == R.MISSING_FILE


def test_submit_skip_modal_validate_prompts_with_non_refundable_warning(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace

    import bittensor as bt

    from radiant_sdk import chainview
    from radiant_sdk import submit as sub_mod

    zp, manifest = _make_valid_solution_zip(tmp_path)

    def fake_campaign(cid, api_url=None, fresh=False):
        payload = _campaign_payload(cid, status="open", amount_tao="0.02")
        payload["manifest"] = manifest
        return payload

    monkeypatch.setattr(sub_mod, "fetch_campaign", fake_campaign)
    monkeypatch.setattr(chainview, "registered", lambda net, netuid, hk: True)
    monkeypatch.setattr(
        sub_mod,
        "_http",
        lambda m, u, b=None: (
            {"network": "test", "netuid": 706, "fee_currency": "testTAO"}
            if u.endswith("/v1/info")
            else {
                "object_key": "radiant/private/campaigns/testnet-cxr-002/solutions/"
                              "5GZ9S5qgBrHCMr3kdvQ8hXdpZqz9D4eW7xvYxpRQHoVUuGKi/"
                              "00000000-0000-0000-0000-000000000001.zip",
                "already_uploaded": True,
                "upload_url": "https://s3.example.com/u",
                "required_headers": {},
            }
        ),
    )

    class _FakeHotkey:
        ss58_address = "5GZ9S5qgBrHCMr3kdvQ8hXdpZqz9D4eW7xvYxpRQHoVUuGKi"

        def sign(self, _msg):
            return b"\x00" * 64

    monkeypatch.setattr(bt, "Wallet", lambda **_k: SimpleNamespace(hotkey=_FakeHotkey()))
    monkeypatch.setattr(bt, "Subtensor", lambda **_k: SimpleNamespace(block=100))
    monkeypatch.setattr("builtins.input", lambda: "n")

    with pytest.raises(ValueError, match="cancelled before payment"):
        submit(
            zp,
            "testnet-cxr-002",
            api_url="http://localhost:8080",
            network="test",
            netuid=706,
            wallet_name="w",
            wallet_hotkey="h",
            skip_modal_validate=True,
            skip_hf=True,
        )
    err = capsys.readouterr().err
    assert "Modal validation skipped; fee is NON-REFUNDABLE if validator gates reject" in err


def test_cli_submit_manifest_with_skip_modal_validate_checks_static_offline(tmp_path, capsys):
    import json

    from radiant_sdk.validate import manifest_hash

    zp, manifest = _make_valid_solution_zip(tmp_path)
    camp_file = tmp_path / "campaign.json"
    camp_file.write_text(
        json.dumps(
            {
                "campaign_id": "testnet-cxr-002",
                "status": "open",
                "manifest": manifest,
                "manifest_hash": manifest_hash(manifest),
            }
        )
    )
    code = cli.main(
        [
            "submit",
            str(zp),
            "--campaign",
            "testnet-cxr-002",
            "--manifest",
            str(camp_file),
            "--skip-modal-validate",
            "--skip-hf",
        ]
    )
    assert code == 3
    err = capsys.readouterr().err
    assert "static checks OK" in err and "Nothing was sent" in err


def test_lock_passes_only_binary_all_to_uv(tmp_path, monkeypatch):
    import subprocess

    from radiant_sdk import lock as lock_mod

    req_in = tmp_path / "requirements.in"
    req_in.write_text("scipy>=1.14\n")
    req_out = tmp_path / "requirements.lock"
    seen_cmd: list[list[str]] = []

    def fake_run(cmd, capture_output=True, text=True):
        seen_cmd.append(list(cmd))
        out_idx = cmd.index("-o") + 1
        Path(cmd[out_idx]).write_text("scipy==1.14.0 --hash=sha256:" + "a" * 64 + "\n")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(lock_mod.shutil, "which", lambda _name: "/usr/bin/uv")
    monkeypatch.setattr(lock_mod.subprocess, "run", fake_run)

    pins = lock_mod.lock(req_in, req_out)
    assert pins == ["scipy==1.14.0"]
    assert len(seen_cmd) == 1
    cmd = seen_cmd[0]
    idx = cmd.index("--only-binary")
    assert cmd[idx + 1] == ":all:"
