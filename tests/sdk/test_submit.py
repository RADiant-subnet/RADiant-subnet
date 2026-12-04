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
        submit(zp, "testnet-cxr-01", api_url="http://localhost:8080", network="test", netuid=292,
               wallet_name="w", wallet_hotkey="h", payment_block=100, payment_tx=None)
    with pytest.raises(ValueError, match="together"):
        submit(zp, "testnet-cxr-01", api_url="http://localhost:8080", network="test", netuid=292,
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
        "manifest_hash": "sha256:" + "0" * 64,
        "submission_fee_history": [
            {"amount_tao": "0", "recipient": "5GYfPfFRQPaLytjCyT78X769ZU9xm5tL43dN11sknTiZx34a", "effective_from_block": 0}
        ],
        "manifest": {"limits": {"max_solution_zip_mb": 10, "max_solution_unzipped_mb": 50}},
    })
    monkeypatch.setattr(sub_mod, "check_receipt", lambda p, cid, mh: {"validated_at": "2026-01-01", "sha256": orig_sha})

    def mutating_http(method, url, body=None):
        # Simulate another `prepare` replacing solution.zip after check_receipt ran.
        zp.write_bytes(b"replaced-bytes")
        return {"network": "test", "netuid": 292}

    monkeypatch.setattr(sub_mod, "_http", mutating_http)
    import bittensor as bt

    monkeypatch.setattr(bt, "Subtensor", lambda network=None: SimpleNamespace(block=10))
    with pytest.raises(ValueError, match="zip changed"):
        submit(zp, "testnet-cxr-01", api_url="http://localhost:8080", network="test", netuid=292,
               wallet_name="w", wallet_hotkey="h", dry_run=True)
