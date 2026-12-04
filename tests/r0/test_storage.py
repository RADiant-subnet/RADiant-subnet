"""Runs the storage probe against moto's S3 server and controlled stubs.

moto enforces If-None-Match but not the signed checksum (nor does it report
ChecksumSHA256 on HEAD), which makes it a useful lax store.
"""

import argparse
import types

import boto3
import pytest

from scripts.r0 import storage
from scripts.r0.report import GateStatus
from scripts.r0.storage import S3Target, checksum_b64, client_for, probe_provider, run

moto_server = pytest.importorskip("moto.server")


@pytest.fixture(scope="module")
def endpoint():
    s = moto_server.ThreadedMotoServer(ip_address="127.0.0.1", port=0, verbose=False)
    s.start()
    host, port = s.get_host_and_port()
    ep = f"http://{host}:{port}"
    boto3.client("s3", endpoint_url=ep, region_name="us-east-1",
                 aws_access_key_id="a", aws_secret_access_key="b").create_bucket(Bucket="r0-bucket")
    yield ep
    s.stop()


def test_probe_against_lax_store(endpoint):
    t = S3Target("moto", endpoint, "us-east-1", "r0-bucket", "a", "b")
    res = {r.gate: r for r in probe_provider(t)}
    # moto does not return ChecksumSHA256 on HEAD
    assert res["storage_moto_presigned_put"].status is GateStatus.FAILED
    assert "not reported" in res["storage_moto_presigned_put"].summary
    assert res["storage_moto_if_none_match"].status is GateStatus.PASSED
    assert res["storage_moto_checksum"].status is GateStatus.FAILED
    # cleanup removed every probe object
    c = boto3.client("s3", endpoint_url=endpoint, region_name="us-east-1",
                     aws_access_key_id="a", aws_secret_access_key="b")
    assert c.list_objects_v2(Bucket="r0-bucket", Prefix="r0-probe/").get("KeyCount", 0) == 0


def test_missing_credentials_block_each_gate(monkeypatch):
    for k in ("ENDPOINT", "BUCKET", "ACCESS_KEY", "SECRET_KEY"):
        monkeypatch.delenv(f"R0_HIPPIUS_S3_{k}", raising=False)

    class A:
        providers = "hippius"
        expires = 60
        keep = False

    res = run(A())
    assert len(res) == 5 and all(r.status is GateStatus.BLOCKED for r in res)


def test_checksum_is_base64_sha256():
    assert checksum_b64(b"") == "47DEQpj8HBSa+/TImW+5JCeuQeRkm5NMpJWZG3hSuFU="


def test_empty_providers_selection_is_rejected():
    p = argparse.ArgumentParser()
    storage.add_arguments(p)
    with pytest.raises(SystemExit):
        p.parse_args(["--providers", ","])

    class A:
        providers = " , "
        expires = 60
        keep = False

    with pytest.raises(ValueError, match="--providers"):
        run(A())


def test_remote_endpoint_requires_https_while_local_http_allowed():
    remote_http = S3Target("hippius", "http://s3.hippius.com", "decentralized", "b", "a", "s")
    with pytest.raises(ValueError, match="https://"):
        client_for(remote_http)

    # Local loopback HTTP is permitted for tests
    storage._validate_endpoint("http://127.0.0.1:9000")
    storage._validate_endpoint("http://localhost:9000")
    storage._validate_endpoint("https://s3.hippius.com")


def _make_stub_client(*, head_checksum="MATCH", head_fails=False, delete_fails=False):
    class StubClient:
        def __init__(self):
            self.presign_calls = []
            self.deleted = []

        def generate_presigned_url(self, op, Params, ExpiresIn):
            idx = len(self.presign_calls)
            self.presign_calls.append((Params["Key"], Params.get("ContentLength")))
            return f"https://s3.example/{Params['Bucket']}/{Params['Key']}?n={idx}"

        def head_object(self, Bucket, Key, ChecksumMode=None):
            if head_fails:
                raise RuntimeError("NoSuchKey")
            out = {"ContentLength": 64 * 1024}
            if head_checksum == "MATCH":
                out["ChecksumSHA256"] = self._last_checksum
            elif head_checksum is not None:
                out["ChecksumSHA256"] = head_checksum
            return out

        def delete_object(self, Bucket, Key):
            self.deleted.append((Bucket, Key))
            if delete_fails:
                raise RuntimeError("AccessDenied")

    return StubClient()


def test_strict_store_passes_all_gates_and_represigns_overwrite(monkeypatch):
    import requests

    stub = _make_stub_client(head_checksum="MATCH")
    monkeypatch.setattr(storage, "client_for", lambda t: stub)
    monkeypatch.setattr(requests, "get", lambda *a, **kw: types.SimpleNamespace(status_code=403))

    seen_urls = []

    def fake_put(url, headers, body):
        seen_urls.append(url)
        if "/ok.zip" in url and len(seen_urls) == 1:
            stub._last_checksum = headers["x-amz-checksum-sha256"]
            return 200, ""
        if "/content-length-ok.zip" in url:
            return 200, ""
        if "/oversize.zip" in url:
            return 403, "<Error><Code>SignatureDoesNotMatch</Code></Error>"
        if "/ok.zip" in url:  # overwrite replay
            assert headers.get("If-None-Match") == "*"
            return 412, "<Error><Code>PreconditionFailed</Code></Error>"
        if "/bad-digest.zip" in url:
            return 400, "<Error><Code>BadDigest</Code></Error>"
        if "/no-header.zip" in url:
            return 403, "<Error><Code>SignatureDoesNotMatch</Code></Error>"
        raise AssertionError(f"unexpected {url}")

    t = S3Target("strict", "https://s3.example", "us-east-1", "b", "a", "s")
    res = {r.gate: r for r in probe_provider(t, put=fake_put)}
    assert all(r.status is GateStatus.PASSED for r in res.values())
    # Overwrite replay must use a newly presigned URL, not the initial PUT's URL
    ok_urls = [u for u in seen_urls if "/ok.zip" in u]
    assert len(ok_urls) == 2 and ok_urls[0] != ok_urls[1]


def test_mismatched_head_checksum_and_failed_put_and_503_fail(monkeypatch):
    import requests

    # 1. Mismatched HEAD checksum fails presigned_put with "mismatched" (not "not reported"),
    #    while privacy still passes because authenticated HEAD confirmed the object exists!
    stub = _make_stub_client(head_checksum="WRONG_CHECKSUM")
    monkeypatch.setattr(storage, "client_for", lambda t: stub)
    monkeypatch.setattr(requests, "get", lambda *a, **kw: types.SimpleNamespace(status_code=403))

    def fake_put_503_missing(url, headers, body):
        if "/ok.zip" in url and url.endswith("?n=0"):
            return 200, ""
        if "/content-length-ok.zip" in url:
            return 200, ""
        if "/oversize.zip" in url:
            return 403, "<Error><Code>AccessDenied</Code></Error>"
        if "/ok.zip" in url:
            return 412, ""
        if "/bad-digest.zip" in url:
            return 400, "<Error><Code>BadDigest</Code></Error>"
        if "/no-header.zip" in url:
            return 503, "Service Unavailable"
        return 500, ""

    t = S3Target("s", "https://s3.example", "us-east-1", "b", "a", "s")
    res = {r.gate: r for r in probe_provider(t, put=fake_put_503_missing)}
    assert res["storage_s_presigned_put"].status is GateStatus.FAILED
    assert "mismatched" in res["storage_s_presigned_put"].summary
    assert res["storage_s_private"].status is GateStatus.PASSED
    # 403 AccessDenied must NOT pass content_length
    assert res["storage_s_content_length"].status is GateStatus.FAILED
    # 503 on missing checksum header must NOT pass checksum
    assert res["storage_s_checksum"].status is GateStatus.FAILED


def test_all_403_provider_fails_private_content_length_and_checksum(monkeypatch):
    import requests

    stub = _make_stub_client(head_fails=True)
    monkeypatch.setattr(storage, "client_for", lambda t: stub)
    monkeypatch.setattr(requests, "get", lambda *a, **kw: types.SimpleNamespace(status_code=403))

    t = S3Target("broken", "https://s3.example", "us-east-1", "b", "a", "s")
    res = {r.gate: r for r in probe_provider(t, put=lambda u, h, b: (403, "<Error><Code>AccessDenied</Code></Error>"))}
    assert res["storage_broken_presigned_put"].status is GateStatus.FAILED
    assert res["storage_broken_private"].status is GateStatus.FAILED
    assert res["storage_broken_content_length"].status is GateStatus.FAILED
    assert res["storage_broken_if_none_match"].status is GateStatus.FAILED
    assert res["storage_broken_checksum"].status is GateStatus.FAILED


def test_delete_cleanup_failures_report_bucket_and_key_and_respect_keep(monkeypatch, capsys):
    import requests

    stub = _make_stub_client(head_checksum="MATCH", delete_fails=True)
    monkeypatch.setattr(storage, "client_for", lambda t: stub)
    monkeypatch.setattr(requests, "get", lambda *a, **kw: types.SimpleNamespace(status_code=403))

    def fake_put(url, headers, body):
        if "/ok.zip" in url and url.endswith("?n=0"):
            stub._last_checksum = headers["x-amz-checksum-sha256"]
            return 200, ""
        return 200, ""

    t = S3Target("s", "https://s3.example", "us-east-1", "my-bucket", "a", "s")
    res = probe_provider(t, keep=False, put=fake_put)
    assert len(stub.deleted) == 5
    err = capsys.readouterr().err
    assert "my-bucket" in err
    assert "ok.zip" in err
    failures = res[-1].details["cleanup_failures"]
    assert len(failures) == 5
    assert all(f["bucket"] == "my-bucket" for f in failures)

    # With keep=True, no deletions or cleanup failures reported
    stub2 = _make_stub_client(head_checksum="MATCH", delete_fails=True)
    monkeypatch.setattr(storage, "client_for", lambda t: stub2)
    res_keep = probe_provider(t, keep=True, put=fake_put)
    assert stub2.deleted == []
    assert "cleanup_failures" not in res_keep[-1].details
