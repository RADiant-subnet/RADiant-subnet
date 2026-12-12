"""Unit and Postgres integration tests for scripts/backup_db.py."""

from __future__ import annotations

import io
import json
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import config
from db import migrate as db_migrate
from scripts import backup_db
from storage import s3 as s3_mod


class _FakeS3Client:
    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], dict] = {}

    def put_object(self, *, Bucket: str, Key: str, Body: bytes, ContentType: str = "", ChecksumSHA256: str = ""):
        self.objects[(Bucket, Key)] = {
            "Body": bytes(Body),
            "ContentType": ContentType,
            "ChecksumSHA256": ChecksumSHA256,
            "LastModified": datetime.now(timezone.utc),
        }

    def get_object(self, *, Bucket: str, Key: str):
        if (Bucket, Key) not in self.objects:
            raise KeyError(Key)
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)]["Body"])}

    def delete_object(self, *, Bucket: str, Key: str):
        self.objects.pop((Bucket, Key), None)

    def get_paginator(self, op_name: str):
        assert op_name == "list_objects_v2"
        parent = self

        class _Pag:
            def paginate(self, *, Bucket: str, Prefix: str = ""):
                items = [
                    {"Key": k, "LastModified": v["LastModified"]}
                    for (b, k), v in sorted(parent.objects.items())
                    if b == Bucket and k.startswith(Prefix)
                ]
                yield {"Contents": items}

        return _Pag()


def _test_settings() -> config.Settings:
    return config.Settings.from_env({
        "RADIANT_NETWORK": "test",
        "RADIANT_NETUID": "292",
        "RADIANT_S3_BUCKET": "radiant-test-bucket",
        "RADIANT_S3_PREFIX": "radiant",
    })


def test_pg_env_rejects_pooled_url_and_extracts_libpq_vars(monkeypatch):
    from db import connection

    with pytest.raises(ValueError, match="unpooled"):
        backup_db._pg_env_from_url("postgresql://u:secret@ep-x-pooler.us-east-2.aws.neon.tech/neondb?sslmode=verify-full")

    # Plaintext / unset remote URLs are rejected even if PGSSLMODE=verify-full is in os.environ.
    monkeypatch.setenv("PGSSLMODE", "verify-full")
    with pytest.raises(ValueError, match="sslmode=verify-full"):
        backup_db._pg_env_from_url("postgresql://u:secret@ep-x.us-east-2.aws.neon.tech/neondb")
    with pytest.raises(ValueError, match="sslmode=verify-full"):
        backup_db._pg_env_from_url("postgresql://u:secret@ep-x.us-east-2.aws.neon.tech/neondb?sslmode=disable")

    # Legacy sslmode=require is transparently upgraded to verify-full + concrete CA bundle file.
    legacy_env, _ = backup_db._pg_env_from_url(
        "postgresql://radiant_readonly:s3cr3t@ep-x.us-east-2.aws.neon.tech:5432/neondb?sslmode=require&channel_binding=require"
    )
    assert legacy_env["PGSSLMODE"] == "verify-full"
    assert legacy_env["PGSSLROOTCERT"] == connection.default_sslrootcert()

    # verify-full + sslrootcert=system resolves to concrete CA bundle file (libpq 12-18 compatible).
    env, dbname = backup_db._pg_env_from_url(
        "postgresql://radiant_readonly:s3cr3t@ep-x.us-east-2.aws.neon.tech:5432/neondb"
        "?sslmode=verify-full&sslrootcert=system&channel_binding=require"
    )
    assert dbname == "neondb"
    assert env["PGHOST"] == "ep-x.us-east-2.aws.neon.tech"
    assert env["PGUSER"] == "radiant_readonly"
    assert env["PGPASSWORD"] == "s3cr3t"
    assert env["PGSSLMODE"] == "verify-full"
    assert env["PGSSLROOTCERT"] == connection.default_sslrootcert()
    assert env["PGCHANNELBINDING"] == "require"

    # Explicit custom sslrootcert path is preserved untouched.
    custom_env, _ = backup_db._pg_env_from_url(
        "postgresql://radiant_readonly:s3cr3t@ep-x.us-east-2.aws.neon.tech:5432/neondb"
        "?sslmode=verify-full&sslrootcert=/etc/ssl/custom%20ca.pem"
    )
    assert custom_env["PGSSLROOTCERT"] == "/etc/ssl/custom ca.pem"


def test_perform_backup_uploads_checksummed_dump_and_prunes_old_objects(tmp_path: Path):
    s = _test_settings()
    fake_s3 = _FakeS3Client()
    prefix = backup_db.backup_prefix_for(s)

    # Seed one stale backup (45 days old) and one recent backup (5 days old).
    stale_key = f"{prefix}/2026-10-01/radiant-test-20261001T033000Z.dump"
    stale_meta = f"{stale_key}.meta.json"
    recent_key = f"{prefix}/2026-12-05/radiant-test-20261205T033000Z.dump"
    fake_s3.put_object(Bucket=s.s3_bucket, Key=stale_key, Body=b"old")
    fake_s3.put_object(Bucket=s.s3_bucket, Key=stale_meta, Body=b"{}")
    fake_s3.put_object(Bucket=s.s3_bucket, Key=recent_key, Body=b"recent")
    fake_s3.objects[(s.s3_bucket, stale_key)]["LastModified"] = datetime.now(timezone.utc) - timedelta(days=45)
    fake_s3.objects[(s.s3_bucket, stale_meta)]["LastModified"] = datetime.now(timezone.utc) - timedelta(days=45)
    fake_s3.objects[(s.s3_bucket, recent_key)]["LastModified"] = datetime.now(timezone.utc) - timedelta(days=5)

    def fake_dump(_url: str, out_path: Path) -> str:
        out_path.write_bytes(b"PGDMP-synthetic-archive-payload")
        return "pg_dump (PostgreSQL) 17.2"

    res = backup_db.perform_backup(
        database_url="postgresql://radiant_readonly:pw@ep-x.aws.neon.tech/neondb?sslmode=verify-full",
        s=s,
        retain_days=30,
        local_dir=tmp_path / "local-backups",
        s3_client=fake_s3,
        dump_fn=fake_dump,
    )
    assert res.ok is True
    assert res.s3_key is not None and res.meta_key is not None
    assert res.pruned_keys == sorted([stale_key, stale_meta])
    assert (s.s3_bucket, recent_key) in fake_s3.objects
    assert (s.s3_bucket, stale_key) not in fake_s3.objects

    stored = fake_s3.objects[(s.s3_bucket, res.s3_key)]
    assert stored["ChecksumSHA256"] == s3_mod.checksum_b64(res.sha256)
    meta = json.loads(fake_s3.objects[(s.s3_bucket, res.meta_key)]["Body"].decode("utf-8"))
    assert meta["sha256"] == res.sha256
    assert Path(res.local_path).is_file()


def test_restore_drill_detects_sha256_mismatch(tmp_path: Path):
    s = _test_settings()
    dump = tmp_path / "bad.dump"
    dump.write_bytes(b"corrupted-bytes")
    Path(f"{dump}.meta.json").write_text(json.dumps({"sha256": "sha256:" + "0" * 64}), encoding="utf-8")

    res = backup_db.perform_restore_drill(
        admin_database_url="postgresql://neondb_owner:pw@127.0.0.1:5432/neondb",
        s=s,
        local_file=dump,
    )
    assert res.ok is False
    assert res.sha256_verified is False
    assert "SHA-256 mismatch" in (res.error or "")
    md = backup_db.render_restore_drill_markdown(res)
    assert "**FAILED**" in md


def test_find_latest_backup_key_skips_incomplete_and_unverified_local_fails(monkeypatch, tmp_path: Path):
    s = _test_settings()
    fake_s3 = _FakeS3Client()
    prefix = backup_db.backup_prefix_for(s)

    complete_key = f"{prefix}/2026-12-09/radiant-test-20261209T033000Z.dump"
    incomplete_key = f"{prefix}/2026-12-10/radiant-test-20261210T033000Z.dump"
    empty_meta_key = f"{prefix}/2026-12-10/radiant-test-20261210T043000Z.dump"
    fake_s3.put_object(Bucket=s.s3_bucket, Key=complete_key, Body=b"ok")
    fake_s3.put_object(
        Bucket=s.s3_bucket,
        Key=f"{complete_key}.meta.json",
        Body=json.dumps({"sha256": "sha256:" + "a" * 64}).encode("utf-8"),
    )
    fake_s3.put_object(Bucket=s.s3_bucket, Key=incomplete_key, Body=b"orphan")
    fake_s3.put_object(Bucket=s.s3_bucket, Key=empty_meta_key, Body=b"empty-sha")
    fake_s3.put_object(Bucket=s.s3_bucket, Key=f"{empty_meta_key}.meta.json", Body=b'{"sha256": ""}')

    assert backup_db.find_latest_backup_key(fake_s3, bucket=s.s3_bucket, prefix=prefix) == complete_key

    # Explicit S3 sidecar with empty sha256 fails cleanly as unverified.
    res_empty = backup_db.perform_restore_drill(
        admin_database_url="postgresql://neondb_owner:pw@127.0.0.1:5432/neondb",
        s=s,
        s3_key=empty_meta_key,
        s3_client=fake_s3,
    )
    assert res_empty.ok is False
    assert res_empty.sha256_verified is False
    assert "missing a non-empty sha256" in (res_empty.error or "")

    # Local dump without .meta.json sidecar runs restore path but never reports sha256_verified=True or PASSED.
    expected_migs = [{"version": v} for v, _, _ in db_migrate.migration_files()]

    class _FakeCursor:
        def __init__(self, rows=None, one=None):
            self._rows = rows or []
            self._one = one

        def fetchall(self):
            return self._rows

        def fetchone(self):
            return self._one

    class _FakeConn:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, query, *_args):
            q = str(query)
            if "schema_migrations" in q and "SELECT version" in q:
                return _FakeCursor(rows=expected_migs)
            if "to_regclass('round_evidence_items')" in q:
                return _FakeCursor(one={"v": "round_evidence_items"})
            if "SELECT count(*)" in q:
                return _FakeCursor(one={"n": 0})
            return _FakeCursor()

    monkeypatch.setattr(backup_db.connection, "connect", lambda *a, **k: _FakeConn())
    unverified_dump = tmp_path / "no-sidecar.dump"
    unverified_dump.write_bytes(b"raw")
    res_local = backup_db.perform_restore_drill(
        admin_database_url="postgresql://neondb_owner:pw@127.0.0.1:5432/neondb",
        s=s,
        local_file=unverified_dump,
        restore_fn=lambda *_a, **_k: None,
    )
    assert res_local.ok is False
    assert res_local.sha256_verified is False
    assert res_local.temp_db_dropped is True
    assert res_local.error == "checksum unverified: no .meta.json sidecar with expected sha256"


def test_backup_and_restore_drill_e2e_postgres(db_url: str, tmp_path: Path):
    if not (shutil.which("pg_dump") and shutil.which("pg_restore")):
        pytest.skip("pg_dump / pg_restore not installed on this host")

    db_migrate.migrate(db_url)
    s = _test_settings()
    fake_s3 = _FakeS3Client()

    b_res = backup_db.perform_backup(database_url=db_url, s=s, s3_client=fake_s3)
    assert b_res.ok is True
    assert b_res.size_bytes > 0
    assert b_res.s3_key is not None

    d_res = backup_db.perform_restore_drill(admin_database_url=db_url, s=s, s3_key=b_res.s3_key, s3_client=fake_s3)
    assert d_res.ok is True, d_res
    assert d_res.sha256_verified is True
    assert d_res.temp_db_dropped is True
    assert d_res.evidence_view_present is True
    assert d_res.migrations_count >= 3
    assert set(d_res.table_counts.keys()) == set(backup_db.CRITICAL_TABLES)
