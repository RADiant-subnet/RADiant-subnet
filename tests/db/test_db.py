import json
import shutil

import psycopg
import pytest
from psycopg.types.json import Jsonb

from campaign import seed, store
from campaign.manifest import load_manifest_file
from db import migrate as mig
from db.connection import connect
from tests.campaign.test_manifest import FIXTURE, FIXTURE_HASH


@pytest.fixture
def migrated(db_url):
    assert mig.main([]) == 0
    return db_url


def seed_out(capsys, *args):
    code = seed.main(["--manifest", str(FIXTURE), *args])
    return code, capsys.readouterr().out.strip()


def test_migrations_apply_once_and_detect_edits(db_url, tmp_path):
    assert mig.migrate(db_url) == [
        "0001_initial",
        "0002_draw_policy",
        "0003_round_evidence_view",
        "0004_round_entry_hardware",
        "0005_nullable_round_entry_gpu",
        "0006_campaign_submissions_closed",
        "0007_score_drift_status",
    ]
    assert mig.migrate(db_url) == []
    edited = tmp_path / "m"
    shutil.copytree(mig.MIGRATIONS_DIR, edited)
    (edited / "0001_initial.sql").write_text((edited / "0001_initial.sql").read_text() + "\n-- edit\n")
    with pytest.raises(mig.MigrationError, match="changed"):
        mig.migrate(db_url, edited)


def test_readonly_role_can_read_but_not_write(migrated, capsys):
    assert seed_out(capsys)[0] == 0
    import os

    role = os.environ["RADIANT_DB_READONLY_ROLE"]
    ro_url = psycopg.conninfo.make_conninfo(migrated, user=role, password="ro-test")
    with psycopg.connect(ro_url) as c:
        assert c.execute("SELECT count(*) FROM campaigns").fetchone()[0] == 1
        with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
            c.execute("UPDATE campaigns SET title = 'x'")
    with psycopg.connect(ro_url, autocommit=True) as c:
        c.execute("SET default_transaction_read_only = off")  # even with read-only lifted, no grant
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            c.execute("UPDATE campaigns SET title = 'x'")
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            c.execute("CREATE TABLE evil (x int)")


def test_service_roles_enforce_least_privilege(db_url, monkeypatch):
    import uuid

    suf = uuid.uuid4().hex[:8]
    roles = {
        "api": (f"api_{suf}", "pw-api"),
        "watcher": (f"watcher_{suf}", "pw-watcher"),
        "worker": (f"worker_{suf}", "pw-worker"),
    }
    for svc, (role, pw) in roles.items():
        monkeypatch.setenv(f"RADIANT_DB_{svc.upper()}_ROLE", role)
        monkeypatch.setenv(f"RADIANT_DB_{svc.upper()}_PASSWORD", pw)
    assert mig.main([]) == 0
    assert seed.main(["--manifest", str(FIXTURE), "--status", "open"]) == 0
    try:
        api_url = psycopg.conninfo.make_conninfo(db_url, user=roles["api"][0], password="pw-api")
        watcher_url = psycopg.conninfo.make_conninfo(db_url, user=roles["watcher"][0], password="pw-watcher")
        worker_url = psycopg.conninfo.make_conninfo(db_url, user=roles["worker"][0], password="pw-worker")

        # API: can SELECT campaigns and round_evidence_items and INSERT upload_authorizations,
        # cannot SELECT raw round_data_* tables, UPDATE campaigns, or INSERT submissions.
        with psycopg.connect(api_url, autocommit=True) as c:
            assert c.execute("SELECT count(*) FROM campaigns").fetchone()[0] == 1
            assert c.execute("SELECT count(*) FROM round_evidence_items").fetchone()[0] == 0
            c.execute("INSERT INTO upload_authorizations (hotkey, campaign_id, sha256, object_key, size_bytes) "
                      "VALUES ('5H', 'testnet-cxr-001', 'sha256:x', 'k', 1)")
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                c.execute("SELECT count(*) FROM round_data_items")
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                c.execute("SELECT count(*) FROM round_data_draws")
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                c.execute("UPDATE campaigns SET title = 'hacked'")
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                c.execute("DELETE FROM upload_authorizations")

        # Watcher: can mirror registered_hotkeys and INSERT submissions, cannot UPDATE campaigns or submissions.
        with psycopg.connect(watcher_url, autocommit=True) as c:
            c.execute("INSERT INTO registered_hotkeys (hotkey, uid, coldkey, synced_block) VALUES ('5H', 1, '5C', 10)")
            sid = c.execute(
                "INSERT INTO submissions (campaign_id, hotkey, sha256, code_sha256, object_key, size_bytes, commit_block) "
                "VALUES ('testnet-cxr-001', '5H', %s, %s, 'k', 10, 11) RETURNING id",
                ("sha256:" + "a" * 64, "sha256:" + "b" * 64),
            ).fetchone()[0]
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                c.execute("UPDATE submissions SET state = 'queued' WHERE id = %s", (sid,))
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                c.execute("UPDATE campaigns SET status = 'closed'")

        # Worker: can UPDATE submissions, write logs, and reap upload_authorizations, cannot modify campaigns or DELETE submissions.
        with psycopg.connect(worker_url, autocommit=True) as c:
            c.execute("UPDATE submissions SET state = 'gating' WHERE id = %s", (sid,))
            c.execute("INSERT INTO submission_logs (submission_id, kind, body) VALUES (%s, 'build', 'ok')", (sid,))
            c.execute("DELETE FROM upload_authorizations")
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                c.execute("DELETE FROM submissions WHERE id = %s", (sid,))
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                c.execute("UPDATE campaigns SET title = 'x'")
    finally:
        pg_admin = psycopg.conninfo.make_conninfo(db_url, dbname="postgres")
        dbname = psycopg.conninfo.conninfo_to_dict(db_url)["dbname"]
        with psycopg.connect(db_url, autocommit=True) as c:
            for _, (role, _) in roles.items():
                c.execute(f'REVOKE ALL ON ALL TABLES IN SCHEMA public FROM "{role}"')
                c.execute(f'REVOKE ALL ON ALL SEQUENCES IN SCHEMA public FROM "{role}"')
                c.execute(f'REVOKE ALL ON SCHEMA public FROM "{role}"')
                c.execute(f'REVOKE ALL ON DATABASE "{dbname}" FROM "{role}"')
        with psycopg.connect(pg_admin, autocommit=True) as c:
            for _, (role, _) in roles.items():
                c.execute(f'DROP ROLE IF EXISTS "{role}"')


def test_seed_is_idempotent_and_hash_stable(migrated, capsys):
    assert seed_out(capsys) == (0, f"seeded testnet-cxr-001 {FIXTURE_HASH}")
    assert seed_out(capsys) == (0, f"unchanged testnet-cxr-001 {FIXTURE_HASH}")
    with connect() as conn:
        rows = store.list_campaigns(conn)
    assert len(rows) == 1 and store.stored_hash_matches(rows[0])
    assert rows[0]["submission_fee_history"] == [
        {"amount_tao": "0.01", "recipient": "5GYfPfFRQPaLytjCyT78X769ZU9xm5tL43dN11sknTiZx34a",
         "effective_from_block": 0}]


def test_fee_override_does_not_move_the_hash(migrated, capsys):
    code, out = seed_out(capsys, "--fee-recipient", "5OwnerColdkey", "--fee-tao", "0.5")
    assert (code, out) == (0, f"seeded testnet-cxr-001 {FIXTURE_HASH}")
    with connect() as conn:
        fee = store.get_campaign(conn, "testnet-cxr-001")["submission_fee_history"][0]
    assert fee["recipient"] == "5OwnerColdkey" and fee["amount_tao"] == "0.5"


def test_changed_manifest_needs_replace_draft_and_is_frozen_once_open(migrated, capsys, tmp_path):
    assert seed_out(capsys)[0] == 0
    changed = json.loads(FIXTURE.read_text())
    changed["limits"]["model_load_timeout_s"] = 90
    path = tmp_path / "changed.json"
    path.write_text(json.dumps(changed))
    assert seed.main(["--manifest", str(path)]) == 3
    assert seed.main(["--manifest", str(path), "--replace-draft"]) == 0
    capsys.readouterr()
    with connect() as conn:
        store.set_status(conn, "testnet-cxr-001", "open")
    assert seed.main(["--manifest", str(FIXTURE), "--replace-draft"]) == 3
    with connect() as conn, pytest.raises(psycopg.errors.RaiseException, match="frozen"):
        conn.execute("UPDATE campaigns SET manifest = manifest || '{\"labels\":[\"x\"]}' WHERE id = 'testnet-cxr-001'")


def test_status_transitions(migrated, capsys):
    assert seed_out(capsys)[0] == 0
    # draft cannot jump straight to submissions_closed
    with connect() as conn, pytest.raises(psycopg.errors.RaiseException, match="cannot move"):
        store.set_status(conn, "testnet-cxr-001", "submissions_closed")
    with connect() as conn:
        store.set_status(conn, "testnet-cxr-001", "open")
        # Direct SQL editor update into submissions_closed works and keeps manifest frozen.
        conn.execute("UPDATE campaigns SET status = 'submissions_closed' WHERE id = 'testnet-cxr-001'")
        assert store.get_campaign(conn, "testnet-cxr-001")["status"] == "submissions_closed"
        store.set_status(conn, "testnet-cxr-001", "open")
        store.set_status(conn, "testnet-cxr-001", "submissions_closed")
    # submissions_closed cannot jump to draft or archived without closing first
    with connect() as conn, pytest.raises(psycopg.errors.RaiseException, match="cannot move"):
        store.set_status(conn, "testnet-cxr-001", "draft")
    with connect() as conn, pytest.raises(psycopg.errors.RaiseException, match="cannot move"):
        store.set_status(conn, "testnet-cxr-001", "archived")
    with connect() as conn, pytest.raises(psycopg.errors.RaiseException, match="frozen"):
        conn.execute("UPDATE campaigns SET manifest = manifest || '{\"labels\":[\"x\"]}' WHERE id = 'testnet-cxr-001'")
    with connect() as conn:
        store.set_status(conn, "testnet-cxr-001", "closed")
    # closed cannot move directly into submissions_closed without explicitly reopening first
    with connect() as conn, pytest.raises(psycopg.errors.RaiseException, match="cannot move"):
        store.set_status(conn, "testnet-cxr-001", "submissions_closed")
    with connect() as conn:
        store.set_status(conn, "testnet-cxr-001", "open")
    with connect() as conn, pytest.raises(psycopg.errors.RaiseException, match="cannot move"):
        store.set_status(conn, "testnet-cxr-001", "draft")


def test_fee_history_is_append_only_in_sql(migrated, capsys):
    assert seed_out(capsys)[0] == 0
    with connect() as conn:
        store.append_fee(conn, "testnet-cxr-001", {"amount_tao": "0.02", "recipient": "5A"}, 500)
    with connect() as conn, pytest.raises(psycopg.errors.RaiseException, match="append-only"):
        conn.execute("UPDATE campaigns SET submission_fee_history = jsonb_build_array(submission_fee_history->0) "
                     "WHERE id = 'testnet-cxr-001'")
    with connect() as conn, pytest.raises(psycopg.errors.CheckViolation):
        conn.execute("UPDATE campaigns SET submission_fee_history = submission_fee_history || "
                     "'[{\"amount_tao\":\"1\",\"recipient\":\"5A\",\"effective_from_block\":10}]'::jsonb "
                     "WHERE id = 'testnet-cxr-001'")


def test_open_start_weights_cannot_exceed_one(migrated):
    base = json.loads(FIXTURE.read_text())
    base["submission_fee"]["recipient"] = "5GYfPfFRQPaLytjCyT78X769ZU9xm5tL43dN11sknTiZx34a"
    with connect() as conn:
        for i, w in enumerate((0.6, 0.5)):
            raw = {**base, "campaign_id": f"c{i}x", "emission_rule": {**base["emission_rule"], "start_weight": w}}
            from campaign.manifest import build_manifest

            store.insert_campaign(conn, build_manifest(raw), status="draft")
        store.set_status(conn, "c0x", "open")
    with connect() as conn, pytest.raises(psycopg.errors.RaiseException, match="over 1.0"):
        store.set_status(conn, "c1x", "open")
    # Moving c0x to submissions_closed still counts toward the 1.0 active emission cap.
    with connect() as conn:
        store.set_status(conn, "c0x", "submissions_closed")
    with connect() as conn, pytest.raises(psycopg.errors.RaiseException, match="over 1.0"):
        store.set_status(conn, "c1x", "open")
    # Closing c0x frees its emission allocation so c1x can open.
    with connect() as conn:
        store.set_status(conn, "c0x", "closed")
        store.set_status(conn, "c1x", "open")


def test_db_rejects_bad_rows_written_by_hand(migrated):
    m = load_manifest_file(FIXTURE)
    with connect() as conn, pytest.raises(psycopg.errors.CheckViolation):
        conn.execute("INSERT INTO campaigns (id, title, manifest_version, manifest, manifest_hash, "
                     "submission_fee_history, visibility) VALUES (%s,%s,1,%s,%s,%s,%s)",
                     ("other-id", "t", Jsonb(m.pinned), m.manifest_hash,
                      Jsonb([{"amount_tao": "0.01", "recipient": "5A", "effective_from_block": 0}]),
                      Jsonb(m.visibility)))


def test_conninfo_helpers_preserve_query_params_and_override_role_credentials():
    base = "postgresql://admin:custompw@db.example.local:5433/postgres?sslmode=require&password=secret"
    db_conn = psycopg.conninfo.make_conninfo(base, dbname="t_abc123")
    parsed = psycopg.conninfo.conninfo_to_dict(db_conn)
    assert parsed["dbname"] == "t_abc123"
    assert parsed["password"] == "secret"
    assert parsed["sslmode"] == "require"

    ro_conn = psycopg.conninfo.make_conninfo(db_conn, user="ro_t_abc123", password="ro-test")
    ro_parsed = psycopg.conninfo.conninfo_to_dict(ro_conn)
    assert ro_parsed["user"] == "ro_t_abc123"
    assert ro_parsed["password"] == "ro-test"
    assert ro_parsed["dbname"] == "t_abc123"
    assert ro_parsed["sslmode"] == "require"
