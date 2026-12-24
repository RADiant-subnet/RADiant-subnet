# RADiant Validator Operations (Production: Neon DB + systemd)

## Production vs Local Development

| Environment | Database | Object Storage | Process Manager |
| :--- | :--- | :--- | :--- |
| **Production / Testnet VM** | **Neon Postgres** (managed) | **Hippius S3** | Native **`systemd`** + **Caddy** (`ops/systemd/`) |
| **Local dev & CI** | Local Postgres 17 (`docker-compose.yml`) | Local MinIO (`docker-compose.yml`) | `docker compose` |

The `ops/systemd/` deployment is portable across **any Linux VM with `systemd`** — Hippius AMD SEV-SNP Confidential VMs, regular cloud VMs (Hetzner, AWS, GCP, etc.), and bare-metal servers. No Docker daemon, local Postgres, MinIO, or Adminer is required on the production host.

For architecture, secret boundaries, auditor setup, and operator CLIs, see [docs/validators.md](../docs/validators.md).

---

## 1. Provision Neon Postgres (Production DB)

1. Create a Neon project and database (e.g. `neondb`).
2. **Do NOT create the service roles via the Neon Console or Neon API** — Neon automatically grants `neon_superuser` to Console/API-created roles, which bypasses table-level `GRANT`/`REVOKE`. Instead, generate six passwords (`openssl rand -hex 24`), put them in `/etc/radiant/admin.env`, and let `python -m db.migrate` create them as true least-privilege SQL roles (`NOSUPERUSER NOCREATEDB NOCREATEROLE`):
   - `radiant_api` — Intake & public API (`api.env`)
   - `radiant_watcher` — Chain watcher (`watcher.env`)
   - `radiant_worker` — Gate & reveal worker (`worker.env`)
   - `radiant_round_worker` — Round worker & daily `/usage` audit (`round-worker.env`)
   - `radiant_weights` — Emissions & `set_weights` loop (`weights.env`)
   - `radiant_readonly` — Read-only operator inspection (`psql`)
3. Note the two Neon hostnames for your branch:
   - **Direct (unpooled):** `ep-xxxx.<region>.aws.neon.tech` — **required** for `admin.env` (`python -m db.migrate` uses session-level `pg_advisory_lock` and refuses pooled URLs).
   - **Pooled (`-pooler.`):** `ep-xxxx-pooler.<region>.aws.neon.tech` — recommended for all five runtime services (`db/connection.py` automatically sets `prepare_threshold=None` for `-pooler.` URLs so psycopg3 works cleanly with Neon's PgBouncer transaction pooler).

> **Security check built into `db.migrate`:** `db.migrate` refuses any service/readonly role that holds `rolsuper` or `neon_superuser` membership. (`--grants-only` remains available for other managed Postgres providers that lack `CREATEROLE` and provide non-privileged pre-created roles.)

---

## 2. Prepare the Linux Host

Install prerequisites on any modern Linux distro (Ubuntu 24.04 / Debian 12+ / RHEL / etc.):
- `python3` (3.12)
- [`uv`](https://docs.astral.sh/uv/)
- [`caddy`](https://caddyserver.com/docs/install) (with ports `80/tcp` and `443/tcp` open to the internet)
- `postgresql-client-18` (`pg_dump` / `pg_restore` matching Neon Postgres 18+, backward-compatible with Postgres 17; required for off-Neon backups and restore drills)
- `rsync` (recommended for clean upgrades)

Ensure DNS for your API domain (e.g. `api.joinradiant.app`) points to the host's public IP before starting Caddy. Share the host's static egress IP with DataHive for API key & presigned URL allowlisting.

---

## 3. Install (or Upgrade) Services

From a clone of this repository on the host:

```bash
sudo ./ops/install_systemd.sh
```

What this does (idempotently — safe to re-run on upgrades):
- Creates isolated system users: `radiant-api`, `radiant-watcher`, `radiant-worker`, `radiant-round-worker`, `radiant-weights`, `radiant-backup`, `radiant-alert`.
- Syncs code into `/opt/radiant` and installs locked dependencies (`uv sync --frozen --extra validator --extra chain --extra sdk`).
- Creates `/var/lib/radiant/scratch` (`0750`, `radiant-worker`), `/var/lib/radiant/round-scratch` (`0750`, `radiant-round-worker`), `/var/lib/radiant/weights` (`0700`, `radiant-weights`), and `/etc/radiant` (`0700`, `root:root`).
- Copies missing templates into `/etc/radiant/{admin,api,watcher,worker,round-worker,weights,backup,alerts,caddy,deploy}.env` (`0600 root:root`). Existing `.env` files are never overwritten.
- Installs `radiant-{api,watcher,worker,round-worker,weights}.service`, `radiant-usage-audit.{service,timer}`, `radiant-db-backup.{service,timer}`, `radiant-deploy.{service,timer}`, `radiant-alert@.service`, `/usr/local/bin/radiant-deploy` (out-of-repo copy of `ops/deploy.py`), `/etc/tmpfiles.d/radiant-deploy.conf`, `/etc/caddy/Caddyfile`, and `/etc/systemd/system/caddy.service.d/override.conf`, then runs `systemctl daemon-reload`.

Fill in secrets in each `/etc/radiant/*.env` file (either manually or automatically from your verified repo `.env` with `sudo bash -c 'set -a; source .env; set +a; /opt/radiant/.venv/bin/python -m scripts.bootstrap_systemd_env --apply'`; single-quote Neon URLs containing `&` so bash `source` never backgrounds them):
- `/etc/radiant/admin.env` — Neon **direct** URL (`neondb_owner`), all six role passwords, `RADIANT_FEE_RECIPIENT`, Hippius S3 keys. Never loaded by daemons.
- `/etc/radiant/api.env` — Neon pooled URL (`radiant_api`), Hippius S3 keys. **No** Modal, HF, DataHive, or wallet keys.
- `/etc/radiant/watcher.env` — Neon pooled URL (`radiant_watcher`), Hippius S3 keys, fee-exempt hotkeys.
- `/etc/radiant/worker.env` — Neon pooled URL (`radiant_worker`), Hippius S3 keys, `MODAL_TOKEN_ID`/`MODAL_TOKEN_SECRET`, `HF_PIN_ORG`/`HF_PIN_TOKEN`.
- `/etc/radiant/round-worker.env` — Neon pooled URL (`radiant_round_worker`), `DATAHIVE_API_BASE`, `DATAHIVE_API_KEY`, `DATAHIVE_API_MODE=spec`, `RADIANT_VALIDATOR_EGRESS_IP`, `RADIANT_AUDIT_HMAC_SECRET`, `RADIANT_SHUFFLE_SECRET`, `MODAL_TOKEN_ID`/`MODAL_TOKEN_SECRET`, optional `RADIANT_ALERT_WEBHOOK_URL`.
- `/etc/radiant/weights.env` — Neon pooled URL (`radiant_weights`), `RADIANT_BURN_UID` (**CRITICAL: set to the actual owner validator UID once the subnet slot is registered!**), `RADIANT_BURN_HOTKEY` (required on `finney`), `RADIANT_VALIDATOR_WALLET`, `RADIANT_VALIDATOR_HOTKEY`. Place **only** the hotkey file (never a coldkey) under `/var/lib/radiant/weights/.bittensor/wallets/<wallet>/hotkeys/<hotkey>` owned by `radiant-weights:radiant-weights` (`0600`).
- `/etc/radiant/backup.env` — Neon **direct** URL (`radiant_readonly` — least-privilege read-only role!), Hippius S3 keys, `RADIANT_BACKUP_RETAIN_DAYS=30`, optional `RADIANT_ALERT_WEBHOOK_URL`.
- `/etc/radiant/alerts.env` — optional `RADIANT_ALERT_WEBHOOK_URL` and `RADIANT_ALERT_WEBHOOK_FORMAT` (`auto|discord|slack|json`) for systemd `OnFailure=radiant-alert@%n.service` notifications (leave blank to disable). Zero DB/S3/Modal/HF/DataHive/wallet secrets.
- `/etc/radiant/caddy.env` — `RADIANT_API_SITE=<your-domain>` and `RADIANT_API_UPSTREAM=127.0.0.1:8000`.
- `/etc/radiant/deploy.env` — `RADIANT_DEPLOY_REPO`, `RADIANT_DEPLOY_BRANCH=main`, `RADIANT_DEPLOY_REMOTE=origin` (auto-populated by `install_systemd.sh`; zero secrets).

---

## 4. RAM-Backed Scratch (`tmpfs`)

By default `/var/lib/radiant/scratch` and `/var/lib/radiant/round-scratch` are directories on ordinary disk, which works on any regular VM or bare-metal server.

> **Required for the RAM-only evaluation image guarantee:** `radiant-round-worker.service` writes metadata-stripped 16-bit grayscale `.png` files to `RADIANT_WORKER_SCRATCH=/var/lib/radiant/round-scratch` before uploading them to the ephemeral Modal Volume (mounted read-only only into the CPU Coordinator Sandbox). That scratch directory is RAM-only **only** when you mount `tmpfs` on it as shown below; without the `tmpfs` mount, staged evaluation PNGs briefly reside on disk until directory cleanup.

On **Confidential CPU VMs (AMD SEV-SNP / Intel TDX)** — or any VM with sufficient RAM where you want zero miner zips, weights, or DataHive evaluation images touching persistent disk — mount `tmpfs` on both scratch directories so transient artifacts stay exclusively in (hardware-encrypted) RAM:

```bash
# Add to /etc/fstab (adjust sizes to fit available RAM):
echo 'tmpfs /var/lib/radiant/scratch tmpfs size=4G,mode=0750,uid=radiant-worker,gid=radiant-worker,noexec,nosuid,nodev 0 0' | sudo tee -a /etc/fstab
echo 'tmpfs /var/lib/radiant/round-scratch tmpfs size=4G,mode=0750,uid=radiant-round-worker,gid=radiant-round-worker,noexec,nosuid,nodev 0 0' | sudo tee -a /etc/fstab
sudo mount /var/lib/radiant/scratch
sudo mount /var/lib/radiant/round-scratch
```

The systemd units work identically with or without these mounts.

---

## 5. Migrate Database, Seed Campaign, and Start Services

Run migrations and apply least-privilege Neon grants using `admin.env`:

```bash
sudo bash -c '
  set -a; source /etc/radiant/admin.env; set +a
  cd /opt/radiant
  .venv/bin/python -m db.migrate
  .venv/bin/python -m storage.bucket
'
```

Seed and open a campaign when ready:

```bash
sudo bash -c '
  set -euo pipefail
  set -a; source /etc/radiant/admin.env; set +a
  cd /opt/radiant
  .venv/bin/python -m campaign.seed --manifest campaign/fixtures/testnet-cxr-002.json
  .venv/bin/python -m campaign.set_status testnet-cxr-002 open
'
```
*(Keep `campaign/fixtures/testnet-cxr-001.json` frozen for historical R8 audit replay only.)*

Enable and start all services and timers (daily `/usage` audit and daily off-Neon DB backup):

```bash
sudo systemctl enable --now \
  radiant-api \
  radiant-watcher \
  radiant-worker \
  radiant-round-worker \
  radiant-weights \
  radiant-usage-audit.timer \
  radiant-db-backup.timer \
  caddy
```

Verify health:

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS "https://$(sudo grep '^RADIANT_API_SITE=' /etc/radiant/caddy.env | cut -d= -f2)/health"
```

---

## 6. Day-2 Operations

### Logs & Status
```bash
sudo systemctl status radiant-api radiant-watcher radiant-worker radiant-round-worker radiant-weights radiant-usage-audit.timer caddy
sudo journalctl -u radiant-api -u radiant-watcher -u radiant-worker -u radiant-round-worker -u radiant-weights -f
```

### Upgrades (Manual & Pull-Based Auto-Deploy Timer)

#### Automatic 60-Second Pull-Based Deploys (`radiant-deploy.timer`)
`ops/install_systemd.sh` installs `radiant-deploy.timer` + `radiant-deploy.service` (backed by `/usr/local/bin/radiant-deploy`, an out-of-repo stdlib-only copy of `ops/deploy.py`). *(For auditor hosts, see `./ops/install_auditor_timer.sh` in [`docs/validators.md`](../docs/validators.md#running-continuously-in-the-background-360-block-loop--60-second-auto-updates).)*

```bash
# Enable automatic 60s deploys from origin/main
sudo systemctl enable --now radiant-deploy.timer

# Operator controls
sudo radiant-deploy status                # current phase, verified/failed commit, pending migrations
sudo radiant-deploy hold --reason "maint" # pause automatic deploys
sudo radiant-deploy unhold                # resume automatic deploys
sudo radiant-deploy retry                 # clear a rolled-back failed_commit to retry
sudo journalctl -u radiant-deploy.service -n 50 --no-pager
```

Safety guarantees enforced on every tick:
- **DB migrations remain manual:** `radiant-deploy` never reads `/etc/radiant/admin.env` and never runs `db.migrate`. Before draining or pulling, it inspects `db/migrations/*.sql` on `origin/main` against live `schema_migrations` (via least-privilege `/etc/radiant/api.env`). If a commit introduces an unapplied migration, auto-deploy stays `idle` (workers keep running) and sends a deduplicated webhook alert until you run `db.migrate` manually.
- **Never interrupts an active round or gating job:** sets `/run/radiant-deploy/state.json` to `draining` so `radiant-worker` and `radiant-round-worker` stop claiming new work, acquires the exclusive `flock` on `/run/radiant-deploy/activity.lock` (held shared by workers across each round/gating cycle), double-checks Neon DB for running rounds or active gating leases, and waits for active `radiant-db-backup`/`radiant-usage-audit` runs.
- **Git hygiene, scoring-rule rollback safety & automatic rollback:** runs git as the repo owner, requires a clean tracked worktree on `main` and a fast-forward merge, validates `Caddyfile` before reloading Caddy if changed, checks `/health` and strict `active` service states across a soak window, and rolls back automatically on failure (recording `failed_commit` so the timer does not retry-loop). On rollback, `ops/deploy.py` inspects active campaigns' `scoring_rule` features (`name`, `metric_aggregation`, `label_aggregation`) against the rollback target commit and keeps `radiant-round-worker` stopped if rolling back would mis-score an active campaign.

#### Manual Upgrade (and Applying New DB Migrations)
`ops/install_systemd.sh` intentionally preserves existing `/etc/radiant/*.env` files. If upgrading an older installation whose `/etc/radiant/*.env` URLs still use `sslmode=require`, migrate them to verified TLS (runtime `db/connection.py` and `scripts/backup_db.py` also auto-upgrade legacy `sslmode=require` to `verify-full` with the system/certifi CA bundle for zero-downtime upgrades, while `scripts.preflight` flags legacy `sslmode=require` configs):

```bash
git pull
sudo ./ops/install_systemd.sh
# Migrate any legacy sslmode=require URLs in installed /etc/radiant/*.env files
# (expands the glob inside a root shell and preserves any existing custom sslrootcert=):
sudo bash -c 'sed -i -e "/sslrootcert=/!s/sslmode=require/sslmode=verify-full\&sslrootcert=system/g" -e "s/sslmode=require/sslmode=verify-full/g" /etc/radiant/*.env'
sudo bash -c 'set -a; source /etc/radiant/admin.env; set +a; cd /opt/radiant && .venv/bin/python -m db.migrate'
sudo systemctl restart radiant-api radiant-watcher radiant-worker radiant-round-worker radiant-weights
```

### Read-Only DB Inspection
Use `psql` (or any SQL client over TLS) with the `radiant_readonly` Neon connection string — no Adminer container is needed in production.

### Backups, Restore Drill & Alerting

Neon provides built-in point-in-time recovery (PITR) and branch snapshots. Pair Neon PITR with daily off-Neon `pg_dump` backups to private S3 (`radiant-db-backup.timer`, running under least-privilege `radiant_readonly`) and periodic isolated restore drills:

```bash
# Run an immediate off-Neon backup (uses radiant_readonly direct URL + S3)
sudo systemctl start radiant-db-backup.service
sudo journalctl -u radiant-db-backup.service -n 50 --no-pager

# Run an isolated restore drill (downloads latest S3 dump, verifies SHA-256,
# restores into a temporary Neon DB, checks tables & round_evidence_items, drops temp DB)
sudo bash -c '
  set -a; source /etc/radiant/admin.env; set +a
  cd /opt/radiant
  .venv/bin/python -m scripts.backup_db restore-drill --out /tmp/restore-drill.md
'

# Optional: test operator webhook alerting (Discord, Slack, or generic JSON; only if RADIANT_ALERT_WEBHOOK_URL is set)
sudo bash -c '
  set -a; source /etc/radiant/alerts.env; set +a
  cd /opt/radiant
  .venv/bin/python -m ops.alerts --test
'
```
