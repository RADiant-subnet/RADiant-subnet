# Validating on RADiant

RADiant splits validator responsibilities into two roles:

1. **Auditor validators (any subnet validator):** fetch the owner validator's published weight vector (`GET /v1/weights`), replay every active (`open` or `submissions_closed`) campaign's crown history against settled per-round audit evidence (`GET /v1/campaigns/{id}/rounds/{round_ordinal}/evidence`, falling back to `GET /v1/rounds/{round_id}/evidence`), independently verify AUROC + chance-adjusted F2-beta scores, linear decay, and burn allocation bit-for-bit, and submit weights on chain every 360 blocks — **no DataHive key, Modal account, or GPUs required**.
2. **Owner validator:** runs the five-service evaluation stack (`api`, `watcher`, `worker`, `round-worker`, `weights`) backed by Neon Postgres, Hippius S3, Modal, Hugging Face, and DataHive. For deploying winning crown-holder models as clinical pre-screening triage services, see [`docs/shipping-crown-models.md`](shipping-crown-models.md).

---

## 1. Running an Auditor Validator

### Prerequisites

- Python 3.12 and [`uv`](https://docs.astral.sh/uv/)
- [`pm2`](https://pm2.keymetrics.io/) (`npm install -g pm2`) for running the background daemon
- A registered Bittensor validator hotkey on the RADiant subnet (testnet: `RADIANT_NETWORK=test`, `RADIANT_NETUID=706`; mainnet: `finney`, netuid TBD). Keep only `coldkeypub.txt` and an **unencrypted** `hotkey` on the auditor host (never the private coldkey) so the background process can sign `set_weights` unattended without an interactive password prompt.
- The owner validator's public HTTPS API URL (`RADIANT_API_URL`)

### Install

```bash
git clone https://github.com/RADiant-subnet/RADiant-subnet.git
cd RADiant-subnet
uv sync --python 3.12 --frozen --extra chain
```

*(Invoke `.venv/bin/python` directly — or `uv run --extra chain python` — after `uv sync` so `uv` does not auto-sync and remove the `chain` extra.)*

### Pre-flight dry-run check (one-off only)

Before starting the background daemon, run a single dry-run check to verify you can fetch and recompute the latest weight vector without submitting a transaction:

```bash
.venv/bin/python -m scripts.auditor \
  --api-url https://api.joinradiant.app \
  --network test \
  --netuid 706 \
  --once --dry-run
```

> Do **not** use `--once` as a manual one-off script for ongoing weight setting. Run `scripts.auditor` continuously in the background (below) so weights are verified and submitted automatically every 360 blocks, fallback state stays warm across ticks, and transient RPC/API errors are retried automatically.

### Running continuously in the background (360-block loop + 60-second auto-updates)

Run `scripts.auditor` continuously under `pm2` so it keeps verifying and setting weights after you close your SSH session, and enable the 60-second `systemd --user` update timer so new `origin/main` commits are fast-forward pulled, dependency-synced (`uv sync --frozen --extra chain` when needed), smoke-checked, and restarted automatically (with automatic rollback on failure):

```bash
# 1. Start the auditor daemon under pm2
mkdir -p ~/.local/state/radiant

pm2 start .venv/bin/python \
  --name radiant-auditor \
  --interpreter none \
  -- -u -m scripts.auditor \
  --api-url https://api.joinradiant.app \
  --network test \
  --netuid 706 \
  --wallet-name <your-wallet> \
  --wallet-hotkey <your-hotkey> \
  --state-file ~/.local/state/radiant/auditor-state.json \
  --interval-blocks 360

pm2 save
pm2 logs radiant-auditor --nostream

# 2. Install and enable the 60-second auto-update timer (pulls origin/main and runs `pm2 restart radiant-auditor`)
./ops/install_auditor_timer.sh
systemctl --user enable --now radiant-auditor-deploy.timer
sudo loginctl enable-linger "$USER"

# Inspect timer / updater logs (edit ~/.config/radiant/auditor-deploy.env to change repo, branch, or service name)
systemctl --user list-timers radiant-auditor-deploy.timer
journalctl --user -u radiant-auditor-deploy.service -n 30 --no-pager
```

*(On testnet `netuid 706`, the owner/burn UID is `0`, so no `--burn-uid` flag is needed. On mainnet `finney`, pin the subnet owner's burn hotkey with `--burn-hotkey <owner-hotkey>` — required for live mainnet verification — instead of relying on an unpinned burn UID. `--state-file` must point to a path writable by the user running the auditor; its parent directory is created automatically.)*

By default, `scripts/auditor.py` runs in recomputing verification mode on every `--interval-blocks` tick (default `360` blocks ≈ 72 min, matching `weights.loop`): it fetches a fresh Bittensor metagraph (`bittensor.metagraph.fetch`), cross-checks `GET /v1/pricing` against its local locked Modal Sandbox pricing schedules (including the 3× Sandbox CPU & RAM multiplier), downloads the latest `GET /v1/weights` snapshot, verifies every active (`open` or `submissions_closed`) campaign's `manifest_hash`, paginates `GET /v1/campaigns/{id}/leader-history` up to the snapshot cutoff, fetches settled per-round evidence from `GET /v1/campaigns/{id}/rounds/{round_ordinal}/evidence` (the same 1-hop campaign-scoped evidence route used by the dashboard audit explorer, with fallback to `GET /v1/rounds/{round_id}/evidence`), recomputes AUROC + chance-adjusted F2-beta quality, `cost_usd` from `(gpu_requested, cpus_requested, memory_mib_requested, pricing_version, sandbox_wall_s)`, relative speed/cost, crown decisions, metagraph UID ownership, and linear-decay burn allocation bit-for-bit, and only then submits `bt.SetWeights` (which automatically handles plaintext or timelocked commit-reveal based on subnet hyperparameters). Pass `--state-file` to retain a chain/holder-bound fallback vector on mismatch, or `--copy-only` for legacy weight-copy mode without recomputation.

### End-to-End Verification (`scripts.auditor_e2e`)

Verify the full multi-round audit relay (Round 1 overtake → Round 2 defense with decay → Round 3 new overtake → tamper & safe fallback) locally with zero external services, or against a live owner validator API:

```bash
# Self-contained 3-round local HTTP simulation (real FastAPI + real auditor; requires --extra validator)
uv run --extra validator python -m scripts.auditor_e2e

# Live owner validator verification + Bittensor metagraph UID ownership check
# (works with --extra chain only; --require-ordinal-route requires at least one settled round)
uv run --extra chain python -m scripts.auditor_e2e \
  --api-url https://api.joinradiant.app \
  --network test \
  --netuid 706 \
  --check-metagraph \
  --require-ordinal-route
```

---

## 2. Operating the Owner Validator

For step-by-step Linux host installation (`systemd` + Caddy + Neon Postgres + Hippius S3), see [ops/README.md](../ops/README.md).

### Environment Setup (`.env` & Neon Postgres)

[`.env.example`](../.env.example) is segmented into **Required** settings at the top and **Optional** sections at the bottom (runtime tuning, local Docker Compose only, and provisioning / legacy R0 probes).

1. **Generate `.env` with fresh random secrets (`0600`):**

   ```bash
   ./scripts/init_env.sh
   ```

   This creates `.env` (never overwriting an existing one) with random values for `RADIANT_AUDIT_HMAC_SECRET`, `RADIANT_SHUFFLE_SECRET`, and all six `RADIANT_DB_*_PASSWORD` SQL role passwords.

2. **Configure Neon Postgres in `.env` (choose Option A or Option B):**

   - **Option A (Recommended — Neon API):** In the Neon Console, create an API key (**Account Settings → API Keys**) and copy the **Project ID** from **Project Settings → General** (it has the form `calm-pine-12345678`, **not** the human-readable project display name). Set these in `.env` and leave `RADIANT_DATABASE_URL` blank:
     ```bash
     NEON_API_KEY='<your-neon-api-key>'
     NEON_PROJECT_ID='calm-pine-12345678'
     NEON_BRANCH=r8-staging          # or `production` for live launch
     NEON_DATABASE=neondb
     NEON_OWNER_ROLE=neondb_owner
     ```
   - **Option B (Direct connection string only):** In **Neon Console → Connect**, turn **OFF** *Connection pooling* (the host must **not** contain `-pooler.`), select `neondb` / `neondb_owner`, and single-quote the URI in `.env` with `sslmode=verify-full&sslrootcert=system` so `&` query parameters are not interpreted by bash and TLS verifies Neon's certificate against the OS CA bundle (installed via `ca-certificates`; `db/connection.py` and `scripts/backup_db.py` automatically resolve the system/certifi CA bundle path even under `systemd` units where `HOME=/tmp`; for manual `psql` on older `libpq < 16` where `sslrootcert=system` is unsupported, replace `sslrootcert=system` in the URI with `sslrootcert=/etc/ssl/certs/ca-certificates.crt` or omit `sslrootcert` from the URI and set `PGSSLROOTCERT=/etc/ssl/certs/ca-certificates.crt`):
     ```bash
     RADIANT_DATABASE_URL='postgresql://neondb_owner:<password>@ep-xxxx.<region>.aws.neon.tech/neondb?channel_binding=require&sslmode=verify-full&sslrootcert=system'
     ```

   > **Do NOT create `radiant_*` roles in the Neon Console or API.** Neon grants `neon_superuser` to Console/API-created roles, which bypasses table-level RBAC and is rejected by `db.migrate`. Let `scripts/check_neon.py` or `python -m db.migrate` create those six roles via SQL.

3. **Fill in the remaining required credentials in `.env`:**

   - **Chain identity:** `RADIANT_NETWORK` (`test` / `finney`), `RADIANT_NETUID`, `RADIANT_FEE_RECIPIENT`, `RADIANT_BURN_UID`, `RADIANT_BURN_HOTKEY` (required on `finney`), `RADIANT_VALIDATOR_WALLET`, `RADIANT_VALIDATOR_HOTKEY`.
   - **DataHive:** `DATAHIVE_API_BASE`, `DATAHIVE_API_KEY`, `DATAHIVE_API_MODE=spec`, and `RADIANT_VALIDATOR_EGRESS_IP` (verify your VM's public IPv4 with `curl -4 -s https://api.ipify.org`). Set `DATAHIVE_MAX_RPM=55` for production's 60 req/min limit (`0` is fine on staging). If `radiant-round-worker` is already running, edit `DATAHIVE_MAX_RPM=55` directly in `/etc/radiant/round-worker.env` (do **not** run a bare `bootstrap_systemd_env --apply` without `--api-site`, as regenerating all files without your API site resets `caddy.env` to `:80`), then run `sudo systemctl restart radiant-round-worker`. `radiant-round-worker` exits immediately when idle and drains any in-flight round cleanly on `SIGTERM` before exiting (`TimeoutStopSec=14400`, covering a full 16-contender round), so do **not** close campaigns just to restart it.
   - **Modal:** `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`.
   - **Solution storage & HF pins:** `RADIANT_S3_*`, `HF_PIN_ORG`, `HF_PIN_TOKEN`.
   - **Operator alerts (optional):** `RADIANT_ALERT_WEBHOOK_URL` (Discord, Slack, or generic JSON webhook URL) and `RADIANT_ALERT_WEBHOOK_FORMAT=auto` (leave blank if you do not use webhook alerting).

4. **Load `.env` and verify Neon & DataHive before launching:**

   > Always re-run `set -a; source .env; set +a` after editing `.env` so stale exported variables in your shell do not override your edits.

   ```bash
   chmod 600 .env
   set -a; source .env; set +a

   # Verify Neon branch, migrations, pooled queries, and 6-role RBAC (Option A)
   uv run --extra validator python -m scripts.check_neon --ensure-branch --ensure-roles --verbose

   # Pre-launch DataHive API UAT & Campaign Draw UAC (balanced-v2)
   uv run --extra validator python -m scripts.datahive_uat --out /tmp/uat-report.md
   uv run --extra validator python -m scripts.campaign_draw_uac --manifest campaign/fixtures/testnet-cxr-002.json --out /tmp/draw-uac.md

   # Full R8.1 staging cutover gate (sources .env automatically; add --dry-sandbox to skip Modal GPU)
   ./scripts/r8_1_exit_gate.sh --out /tmp/r8-1-report.md
   ```

   For production `systemd` deployment, split these values into the per-service `/etc/radiant/<service>.env` files using the step-by-step walkthrough below (runtime daemons use the **pooled** `-pooler.` Neon URL with their dedicated least-privilege role, while `admin.env` and `backup.env` use the **direct** host).

### Stand Up the Full Isolated `systemd` Stack

Once `.env` is verified above, run these steps on your Linux validator host (Ubuntu 24.04 / Debian 12+ / Hippius AMD SEV-SNP CVM) to deploy the full production `systemd` + Caddy stack. Ensure DNS for your public API domain (e.g. `api.joinradiant.app`) points to this host's public IPv4 and ports `80/tcp` and `443/tcp` are open for Let's Encrypt TLS.

1. **Install prerequisites (`postgresql-client-18`, `uv`, Caddy, `rsync`) and install `systemd` units:**

   ```bash
   # Base tools + PGDG PostgreSQL 18 client (matches Neon Postgres 18 for pg_dump/pg_restore; backward-compatible with Postgres 17)
   sudo apt-get update && sudo apt-get install -y curl gnupg rsync ca-certificates lsb-release
   curl -fsSL https://www.postgresql.org/media/keys/ACCC4CF8.asc | sudo gpg --dearmor -o /usr/share/keyrings/pgdg.gpg
   echo "deb [signed-by=/usr/share/keyrings/pgdg.gpg] https://apt.postgresql.org/pub/repos/apt $(lsb_release -cs)-pgdg main" | sudo tee /etc/apt/sources.list.d/pgdg.list
   sudo apt-get update && sudo apt-get install -y postgresql-client-18

   # uv (https://docs.astral.sh/uv/) and Caddy (https://caddyserver.com/docs/install)
   curl -LsSf https://astral.sh/uv/install.sh | sh
   source "$HOME/.local/bin/env"
   sudo apt-get install -y debian-keyring debian-archive-keyring apt-transport-https
   curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/gpg.key' | sudo gpg --dearmor -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
   curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt' | sudo tee /etc/apt/sources.list.d/caddy-stable.list
   sudo apt-get update && sudo apt-get install -y caddy

   # Sync code into /opt/radiant, create dedicated OS users, and install systemd units
   cd ~/RADiant-subnet && git checkout main && git pull origin main
   sudo ./ops/install_systemd.sh
   ```

2. **Mount RAM-only `tmpfs` scratch directories** (keeps decoded evaluation CXRs and miner zips strictly in RAM, never touching persistent disk or swap):

   ```bash
   # Disable swap (and comment out any swap lines in /etc/fstab) so tmpfs pages never spill to unencrypted disk swap.
   # On Linux 6.4+ kernels you may also append `,noswap` to the tmpfs mount options below.
   sudo swapoff -a
   echo 'tmpfs /var/lib/radiant/scratch tmpfs size=4G,mode=0750,uid=radiant-worker,gid=radiant-worker,noexec,nosuid,nodev 0 0' | sudo tee -a /etc/fstab
   echo 'tmpfs /var/lib/radiant/round-scratch tmpfs size=4G,mode=0750,uid=radiant-round-worker,gid=radiant-round-worker,noexec,nosuid,nodev 0 0' | sudo tee -a /etc/fstab
   sudo mount /var/lib/radiant/scratch
   sudo mount /var/lib/radiant/round-scratch
   ```

3. **Generate all nine isolated `0600` `/etc/radiant/*.env` files from `.env`:**

   `scripts.bootstrap_systemd_env` needs `NEON_API_KEY` + `NEON_PROJECT_ID` (Option A), or both `NEON_OWNER_DIRECT_URL` + `NEON_OWNER_POOLED_URL`, or explicit `--direct-url` + `--pooled-url` flags (`RADIANT_DATABASE_URL` alone is insufficient because services need both direct and `-pooler.` URLs).

   ```bash
   # Preview first (prints only file paths, key counts, and any blank keys — never secrets)
   set -a; source .env; set +a
   uv run --extra validator python -m scripts.bootstrap_systemd_env --api-site <your-api-domain>

   # Write atomic 0600 root:root env files under /etc/radiant/
   sudo bash -c 'set -euo pipefail; set -a; source .env; set +a; /opt/radiant/.venv/bin/python -m scripts.bootstrap_systemd_env --api-site <your-api-domain> --apply'
   ```

4. **Regenerate ONLY the owner validator's `coldkeypub` (public key) and `hotkey` for `radiant-weights` (never put the private coldkey on this host):**

   `ops/install_systemd.sh` installs `bittensor-cli` into `/opt/radiant/.venv/bin/btcli` (via the `chain` extra). Run both `btcli` commands as `radiant-weights` so keys are created directly under `/var/lib/radiant/weights/.bittensor/wallets` with the right ownership; `regen-hotkey` prompts interactively for the hotkey mnemonic so it never enters shell history:

   ```bash
   # 4a. Regenerate coldkeypub.txt ONLY (public SS58 address — never the private coldkey)
   sudo -u radiant-weights HOME=/var/lib/radiant/weights \
     /opt/radiant/.venv/bin/btcli w regen-coldkeypub \
       --wallet-name <wallet> \
       --wallet-path /var/lib/radiant/weights/.bittensor/wallets \
       --ss58 <owner-coldkey-ss58>

   # 4b. Regenerate the validator hotkey (prompts interactively for mnemonic; unencrypted so systemd can sign set_weights)
   sudo -u radiant-weights HOME=/var/lib/radiant/weights \
     /opt/radiant/.venv/bin/btcli w regen-hotkey \
       --wallet-name <wallet> \
       --hotkey <hotkey> \
       --wallet-path /var/lib/radiant/weights/.bittensor/wallets \
       --no-use-password

   # 4c. Lock down permissions and confirm ONLY coldkeypub.txt + hotkeys/ exist (NO private coldkey file)
   sudo chmod 0700 \
     /var/lib/radiant/weights/.bittensor \
     /var/lib/radiant/weights/.bittensor/wallets \
     /var/lib/radiant/weights/.bittensor/wallets/<wallet> \
     /var/lib/radiant/weights/.bittensor/wallets/<wallet>/hotkeys
   sudo chmod 0600 \
     /var/lib/radiant/weights/.bittensor/wallets/<wallet>/coldkeypub.txt \
     /var/lib/radiant/weights/.bittensor/wallets/<wallet>/hotkeys/<hotkey>
   sudo ls -la /var/lib/radiant/weights/.bittensor/wallets/<wallet>/
   ```

5. **Run migrations, verify/provision the S3 bucket, seed & open the campaign, and start all services & timers:**

   ```bash
   sudo bash -c '
     set -euo pipefail
     set -a; source /etc/radiant/admin.env; set +a
     cd /opt/radiant
     .venv/bin/python -m db.migrate
     .venv/bin/python -m storage.bucket
     .venv/bin/python -m campaign.seed --manifest campaign/fixtures/testnet-cxr-002.json
     .venv/bin/python -m campaign.set_status testnet-cxr-002 open
   ' && sudo systemctl enable --now \
     radiant-api radiant-watcher radiant-worker radiant-round-worker radiant-weights \
     radiant-usage-audit.timer radiant-db-backup.timer caddy \
     && sudo systemctl restart caddy
   ```

   *(Restarting `caddy` ensures it reloads `/etc/caddy/Caddyfile` and `/etc/radiant/caddy.env` even when the Debian/Ubuntu `caddy` package auto-started during installation.)*

6. **Verify the live stack end-to-end (R8.2 exit gate):**

   ```bash
   sudo ./scripts/r8_2_exit_gate.sh \
     --api-url https://<your-api-domain>
   ```

   *(Webhook alerting is optional and excluded from the default R8.2 exit gate; pass `--test-alert` only if you configure `RADIANT_ALERT_WEBHOOK_URL` in `/etc/radiant/alerts.env` and want to verify live webhook delivery. Add `--cvm-id <hippius-vm-id>` on a Hippius AMD SEV-SNP CVM to verify hardware attestation, or `--skip-tmpfs` only on non-production scratch hosts without `tmpfs`. See [ops/README.md](../ops/README.md) for upgrades, log commands, and Day-2 operations.)*

#### Optional: Fronting or Redirecting the Validator API via a Vercel App

Normally, point your public API domain's DNS (`A` record) directly to the validator host so Caddy terminates TLS directly and sees each caller's real IP for per-IP rate limiting. If your primary domain is managed on **Vercel** and you want a Vercel app to redirect or proxy to your validator's Caddy HTTPS endpoint:

1. **Point DNS and configure HTTPS on the validator VM's Caddy** using a dedicated origin hostname (e.g. `origin-api.joinradiant.app`):
   - First create a DNS `A` record for `origin-api.joinradiant.app` pointing to your validator host's public IPv4 address (required so Caddy can issue a TLS certificate and so Vercel/clients can resolve the origin).
   - Set `RADIANT_API_SITE=origin-api.joinradiant.app` in `/etc/radiant/caddy.env` and restart Caddy so it serves TLS for the origin hostname before enabling Vercel redirects or rewrites:
     ```bash
     sudo systemctl restart caddy
     curl -fsS https://origin-api.joinradiant.app/health
     ```
2. **Create a minimal Vercel redirect/proxy project** with `vercel.json`:

   - **Option 1 — Permanent Redirect (`308`, recommended when using Vercel):** redirects every request from your Vercel domain (e.g. `api.joinradiant.app`) straight to Caddy while preserving HTTP methods & JSON bodies for `POST /v1/uploads/solution` **and** preserving each caller's real IP for `api/server.py` rate limiting:

     ```json
     {
       "redirects": [
         {
           "source": "/(.*)",
           "destination": "https://origin-api.joinradiant.app/$1",
           "permanent": true
         }
       ]
     }
     ```

   - **Option 2 — Transparent Reverse Proxy (`rewrites`):** keeps the Vercel domain in the URL bar and forwards requests to Caddy (note: Caddy's `X-Real-IP {remote_host}` then sees Vercel's edge IPs rather than individual callers, so prefer Option 1 or direct DNS if you expect heavy concurrent miner/auditor traffic):

     ```json
     {
       "rewrites": [
         {
           "source": "/(.*)",
           "destination": "https://origin-api.joinradiant.app/$1"
         }
       ]
     }
     ```

3. **Deploy to Vercel and attach your domain:**

   ```bash
   mkdir radiant-api-edge && cd radiant-api-edge
   # write vercel.json from Option 1 or Option 2 above
   npx vercel --prod
   ```

   Attach your public API domain under **Vercel Project → Settings → Domains**, then verify both health and chain info (follow redirects with `-L` for Option 1):

   ```bash
   curl -fsSL https://<your-vercel-api-domain>/health
   curl -fsSL https://<your-vercel-api-domain>/v1/info
   ```

   *(Large miner solution zips never transit Vercel — `POST /v1/uploads/solution` returns a presigned S3 PUT URL so miners upload directly to Hippius S3, well clear of Vercel's 4.5 MB request body cap.)*

### Service & Secret Isolation Matrix

Every daemon runs under its own unprivileged OS user, its own `0600 root:root` `/etc/radiant/<service>.env` file, and its own least-privilege Postgres SQL role:

| Service | Systemd Unit / User | Neon SQL Role | Holds Secrets | Must NEVER Hold |
| :--- | :--- | :--- | :--- | :--- |
| **Public API** | `radiant-api.service` (`radiant-api`) | `radiant_api` (pooled) | Hippius S3 creds | Modal, HF, DataHive, wallet |
| **Chain Watcher** | `radiant-watcher.service` (`radiant-watcher`) | `radiant_watcher` (pooled) | Hippius S3 creds | Modal, HF, DataHive, wallet |
| **Gate & Reveal Worker** | `radiant-worker.service` (`radiant-worker`) | `radiant_worker` (pooled) | Hippius S3, Modal, `HF_PIN_TOKEN` | DataHive, wallet |
| **Round Worker & Audit** | `radiant-round-worker.service` + `radiant-usage-audit.timer` (`radiant-round-worker`) | `radiant_round_worker` (pooled) | DataHive API key, Modal, HMAC & shuffle secrets, alert webhook | HF, S3, wallet |
| **Weights Loop** | `radiant-weights.service` (`radiant-weights`) | `radiant_weights` (pooled) | Validator **coldkeypub** + **hotkey** only (never private coldkey) | S3, Modal, HF, DataHive |
| **Daily Off-Neon Backup** | `radiant-db-backup.timer` (`radiant-backup`) | `radiant_readonly` (direct host) | Hippius S3 backup creds, alert webhook | `neondb_owner`, DataHive, Modal, HF, wallet |
| **Auto-Deploy Timer** | `radiant-deploy.timer` (`root`, out-of-repo stdlib runner) | `radiant_api` (read-only probe via `api.env`) | Repo path & branch only (`deploy.env`); reads `alerts.env` for failure/migration alerts | `admin.env` / `neondb_owner` (migrations stay manual) |
| **Failure Alerts** | `radiant-alert@.service` (`radiant-alert`) | None | Alert webhook URL only (`alerts.env`) | DB, S3, Modal, HF, DataHive, wallet |
| **Admin CLIs** | Manual (`admin.env`, never a daemon) | `neondb_owner` (direct host) | Migrations, campaign seed/status, restore drill, `worker.admin` | DataHive, Modal, HF, wallet |
| **Read-only inspection** | Manual (`psql` over TLS) | `radiant_readonly` | Read-only SELECT on all tables & sequences | Any write |

> **CRITICAL BEFORE MAINNET LAUNCH — `RADIANT_BURN_UID`:**
> `RADIANT_BURN_UID` defaults to `0` as a placeholder only. Once the mainnet subnet slot is registered and the owner validator's actual UID is known, set `RADIANT_BURN_UID=<owner_uid>` in `/etc/radiant/weights.env` before starting `radiant-weights.service`. Residual emissions (vacant crowns, seed leaders, deregistered/disqualified leaders, and linear decay remainder) are directed to `RADIANT_BURN_UID`.

### Public API Endpoints

| Route | Purpose |
| :--- | :--- |
| `GET /health` | Database connectivity & applied migration count |
| `GET /v1/info` | Network, netuid, supported SDK versions, fee currency, active `pricing_version` |
| `GET /v1/pricing` | Locked Modal Sandbox GPU, CPU, and RAM cost schedules (`modal-sandbox-v2`) |
| `GET /v1/campaigns` | Non-draft campaigns (`?include_drafts=1` for drafts) |
| `GET /v1/campaigns/{id}` | Campaign manifest, `manifest_hash`, fee history, reveal policy |
| `GET /v1/campaigns/{id}/leader` | Current crown holder (`pin_repo` exposed only after reveal) |
| `GET /v1/campaigns/{id}/leader-history` | Crown timeline (`seeded`, `overtaken`, `defended`, `vacated`) |
| `GET /v1/campaigns/{id}/score-progress` | Per-round leader/challenger score progression series for charts |
| `GET /v1/campaigns/{id}/submissions` | Submissions in a campaign (filterable by `?hotkey=` and `?state=`) |
| `GET /v1/campaigns/{id}/submissions/{sha256}` | Single submission detail scoped to a campaign |
| `GET /v1/campaigns/{id}/rounds` | Recent rounds + current `queued_challengers` count |
| `GET /v1/campaigns/{id}/rounds/latest` | Full scorecard for the campaign's most recent round |
| `GET /v1/campaigns/{id}/rounds/{round_ordinal}` | Full scorecard for a campaign round by 1-based ordinal |
| `GET /v1/campaigns/{id}/rounds/{round_ordinal}/evidence` | 1-hop settled per-item audit evidence (opaque IDs, true labels, 3-decimal predictions, scoring rule) |
| `GET /v1/rounds/{round_id}` | Full scorecard for one round (sorted by final score; zero raw predictions) |
| `GET /v1/rounds/{round_id}/entries/{entry_id}/report` | Detailed per-label metrics, timings, cost, and hardware for one entry |
| `GET /v1/rounds/{round_id}/evidence` | Settled per-item audit evidence by global `round_id` (alias of the campaign-scoped evidence route) |
| `GET /v1/campaigns/{id}/submissions/{sha256}/solution` | Reveal schedule/status, presigned S3 download URL once revealed (`?raw=1` streams re-verified stripped zip) |
| `POST /v1/uploads/solution` | Hotkey-signed presigned PUT for registered, non-disqualified hotkeys |
| `GET /v1/submissions/{sha256}` | Submission state, events, round scores, and intake rejections |
| `GET /v1/submissions/{sha256}/logs` | Redacted `build` and `qualification` logs only (never round logs) |
| `GET /v1/weights` | Latest owner weight vector and per-campaign emission breakdown |

### Operator CLIs (run with `/etc/radiant/admin.env`)

All operator CLIs run from `/opt/radiant` with `admin.env` sourced (using Neon's **direct**, unpooled host):

```bash
# Database migrations & 6-role least-privilege grants
.venv/bin/python -m db.migrate
.venv/bin/python -m db.migrate --status

# Campaign lifecycle (ensure all validator services & auditors are upgraded past migration 0006 before using submissions_closed; keep testnet-cxr-001.json frozen for historical R8 replay only)
.venv/bin/python -m campaign.seed --manifest campaign/fixtures/testnet-cxr-002.json
.venv/bin/python -m campaign.set_status <campaign_id> open                # draft -> open <-> submissions_closed -> closed -> archived
.venv/bin/python -m campaign.set_status <campaign_id> submissions_closed  # bar new submissions; drain in-flight queue & decay crown to floor until closed
.venv/bin/python -m campaign.set_fee <campaign_id> --amount-tao 0.05 --effective-from-block <block>
.venv/bin/python -m campaign.set_emission_rule <campaign_id> --decay-blocks 28800  # then restart radiant-weights & radiant-api

# Submission & hotkey administration
.venv/bin/python -m worker.admin disqualify <campaign_id> <hotkey> --reason "..."
.venv/bin/python -m worker.admin undisqualify <campaign_id> <hotkey>
.venv/bin/python -m worker.admin requeue <submission_id>       # returns post-gate failures to queued, gating failures to pending
.venv/bin/python -m worker.admin seed-leader <campaign_id> <submission_id> --block <block>

# One-shot dry runs for debugging
.venv/bin/python -m weights.loop --once --dry-run
.venv/bin/python -m data.usage_audit --hours 25
```

### Round Cadence & DataHive Budget

Round scheduling separates the validator-wide DataHive budget cap (environment variable) from per-campaign batching rules (pinned in each campaign's `manifest.rounds`):

| Setting | Where | Default | Behavior |
| :--- | :--- | :---: | :--- |
| `MAX_ROUNDS_PER_24H` | `round-worker.env` | `1` | Global rolling 24-hour cap across **all** open campaigns. Void rounds still count against the window to prevent retry loops from burning DataHive quota. |
| `rounds.round_size` | Campaign manifest | `10` | Minimum queued challengers needed to launch a round immediately when 24h budget is available. |
| `rounds.round_max_size` | Campaign manifest | `15` | Maximum challengers pulled into a single round (FIFO by `commit_block ASC, id ASC`), plus the current leader if seated. Must be `>= round_size`. |
| `rounds.round_max_wait_s` | Campaign manifest | `129600` (36 h) | Maximum time the earliest queued challenger waits before launching a smaller round (`1` to `round_size - 1` challengers) once 24h budget is open. |
| `rounds.round_sample_size` | Campaign manifest | `100` | Fresh DataHive studies fetched per round (shared across the leader and all challengers in that round). |

- **Multi-campaign fairness:** `radiant-round-worker` scans open campaigns ordered by least-recently-started round first (`NULLS FIRST`) so a tight `MAX_ROUNDS_PER_24H=1` cap cannot starve other open campaigns, and skips chain RPC polling while the 24h cap is exhausted.
- **Scaling throughput without raising DataHive spend:** because every contender in a round shares one 100-study DataHive draw, raise `round_max_size` on new campaigns rather than raising `MAX_ROUNDS_PER_24H` to absorb higher submission volume at flat DataHive API cost.

### Data Isolation Guarantees

- `DATAHIVE_API_KEY` lives exclusively in `/etc/radiant/round-worker.env` on the validator host (static egress IP whitelisted with DataHive).
- Images are staged in `RADIANT_WORKER_SCRATCH` (`/var/lib/radiant/round-scratch`), decoded and re-encoded to strictly metadata-free 16-bit grayscale `.png` files (`IHDR`/`IDAT`/`IEND` only) under random opaque `<32hex>.png` filenames, uploaded to an ephemeral read-only per-round Modal Volume v2, and removed in cleanup. **Keeping decoded images strictly in RAM (never touching disk) requires mounting `tmpfs` at `/var/lib/radiant/round-scratch`** (see [ops/README.md Section 4](../ops/README.md#4-ram-backed-scratch-tmpfs)); without a `tmpfs` mount, staged files use ordinary disk storage before removal. **True labels, clinical findings, and DataHive IDs are written only to Postgres — never to any Modal Volume.**
- Each evaluated entry spawns **3 fresh, independent Miner Sandboxes** (1 per shuffled pass, zero shared RAM between passes). Miner sandboxes mount **no `/inputs` volume at all** and run a pure-stdlib root netns bridge (`/usr/local/bin/python -S -P /opt/radiant/radiant_sdk/bridge.py`, injected in the final root-owned image layer *after* unprivileged `nobody` installs miner wheels into `/opt/miner-venv`), enforcing `outbound_cidr_allowlist=[]`, `unshare(CLONE_NEWUSER | CLONE_NEWNET)` on the `nobody` worker subprocess (blocking IPv4, IPv6, cloud metadata, and Modal's `172.21.0.1:53` DNS resolver), `AF_UNIX` `socketpair` IPC (zero `/dev/shm` temp files), `encrypted_ports=[8000]` (guarded by a per-sandbox 256-bit Bearer token), `secrets=[]`, `include_oidc_identity_token=False`, and **zero timing or stdout protocol trust in the Miner Sandbox**. A separate validator-owned lightweight CPU **Coordinator Sandbox** is the **only** sandbox with read-only `/inputs` access (`outbound_cidr_allowlist=[]` + `outbound_domain_allowlist` pinned strictly to the miner's encrypted tunnel hostnames), triggering `POST /load`, polling `GET /health` (`host_load_s = median(pass_1..3 load_s)`), pre-encoding payloads in RAM (up to a 1.5 GiB cap), capping HTTP responses at 64 KiB, streaming **3 independently shuffled passes concurrently** over HTTP/1.1 Keep-Alive (`host_eval_s = max(pass_1..3 eval_s)`), and enforcing raw, span-normalized, robust clustered micro-band, and threshold-flip `SCORE_DRIFT` checks. Round sandbox stdout/stderr is never persisted or returned to miners. See [Round Execution & Sandbox Isolation Architecture](round-execution-architecture.md) for the full diagram and threat model.
- Every evaluated submission's stripped zip is re-verified (zero `.env`, exact `code_sha256`) before reveal publication, and its pinned HF repo is switched from private to public by `worker`.
