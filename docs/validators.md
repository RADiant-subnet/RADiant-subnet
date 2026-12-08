# Validating on RADiant

RADiant splits validator responsibilities into two roles:

1. **Auditor validators (any subnet validator):** fetch the owner validator's published weight vector from `GET /v1/weights`, validate it, and submit it on chain every 360 blocks — **no DataHive key, Modal account, or GPUs required**. (In R8, the recomputing auditor will also download round evidence and verify every round's scores and decayed weights before setting weights.)
2. **Owner validator:** runs the five-service evaluation stack (`api`, `watcher`, `worker`, `round-worker`, `weights`) backed by Neon Postgres, Hippius S3, Modal, Hugging Face, and DataHive.

---

## 1. Running an Auditor Validator

### Prerequisites

- Python 3.12 and [`uv`](https://docs.astral.sh/uv/)
- A registered Bittensor validator hotkey on the RADiant subnet (testnet: `RADIANT_NETWORK=test`, `RADIANT_NETUID=292`; mainnet: `finney`, netuid TBD)
- The owner validator's public HTTPS API URL (`RADIANT_API_URL`)

### Install

```bash
git clone https://github.com/tripathiarpan20/RADiant-subnet.git
cd RADiant-subnet
uv sync --python 3.12 --frozen --extra chain
```

### Dry-run check

Verify you can fetch and validate the latest weight vector without submitting a transaction:

```bash
uv run python -m scripts.auditor \
  --api-url https://api.radiant.example \
  --network test \
  --netuid 292 \
  --once --dry-run
```

### Continuous 360-block loop

```bash
uv run python -m scripts.auditor \
  --api-url https://api.radiant.example \
  --network test \
  --netuid 292 \
  --wallet-name <your-wallet> \
  --wallet-hotkey <your-hotkey> \
  --interval-blocks 360
```

`scripts/auditor.py` checks that the fetched vector is non-empty, finite, non-negative, and sums to `1.0`, then submits `bt.SetWeights` (which automatically handles plaintext or timelocked commit-reveal based on subnet hyperparameters).

---

## 2. Operating the Owner Validator

For step-by-step Linux host installation (`systemd` + Caddy + Neon Postgres + Hippius S3), see [ops/README.md](../ops/README.md).

### Service & Secret Isolation Matrix

Every daemon runs under its own unprivileged OS user, its own `0600 root:root` `/etc/radiant/<service>.env` file, and its own least-privilege Postgres SQL role:

| Service | Systemd Unit / User | Neon SQL Role | Holds Secrets | Must NEVER Hold |
| :--- | :--- | :--- | :--- | :--- |
| **Public API** | `radiant-api.service` (`radiant-api`) | `radiant_api` | Hippius S3 creds | Modal, HF, DataHive, wallet |
| **Chain Watcher** | `radiant-watcher.service` (`radiant-watcher`) | `radiant_watcher` | Hippius S3 creds | Modal, HF, DataHive, wallet |
| **Gate & Reveal Worker** | `radiant-worker.service` (`radiant-worker`) | `radiant_worker` | Hippius S3, Modal, `HF_PIN_TOKEN` | DataHive, wallet |
| **Round Worker & Audit** | `radiant-round-worker.service` + `radiant-usage-audit.timer` (`radiant-round-worker`) | `radiant_round_worker` | DataHive API key, Modal, HMAC & shuffle secrets | HF, S3, wallet |
| **Weights Loop** | `radiant-weights.service` (`radiant-weights`) | `radiant_weights` | Validator **hotkey** only (never coldkey) | S3, Modal, HF, DataHive |
| **Admin CLIs** | Manual (`admin.env`, never a daemon) | `neondb_owner` (direct host) | Migrations, campaign seed/status, `worker.admin` | — |
| **Read-only inspection** | Manual (`psql` over TLS) | `radiant_readonly` | Read-only SELECT on all tables | Any write |

> **CRITICAL BEFORE MAINNET LAUNCH — `RADIANT_BURN_UID`:**
> `RADIANT_BURN_UID` defaults to `0` as a placeholder only. Once the mainnet subnet slot is registered and the owner validator's actual UID is known, set `RADIANT_BURN_UID=<owner_uid>` in `/etc/radiant/weights.env` before starting `radiant-weights.service`. Residual emissions (vacant crowns, seed leaders, deregistered/disqualified leaders, and linear decay remainder) are directed to `RADIANT_BURN_UID`.

### Public API Endpoints

| Route | Purpose |
| :--- | :--- |
| `GET /health` | Database connectivity & applied migration count |
| `GET /v1/info` | Network, netuid, supported SDK versions, fee currency |
| `GET /v1/campaigns` | Non-draft campaigns (`?include_drafts=1` for drafts) |
| `GET /v1/campaigns/{id}` | Campaign manifest, `manifest_hash`, fee history, reveal policy |
| `GET /v1/campaigns/{id}/leader` | Current crown holder (`pin_repo` exposed only after reveal) |
| `GET /v1/campaigns/{id}/leader-history` | Crown timeline (`seeded`, `overtaken`, `defended`, `vacated`) |
| `GET /v1/campaigns/{id}/submissions` | Submissions in a campaign (filterable by `?hotkey=` and `?state=`) |
| `GET /v1/campaigns/{id}/rounds` | Recent rounds + current `queued_challengers` count |
| `GET /v1/campaigns/{id}/rounds/latest` | Full scorecard for the campaign's most recent round |
| `GET /v1/rounds/{round_id}` | Full scorecard for one round (sorted by final score; zero raw predictions) |
| `GET /v1/rounds/{round_id}/entries/{entry_id}/report` | Detailed per-label metrics, timings, cost, and hardware for one entry |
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

# Campaign lifecycle
.venv/bin/python -m campaign.seed --manifest campaign/fixtures/testnet-cxr-01.json
.venv/bin/python -m campaign.set_status <campaign_id> open      # draft -> open <-> closed -> archived
.venv/bin/python -m campaign.set_fee <campaign_id> --amount-tao 0.05 --effective-block <block>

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
- Images are staged in `RADIANT_WORKER_SCRATCH` (`/var/lib/radiant/round-scratch`), decoded to bare `uint16` `.npy` pixel arrays under random opaque filenames, uploaded to an ephemeral read-only per-round Modal Volume, and removed in cleanup. **Keeping decoded images strictly in RAM (never touching disk) requires mounting `tmpfs` at `/var/lib/radiant/round-scratch`** (see [ops/README.md Section 4](../ops/README.md#4-ram-backed-scratch-tmpfs)); without a `tmpfs` mount, staged files use ordinary disk storage before removal. **True labels, clinical findings, and DataHive IDs are written only to Postgres — never to any Modal Volume.**
- Round sandboxes run with `block_network=True`, `secrets=[]`, `include_oidc_identity_token=False`, read-only `/inputs`, per-sandbox `--order-seed`, and external host wall-clock timing. Round sandbox stdout/stderr is never persisted or returned to miners.
- Every evaluated submission's stripped zip is re-verified (zero `.env`, exact `code_sha256`) before reveal publication, and its pinned HF repo is switched from private to public by `worker`.
