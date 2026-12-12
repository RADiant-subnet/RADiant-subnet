# RADiant subnet

RADiant is a campaign-based Bittensor subnet for chest X-ray classifiers. Miners
submit zipped solutions that subclass a per-campaign base class; the owner
validator gates, builds, and evaluates them in isolated offline Modal sandboxes
on studies fetched live from the DataHive API, scores them on quality, speed,
and cost in rounds, reveals every evaluated submission after its reveal delay,
and sets decaying leader emissions on chain.

## Documentation

- **Whitepaper:** [docs/whitepaper/radiant-whitepaper.pdf](docs/whitepaper/radiant-whitepaper.pdf) ([TeX source](docs/whitepaper/radiant-whitepaper.tex)) — technical specification of RADiant's decentralised medical imaging hill-climbing protocol, scoring curves, emission decay, data isolation, and auditor verification.
- **Miners:** [docs/miners.md](docs/miners.md) — prerequisites, `radiant-sdk` workflow (`prepare`, `validate`, `submit`, `status`, `prepare --from`), solution contract, and reveal rules.
- **Public API Reference (Frontend & Miners):** [docs/api-reference.md](docs/api-reference.md) — complete HTTP API specification, TypeScript interfaces, rate limits, reason codes, and miner website page-to-endpoint guide.
- **Validators (auditors & owner):** [docs/validators.md](docs/validators.md) — running an auditor validator (`scripts/auditor.py`), owner validator `.env`/Neon/DataHive setup, full isolated `systemd` + Caddy rollout, secret boundaries, public API endpoints, operator CLIs, round cadence, and data isolation guarantees.
- **Production Operations:** [ops/README.md](ops/README.md) — native `systemd` + Caddy deployment backed by Neon Postgres and Hippius S3 (portable across Hippius AMD SEV-SNP Confidential VMs, regular cloud VMs, and bare-metal).
- **Implementation Plan & Launch Checklist:** [docs/implementation-plan.md](docs/implementation-plan.md), [TODO.md](TODO.md), and phase reports in `docs/implementation/R0.md`–`R8.2.md`.

## Architecture

Five isolated core services share one Postgres database (**Neon Postgres** in production, local Postgres 17 in dev/CI), each running with its own OS user, least-privilege SQL role, and scoped environment file:

```text
               miners & auditors: chain commitments, HTTPS API, S3 bucket
                                          |
                 Caddy  ->  api   (radiant_api role + S3 creds only; no Modal/HF/DataHive/wallet)
                                          |
   watcher  --  worker  --  round-worker (+ usage-audit timer)  --  weights      psql / backup (radiant_readonly)
      \           |                  |                                |
       \----------┴------ Neon Postgres (prod) / local Postgres ------┴----------/
    chain (subtensor)    Modal + HF pins    DataHive + Modal Volumes   set_weights (coldkeypub + hotkey)
```

- **`api`** (`api.server:app`) — public campaign, upload presign, submission status/logs, rounds/reports/evidence, leader, reveal, and `/v1/weights` endpoints (see [Public API Endpoints](docs/validators.md#public-api-endpoints)).
- **`watcher`** (`worker.watcher`) — syncs the metagraph (`registered_hotkeys`), verifies on-chain fee proofs and commitments, and enqueues pending submissions.
- **`worker`** (`worker`) — runs gates g0–g9 (static checks, obfuscation scan, HF download & `.env` stripping, duplicate check, killable Modal image build, offline qualification, private HF pin), reaps orphaned uploads, and sweeps due submission reveals (publishing verified stripped zips to S3 and flipping HF pins to public).
- **`round-worker`** (`worker.round_job` + `radiant-usage-audit.timer`) — triggers rounds within `MAX_ROUNDS_PER_24H`, stages live DataHive studies in `tmpfs`-backed RAM scratch (requires mounting `tmpfs` with swap disabled; see [Data Isolation Guarantees](docs/validators.md#data-isolation-guarantees)), strips labels into Postgres, uploads label-free `uint16` `.npy` arrays to an ephemeral read-only Modal Volume, runs isolated offline sandboxes with external host timing, computes quality/speed/cost outside the sandbox, updates `leader_history`, reports `/feedback`, tears down the Volume, and audits `/usage` daily.
- **`weights`** (`weights.loop`) — computes linear-decay leader emissions across open campaigns (with residual burned to `RADIANT_BURN_UID`; holds only `coldkeypub.txt` + `hotkey`, never the private coldkey), persists `weight_sets`, and submits `bt.SetWeights` every 360 blocks.

Companion operational units handle daily off-Neon `pg_dump` backups (`radiant-db-backup.timer` under `radiant-backup` / `radiant_readonly`) and `OnFailure` webhook alerting (`radiant-alert@.service` under `radiant-alert`). See [docs/validators.md](docs/validators.md#service--secret-isolation-matrix) for the full service and secret isolation matrix, round cadence settings, and operator CLIs.

## Status

| Phase | Status | Report |
| :--- | :--- | :--- |
| **R0** Feasibility | Complete (27 Nov 2026) | [docs/implementation/R0.md](docs/implementation/R0.md) |
| **R1** Foundations | Complete (27 Nov 2026) | [docs/implementation/R1.md](docs/implementation/R1.md) |
| **R2** SDK & reference miner | Complete (27 Nov 2026) | [docs/implementation/R2.md](docs/implementation/R2.md) |
| **R3** Chain intake | Complete (27 Nov 2026) | [docs/implementation/R3.md](docs/implementation/R3.md) |
| **R4** Gates, build, qualification | Complete (27 Nov 2026) | [docs/implementation/R4.md](docs/implementation/R4.md) |
| **R4.5** Hippius CVM, Neon DB & `systemd` E2E | Complete (28 Nov 2026) | [docs/implementation/R4.5.md](docs/implementation/R4.5.md) |
| **R5** Live data fetch (Demo API + v1 stand-in) | Complete (29 Nov 2026) | [docs/implementation/R5.md](docs/implementation/R5.md) |
| **R6** Rounds & scoring (offline Modal T4) | Complete (29 Nov 2026) | [docs/implementation/R6.md](docs/implementation/R6.md) |
| **R7** Emissions, weights, reveal & auditor | Complete (29 Nov 2026) | [docs/implementation/R7.md](docs/implementation/R7.md) |
| **R7.5** Evidence API, recomputing auditor & hardening | Complete (8 Dec 2026) | [docs/implementation/R7.5.md](docs/implementation/R7.5.md) |
| **R8.1** Live DataHive staging cutover & 100-study validation | Complete (10 Dec 2026) | [docs/implementation/R8.1.md](docs/implementation/R8.1.md) |
| **R8.2** Production `systemd` stack, backups, alerts & testnet rollout | Complete (12 Dec 2026) | [docs/implementation/R8.2.md](docs/implementation/R8.2.md) |
| **R8.3** Production DataHive cutover & mainnet launch | Next | [docs/implementation-plan.md](docs/implementation-plan.md) |

## Quickstarts

### Miner SDK

See [docs/miners.md](docs/miners.md) for full details.

```bash
pip install "radiant-subnet[sdk] @ git+https://github.com/RADiant-subnet/RADiant-subnet"
modal setup
cp -r radiant_sdk/reference_miner my-miner && cp my-miner/.env.template my-miner/.env
radiant-sdk prepare my-miner --out build
radiant-sdk validate build/solution.zip --campaign testnet-cxr-01 --api-url https://api.joinradiant.app
radiant-sdk submit build/solution.zip --campaign testnet-cxr-01 --wait 300

# Fork any revealed submission:
radiant-sdk prepare --from sha256:<hash> --campaign testnet-cxr-01 --api-url https://api.joinradiant.app --out my-fork
```

### Auditor Validator (non-owner)

See [docs/validators.md](docs/validators.md#1-running-an-auditor-validator) for prerequisites and full background-process instructions (`nohup`, `systemd` user service, and `pm2`).

```bash
uv sync --python 3.12 --frozen --extra chain

# One-off pre-flight dry-run check (testnet)
.venv/bin/python -m scripts.auditor \
  --api-url https://api.joinradiant.app \
  --network test \
  --netuid 292 \
  --once --dry-run

# End-to-end live check (requires at least one settled round when --require-ordinal-route is passed)
uv run --extra chain python -m scripts.auditor_e2e \
  --api-url https://api.joinradiant.app \
  --network test \
  --netuid 292 \
  --burn-uid 16 \
  --check-metagraph \
  --require-ordinal-route

# Run continuously in the background every 360 blocks with nohup
# (on mainnet `finney`, replace --burn-uid 16 with --burn-hotkey <owner-hotkey>)
mkdir -p ~/.local/state/radiant
nohup .venv/bin/python -u -m scripts.auditor \
  --api-url https://api.joinradiant.app \
  --network test \
  --netuid 292 \
  --burn-uid 16 \
  --wallet-name <your-wallet> \
  --wallet-hotkey <your-hotkey> \
  --state-file ~/.local/state/radiant/auditor-state.json \
  --interval-blocks 360 \
  < /dev/null >> ~/.local/state/radiant/auditor.log 2>&1 &
echo $! > ~/.local/state/radiant/auditor.pid
tail -f ~/.local/state/radiant/auditor.log
```

### Production Owner Validator (`systemd` + Neon + Hippius S3)

Follow the complete step-by-step rollout guide in [docs/validators.md](docs/validators.md#2-operating-the-owner-validator) (and [ops/README.md](ops/README.md) for upgrades, logs, and Day-2 operations):

1. **Configure and verify `.env`** (`./scripts/init_env.sh`, Neon Postgres via API or direct URL — never create `radiant_*` roles in the Neon Console — plus DataHive, Modal, S3, HF, and optional alert webhook credentials) and run the Neon/DataHive pre-launch checks ([Environment Setup](docs/validators.md#environment-setup-env--neon-postgres)).
2. **Install prerequisites & `systemd` units** (`postgresql-client-18`, `uv`, Caddy, `rsync`, and `sudo ./ops/install_systemd.sh`), disable swap, and mount `tmpfs` scratch directories ([Stand Up the Full Isolated `systemd` Stack](docs/validators.md#stand-up-the-full-isolated-systemd-stack)).
3. **Bootstrap all nine `0600` `/etc/radiant/*.env` files** (`admin`, `api`, `watcher`, `worker`, `round-worker`, `weights`, `backup`, `alerts`, `caddy`) via `scripts.bootstrap_systemd_env`, and regenerate **only** `coldkeypub.txt` + `hotkey` for `radiant-weights` with `btcli` (never place the private coldkey on the host).
4. **Migrate, provision S3, seed & open a campaign, start all services & timers** (`radiant-{api,watcher,worker,round-worker,weights}`, `radiant-usage-audit.timer`, `radiant-db-backup.timer`, `caddy`), and verify end-to-end with `scripts/r8_2_exit_gate.sh` (plus optional Vercel API redirect/proxy setup in [docs/validators.md](docs/validators.md#optional-fronting-or-redirecting-the-validator-api-via-a-vercel-app)).

### Local Development & Tests (`docker-compose` is dev/CI only)

```bash
uv sync --python 3.12 --frozen --extra validator --extra chain --extra sdk --extra r0 --extra dev
uv run pytest

# Local dev stack (Postgres 17 + MinIO + Adminer + API/watcher/worker):
scripts/init_env.sh
docker compose up -d --build
# Optional local profiles:
docker compose --profile rounds --profile weights up -d
```

Exit gates: `scripts/r1_exit_gate.sh` through `scripts/r7_exit_gate.sh` (`r5`–`r7` default to Neon when `.env.r45` has `NEON_API_KEY`, or pass `--docker` for throwaway local Postgres), plus `scripts/r8_1_exit_gate.sh` (staging cutover) and `scripts/r8_2_exit_gate.sh` (live `systemd` host verification — see [docs/validators.md](docs/validators.md#2-operating-the-owner-validator)).
