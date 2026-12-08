# RADiant subnet

RADiant is a campaign-based Bittensor subnet for chest X-ray classifiers. Miners
submit zipped solutions that subclass a per-campaign base class; the owner
validator gates, builds, and evaluates them in isolated offline Modal sandboxes
on studies fetched live from the DataHive API, scores them on quality, speed,
and cost in rounds, reveals every evaluated submission after its reveal delay,
and sets decaying leader emissions on chain.

## Documentation

- **Miners:** [docs/miners.md](docs/miners.md) — prerequisites, `radiant-sdk` workflow (`prepare`, `validate`, `submit`, `status`, `prepare --from`), solution contract, and reveal rules.
- **Public API Reference (Frontend & Miners):** [docs/api-reference.md](docs/api-reference.md) — complete HTTP API specification, TypeScript interfaces, rate limits, reason codes, and miner website page-to-endpoint guide.
- **Validators (auditors & owner):** [docs/validators.md](docs/validators.md) — running an auditor validator (`scripts/auditor.py`), owner validator architecture, secret boundaries, and operator CLIs.
- **Production Operations:** [ops/README.md](ops/README.md) — native `systemd` + Caddy deployment backed by Neon Postgres and Hippius S3 (portable across Hippius AMD SEV-SNP Confidential VMs, regular cloud VMs, and bare-metal).
- **Implementation Plan & Launch Checklist:** [docs/implementation-plan.md](docs/implementation-plan.md), [TODO.md](TODO.md), and phase reports in `docs/implementation/R0.md`–`R7.5.md`.

## Architecture

Five isolated services share one Postgres database (**Neon Postgres** in production, local Postgres 17 in dev/CI), each running with its own OS user, least-privilege SQL role, and scoped environment file:

```text
               miners & auditors: chain commitments, HTTPS API, S3 bucket
                                          |
                 Caddy  ->  api   (radiant_api role + S3 creds only; no Modal/HF/DataHive/wallet)
                                          |
   watcher  --  worker  --  round-worker (+ usage-audit timer)  --  weights      psql (radiant_readonly)
      \           |                  |                                |
       \----------┴------ Neon Postgres (prod) / local Postgres ------┴----------/
    chain (subtensor)    Modal + HF pins    DataHive + Modal Volumes   set_weights (hotkey)
```

- **`api`** (`api.server:app`) — public campaign, upload presign, submission status/logs, leader, reveal, and `/v1/weights` endpoints.
- **`watcher`** (`worker.watcher`) — syncs the metagraph (`registered_hotkeys`), verifies on-chain fee proofs and commitments, and enqueues pending submissions.
- **`worker`** (`worker`) — runs gates g0–g9 (static checks, obfuscation scan, HF download & `.env` stripping, duplicate check, killable Modal image build, offline qualification, private HF pin), reaps orphaned uploads, and sweeps due submission reveals (publishing verified stripped zips to S3 and flipping HF pins to public).
- **`round-worker`** (`worker.round_job` + `radiant-usage-audit.timer`) — triggers rounds within `MAX_ROUNDS_PER_24H`, fetches live DataHive studies into RAM scratch, strips labels into Postgres, uploads label-free `uint16` `.npy` arrays to an ephemeral read-only Modal Volume, runs isolated offline sandboxes with external host timing, computes quality/speed/cost outside the sandbox, updates `leader_history`, reports `/feedback`, tears down the Volume, and audits `/usage` daily.
- **`weights`** (`weights.loop`) — computes linear-decay leader emissions across open campaigns (with residual burned to `RADIANT_BURN_UID`), persists `weight_sets`, and submits `bt.SetWeights` every 360 blocks.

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
| **R8** DataHive staging/prod cutover & rollout | Next | [docs/implementation-plan.md](docs/implementation-plan.md) |

## Quickstarts

### Miner SDK

See [docs/miners.md](docs/miners.md) for full details.

```bash
pip install "radiant-subnet[sdk] @ git+https://github.com/tripathiarpan20/RADiant-subnet"
modal setup
cp -r radiant_sdk/reference_miner my-miner && cp my-miner/.env.template my-miner/.env
radiant-sdk prepare my-miner --out build
radiant-sdk validate build/solution.zip --campaign testnet-cxr-01 --api-url https://api.radiant.example
radiant-sdk submit build/solution.zip --campaign testnet-cxr-01 --wait 300

# Fork any revealed submission:
radiant-sdk prepare --from sha256:<hash> --campaign testnet-cxr-01 --api-url https://api.radiant.example --out my-fork
```

### Auditor Validator (non-owner)

See [docs/validators.md](docs/validators.md) for full details.

```bash
uv sync --python 3.12 --frozen --extra chain
uv run python -m scripts.auditor --api-url https://api.radiant.example --once --dry-run
uv run python -m scripts.auditor --api-url https://api.radiant.example --wallet-name <wallet> --wallet-hotkey <hotkey>
```

### Production Owner Validator (`systemd` + Neon + Hippius S3)

See [ops/README.md](ops/README.md) and [docs/validators.md](docs/validators.md).

```bash
sudo ./ops/install_systemd.sh
# Fill /etc/radiant/{admin,api,watcher,worker,round-worker,weights,caddy}.env
# Run migrations & 6-role Neon setup, seed a campaign, then start all services.
```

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

Exit gates: `scripts/r1_exit_gate.sh` through `scripts/r7_exit_gate.sh` (`r5`–`r7` default to Neon when `.env.r45` has `NEON_API_KEY`, or pass `--docker` for throwaway local Postgres).
