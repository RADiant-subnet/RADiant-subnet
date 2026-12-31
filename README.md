```text
     .  *  .        ____       _      ____    _                   _
   *  \ | /  *     |  _ \     / \    |  _ \  (_)   __ _   _ __   | |_
  --- ( + ) ---    | |_) |   / _ \   | | | | | |  / _` | | '_ \  | __|
   *  / | \  *     |  _ <   / ___ \  | |_| | | | | (_| | | | | | | |_
     '  *  '       |_| \_\ /_/   \_\ |____/  |_|  \__,_| |_| |_|  \__|
```

# RADiant — Decentralized Radiology AI on Bittensor

RADiant is a campaign-based Bittensor subnet for **clinical radiology AI** — and it is **built to be AI-agent mineable out of the box**. Miners (human or AI coding agents via [`radiant_sdk/AGENTS.md`](radiant_sdk/AGENTS.md)) submit self-contained Python models with `safetensors` weights pinned on Hugging Face instead of self-reported predictions. The validator gates, builds, and executes every contender inside **offline Modal GPU or CPU-only sandboxes** against fresh clinical studies drawn live from the **DataHive API**, scores them on **clinical quality, speed, and compute cost**, reveals every evaluated submission after a short delay so humans and agents can fork and compound on winning architectures, and emits decaying on-chain rewards to each campaign's crown holder.

> **Testnet live on Bittensor Subnet 706 (`test`)** · Dashboard: [`joinradiant.app/dashboard`](https://www.joinradiant.app/dashboard) · Public API: `https://api.joinradiant.app` · **Whitepaper:** [`radiant-whitepaper.pdf`](docs/whitepaper/radiant-whitepaper.pdf) · **Agent Mining Guide:** [`radiant_sdk/AGENTS.md`](radiant_sdk/AGENTS.md)

---

## Participate

- **AI Coding Agents (Agentic Mining)** can mine RADiant end-to-end — installing `radiant-sdk`, inspecting live campaigns and leader scorecards, safely forking revealed leaders, building & validating models on Modal, and pausing for human confirmation before spending TAO/testTAO. Point your agent directly at **[`radiant_sdk/AGENTS.md`](radiant_sdk/AGENTS.md)**.
- **Miners** build and submit radiology models with `radiant-sdk`, or fork revealed leaders to push clinical performance higher. Start with [docs/miners.md](docs/miners.md) and [radiant_sdk/docs/miner-resources.md](radiant_sdk/docs/miner-resources.md).
- **Auditor Validators** keep emissions honest by independently recomputing scores, decay, and burn allocation bit-for-bit from public round evidence — **no GPUs, Modal account, or DataHive key required**. Start with [docs/validators.md](docs/validators.md#1-running-an-auditor-validator).
- **Owner Validator Operators** run the isolated five-service evaluation stack (`systemd` + Caddy + Neon Postgres + Hippius S3 + Modal). Start with [docs/validators.md](docs/validators.md#2-operating-the-owner-validator) and [ops/README.md](ops/README.md).

---

## Table of Contents

- [How It Works](#how-it-works)
- [Architecture Overview](#architecture-overview)
- [Scoring & Incentives](#scoring--incentives)
- [Prerequisites](#prerequisites)
- [Quickstarts](#quickstarts)
  - [Mine with an AI Coding Agent (`radiant_sdk/AGENTS.md`)](#mine-with-an-ai-coding-agent-radiant_sdkagentsmd)
  - [Miner (`radiant-sdk`)](#miner-radiant-sdk)
  - [Auditor Validator (No GPUs Required)](#auditor-validator-no-gpus-required)
  - [Owner Validator (Production Stack)](#owner-validator-production-stack)
  - [Local Development & Tests](#local-development--tests)
- [Public API Highlights](#public-api-highlights)
- [Repository Layout](#repository-layout)
- [Roadmap & Status](#roadmap--status)
- [Documentation](#documentation)

---

## How It Works

1. **Campaign Manifest Published** — Each campaign defines target clinical labels, allowed GPUs/resources, scoring weights, batch cadence, and reveal rules under an immutable manifest hash.
2. **Miner Prepares & Validates Locally** — Miners subclass the campaign's base class (e.g. `radiant_sdk.models.v1:ChestXRayClassifier`), pin `safetensors` weights on Hugging Face, and run `radiant-sdk validate` to verify the exact same gates and offline Modal qualification the validator enforces.
3. **Upload, Fee & On-Chain Commit** — `radiant-sdk submit` uploads the solution zip to presigned S3 storage, pays the campaign submission fee, and commits the code hash on chain.
4. **Automated Gating (`g0`–`g9`)** — The owner validator runs static and obfuscation checks, unpacks untrusted zips inside an isolated Modal sandbox, downloads & pins `safetensors` weights privately (stripping `.env`), builds a locked Modal image, and runs offline qualification.
5. **Batched Live Evaluation Rounds** — Once `round_size` challengers queue (default `10`, or after `36h` wait, capped at `MAX_ROUNDS_PER_24H`), the validator draws fresh studies live from DataHive into RAM-only `tmpfs`, strips labels and metadata into Postgres and 16-bit grayscale `.png` files, mounts that label-free ephemeral Modal Volume read-only **exclusively** into a lightweight CPU Coordinator Sandbox, streams 3 independently shuffled single-image `/inference` passes concurrently to **3 fresh Miner Sandboxes** (zero `/inputs` mount, deny-all egress), scores quality/speed/cost outside the sandbox, reports `/feedback`, and destroys the Volume.
6. **Decaying Emissions & Open Reveal** — The crown holder earns linearly decaying on-chain weight every 360 blocks (residual burned). After the reveal delay (default `48h`), every evaluated submission's stripped code zip and pinned HF weights flip public so anyone can inspect, audit, or fork them (`radiant-sdk prepare --from`).

---

## Architecture Overview

```text
┌───────────────────────────────────┐       ┌──────────────────────────────────┐
│              MINERS               │       │           DATAHIVE API           │
│  • radiant-sdk prepare / validate │       │  • Live clinical radiology data  │
│  • Zip code + safetensors on HF   │       │  • Stratified per-round draws    │
│  • Pay fee + commit hash on-chain │       │  • Zero-retention RAM staging    │
└─────────────────┬─────────────────┘       └────────────────┬─────────────────┘
                  │  HTTPS API + S3 + Chain                  │  Live draw (tmpfs)
                  ▼                                          ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                 OWNER VALIDATOR  (5 Isolated systemd Services)               │
├──────────────────────────────────────────────────────────────────────────────┤
│  api          Caddy TLS · public REST API · rate-limited · S3 creds only     │
│  watcher      Metagraph sync · fee proof & on-chain commitment intake        │
│  worker       Gates g0–g9 · Modal zip gate/build/qualify · 48h open reveal   │
│  round-worker tmpfs RAM draw · label-free Modal Volume · offline GPU scoring │
│  weights      Decaying leader emissions · burn residual · set_weights / 360  │
├──────────────────────────────────────────────────────────────────────────────┤
│  State: Neon Postgres (6 least-privilege roles) · Hippius S3 · Modal T4/L40S │
└─────────────────┬──────────────────────────────────────────┬─────────────────┘
                  │  /v1/weights + /evidence                 │  bt.SetWeights
                  ▼                                          ▼
┌───────────────────────────────────┐       ┌──────────────────────────────────┐
│        AUDITOR VALIDATORS         │       │       BITTENSOR BLOCKCHAIN       │
│  • Zero GPUs / DataHive / Modal   │──────▶│  • Subnet 706 (test) / Finney    │
│  • Recomputes AUROC, F2, decay    │       │  • Commitments & fee proofs      │
│  • Verifies weights bit-for-bit   │       │  • Alpha emissions & burn UID    │
└───────────────────────────────────┘       └──────────────────────────────────┘
```

### Isolated Core Services

Five core services share one Postgres database (**Neon Postgres** in production, local Postgres 17 in dev/CI), each running under its own OS user, least-privilege SQL role, and `0600` environment file:

| Service | Entrypoint | Responsibility & Secret Scope |
| :--- | :--- | :--- |
| **`api`** | `api.server:app` | Public campaign, upload presign, submission status/logs, rounds/reports/evidence, leader, reveal, and `/v1/weights` endpoints ([Public API Endpoints](docs/validators.md#public-api-endpoints)). Holds only `radiant_api` DB role + S3 creds (no Modal/HF/DataHive/wallet). |
| **`watcher`** | `worker.watcher` | Syncs the Bittensor metagraph (`registered_hotkeys`), verifies on-chain fee proofs and commitments, and enqueues pending submissions. |
| **`worker`** | `worker` | Runs gates `g0`–`g9` (static & obfuscation checks, Modal-sandboxed zip gate/unpack, HF download & `.env` stripping, duplicate check, killable Modal image build, offline qualification, private HF pin across phase-scoped Modal Apps), reaps orphaned uploads, and sweeps due reveals (publishing verified stripped zips to S3 and flipping HF pins to public). |
| **`round-worker`** | `worker.round_job` + `radiant-usage-audit.timer` | Triggers rounds within `MAX_ROUNDS_PER_24H`, stages live DataHive studies in `tmpfs`-backed RAM scratch (swap disabled; see [Data Isolation Guarantees](docs/validators.md#data-isolation-guarantees)), strips labels into Postgres, uploads metadata-stripped 16-bit grayscale `.png` files to an ephemeral Modal Volume mounted read-only **only** into the CPU Coordinator Sandbox, evaluates contenders across 3 fresh single-image `/inference` Miner Sandboxes (zero `/inputs` mount) with external host timing, computes quality/speed/cost outside the sandbox, updates `leader_history`, reports `/feedback`, tears down the Volume, and audits `/usage` daily. |
| **`weights`** | `weights.loop` | Computes linear-decay leader emissions across open campaigns (residual burned to `RADIANT_BURN_UID`), persists `weight_sets`, and submits `bt.SetWeights` every 360 blocks. Holds only `coldkeypub.txt` + `hotkey` — never the private coldkey. |

Companion operational units handle daily off-Neon `pg_dump` backups (`radiant-db-backup.timer` under `radiant-backup` / `radiant_readonly`) and `OnFailure` webhook alerting (`radiant-alert@.service` under `radiant-alert`). See the full [Service & Secret Isolation Matrix](docs/validators.md#service--secret-isolation-matrix).

---

## Scoring & Incentives

Every round evaluates queued challengers head-to-head against the current campaign leader on the **exact same fresh DataHive draw** (default `100` studies). Failed or timed-out sandboxes score `0.0` and never distort speed or cost baselines.

Under the default **`weighted_quality_speed_cost_v2`** rule, speed and cost credit are **quality-gated by `Q`**:

```text
Final Score = Q × (0.70 + 0.15 × Speed (S) + 0.15 × Cost (C))
            = 0.70 × Q + Q × (0.15 × S + 0.15 × C)
```

Because `S` and `C` are clamped to `[0, 1]`, `Q` acts as an upper bound (`Final Score <= Q`): the fastest, cheapest qualified entry retains 100% of `Q`, slower/pricier entries are discounted down toward `0.70 × Q`, and a `Q = 0` predictor always scores `0.0`. *(Historical `weighted_quality_speed_cost_v1` rounds used additive `0.70 × Q + 0.15 × S + 0.15 × C` and remain bit-for-bit auditable.)*

| Component | Weight (`002` / Default) | How It Is Computed |
| :--- | :---: | :--- |
| **Quality (`Q`)** | **90%** / **70%** (base) | Two-factor clinical score combining **AUROC / partial AUROC (`pAUROC(max_fpr)`) + chance-adjusted (and optionally prevalence-adjusted) F2-beta**, with optional healthy-stratified negative weighting (`healthy_negative_weight`) — all pinned in the campaign manifest's `scoring_rule` and computed from predictions rounded to 3 decimals for bit-for-bit auditing. Each eligible label passes through parabolic S-curves `q(m)` (`lower_curvature`, `curvature`) before intra-label metric blending (`metric_aggregation`: `geometric` on `testnet-cxr-002`, `arithmetic` legacy) and cross-label aggregation (`label_aggregation`: `geometric` or `arithmetic`), so every pathology counts equally and uncalibrated, constant, or random predictors score `0.0`. |
| **Speed (`S`)** | **5%** / **15%** (× `Q`) | Relative external sandbox wall time (`log_ratio`: `1.0` when `t_i <= min_t`, else `1 / (1 + ln(t_i / min_t))` on `testnet-cxr-002`; or `clamp(min_t / t_i, 0, 1)` default), measured by the validator host outside the container (covering cold-start imports, model load, and inference). Under `v2`, `min(t)` is anchored only on qualified survivors (and within `ref_Q - anchor_quality_margin` when configured). |
| **Cost (`C`)** | **5%** / **15%** (× `Q`) | Relative USD compute cost (`log_ratio`: `1.0` when `c_i <= min_c`, else `1 / (1 + ln(c_i / min_c))`; or linear `clamp(min_c / c_i, 0, 1)`), priced from locked Modal Sandbox GPU/CPU/RAM rates (live at `GET /v1/pricing`) multiplied by external wall time, anchored on the same competitive quality pool. |

See **[docs/incentive_mechanism.md](docs/incentive_mechanism.md)** for the full mathematical breakdown, timing/pricing details, and parabolic AUROC / F2 quality-curve graphs.

### Crown Takeover, Decaying Emissions & Open Reveals

- **Crown quality floor (`min_crown_quality`):** Under `weighted_quality_speed_cost_v2`, a challenger must meet the campaign's manifest-pinned `min_crown_quality` (e.g. **`0.40`** on `testnet-cxr-002`, **`0.25`** default; check each campaign's `scoring_rule`) to claim a vacant crown or overtake an incumbent.
- **Two-path overtake margin & clinical gate:** When `min_overtake_pauroc_gain` is pinned (**`+0.05`** capped at **`70%`** remaining `1 - pAUROC` error reduction via `min_overtake_error_reduction = 0.7`, with `clinical_overtake_quality_only = true`, on campaigns seeded from the current `testnet-cxr-002` fixture; `+0.025` without error-reduction cap on campaigns seeded from the previous fixture; the rule that applies is always the one pinned in `scoring_rule`, returned by `GET /v1/campaigns/{id}`), a qualifying challenger overtakes a seated leader by clearing either **Path 1 (Clinical Upgrade):** strictly improving overall quality (`Q > leader.Q` when `clinical_overtake_quality_only = true`, otherwise `Final Score > leader × (1 + overtake_epsilon)` with `Q >= leader.Q`) and strictly positive `Δmean_pAUROC > 0` with `Δmean_pAUROC >= min(min_overtake_pauroc_gain, min_overtake_error_reduction × (1 - leader.mean_pAUROC))`, **or Path 2 (Quantization / Efficiency Upgrade, when `efficiency_overtake` is configured):** beating `leader.Final Score × (1 + overtake_epsilon)` (**`+3%`** on `testnet-cxr-002`, default **`+1%`**) with `>= 2×` faster or `>= 2×` cheaper, `ΔQ >= -0.003`, `Δmean_pAUROC >= -0.003`, and per-label `ΔpAUROC_l >= -0.005` and `Δq_l >= -0.015` on every eligible label.
- **Linear emission decay:** Each open campaign's crown holder earns a weight share that decays linearly from **`10%`** (`start_weight = 0.10`) down to **`2%`** (`floor_weight = 0.02`) over **`28,800` blocks** (~4 days). Defending the crown does not reset the decay clock, keeping pressure on continual clinical improvement.
- **Burn residual:** Any unallocated weight (`1.0 - sum(leader_weights)`) — including vacant, seed, or deregistered crowns — is burned to `RADIANT_BURN_UID`.
- **Delayed open-source reveal:** Every evaluated submission is revealed after its first settled round (default **`48 hours`**, or faster if the round leader sits below the campaign's `fast_reveal_quality_threshold`). Once revealed, its `.env`-stripped zip and validator-pinned HF weights stay public permanently.

---

## Prerequisites

| Role | Requirements |
| :--- | :--- |
| **Miner** | Python 3.12+, [`uv`](https://docs.astral.sh/uv/), a [Modal](https://modal.com) account (`modal setup`), a [Hugging Face](https://huggingface.co) account (for `safetensors` weights), and a Bittensor wallet registered on subnet `706` (`test`) |
| **Auditor Validator** | Python 3.12+, [`uv`](https://docs.astral.sh/uv/), and a registered validator hotkey (`coldkeypub.txt` + unencrypted `hotkey` only). **No GPUs, Modal, or DataHive credentials needed.** |
| **Owner Validator** | Linux host (Ubuntu 24.04 / Debian 12+ / Hippius AMD SEV-SNP CVM), `postgresql-client-18`, `uv`, Caddy, `rsync`, swap disabled + `tmpfs` scratch mounts, plus Neon Postgres, Hippius S3, DataHive, Modal, and HF credentials |

---

## Quickstarts

### Mine with an AI Coding Agent (`radiant_sdk/AGENTS.md`)

RADiant ships a dedicated agent playbook at **[`radiant_sdk/AGENTS.md`](radiant_sdk/AGENTS.md)** (bundled inside the `radiant-sdk` package) so coding agents like Claude Code, Codex, or Cursor can run the entire mining loop for you:

```text
Read radiant_sdk/AGENTS.md and get me from zero to a validated submission on RADiant:
inspect open campaigns and revealed leaders, run the Modal sanity check, and pause before
spending any TAO/testTAO.
```

What [`radiant_sdk/AGENTS.md`](radiant_sdk/AGENTS.md) enables out of the box:

- **Zero-to-validated automation:** Installs `radiant-sdk`, queries live campaigns/pricing/scorecards via API & CLI, guides Modal (`$30/mo` free Starter credits) and read-only HF token setup, and validates in Modal's offline GPU sandbox.
- **Compounding on revealed winners:** Programmatically inspects per-label AUROC/F2 bottlenecks, reads build & qualification logs, and forks revealed top submissions with `radiant-sdk prepare --from`.
- **Built-in safety & security guardrails:** Never runs a live `submit` or spends TAO/testTAO without explicit user confirmation, keeps secrets out of `solution.zip`, and enforces strict prompt-injection & offline-sandbox rules when inspecting untrusted forked code.

### Miner (`radiant-sdk`)

Package, validate, and submit a radiology model — or fork any revealed winner. See [docs/miners.md](docs/miners.md) for the full workflow, solution contract, and reason codes.

```bash
# 1. Install the SDK and authenticate Modal
pip install "radiant-subnet[sdk] @ git+https://github.com/RADiant-subnet/RADiant-subnet"
modal setup

# 2. Copy the reference miner and prepare solution.zip
cp -r "$(python -c 'import radiant_sdk, pathlib; print(pathlib.Path(radiant_sdk.__file__).parent / "reference_miner")')" my-miner
# (from a repo clone, you can also run: cp -r radiant_sdk/reference_miner my-miner)
cp my-miner/.env.template my-miner/.env
radiant-sdk prepare my-miner --out build

# 3. Check open campaigns and validate locally + on Modal against the live campaign manifest
curl -s "https://api.joinradiant.app/v1/campaigns?include_drafts=false"
radiant-sdk validate build/solution.zip \
  --campaign testnet-cxr-002 \
  --api-url https://api.joinradiant.app

# 4. Upload, pay campaign fee, commit on-chain, and follow intake
radiant-sdk submit build/solution.zip --campaign testnet-cxr-002 --wait 300

# 5. Fork any revealed submission into a clean workspace
radiant-sdk prepare --from sha256:<hash> \
  --campaign testnet-cxr-002 \
  --api-url https://api.joinradiant.app \
  --out my-fork
```

### Auditor Validator (No GPUs Required)

Verify every round's clinical scores, decay curve, and burn allocation independently and set weights every 360 blocks. See [docs/validators.md](docs/validators.md#1-running-an-auditor-validator) for `systemd` user service and `pm2` setups.

```bash
git clone https://github.com/RADiant-subnet/RADiant-subnet.git
cd RADiant-subnet
uv sync --python 3.12 --frozen --extra chain

# One-off pre-flight dry-run check (testnet)
.venv/bin/python -m scripts.auditor \
  --api-url https://api.joinradiant.app \
  --network test \
  --netuid 706 \
  --once --dry-run

# End-to-end live verification (requires >=1 settled round when --require-ordinal-route is passed)
uv run --extra chain python -m scripts.auditor_e2e \
  --api-url https://api.joinradiant.app \
  --network test \
  --netuid 706 \
  --check-metagraph \
  --require-ordinal-route

# Run continuously in the background every 360 blocks with nohup
# (on mainnet `finney`, pass --burn-hotkey <owner-hotkey>)
mkdir -p ~/.local/state/radiant
nohup .venv/bin/python -u -m scripts.auditor \
  --api-url https://api.joinradiant.app \
  --network test \
  --netuid 706 \
  --wallet-name <your-wallet> \
  --wallet-hotkey <your-hotkey> \
  --state-file ~/.local/state/radiant/auditor-state.json \
  --interval-blocks 360 \
  < /dev/null >> ~/.local/state/radiant/auditor.log 2>&1 &
echo $! > ~/.local/state/radiant/auditor.pid
tail -f ~/.local/state/radiant/auditor.log
```

### Owner Validator (Production Stack)

Follow the complete production rollout guide in [docs/validators.md](docs/validators.md#2-operating-the-owner-validator) and Day-2 operations in [ops/README.md](ops/README.md):

1. **Configure and verify `.env`** — Run `./scripts/init_env.sh`, wire Neon Postgres (via API or direct URL — never create `radiant_*` roles in the Neon Console), DataHive, Modal, Hippius S3, HF, and optional alert webhooks, then run the pre-launch checks ([Environment Setup](docs/validators.md#environment-setup-env--neon-postgres)).
2. **Install host prerequisites & `systemd` units** — Install `postgresql-client-18`, `uv`, Caddy, and `rsync`, run `sudo ./ops/install_systemd.sh`, disable swap, and mount `tmpfs` scratch directories ([Stand Up the Full Isolated `systemd` Stack](docs/validators.md#stand-up-the-full-isolated-systemd-stack)).
3. **Bootstrap scoped credentials** — Generate all nine `0600` `/etc/radiant/*.env` files (`admin`, `api`, `watcher`, `worker`, `round-worker`, `weights`, `backup`, `alerts`, `caddy`) with `scripts.bootstrap_systemd_env`, and place **only** `coldkeypub.txt` + `hotkey` for `radiant-weights` (never the private coldkey).
4. **Migrate, seed, start & verify** — Run migrations, provision S3, seed & open a campaign, start all services and timers (`radiant-{api,watcher,worker,round-worker,weights}`, `radiant-usage-audit.timer`, `radiant-db-backup.timer`, `caddy`), and pass `scripts/r8_2_exit_gate.sh` (plus optional Vercel API redirect/proxy setup in [docs/validators.md](docs/validators.md#optional-fronting-or-redirecting-the-validator-api-via-a-vercel-app)).

### Local Development & Tests

> `docker-compose.yml` is for local development and CI only; production runs natively under `systemd` + Caddy.

```bash
uv sync --python 3.12 --frozen --extra validator --extra chain --extra sdk --extra r0 --extra dev
uv run pytest

# Local dev stack (Postgres 17 + MinIO + Adminer + API / watcher / worker)
scripts/init_env.sh
docker compose up -d --build

# Optional local profiles for rounds and weight setting
docker compose --profile rounds --profile weights up -d
```

<details>
<summary>Exit gate verification scripts (<code>r1</code>–<code>r8_2</code>)</summary>

- `scripts/r1_exit_gate.sh` through `scripts/r7_exit_gate.sh` validate each subsystem (`r5`–`r7` default to Neon when `.env.r45` has `NEON_API_KEY`; pass `--docker` for throwaway local Postgres).
- `scripts/r8_1_exit_gate.sh` runs the live DataHive staging cutover & 100-study validation gate.
- `scripts/r8_2_exit_gate.sh` verifies a live production `systemd` host end-to-end (preflight, `radiant_readonly` backup + restore drill, and bit-for-bit auditor verification — see [docs/validators.md](docs/validators.md#2-operating-the-owner-validator)).

</details>

---

## Public API Highlights

Base URL (testnet): `https://api.joinradiant.app` — see [docs/api-reference.md](docs/api-reference.md) for all 22 endpoints, schemas, rate limits, and reason codes.

| Endpoint | Used By | Purpose |
| :--- | :--- | :--- |
| `GET /v1/info` | All | Validator network, netuid, active pricing version, and health metadata |
| `GET /v1/campaigns` | All | List active/upcoming/closed campaigns, labels, hardware limits, and fees |
| `GET /v1/pricing` | Miners / Auditors | Locked Modal Sandbox GPU, CPU, and RAM cost schedule |
| `POST /v1/uploads/solution` | Miners | Request a presigned S3 upload URL (registered hotkeys only) |
| `GET /v1/campaigns/{id}/rounds` | All | Queue depth, trigger thresholds, and settled round history |
| `GET /v1/campaigns/{id}/rounds/{ordinal}/evidence` | Auditors | Full per-study predictions & ground-truth labels for bit-for-bit verification |
| `GET /v1/campaigns/{id}/submissions/{sha256}/solution` | Miners | Reveal status, countdown, HF pin link, and verified zip download URL |
| `GET /v1/weights` | Auditors | Latest owner weight vector, per-campaign decay breakdown, and burn share |

---

## Repository Layout

```text
RADiant-subnet/
├── api/                 # FastAPI public HTTP server & response cache
├── build/               # Modal zip gate, image builder, and HF repo pinning
├── campaign/            # Campaign manifest schemas, fees, visibility & seeding CLIs
├── chain/               # Bittensor RPC, commitment/payment verification & weight tx
├── data/                # DataHive client, stratified draw, tmpfs Volume & usage audit
├── db/                  # SQL migrations and least-privilege role setup
├── gate/                # Submission gate contract definitions
├── ops/                 # Production systemd units, Caddyfile, deploy & alert scripts
├── radiant_sdk/         # Installable miner SDK (AGENTS.md, CLI, base class, harness, reference miner)
├── round/               # Round creation, AUROC/F2 quality scoring, ranking & runner
├── sandbox/             # Offline Modal GPU sandbox runner & locked pricing schedules
├── scripts/             # Auditor daemon, E2E checks, backups, preflight & exit gates
├── storage/             # S3/Hippius presign & verified artifact helpers
├── weights/             # Decaying leader emissions calculator & 360-block loop
├── worker/              # Watcher, gating pipeline, round worker & upload reaper
└── docs/                # Miner, validator, API, campaign launch & implementation docs
```

---

## Roadmap & Status

**Current phase:** `R0`–`R8.2` are complete and verified live on Bittensor testnet (`netuid 706`). Next milestone: **`R8.3` — Production DataHive cutover & Bittensor mainnet (`finney`) launch**.

<details>
<summary>Full implementation milestone log (R0 – R8.3)</summary>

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
| **R8.3** Production DataHive cutover & mainnet launch | Cutover prep ready (live cutover pending) | [docs/implementation/R8.3.md](docs/implementation/R8.3.md) |

</details>

---

## Documentation

- **Incentive Mechanism & Scoring Guide:** [docs/incentive_mechanism.md](docs/incentive_mechanism.md) — dedicated deep dive into `weighted_quality_speed_cost_v2`, external wall-clock timing & Modal Sandbox pricing (`/v1/pricing`), McClish `pAUROC(0.30)`, prevalence- & chance-adjusted `F2`, parabolic S-curves (with graphs), geometric label aggregation, and crown emissions.
- **Round Execution & Sandbox Isolation Architecture:** [docs/round-execution-architecture.md](docs/round-execution-architecture.md) — full architecture diagram, Option B pure-stdlib netns bridge (`radiant_sdk/bridge.py`), Coordinator-only external timing/drift checks, `g2`/`g5`/`g7`/`g9` build/pin hardening, and fault-attribution matrix.
- **Technical Whitepaper:** [docs/whitepaper/radiant-whitepaper.pdf](docs/whitepaper/radiant-whitepaper.pdf) ([TeX source](docs/whitepaper/radiant-whitepaper.tex)) — full technical specification of RADiant's decentralised radiology hill-climbing protocol, scoring curves, emission decay, data isolation, and auditor verification.
- **AI Agent Mining Playbook:** [radiant_sdk/AGENTS.md](radiant_sdk/AGENTS.md) — end-to-end runbook and security guardrails for AI coding agents to mine RADiant autonomously with `radiant-sdk`.
- **Miners Guide:** [docs/miners.md](docs/miners.md) — prerequisites, `radiant-sdk` workflow (`prepare`, `validate`, `submit`, `status`, `prepare --from`), solution contract, and reveal rules.
- **Miner Modeling Resources:** [radiant_sdk/docs/miner-resources.md](radiant_sdk/docs/miner-resources.md) — public radiology datasets, 16-bit preprocessing notes, MONAI, and vision-language modeling pointers.
- **Validators Guide (Auditors & Owner):** [docs/validators.md](docs/validators.md) — auditor validator setup (`nohup`, `systemd`, `pm2`), owner validator `.env`/Neon/DataHive rollout, secret isolation matrix, operator CLIs, round cadence, and data isolation guarantees.
- **Public API Reference:** [docs/api-reference.md](docs/api-reference.md) — complete HTTP API specification, TypeScript interfaces, rate limits, reason codes, and frontend page-to-endpoint guide.
- **Production Operations:** [ops/README.md](ops/README.md) — native `systemd` + Caddy deployment, upgrades, backups, and alerts (portable across Hippius AMD SEV-SNP CVMs, cloud VMs, and bare-metal).
- **Campaign Launch Guide:** [docs/campaign-launch.md](docs/campaign-launch.md) — creating, validating, and opening new radiology campaigns.
- **Implementation Plan & Launch Checklist:** [docs/implementation-plan.md](docs/implementation-plan.md), [TODO.md](TODO.md), and phase reports in `docs/implementation/R0.md`–`R8.2.md`.

---

## License

MIT — see [LICENSE](LICENSE).
