# RADiant Public API Reference (Frontend & Miner Portal Guide)

This document is the complete reference for the RADiant validator HTTP API (`api/server.py`), designed for engineers building the public miner-facing website, campaign dashboards, submission trackers, round scorecards, and audit explorers.

All endpoints, schemas, headers, and status codes below reflect the live FastAPI implementation in [`api/server.py`](../api/server.py).

---

## 1. Conventions, Caching, Rate Limits & CORS

### Base URL & Content Type
- **Production:** `https://<RADIANT_API_SITE>` (TLS terminated by Caddy; e.g. `https://api.joinradiant.app`)
- **Local dev (`docker compose up`):** `http://127.0.0.1:8080` (Caddy) or `http://127.0.0.1:8000` (uvicorn direct)
- **Format:** JSON (`application/json`) for all routes except `GET .../solution?raw=1` (`application/zip`).
- **OpenAPI / Swagger UI:** Enabled at `/docs` (Swagger UI), `/redoc` (ReDoc), and `/openapi.json`.
- **Timestamps:** ISO-8601 UTC strings (e.g. `"2026-12-08T12:00:00+00:00"`).
- **Hashes:** Prefixed lowercase hex `sha256:<64 hex chars>`.
- **Hotkeys:** Bittensor SS58 addresses matching `^5[1-9A-HJ-NP-Za-km-z]{46,47}$`.

### Caching
`api/server.py` shields Neon Postgres with a bounded in-process LRU response cache (`api/cache.py`: `RADIANT_API_CACHE_MAX_ENTRIES=1024`, `RADIANT_API_CACHE_MAX_BYTES=64 MiB`, `RADIANT_API_CACHE_MAX_ENTRY_BYTES=4 MiB`) with **per-key single-flight request coalescing** so concurrent misses from 20+ dashboard users trigger at most one DB query per TTL window. Cached routes emit `X-Cache: HIT | MISS | BYPASS` (and `Age` on hits). Errors (`4xx`/`5xx`), `POST /v1/uploads/solution`, and `?raw=1` solution ZIP streams are **never cached** (`Cache-Control: no-store`).

| Tier | Default TTL (env var) | HTTP `Cache-Control` | Routes |
| :--- | :--- | :--- | :--- |
| **Detail / short live** | `5s` (`RADIANT_API_CACHE_TTL_DETAIL_S`) | `public, max-age=5` (`no-store` for `/health` and `/solution`) | `GET /health` (`200` only), active submission details, `GET .../solution` (`raw=false`, capped by presign TTL & `eligible_at`) |
| **Live lists / running** | `10s` (`RADIANT_API_CACHE_TTL_LIVE_S`) | `public, max-age=10` | `GET /v1/campaigns/{id}/rounds`, `/rounds/latest`, running round scorecards & entry reports, `GET /v1/campaigns/{id}/submissions`, running `/score-progress`, terminal submission details, partial `/logs` |
| **Metadata / slow** | `30s` (`RADIANT_API_CACHE_TTL_SHORT_S`) | `public, max-age=30` | `GET /v1/info` (no DB), `GET /v1/campaigns`, `/v1/campaigns/{id}`, `/leader`, `/leader-history`, idle `/score-progress`, `GET /v1/weights` |
| **Settled immutable** | `300s` (`RADIANT_API_CACHE_TTL_SETTLED_S`) | `public, max-age=300` (`public, max-age=30` on `/evidence`) | Completed/void round scorecards & entry reports, settled `GET /v1/campaigns/{id}/rounds/{round_ordinal}/evidence` and `GET /v1/rounds/{id}/evidence`, complete `build`+`qualification` logs |
| **Uncached** | `0s` | `no-store` | `POST /v1/uploads/solution`, `GET .../solution?raw=1`, all `4xx`/`5xx` responses |

### Rate Limiting
Enforced per client IP in [`api/server.py`](../api/server.py) (rolling 60-second sliding window):
- **Read (`GET`/`HEAD`/`OPTIONS`):** `600` requests/minute per IP (`RADIANT_API_RATE_LIMIT_READ_PER_MIN`).
- **Write (`POST`):** `30` requests/minute per IP (`RADIANT_API_RATE_LIMIT_WRITE_PER_MIN`), plus a per-hotkey database cap of **`10` upload authorizations/hour** on `POST /v1/uploads/solution`.
- **`/health`:** Exempt from rate limiting.
- **On limit exceeded:** HTTP `429 Too Many Requests` with `Retry-After: <seconds>` and `Cache-Control: no-store`.

> **Frontend polling recommendation:** Pair this server-side cache with BFF caching (Next.js Data Cache / ISR) and 10–15 s client poll intervals (paused when tab is hidden) so 20+ concurrent dashboard users behind a shared Vercel/NAT egress IP stay well within the read budget while keeping Neon DB load flat.

### CORS Note for Browser Frontends
`api/server.py` does not currently send `Access-Control-Allow-Origin` headers by default. For a browser web app hosted on a different origin (e.g. `https://joinradiant.app` calling `https://api.joinradiant.app`):
- **Recommended:** Proxy `/v1/*` through your frontend's own server/BFF (e.g. Next.js API routes / server components), which also lets you cache campaign & settled-round responses cleanly.
- **Alternative:** Add a Caddy `header Access-Control-Allow-Origin "https://joinradiant.app"` block in [`Caddyfile`](../Caddyfile) for read-only browser calls.

### Error Envelope
All application errors return JSON:
```json
{ "detail": "human-readable error description" }
```
FastAPI validation errors (e.g. invalid query/body schema) return HTTP `422 Unprocessable Entity` with FastAPI's standard `{"detail": [...]}` array.

---

## 2. Endpoint Index

| Group | Method & Path | Auth | Cache | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| **System** | `GET /health` | Public | `no-store` (5s server) | DB liveness & applied migration count |
| **System** | `GET /v1/info` | Public | `max-age=30` | Active network, netuid, SDK versions, fee currency |
| **Campaigns** | `GET /v1/campaigns` | Public | `max-age=30` | List campaigns (non-draft by default) |
| **Campaigns** | `GET /v1/campaigns/{campaign_id}` | Public | `max-age=30` | Single campaign manifest, fees, visibility |
| **Campaigns** | `GET /v1/campaigns/{campaign_id}/leader` | Public | `max-age=30` | Current crown holder (or `null`) |
| **Campaigns** | `GET /v1/campaigns/{campaign_id}/leader-history` | Public | `max-age=30` | Chronological crown timeline |
| **Campaigns** | `GET /v1/campaigns/{campaign_id}/score-progress` | Public | `max-age=10..30` | Per-round leader & entry score series for dashboard charts |
| **Submissions** | `GET /v1/campaigns/{campaign_id}/submissions` | Public | `max-age=10` | Filterable, paginated list of campaign submissions |
| **Submissions** | `GET /v1/campaigns/{campaign_id}/submissions/{sha256}` | Public | `max-age=5..10` | Campaign-scoped submission status, gate timeline, round scores & rejections |
| **Submissions** | `GET /v1/submissions/{sha256}` | Public | `max-age=5..10` | Global submission lookup across campaigns by hash |
| **Submissions** | `GET /v1/submissions/{sha256}/logs` | Public | `max-age=10..300` | Build & qualification logs only (never round output) |
| **Reveal** | `GET /v1/campaigns/{campaign_id}/submissions/{sha256}/solution` | Public | `no-store` (5s meta; raw uncached) | Reveal status, presigned download URL, or `?raw=1` verified zip stream |
| **Rounds** | `GET /v1/campaigns/{campaign_id}/rounds` | Public | `max-age=10` | Paginated round history + queued challenger progress |
| **Rounds** | `GET /v1/campaigns/{campaign_id}/rounds/latest` | Public | `max-age=10` | Full scorecard for campaign's latest round |
| **Rounds** | `GET /v1/campaigns/{campaign_id}/rounds/{round_ordinal}` | Public | `max-age=10..300` | Full scorecard for a campaign round by 1-based ordinal |
| **Rounds** | `GET /v1/rounds/{round_id}` | Public | `max-age=10..300` | Full scorecard for any round by ID |
| **Rounds** | `GET /v1/rounds/{round_id}/entries/{entry_id}/report` | Public | `max-age=10..300` | Detailed single-entry report + two-factor quality breakdown |
| **Audit** | `GET /v1/pricing` | Public | `max-age=60` | Discloses active and historical locked Modal Sandbox GPU/CPU/RAM pricing schedules (incl. 3× Sandbox CPU/RAM multiplier) |
| **Audit** | `GET /v1/campaigns/{campaign_id}/rounds/{round_ordinal}/evidence` | Public | `max-age=30` (300s server) | 1-hop campaign-scoped settled per-item audit evidence (opaque IDs, true labels, 3-decimal predictions & scoring rule) |
| **Audit** | `GET /v1/rounds/{round_id}/evidence` | Public | `max-age=30` (300s server) | Settled per-item audit evidence by global `round_id` (same schema as above) |
| **Emissions** | `GET /v1/weights` | Public | `max-age=30` | Latest owner weight vector & per-campaign emission breakdown |
| **Uploads** | `POST /v1/uploads/solution` | Hotkey sig | `no-store` | Request a presigned S3 PUT URL for a solution zip (used by `radiant-sdk submit`) |

---

## 3. Detailed Endpoint Reference

### 3.1 System & Network Metadata

#### `GET /health`
Database reachability probe. Exempt from rate limiting.

- **200 OK**
```json
{
  "ok": true,
  "migrations": 7
}
```
- **503 Service Unavailable:** Database unreachable (`{"detail": "database unavailable: OperationalError"}`).

---

#### `GET /v1/info`
Identifies the Bittensor network, subnet UID, supported `radiant-sdk` versions, and fee currency. Use this in the site header/banner (e.g. Testnet 706 vs Mainnet badge) and in SDK copy-paste snippets.

- **200 OK**
```json
{
  "network": "test",
  "netuid": 706,
  "sdk_versions": ["1.0.0"],
  "fee_currency": "testTAO",
  "pricing_version": "modal-sandbox-v2"
}
```
- `network`: `"local" | "test" | "finney"`
- `fee_currency`: `"testTAO"` when `network == "test"`, otherwise `"TAO"`.
- `pricing_version`: Active locked Modal Sandbox pricing schedule version (full rates at `GET /v1/pricing`).

---

#### `GET /v1/pricing`
Discloses the active and historical locked Modal Sandbox GPU, CPU, and RAM pricing schedules used for deterministic round cost accounting (`cost_usd` and `cost_score`). Independent auditors cross-check this disclosure against their local locked schedule table before recomputing every scored entry's `cost_usd`.

- **200 OK**
```json
{
  "pricing_version": "modal-sandbox-v2",
  "currency": "USD",
  "verified_at": "2026-12-13",
  "source": "modal billing rates --json",
  "sandbox_cpu_mem_multiplier": 3.0,
  "cpu_usd_per_core_s": 0.00003942,
  "memory_usd_per_gib_s": 0.00000667,
  "gpu_usd_per_s": {
    "T4": 0.00015,
    "L4": 0.000206,
    "A10G": 0.000275,
    "L40S": 0.000553,
    "A100-40GB": 0.000608,
    "A100-80GB": 0.000747,
    "H100": 0.001192,
    "H200": 0.001386,
    "B200": 0.002081
  },
  "formula": "sandbox_wall_s * (gpu_usd_per_s[gpu] + cpus * cpu_usd_per_core_s + (memory_mib / 1024) * memory_usd_per_gib_s)",
  "schedules": {
    "modal-sandbox-v2": { "...": "same schema as above" }
  }
}
```

---

### 3.2 Campaigns & Leaderboard

#### `GET /v1/campaigns`
Lists campaigns ordered by creation. Excludes `"draft"` campaigns unless `include_drafts=true`.

- **Query parameters:**
  - `include_drafts` (`boolean`, default `false`)
- **200 OK:** Array of `Campaign` objects (same schema as `GET /v1/campaigns/{campaign_id}`).

---

#### `GET /v1/campaigns/{campaign_id}`
Full campaign metadata, pinned manifest, fee history, and reveal policy.

- **Path parameters:** `campaign_id` (slug, e.g. `testnet-cxr-002`)
- **Query parameters:**
  - `fresh` (`boolean`, default `false`): when `true`, bypasses the in-process API response cache (`X-Cache: BYPASS`, `Cache-Control: no-store`) and reads live campaign state directly from Postgres (used by `radiant-sdk submit` before uploading and right before paying the submission fee).
- **200 OK**
```json
{
  "campaign_id": "testnet-cxr-002",
  "title": "Testnet chest X-ray 002: TB, silicosis, pneumonia, fibrosis",
  "status": "open",
  "accepting_submissions": true,
  "manifest_hash": "sha256:...",
  "manifest": {
    "manifest_version": 1,
    "campaign_id": "testnet-cxr-002",
    "labels": ["fibrosis", "pneumonia", "silicosis", "tuberculosis"],
    "solution": {
      "base_class": "radiant_sdk.models.v1:ChestXRayClassifier",
      "sdk_version": "1.0.0",
      "format": "r1"
    },
    "data_pool": {
      "source": "datahive",
      "api_version": "v1",
      "countries": [],
      "positive_certainty": ["definite", "probable", "possible"]
    },
    "hardware": {
      "allowed_gpus": ["L40S", "T4"],
      "max_cpus": 8,
      "max_memory_mib": 32768
    },
    "limits": {
      "max_solution_zip_mb": 10,
      "max_solution_unzipped_mb": 50,
      "max_weights_mb": 2048,
      "image_cap_gb": 10,
      "modal_build_timeout_s": 1800,
      "model_load_timeout_s": 60,
      "eval_timeout_min_s": 300,
      "eval_timeout_per_megapixel_s": 0.05
    },
    "harness": {
      "input_dtype": "uint16",
      "prediction_decimals": 3
    },
    "rounds": {
      "round_size": 10,
      "round_max_size": 15,
      "round_max_wait_s": 129600,
      "round_sample_size": 100,
      "min_positives_per_label": 15,
      "min_negatives_per_label": 50,
      "sampling": {
        "policy": "balanced-v2",
        "normal_reserve_share": 0.4,
        "single_label_share": 0.5,
        "multi_label_share": 0.2,
        "fill_mode": "normal_first",
        "min_normal_studies": 35
      }
    },
    "scoring_rule": {
      "name": "weighted_quality_speed_cost_v2",
      "metric": "auroc_fbeta",
      "metric_aggregation": "geometric",
      "label_aggregation": "geometric",
      "efficiency_scaling": "log_ratio",
      "healthy_negative_weight": 0.55,
      "pricing_version": "modal-sandbox-v2",
      "weights": { "quality": 0.9, "speed": 0.05, "cost": 0.05 },
      "overtake_epsilon": 0.03,
      "min_overtake_pauroc_gain": 0.05,
      "min_overtake_error_reduction": 0.7,
      "clinical_overtake_quality_only": true,
      "require_non_regressing_quality": true,
      "anchor_quality_margin": 0.003,
      "efficiency_overtake": {
        "min_speedup_ratio": 2.0,
        "min_cost_reduction_ratio": 2.0,
        "max_quality_drop": 0.003,
        "max_pauroc_drop": 0.003,
        "max_label_pauroc_drop": 0.005,
        "max_label_q_drop": 0.015
      },
      "min_crown_quality": 0.4,
      "label_weights": {
        "fibrosis": 1.0,
        "pneumonia": 1.0,
        "silicosis": 1.0,
        "tuberculosis": 1.0
      },
      "auroc": {
        "weight": 0.6,
        "max_fpr": 0.3,
        "curve": {
          "chance": 0.5,
          "knee": 0.85,
          "knee_value": 0.7,
          "lower_curvature": 2.0,
          "curvature": 2.0
        }
      },
      "fbeta": {
        "weight": 0.4,
        "beta": 2.0,
        "threshold": 0.2,
        "target_prevalence": 0.05,
        "curve": {
          "chance": 0.0,
          "knee": 0.8,
          "knee_value": 0.8,
          "lower_curvature": 2.0,
          "curvature": 2.0
        }
      }
    },
    "gates": {
      "weights_formats": ["safetensors"],
      "obfuscation_rules": "radiant-v1"
    },
    "emission_rule": {
      "name": "linear_decay",
      "start_weight": 0.1,
      "floor_weight": 0.02,
      "decay_blocks": 28800
    }
  },
  "labels": ["fibrosis", "pneumonia", "silicosis", "tuberculosis"],
  "allowed_gpus": ["L40S", "T4"],
  "submission_fee": {
    "amount_tao": "0.01",
    "recipient": "5F4F8jJ4SXSe7s3Yt1gybFPJm49xAX3zHr2xk4iz7RVZnxnR"
  },
  "submission_fee_history": [
    {
      "amount_tao": "0.01",
      "recipient": "5F4F8jJ4SXSe7s3Yt1gybFPJm49xAX3zHr2xk4iz7RVZnxnR",
      "effective_from_block": 0
    }
  ],
  "visibility": {
    "mode": "public_after_reveal",
    "reveal_delay_s": 172800,
    "fast_reveal_quality_threshold": 0.5,
    "fast_reveal_delay_s": 21600
  },
  "opened_at_block": 8500000,
  "created_at": "2026-12-01T00:00:00+00:00",
  "updated_at": "2026-12-01T00:00:00+00:00"
}
```
- **404 Not Found:** Campaign does not exist.
- `status`: `"draft" | "open" | "submissions_closed" | "closed" | "archived"`.
  - `"submissions_closed"` sits between `"open"` and `"closed"`: new uploads, payments, and on-chain commitments are barred (`accepting_submissions: false`), already-ingested submissions drain through gating and final rounds, and the crown holder continues earning linearly decaying emissions (down to `floor_weight` in the worst case) until the campaign moves to `"closed"`.
- `accepting_submissions`: `boolean` (`true` only when `status === "open"`).

---

#### `GET /v1/campaigns/{campaign_id}/leader`
Returns the active crown holder for a campaign, or `leader: null` when vacant. Note that `pin_repo`, `pin_revision`, and `pin_public` are **withheld (`null` / `false`) until `revealed == true`**.

- **200 OK**
```json
{
  "campaign_id": "testnet-cxr-01",
  "leader": {
    "submission_id": 42,
    "hotkey": "5GZ9S5qgBrHCMr3kdvQ8hXdpZqz9D4eW7xvYxpRQHoVUuGKi",
    "round_id": 12,
    "event": "overtaken",
    "won_at_block": 8549100,
    "is_seed_leader": false,
    "score": 0.8359,
    "quality": 0.8421,
    "sha256": "sha256:aaaa...",
    "code_sha256": "sha256:cccc...",
    "revealed": true,
    "revealed_at": "2026-12-03T12:00:00+00:00",
    "pin_repo": "radiant-bittensor/rad-testnet-cxr-01-5GZ9...-s42",
    "pin_revision": "6b79d7136dfd...",
    "pin_public": true
  }
}
```
- **404 Not Found:** Unknown campaign.
- **UI note:** If `is_seed_leader == true`, display a "Seed Baseline (emissions burned)" badge—seed leaders do not earn miner emissions.

---

#### `GET /v1/campaigns/{campaign_id}/leader-history`
Crown timeline for a campaign, **newest first**.

- **Query parameters:**
  - `limit` (`integer`, default `50`, clamped to `1..200`)
  - `before_id` (`integer`, optional): Cursor for backward pagination (`lh.id < before_id`).
  - `max_id` (`integer`, optional): Snapshot cutoff (`lh.id <= max_id`), matching `leader_history_id` in `/v1/weights` breakdown entries.
- **200 OK**
```json
{
  "campaign_id": "testnet-cxr-01",
  "has_more": false,
  "next_before_id": null,
  "history": [
    {
      "id": 9,
      "round_id": 12,
      "round_ordinal": 3,
      "submission_id": 42,
      "sha256": "sha256:aaaa...",
      "hotkey": "5GZ9S5qgBrHCMr3kdvQ8hXdpZqz9D4eW7xvYxpRQHoVUuGKi",
      "event": "overtaken",
      "won_at_block": 8549100,
      "is_seed_leader": false,
      "score": 0.8359,
      "quality": 0.8421,
      "created_at": "2026-12-01T21:00:00+00:00"
    }
  ]
}
```
- `event`: `"seeded" | "overtaken" | "defended" | "vacated"`.
- Notice that on `"defended"`, `won_at_block` stays equal to the block where that leader originally took the crown (defending does not reset emission decay).

---

#### `GET /v1/campaigns/{campaign_id}/score-progress`
Chronological per-round leader and contender score series (oldest round first) for frontend score-progress charts.

- **Query parameters:**
  - `limit` (`integer`, default `200`, clamped to `1..500`)
- **200 OK**
```json
{
  "campaign_id": "testnet-cxr-01",
  "points": [
    {
      "round_id": 12,
      "round_ordinal": 3,
      "status": "completed",
      "overtaken": true,
      "leader_submission_id": 31,
      "winner_submission_id": 42,
      "leader_score": 0.8359,
      "leader_quality": 0.8421,
      "settled_at": "2026-12-01T21:00:00+00:00",
      "entries": [
        {
          "entry_id": 201,
          "submission_id": 42,
          "hotkey": "5GZ9S5qgBrHCMr3kdvQ8hXdpZqz9D4eW7xvYxpRQHoVUuGKi",
          "role": "challenger",
          "status": "scored",
          "final_score": 0.8359,
          "quality_score": 0.8421
        }
      ]
    }
  ]
}
```
- **404 Not Found:** Unknown campaign.

---

### 3.3 Submissions, Logs & Reveal Downloads

#### `GET /v1/campaigns/{campaign_id}/submissions`
Lists submissions in a campaign (newest first), filterable by miner `hotkey` or pipeline `state`. Ideal for the "My Submissions" table and queue monitor (`?state=queued`).

- **Query parameters:**
  - `hotkey` (`string`, optional): Exact SS58 hotkey filter.
  - `state` (`string`, optional): Exact pipeline state filter (e.g. `gating`, `queued`, `scored`, `rejected`, `infra_failed`).
  - `limit` (`integer`, default `50`, clamped to `1..200`).
  - `offset` (`integer`, default `0`, `>= 0`).
- **200 OK**
```json
{
  "campaign_id": "testnet-cxr-01",
  "total": 42,
  "limit": 50,
  "offset": 0,
  "submissions": [
    {
      "submission_id": 42,
      "hotkey": "5GZ9S5qgBrHCMr3kdvQ8hXdpZqz9D4eW7xvYxpRQHoVUuGKi",
      "sha256": "sha256:aaaa...",
      "code_sha256": "sha256:cccc...",
      "state": "scored",
      "gpu": "T4",
      "cpus": 4,
      "memory_mib": 4096,
      "commit_block": 8549050,
      "reason_code": null,
      "revealed": false,
      "latest_round_id": 12,
      "latest_score": 0.8359,
      "latest_quality": 0.8421,
      "created_at": "2026-12-01T18:00:00+00:00",
      "updated_at": "2026-12-01T21:00:00+00:00"
    }
  ]
}
```
- **404 Not Found:** Unknown campaign.

---

#### `GET /v1/submissions/{sha256}`
Full status view for a submission hash: pipeline state, gate event log, round history with per-label metrics, and any on-chain intake rejections.

- **Path parameters:** `sha256` (`sha256:<64 hex>`)
- **200 OK**
```json
{
  "sha256": "sha256:aaaa...",
  "submissions": [
    {
      "submission_id": 42,
      "campaign_id": "testnet-cxr-01",
      "hotkey": "5GZ9S5qgBrHCMr3kdvQ8hXdpZqz9D4eW7xvYxpRQHoVUuGKi",
      "code_sha256": "sha256:cccc...",
      "gpu": "T4",
      "cpus": 4,
      "memory_mib": 4096,
      "size_bytes": 451230,
      "state": "scored",
      "commit_block": 8549050,
      "reason_code": null,
      "reason_detail": null,
      "pin_repo": null,
      "pin_revision": null,
      "pin_public": false,
      "revealed": false,
      "revealed_at": null,
      "payment": "8549049-3",
      "created_at": "2026-12-01T18:00:00+00:00",
      "updated_at": "2026-12-01T21:00:00+00:00",
      "events": [
        { "state": "pending", "at": "2026-12-01T18:00:01+00:00" },
        { "state": "identity_ok", "at": "2026-12-01T18:00:12+00:00" },
        { "state": "fetched", "at": "2026-12-01T18:00:15+00:00" },
        { "state": "static_ok", "at": "2026-12-01T18:00:18+00:00" },
        { "state": "weights_ok", "at": "2026-12-01T18:01:02+00:00" },
        { "state": "stripped", "at": "2026-12-01T18:01:04+00:00" },
        { "state": "unique", "at": "2026-12-01T18:01:05+00:00" },
        { "state": "built", "at": "2026-12-01T18:03:40+00:00" },
        { "state": "qualified", "at": "2026-12-01T18:04:10+00:00" },
        { "state": "pinned", "at": "2026-12-01T18:04:30+00:00" },
        { "state": "queued", "at": "2026-12-01T18:04:33+00:00" },
        { "state": "in_round", "at": "2026-12-01T20:00:00+00:00" },
        { "state": "scored", "at": "2026-12-01T21:00:00+00:00" }
      ],
      "round_entries": [
        {
          "entry_id": 201,
          "round_id": 12,
          "round_ordinal": 3,
          "round_status": "completed",
          "role": "challenger",
          "status": "scored",
          "reason_code": null,
          "gpu_requested": "T4",
          "gpu_observed": "T4",
          "cpus_requested": 4,
          "memory_mib_requested": 4096,
          "pricing_version": "modal-sandbox-v2",
          "host_load_s": 11.2,
          "host_eval_s": 8.34,
          "sandbox_wall_s": 19.54,
          "cost_usd": 0.00444,
          "quality_score": 0.8421,
          "quality_breakdown": {
            "metric": "auroc_fbeta",
            "auroc": { "weight": 0.8, "mean_raw": 0.87, "quality_score": 0.85 },
            "fbeta": {
              "weight": 0.2,
              "beta": 2.0,
              "threshold": 0.5,
              "mean_raw": 0.81,
              "mean_adjusted": 0.62,
              "quality_score": 0.81
            }
          },
          "speed_score": 0.951,
          "cost_score": 1.0,
          "final_score": 0.8359,
          "per_label_metrics": { "...": {} },
          "failed_items": 0,
          "settled_at": "2026-12-01T21:00:00+00:00"
        }
      ]
    }
  ],
  "rejections": [
    {
      "hotkey": "5Other...",
      "commit_block": 8549055,
      "campaign_id": "testnet-cxr-01",
      "reason": "duplicate_hash",
      "last_seen": "2026-12-01T18:01:00+00:00"
    }
  ]
}
```
- **400 Bad Request:** Malformed `sha256`.
- **404 Not Found:** Hash has not been seen on chain yet.
- Note: `submissions` is an array because the same zip hash could theoretically be submitted to two different campaigns; `rejections` captures commitments rejected at chain-intake time before creating a `submissions` row (e.g. invalid payment proof, duplicate hash, foreign locator).

---

#### `GET /v1/campaigns/{campaign_id}/submissions/{sha256}`
Campaign-scoped variant of `GET /v1/submissions/{sha256}` (recommended for frontend `/dashboard/campaigns/{id}/submissions/{sha256}` pages). Returns a single `submission` object (or `null` when only intake `rejections` exist) scoped to `{campaign_id}`.

- **200 OK**
```json
{
  "campaign_id": "testnet-cxr-01",
  "sha256": "sha256:aaaa...",
  "submission": { "...same schema as submissions[0] above..." : "..." },
  "rejections": []
}
```
- **400 Bad Request:** Malformed `sha256`.
- **404 Not Found:** Unknown campaign, or hash has neither a submission nor an intake rejection in this campaign.

---

#### `GET /v1/submissions/{sha256}/logs`
Returns the Modal image **build** log and **qualification** sandbox log. Neither sandbox ever mounts evaluation data; round sandbox stdout/stderr is **never** stored here or exposed to miners.

- **200 OK**
```json
{
  "sha256": "sha256:aaaa...",
  "logs": [
    { "submission_id": 42, "kind": "build", "body": "..." },
    { "submission_id": 42, "kind": "qualification", "body": "..." }
  ]
}
```
- `kind`: `"build" | "qualification"`.
- **400 Bad Request:** Malformed `sha256`.
- **404 Not Found:** No logs recorded yet (submission has not reached g7/g8).

---

#### `GET /v1/campaigns/{campaign_id}/submissions/{sha256}/solution`
Returns reveal eligibility, countdown (`eligible_at`, `delay_s`, `fast_reveal`), public Hugging Face pin info, and a short-lived presigned S3 download URL once revealed—or streams the verified `.env`-stripped zip directly when `?raw=1`.

- **Query parameters:**
  - `raw` (`boolean`, default `false`): When `true` (`?raw=1`), returns `application/zip` bytes directly after verifying zero `.env` and exact `code_sha256`.
- **200 OK (`raw=false`, before reveal)**
```json
{
  "submission_id": 42,
  "campaign_id": "testnet-cxr-01",
  "sha256": "sha256:aaaa...",
  "code_sha256": "sha256:cccc...",
  "revealed": false,
  "revealed_at": null,
  "eligible_at": "2026-12-03T21:00:00+00:00",
  "delay_s": 172800,
  "fast_reveal": false,
  "public_object_key": null,
  "download_url": null,
  "pin_repo": null,
  "pin_revision": null,
  "pin_public": false
}
```
- **200 OK (`raw=false`, after reveal):** `revealed: true`, `download_url: "https://..."` (presigned S3 GET), `pin_repo`, `pin_revision`, `pin_public: true`.
- **200 OK (`raw=true`, after reveal):** Binary `application/zip` response with headers:
  - `Content-Disposition: attachment; filename="<first16hex>.code.zip"`
  - `X-Radiant-Code-Sha256: sha256:...`
- **403 Forbidden (`raw=true`, before reveal):** `{"detail": "solution is not revealed yet"}`.
- **404 Not Found:** Unknown campaign or submission.
- **500 / 503:** Artifact integrity verification failure or S3 storage temporarily unavailable.
- **UI tip:** When `revealed == true`, show a "Download Code ZIP" button (`download_url` or `?raw=1`), link to `https://huggingface.co/{pin_repo}/tree/{pin_revision}`, and render a copyable CLI command:
  ```bash
  radiant-sdk prepare --from <sha256> --campaign <campaign_id> --api-url <api_url> --out my-fork
  ```

---

### 3.4 Rounds, Scorecards & Entry Reports

#### `GET /v1/campaigns/{campaign_id}/rounds`
Lists rounds for a campaign (newest first) along with live queue progress toward triggering the next round.

- **Query parameters:**
  - `limit` (`integer`, default `20`, clamped to `1..100`)
  - `offset` (`integer`, default `0`, `>= 0`)
- **200 OK**
```json
{
  "campaign_id": "testnet-cxr-01",
  "total": 3,
  "limit": 20,
  "offset": 0,
  "round_size": 10,
  "round_max_size": 15,
  "round_max_wait_s": 129600,
  "queued_challengers": 4,
  "rounds": [
    {
      "round_id": 12,
      "round_ordinal": 3,
      "status": "completed",
      "void_reason": null,
      "seed_block": 8549100,
      "leader_submission_id": 31,
      "winner_submission_id": 42,
      "leader_quality": 0.8421,
      "overtaken": true,
      "eligible_labels": ["tuberculosis", "silicosis", "pneumonia", "fibrosis"],
      "skipped_labels": [],
      "entry_count": 11,
      "started_at": "2026-12-01T20:00:00+00:00",
      "heartbeat_at": "2026-12-01T20:59:10+00:00",
      "settled_at": "2026-12-01T21:00:00+00:00"
    }
  ]
}
```
- **UI tip:** Render a queue progress bar using `queued_challengers / round_size` (note that up to `round_max_size` challengers are pulled in FIFO commit order when the round starts, and a round also triggers after `round_max_wait_s` once at least 1 challenger is queued, subject to the global `MAX_ROUNDS_PER_24H` daily cap).

---

#### `GET /v1/campaigns/{campaign_id}/rounds/latest`
#### `GET /v1/campaigns/{campaign_id}/rounds/{round_ordinal}`
#### `GET /v1/rounds/{round_id}`
Full scorecard for the campaign's latest round, a campaign round addressed by 1-based `round_ordinal`, or a specific `round_id`. Entries are sorted by `final_score DESC NULLS LAST, role ASC, id ASC`. Never includes `predictions_json`.

- **200 OK**
```json
{
  "round_id": 12,
  "campaign_id": "testnet-cxr-01",
  "round_ordinal": 3,
  "status": "completed",
  "void_reason": null,
  "seed_block": 8549100,
  "leader_submission_id": 31,
  "winner_submission_id": 42,
  "leader_quality": 0.8421,
  "overtaken": true,
  "eligible_labels": ["tuberculosis", "silicosis", "pneumonia", "fibrosis"],
  "skipped_labels": [],
  "started_at": "2026-12-01T20:00:00+00:00",
  "heartbeat_at": "2026-12-01T20:59:10+00:00",
  "settled_at": "2026-12-01T21:00:00+00:00",
  "entries": [
    {
      "entry_id": 201,
      "round_id": 12,
      "submission_id": 42,
      "sha256": "sha256:aaaa...",
      "hotkey": "5GZ9S5qgBrHCMr3kdvQ8hXdpZqz9D4eW7xvYxpRQHoVUuGKi",
      "role": "challenger",
      "status": "scored",
      "reason_code": null,
      "gpu_requested": "T4",
      "gpu_observed": "T4",
      "cpus_requested": 4,
      "memory_mib_requested": 4096,
      "pricing_version": "modal-sandbox-v2",
      "host_load_s": 11.2,
      "host_eval_s": 8.34,
      "sandbox_wall_s": 19.54,
      "cost_usd": 0.00444,
      "quality_score": 0.8421,
      "quality_breakdown": {
        "metric": "auroc_fbeta",
        "auroc": { "weight": 0.8, "mean_raw": 0.87, "quality_score": 0.85 },
        "fbeta": {
          "weight": 0.2,
          "beta": 2.0,
          "threshold": 0.5,
          "mean_raw": 0.81,
          "mean_adjusted": 0.62,
          "quality_score": 0.81
        }
      },
      "speed_score": 0.951,
      "cost_score": 1.0,
      "final_score": 0.8359,
      "per_label_metrics": {
        "tuberculosis": {
          "included": true,
          "metric": "auroc_fbeta",
          "raw_metric": 0.88,
          "weight": 1.0,
          "positives": 22,
          "negatives": 78,
          "auroc": 0.88,
          "q_auroc": 0.928,
          "fbeta": 0.79,
          "chance_baseline": 0.585106,
          "adjusted_fbeta": 0.493846,
          "q_fbeta": 0.658461,
          "q": 0.874092
        }
      },
      "failed_items": 0,
      "completed_at": "2026-12-01T20:55:12+00:00"
    }
  ]
}
```
- **404 Not Found:** Unknown campaign, no rounds yet (`/latest`), or unknown `round_id`.

---

#### `GET /v1/rounds/{round_id}/entries/{entry_id}/report`
Detailed single-entry report with round context (`campaign_id`, `round_ordinal`, `round_status`, `eligible_labels`, `skipped_labels`, `settled_at`) plus all `RoundEntry` fields, `quality_breakdown`, and `per_label_metrics`.

- **404 Not Found:** No matching `(round_id, entry_id)`.

---

### 3.5 Audit Evidence (R7.5)

#### `GET /v1/campaigns/{campaign_id}/rounds/{round_ordinal}/evidence`
#### `GET /v1/rounds/{round_id}/evidence`
Publishes the complete, deterministic audit bundle for a **completed** round so auditor validators (`scripts/auditor.py`) and frontend tools (e.g. client-side ROC curves, PR curves, confusion matrices, or score verification widgets) can reproduce every metric bit-for-bit from the same canonical route.

- **Preferred 1-hop route:** `GET /v1/campaigns/{campaign_id}/rounds/{round_ordinal}/evidence` (addresses a round directly by campaign and 1-based ordinal without first looking up `round_id`; returns `404` if `round_ordinal < 1` or no matching campaign/round exists). `GET /v1/rounds/{round_id}/evidence` returns the exact same payload addressed by global `round_id`.

- **Availability:** Only available when `status == "completed"`. Returns **`409 Conflict`** (`Cache-Control: no-store`) for `running` or `void` rounds.
- **Caching:** `Cache-Control: public, max-age=30` on `200 OK`.
- **Privacy guarantees:** Never contains pixels, image/pixel hashes, DataHive filenames, volume tokens, or clinical findings. Served from a dedicated settled-only Postgres view (`round_evidence_items`).
- **200 OK**
```json
{
  "evidence_version": 1,
  "round_id": 12,
  "campaign_id": "testnet-cxr-01",
  "round_ordinal": 3,
  "status": "completed",
  "seed_block": 8549100,
  "manifest_hash": "sha256:...",
  "labels": ["tuberculosis", "silicosis", "pneumonia", "fibrosis"],
  "prediction_decimals": 3,
  "overtake_epsilon": 0.03,
  "min_overtake_pauroc_gain": 0.05,
  "scoring_rule": { "...": {} },
  "leader_submission_id": 31,
  "winner_submission_id": 42,
  "leader_quality": 0.8421,
  "overtaken": true,
  "eligible_labels": ["tuberculosis", "silicosis", "pneumonia", "fibrosis"],
  "skipped_labels": [],
  "started_at": "2026-12-01T20:00:00+00:00",
  "settled_at": "2026-12-01T21:00:00+00:00",
  "items": [
    {
      "opaque_item_id": "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08",
      "labels": {
        "tuberculosis": 1,
        "silicosis": 0,
        "pneumonia": 0,
        "fibrosis": 1
      }
    }
  ],
  "entries": [
    {
      "...all RoundEntry fields...": "...",
      "commit_block": 8549050,
      "predictions": {
        "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08": {
          "tuberculosis": 0.912,
          "silicosis": 0.041,
          "pneumonia": 0.115,
          "fibrosis": 0.804
        }
      }
    }
  ]
}
```
- If an item failed inside the sandbox for a `scored` entry, its `predictions[opaque_item_id]` is `null` (scored as maximally wrong: `0.0` for positive labels, `1.0` for negative labels).
- Non-`scored` entries (`failed` / `score_drift` / `infra_failed`) always have `predictions: {}`.

---

### 3.6 Emissions & Weights

#### `GET /v1/weights`
Latest on-chain weight vector computed by the owner validator, including per-campaign emission breakdown and burn residual.

- **200 OK**
```json
{
  "weight_set_id": 14,
  "block_number": 8600400,
  "burn_uid": 0,
  "weights": {
    "0": 0.92,
    "7": 0.08
  },
  "breakdown": [
    {
      "campaign_id": "testnet-cxr-01",
      "status": "active",
      "leader_history_id": 9,
      "submission_id": 42,
      "hotkey": "5GZ9S5qgBrHCMr3kdvQ8hXdpZqz9D4eW7xvYxpRQHoVUuGKi",
      "uid": 7,
      "won_at_block": 8550000,
      "blocks_held": 50400,
      "emission_share": 0.08
    }
  ],
  "set_on_chain": true,
  "tx_hash": "8600401-2",
  "created_at": "2026-12-08T12:00:00+00:00"
}
```
- `breakdown[].status`: `"active" | "vacant" | "burned_seed_leader" | "burned_disqualified" | "burned_deregistered"`.
- **404 Not Found:** No weight set has been computed yet.

---

### 3.7 Solution Upload Presign (Miner CLI / Wallet Integration)

#### `POST /v1/uploads/solution`
Hotkey-authenticated endpoint used by `radiant-sdk submit` (or a future browser wallet signer) to obtain a short-lived presigned S3 `PUT` URL for uploading a `solution.zip`.

- **Signing scheme** ([`radiant_sdk/upload.py`](../radiant_sdk/upload.py)):
  Construct canonical JSON over the 9 unsigned fields (`sort_keys=True`, compact separators `","` and `":"`, ASCII), prefixed with `radiant.solution-upload.v1\n`, and sign with the miner's sr25519 hotkey (64-byte signature, 128 hex chars):
  ```text
  radiant.solution-upload.v1\n{"campaign_id":"...","code_sha256":"sha256:...","expires_at":1796745600,"hotkey":"5...","netuid":706,"network":"test","sha256":"sha256:...","size_bytes":123456,"upload_id":"..."}
  ```
- **Request Body:**
```json
{
  "campaign_id": "testnet-cxr-01",
  "hotkey": "5GZ9S5qgBrHCMr3kdvQ8hXdpZqz9D4eW7xvYxpRQHoVUuGKi",
  "sha256": "sha256:...",
  "code_sha256": "sha256:...",
  "size_bytes": 451230,
  "upload_id": "550e8400-e29b-41d4-a716-446655440000",
  "expires_at": 1796745600,
  "network": "test",
  "netuid": 706,
  "signature": "<128 lowercase hex chars>"
}
```
- **200 OK:**
```json
{
  "upload_url": "https://s3.hippius.com/...",
  "object_key": "radiant/private/campaigns/testnet-cxr-01/solutions/5GZ9.../550e8400-....zip",
  "expires_in": 300,
  "required_headers": {
    "x-amz-checksum-sha256": "<base64-sha256>",
    "If-None-Match": "*",
    "Content-Length": "451230"
  },
  "already_uploaded": false
}
```
- **Error codes:**
  - `400`: Campaign is not `"open"`.
  - `403`: Bad signature, expired/future TTL, wrong network/netuid, hotkey not registered on `netuid`, or hotkey disqualified from campaign.
  - `404`: Unknown campaign.
  - `409`: `upload_id` already exists with a different checksum.
  - `413`: `size_bytes` exceeds `manifest.limits.max_solution_zip_mb * 1_000_000`.
  - `429`: Per-IP write rate limit or per-hotkey hourly upload cap (`10/hr`) exceeded.
  - `503`: Metagraph not synced yet or S3 unavailable.

---

## 4. TypeScript Interfaces (Copy-Pasteable for Frontend)

```ts
export interface HealthResponse {
  ok: boolean;
  migrations: number;
}

export interface InfoResponse {
  network: "local" | "test" | "finney";
  netuid: number;
  sdk_versions: string[];
  fee_currency: "testTAO" | "TAO";
  pricing_version: string;
}

export interface FeeEntry {
  amount_tao: string;
  recipient: string;
  effective_from_block: number;
}

export interface VisibilityPolicy {
  mode: "private" | "public_after_reveal";
  reveal_delay_s?: number;
  fast_reveal_quality_threshold?: number | null;
  fast_reveal_delay_s?: number | null;
}

export interface Campaign {
  campaign_id: string;
  title: string;
  status: "draft" | "open" | "submissions_closed" | "closed" | "archived";
  accepting_submissions: boolean;
  manifest_hash: string;
  manifest: Record<string, unknown>;
  labels: string[];
  allowed_gpus: string[] | null;
  submission_fee: { amount_tao: string; recipient: string };
  submission_fee_history: FeeEntry[];
  visibility: VisibilityPolicy;
  opened_at_block: number | null;
  created_at: string;
  updated_at: string;
}

export interface CampaignLeaderResponse {
  campaign_id: string;
  leader: {
    submission_id: number;
    hotkey: string;
    round_id: number | null;
    event: "seeded" | "overtaken" | "defended" | "vacated";
    won_at_block: number;
    is_seed_leader: boolean;
    score: number | null;
    quality: number | null;
    sha256: string | null;
    code_sha256: string | null;
    revealed: boolean;
    revealed_at: string | null;
    pin_repo: string | null;
    pin_revision: string | null;
    pin_public: boolean;
  } | null;
}

export interface LeaderHistoryResponse {
  campaign_id: string;
  has_more: boolean;
  next_before_id: number | null;
  history: Array<{
    id: number;
    round_id: number | null;
    round_ordinal: number | null;
    submission_id: number | null;
    sha256: string | null;
    hotkey: string | null;
    event: "seeded" | "overtaken" | "defended" | "vacated";
    won_at_block: number;
    is_seed_leader: boolean;
    score: number | null;
    quality: number | null;
    created_at: string;
  }>;
}

export interface ScoreProgressSeries {
  campaign_id: string;
  points: Array<{
    round_id: number;
    round_ordinal: number;
    status: "running" | "completed" | "void";
    overtaken: boolean;
    leader_submission_id: number | null;
    winner_submission_id: number | null;
    leader_score: number | null;
    leader_quality: number | null;
    settled_at: string | null;
    entries: Array<{
      entry_id: number;
      submission_id: number;
      hotkey: string;
      role: "leader" | "challenger";
      status: "pending" | "running" | "scored" | "failed" | "score_drift" | "infra_failed";
      final_score: number | null;
      quality_score: number | null;
    }>;
  }>;
}

export interface SubmissionsPage {
  campaign_id: string;
  total: number;
  limit: number;
  offset: number;
  submissions: Array<{
    submission_id: number;
    hotkey: string;
    sha256: string;
    code_sha256: string;
    state: string;
    gpu: string | null;
    cpus: number | null;
    memory_mib: number | null;
    commit_block: number;
    reason_code: string | null;
    revealed: boolean;
    latest_round_id: number | null;
    latest_score: number | null;
    latest_quality: number | null;
    created_at: string;
    updated_at: string;
  }>;
}

export interface RoundsPage {
  campaign_id: string;
  total: number;
  limit: number;
  offset: number;
  round_size: number;
  round_max_size: number;
  round_max_wait_s: number;
  queued_challengers: number;
  rounds: RoundSummary[];
}

export interface QualityBreakdown {
  metric: "auroc_fbeta";
  metric_aggregation?: "geometric";
  label_aggregation?: "geometric";
  healthy_negative_weight?: number;
  auroc: {
    weight: number | null;
    max_fpr?: number;
    mean_raw: number | null;
    quality_score: number | null;
  };
  fbeta: {
    weight: number | null;
    beta: number | null;
    threshold: number | null;
    target_prevalence?: number;
    mean_raw: number | null;
    mean_adjusted: number | null;
    quality_score: number | null;
  };
}

export interface PerLabelMetric {
  included: boolean;
  reason?: "quota_unmet" | "single_class";
  metric?: "auroc" | "fbeta" | "auroc_fbeta";
  raw_metric?: number;
  weight?: number;
  positives: number;
  negatives: number;
  auroc?: number;
  max_fpr?: number;
  q_auroc?: number;
  fbeta?: number;
  target_prevalence?: number;
  chance_baseline?: number;
  adjusted_fbeta?: number;
  q_fbeta?: number;
  healthy_negative_weight?: number;
  healthy_negatives?: number;
  other_disease_negatives?: number;
  q?: number;
}

export interface RoundEntry {
  entry_id: number;
  round_id: number;
  submission_id: number;
  sha256: string;
  hotkey: string;
  role: "leader" | "challenger";
  status: "pending" | "running" | "scored" | "failed" | "score_drift" | "infra_failed";
  reason_code: string | null;
  gpu_requested: string | null;
  gpu_observed: string | null;
  cpus_requested: number | null;
  memory_mib_requested: number | null;
  pricing_version: string | null;
  host_load_s: number | null;
  host_eval_s: number | null;
  sandbox_wall_s: number | null;
  cost_usd: number | null;
  quality_score: number | null;
  quality_breakdown: QualityBreakdown | null;
  speed_score: number | null;
  cost_score: number | null;
  final_score: number | null;
  per_label_metrics: Record<string, PerLabelMetric>;
  failed_items: number;
  completed_at: string | null;
}

export interface RoundSummary {
  round_id: number;
  round_ordinal: number;
  status: "running" | "completed" | "void";
  void_reason: string | null;
  seed_block: number;
  leader_submission_id: number | null;
  winner_submission_id: number | null;
  leader_quality: number | null;
  overtaken: boolean;
  eligible_labels: string[];
  skipped_labels: string[];
  entry_count: number;
  started_at: string | null;
  heartbeat_at: string | null;
  settled_at: string | null;
}

export interface RoundDetail extends Omit<RoundSummary, "entry_count"> {
  campaign_id: string;
  entries: RoundEntry[];
}

export interface RoundEvidence extends Omit<RoundDetail, "void_reason" | "heartbeat_at" | "entries"> {
  evidence_version: 1;
  manifest_hash: string;
  labels: string[];
  prediction_decimals: number;
  overtake_epsilon: number;
  min_overtake_pauroc_gain?: number; // present when > 0 in scoring_rule
  scoring_rule: Record<string, unknown>;
  items: Array<{
    opaque_item_id: string;
    labels: Record<string, 0 | 1>;
  }>;
  entries: Array<
    RoundEntry & {
      commit_block: number;
      predictions: Record<string, Record<string, number> | null>;
    }
  >;
}

export interface SolutionReveal {
  submission_id: number;
  campaign_id: string;
  sha256: string;
  code_sha256: string;
  revealed: boolean;
  revealed_at: string | null;
  eligible_at: string | null;
  delay_s: number | null;
  fast_reveal: boolean;
  public_object_key: string | null;
  download_url: string | null;
  pin_repo: string | null;
  pin_revision: string | null;
  pin_public: boolean;
}

export interface WeightSet {
  weight_set_id: number;
  block_number: number;
  burn_uid: number;
  weights: Record<string, number>;
  breakdown: Array<{
    campaign_id: string;
    status: "active" | "vacant" | "burned_seed_leader" | "burned_disqualified" | "burned_deregistered";
    leader_history_id?: number | null;
    submission_id?: number;
    hotkey?: string;
    uid?: number;
    won_at_block?: number;
    blocks_held?: number;
    emission_share: number;
    reason?: string;
  }>;
  set_on_chain: boolean;
  tx_hash: string | null;
  created_at: string;
}
```

---

## 5. Lifecycle States & Reason Codes (UI Status Badges)

### Submission Pipeline States
| State | Meaning | Suggested UI Badge |
| :--- | :--- | :--- |
| `pending` | Commitment ingested by watcher; waiting for gate worker | Neutral / Pending |
| `gating` | Claimed by gate worker; active in gates g0–g9 (see `events[]` for step: `identity_ok`, `fetched`, `static_ok`, `weights_ok`, `stripped`, `unique`, `built`, `qualified`, `pinned`) | Info / In Progress |
| `queued` | Passed all gates & pinned; waiting for next round | Info / Queued |
| `in_round` | Currently being evaluated in a live round | Info / Running |
| `scored` | Evaluated in a completed round | Success |
| `infra_failed` | Validator/GPU/Modal infra failure (never miner's fault; auto-requeued once) | Warning / Retry |
| `rejected` | Failed a static, HF, build, or qualification gate (see `reason_code` & `/logs`) | Error |
| `rejected_duplicate` | Identical `(code_sha256, weights_repo, weights_revision)` already submitted earlier | Error |

### Reason Codes (`radiant_sdk/reasons.py`)
- **Infrastructure (not miner's fault — highlight as retryable warning):**
  `GPU_UNAVAILABLE`, `SANDBOX_START_FAILED`, `HF_INFRA_ERROR`, `BUILD_INFRA_ERROR`, `STORAGE_UNAVAILABLE`, `WORKER_ERROR`
- **Identity / Integrity (g0–g1):**
  `NOT_REGISTERED`, `CAMPAIGN_NOT_OPEN`, `DISQUALIFIED`, `ZIP_MISSING`, `SHA256_MISMATCH`, `CODE_SHA256_MISMATCH`, `DUPLICATE`
- **Archive & Descriptor (g2):**
  `ZIP_TOO_LARGE`, `ZIP_INVALID`, `UNZIPPED_TOO_LARGE`, `TOO_MANY_FILES`, `PATH_ESCAPE`, `SYMLINK`, `NESTED_ARCHIVE`, `OPAQUE_BINARY`, `MISSING_FILE`, `UNEXPECTED_FILE`, `DESCRIPTOR_INVALID`, `BASE_CLASS_MISMATCH`, `SDK_VERSION_MISMATCH`, `GPU_NOT_ALLOWED`, `CPUS_OVER_LIMIT`, `MEMORY_INVALID`, `BATCH_SIZE_INVALID`
- **Lockfile / `.env` / Contract / Obfuscation (g3–g5):**
  `ENV_INVALID`, `ENV_UNKNOWN_KEY`, `ENV_BAD_REPO`, `ENV_BAD_REVISION`, `LOCK_INVALID`, `LOCK_UNPINNED`, `LOCK_MISSING_HASH`, `LOCK_FORBIDDEN_OPTION`, `SYNTAX_ERROR`, `CONTRACT_NO_SUBCLASS`, `CONTRACT_MULTIPLE_SUBCLASSES`, `CONTRACT_MISSING_OVERRIDE`, `CONTRACT_FORBIDDEN_OVERRIDE`, `BANNED_IMPORT`, `OBFUSCATED`
- **Hugging Face (g5):**
  `HF_UNREACHABLE`, `HF_REVISION_MISMATCH`, `HF_WEIGHTS_TOO_LARGE`, `HF_HASH_MISMATCH`, `HF_WEIGHTS_FORMAT`, `HF_TOKEN_WRITE_SCOPE`
- **Build / Qualification / Round Sandbox (g7–g8 & rounds):**
  `BUILD_FAILED`, `BUILD_TIMEOUT`, `IMPORT_FAILED`, `INIT_FAILED`, `LOAD_TIMEOUT`, `LOAD_CRASH`, `EVAL_CRASH`, `EVAL_TIMEOUT`, `BAD_OUTPUT`, `SCORE_DRIFT`, `SANDBOX_FAILED`

---

## 6. Frontend Page-to-Endpoint Blueprint

| Website Page | Endpoints Called | Key UI Elements |
| :--- | :--- | :--- |
| **Global Header / Network Banner** | `GET /v1/info`, `GET /health` | Network badge (`test` netuid 706 vs `finney`), required SDK version, validator health indicator |
| **Campaigns Directory (`/`)** | `GET /v1/campaigns`, `GET /v1/weights` | Open/closed campaign cards, current emission share per campaign, fee in TAO/testTAO, labels & allowed GPUs |
| **Campaign Overview (`/campaigns/:id`)** | `GET /v1/campaigns/:id`, `GET /v1/campaigns/:id/leader`, `GET /v1/campaigns/:id/rounds`, `GET /v1/campaigns/:id/leader-history`, `GET /v1/campaigns/:id/score-progress` | Current crown holder + emission decay countdown, queue progress (`queued_challengers / round_size`, `round_max_size`, `round_max_wait_s`), score progress & crown history chart, manifest terms & scoring curve explainer |
| **Miner Dashboard (`/miners/:hotkey`)** | `GET /v1/campaigns/:id/submissions?hotkey=...` | All submissions for a hotkey across states, latest round score/quality, quick links to logs & reveal status |
| **Submission Inspector (`/campaigns/:id/submissions/:sha256`)** | `GET /v1/campaigns/:id/submissions/:sha256`, `GET /v1/submissions/:sha256/logs`, `GET /v1/campaigns/:id/submissions/:sha256/solution` | Gate-by-gate timeline (`events[]`), build & qualification log viewer, intake rejections, per-round scorecards, reveal countdown or one-click ZIP download + HF weights link + `radiant-sdk prepare --from` copy box |
| **Round Scorecard (`/campaigns/:id/rounds/:ordinal`)** | `GET /v1/campaigns/:id/rounds/:ordinal`, `GET /v1/rounds/:roundId/entries/:entryId/report` | Ranked contender table (leader vs challengers), quality breakdown (manifest-pinned AUROC / `pAUROC(max_fpr)` + chance-/prevalence-adjusted F2-beta, `metric_aggregation`, `label_aggregation`, `healthy_negative_weight`), per-label metric grid, observed GPU, `sandbox_wall_s`, and `cost_usd` |
| **Round Audit Explorer (`/campaigns/:id/rounds/:ordinal/audit`)** | `GET /v1/campaigns/:id/rounds/:ordinal/evidence` (or 2-hop `GET /v1/campaigns/:id/rounds/:ordinal` + `GET /v1/rounds/:roundId/evidence`) | Client-side ROC curves, F2-beta threshold analysis, confusion matrices, and live in-browser score verification against `items[]` and `entries[].predictions` (handle `409` gracefully while round is running/void) |
| **Emissions & Burn (`/emissions`)** | `GET /v1/weights` | Pie/bar breakdown of active campaign leader UIDs vs burn UID, decay progress (`blocks_held / decay_blocks`), and on-chain `tx_hash` |

---

## 7. Security & Privacy Invariants (Frontend Expectations)

- **No medical images ever touch the API:** Evaluation X-rays never enter Postgres or `api/server.py`; the frontend will never receive image URLs, pixels, image hashes, or DataHive filenames.
- **No direct superuser DB credentials in the frontend:** Public frontends (e.g. Vercel Next.js apps) should read through this HTTP API (`RADIANT_API_URL`) rather than connecting directly to Neon Postgres with `neondb_owner` (Vercel's default Neon Marketplace role) or `radiant_readonly`, both of which can read restricted `round_data_items` / `round_data_draws` tables.
- **No round sandbox logs:** Only `build` and `qualification` logs exist on `/v1/submissions/{sha256}/logs`. Round failures always surface as fixed allowlisted `reason_code` strings.
- **Pre-reveal privacy:** Until a submission's reveal delay elapses and the worker completes reveal publication, `pin_repo`, `pin_revision`, and `download_url` are `null`, and `?raw=1` returns `403`.
- **Clean revealed archives:** Every revealed ZIP served from `/solution` has `.env` stripped (never contains a miner's `HF_TOKEN`) and is verified against the on-chain `code_sha256`.
