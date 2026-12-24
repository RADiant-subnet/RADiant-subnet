# Round Execution & Sandbox Isolation Architecture (R6)

This document specifies how RADiant builds miner images (`g2`/`g5`/`g7`), pins weights (`g9`), and executes live evaluation rounds (`R6`) across Modal Serverless sandboxes with zero DataHive exfiltration, zero draw lookahead, and unforgeable external timing.

---

## 1. End-to-End Architecture: Live Round with 2 Miners (Leader + Challenger)

Each live round runs contenders **sequentially** (seated Leader first, then Challengers; a Leader infrastructure failure short-circuits and voids the round without penalizing Challengers). Each contender spawns **4 ephemeral Modal sandboxes**: **3 fresh Miner Sandboxes** running the pure-stdlib root netns bridge (`radiant_sdk/bridge.py`) and **1 clean CPU Coordinator Sandbox** (`radiant_sdk/coordinator.py`).

```text
┌─────────────────────────────────────────────────────────────────────────────────────────┐
│                              VALIDATOR CVM (Trusted Host)                               │
│                                                                                         │
│  1. DataHive API ──► RAM tmpfs (swap off) ──► strip PNG metadata ──► 100 × 16-bit PNG   │
│  2. Store labels, patient-free filenames & opaque IDs in Postgres ONLY                  │
│  3. Upload 100 label-free <32hex>.png files ──► Ephemeral Modal Volume (rad-round-...)  │
│  4. Evaluate contenders SEQUENTIALLY: [Miner 1 (Leader)] ──► [Miner 2 (Challenger)]     │
│  5. Score Coordinator predictions vs Postgres labels ──► Settle & delete Modal Volume   │
└───────────────────────────┬─────────────────────────────────────────┬───────────────────┘
                            │ (Miner 1 first, then Miner 2)           │
                            ▼                                         ▼
┌─────────────────────────────────────────────────────────────────────────────────────────┐
│                    PER-MINER EVALUATION (repeated once per contender)                   │
│                                                                                         │
│  ┌───────────────────────────────────────────────────────────────────────────────────┐  │
│  │  CPU COORDINATOR SANDBOX (1×, clean validator-built image — NEVER miner image_id) │  │
│  │  • ONLY sandbox mounting /inputs (ephemeral Modal Volume RO, <32hex>.png only)    │  │
│  │  • outbound_cidr_allowlist=[] + outbound_domain_allowlist=[3 miner tunnel hosts]  │  │
│  │  • secrets=[], include_oidc_identity_token=False                                  │  │
│  │  • 3 concurrent pass threads, 3 distinct deterministic shuffles of the 100 PNGs   │  │
│  │  • SOLE SOURCE OF TRUTH for timing, billing, validation, timeouts & drift:        │  │
│  │      1. POST /load ──► poll GET /health until 200 OK  ──► measures host_load_s    │  │
│  │      2. Stream 100 PNGs 1-by-1 (POST /inference)      ──► measures host_eval_s    │  │
│  │      3. Enforce 64 KiB cap, [0,1] output check & multi-layer SCORE_DRIFT checks   │  │
│  │      4. POST /shutdown ──► emit authenticated RADIANT_RESULT to Validator CVM     │  │
│  └──────────┬───────────────────────────────┬──────────────────────────────┬─────────┘  │
│             │ HTTPS (shuffle #1, 1-by-1)    │ HTTPS (shuffle #2, 1-by-1)   │ (#3)       │
│             │ Bearer <token_1>              │ Bearer <token_2>             │ <token_3>  │
│             ▼                               ▼                              ▼            │
│  ┌───────────────────────┐       ┌───────────────────────┐       ┌───────────────────┐  │
│  │ MINER SANDBOX #1      │       │ MINER SANDBOX #2      │       │ MINER SANDBOX #3  │  │
│  │ (miner image_id)      │       │ (miner image_id)      │       │ (same layout)     │  │
│  │ • ZERO volumes        │       │ • ZERO volumes        │       └───────────────────┘  │
│  │   (never /inputs)     │       │   (never /inputs)     │                              │
│  │ • outbound_cidr=[]    │       │ • outbound_cidr=[]    │                              │
│  │ • encrypted_ports     │       │ • encrypted_ports     │                              │
│  │   =[8000], secrets=[] │       │   =[8000], secrets=[] │                              │
│  │ • NO PROTO_TOKEN      │       │ • NO PROTO_TOKEN      │                              │
│  │ • NO timing trust     │       │ • NO timing trust     │                              │
│  │                       │       │                       │                              │
│  │ ┌───────────────────┐ │       │ ┌───────────────────┐ │                              │
│  │ │ ROOT NETNS BRIDGE │ │       │ │ ROOT NETNS BRIDGE │ │                              │
│  │ │ /usr/local/bin/   │ │       │ │ /usr/local/bin/   │ │                              │
│  │ │  python -S -P     │ │       │ │  python -S -P     │ │                              │
│  │ │  bridge.py        │ │       │ │  bridge.py        │ │                              │
│  │ │ • Pure stdlib     │ │       │ │ • Pure stdlib     │ │                              │
│  │ │ • Injected AFTER  │ │       │ │ • Injected AFTER  │ │                              │
│  │ │   pip install     │ │       │ │   pip install     │ │                              │
│  │ │ • PR_SET_DUMPABLE │ │       │ │ • PR_SET_DUMPABLE │ │                              │
│  │ │   = 0             │ │       │ │   = 0             │ │                              │
│  │ │ • Bearer auth +   │ │       │ │ • Bearer auth +   │ │                              │
│  │ │   1-in-flight     │ │       │ │   1-in-flight     │ │                              │
│  │ └─────────┬─────────┘ │       │ └─────────┬─────────┘ │                              │
│  │   AF_UNIX │ socketpair│       │   AF_UNIX │ socketpair│                              │
│  │   (length-│ prefixed, │       │   (length-│ prefixed, │                              │
│  │    no /dev/shm!)      │       │    no /dev/shm!)      │                              │
│  │           ▼           │       │           ▼           │                              │
│  │ ┌───────────────────┐ │       │ ┌───────────────────┐ │                              │
│  │ │ MINER WORKER      │ │       │ │ MINER WORKER      │ │                              │
│  │ │ (uid=nobody)      │ │       │ │ (uid=nobody)      │ │                              │
│  │ │ unshare(NEWUSER | │ │       │ │ unshare(NEWUSER | │ │                              │
│  │ │         NEWNET)   │ │       │ │         NEWNET)   │ │                              │
│  │ │ • ZERO interfaces │ │       │ │ • ZERO interfaces │ │                              │
│  │ │ • ZERO DNS        │ │       │ │ • ZERO DNS        │ │                              │
│  │ │   (172.21.0.1:53  │ │       │ │   (172.21.0.1:53  │ │                              │
│  │ │    unreachable!)  │ │       │ │    unreachable!)  │ │                              │
│  │ │ • /opt/miner-venv │ │       │ │ • /opt/miner-venv │ │                              │
│  │ │ • /solution (RO)  │ │       │ │ • /solution (RO)  │ │                              │
│  │ │ • /weights  (RO)  │ │       │ │ • /weights  (RO)  │ │                              │
│  │ └───────────────────┘ │       │ └───────────────────┘ │                              │
│  └───────────────────────┘       └───────────────────────┘                              │
└─────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Security Premises & Threat Model Controls

### 2.1 Zero DataHive Exfiltration (Closing Modal's `172.21.0.1:53` DNS Surface)
Modal Sandboxes cannot combine `block_network=True` with `encrypted_ports=[8000]`. Instead, Miner Sandboxes use `outbound_cidr_allowlist=[]` + `encrypted_ports=[8000]`, which blocks all direct outbound IPv4/IPv6 connections while leaving Modal's internal recursive DNS resolver (`172.21.0.1:53`) reachable from the container's default network namespace.

RADiant closes DNS tunneling with **four stacked boundaries**:
1. **Unprivileged build (`g7`):** `_PIP_INSTALL_CMD` drops privileges to `nobody:nogroup` (`65534:65534`) for both `pip download` and `pip install`, owning only `/opt/miner-venv` and `/tmp/wheels`, then `root` locks `/opt/miner-venv` read-only (`chown -R 0:0 && chmod -R a+rX,go-w`). Untrusted wheels cannot touch `/usr/local`, `/opt/radiant`, `/opt/radiant-venv`, `/weights`, or `/solution`.
2. **Post-install SDK layer ordering (`g7`):** `/opt/radiant/radiant_sdk` (including `bridge.py`) is copied into the image **after** `_PIP_INSTALL_CMD` completes, so miner build layers can never overwrite the bridge.
3. **Pure-stdlib root bridge (`radiant_sdk/bridge.py`):** Runs directly under `/usr/local/bin/python -S -P /opt/radiant/radiant_sdk/bridge.py` — `-S` disables `site-packages`, `.pth`, `sitecustomize.py`, and `usercustomize.py`; `-P` disables CWD imports; zero third-party imports (`numpy`/`torch` are never imported in the root process). Sets `PR_SET_DUMPABLE=0`, probes `unshare(CLONE_NEWUSER | CLONE_NEWNET)` with `sys.executable -S -P` before emitting `STARTED_MARKER`, and refuses to start if `/inputs` exists.
4. **Empty Linux netns worker (`--_serve-worker`):** Every line of untrusted miner code runs as `uid=nobody` inside `unshare(CLONE_NEWUSER | CLONE_NEWNET)` with **zero network interfaces** — blocking IPv4, IPv6, cloud metadata, loopback to `:8000`, and `172.21.0.1:53` DNS resolution while preserving full CUDA GPU access. Requests stream over an inherited `AF_UNIX` `socketpair` FD (length-prefixed, 96 MiB in / 64 KiB out, zero `/dev/shm` temp files).

### 2.2 Build-Time (`g2`, `g5`, `g7`) & Pin-Time (`g9`) Hardening
| Gate | Threat Closed | Mechanism |
| :--- | :--- | :--- |
| **`g2` (`check_lock` + `canonicalize_lock`)** | Quoted/escaped pip flags (`"--no-binary=:all:"`, `-"-no-binary=:all:"`, `"-c"`, `"-r"`) enabling build-time `setup.py` RCE | Validates both raw and `shlex.split` tokens, parses PEP 508 markers via a strict recursive-descent parser, and writes the reconstructed canonical lockfile (never raw miner text) to `/tmp/requirements.lock` (`radiant_sdk/checks.py`, `radiant_sdk/validate.py`). |
| **`g3` (`_banned_imports`)** | Importing or monkey-patching internal SDK runner/bridge modules | Blocks `BANNED_MODULES` plus `BANNED_SUBMODULES` (`radiant_sdk.bridge`, `radiant_sdk.harness`, `radiant_sdk.validate`, `radiant_sdk.coordinator`) statically by AST (`radiant_sdk/checks.py`). |
| **`g5` (`check_weight_files`)** | Hidden `.cache/*.safetensors` weight smuggling past HF reveal pins | Rejects any hidden dot-directory component (`part.startswith(".")` in parent path segments) while keeping top-level `.gitattributes` allowed (`radiant_sdk/checks.py`, `radiant_sdk/validate.py`, `build/hf_pin.py`). |
| **`g7` (`_WHEEL_SCAN_PY` + `solution_image`)** | Malicious `entry_points.txt` console-script traversal (`../../radiant-venv/bin/python`, `python*`/`pip*`, `[DEFAULT]`), compiled `.so`/`.pyc` shadows, or wheel tampering | Enforces stem-based forbidden module blocking (`radiant_sdk`, `sitecustomize`, `usercustomize` across `.py`/`.so`/`.pyc`), validates all `entry_points.txt` sections (`<= 256 KiB`, `delimiters=("=",)`, rejects `python*`/`pip*` & non-alphanumeric paths), runs `pip download` + `pip install` as `uid=65534:65534` (`nobody`), runs `_HF_WEIGHTS_FETCH`, `_WHEEL_SCAN_PY`, and `_CODE_UNPACK` via `/usr/local/bin/python -S -P`, and injects `/opt/radiant/radiant_sdk` in the final layer after `_PIP_INSTALL_CMD`. |
| **`g9` (`pin_from_image`)** | Compromised `HARNESS_VENV` or empty/hidden weight pins | Stage 1 runs offline (`block_network=True`, `secrets=[]`) under `/usr/local/bin/python -S -P` (immune to `MINER_VENV`), refuses hidden dot-directories, and asserts `>= 1` `.safetensors` file in both Stage 1 and Stage 2; Stage 2 uploads from a separate validator-owned `debian_slim` image holding `HF_PIN_TOKEN`. |

### 2.3 External Coordinator-Only Measurement (Zero Timing/Billing Trust in Miner Sandboxes)
Miner Sandboxes receive **no `RADIANT_PROTO_TOKEN`** and emit **no `RADIANT_RESULT`** or `infer_s` telemetry. All scoring clocks live exclusively inside the clean **CPU Coordinator Sandbox** (`radiant_sdk/coordinator.py`):

```text
GPU queue & bridge boot  |  POST /load ──► GET /health 200  |  100 × POST /inference (1-by-1)
      (NOT timed)        |     <--- load_s_k (per pass) --->|  <--- eval_s_k (per pass) --->
                         |     host_load_s = median(load_s) |  host_eval_s = max(eval_s)
                         |     <======== sandbox_wall_s = host_load_s + host_eval_s ========>
```

- **Zero idle gap between load and inference:** Each Coordinator pass thread triggers `POST /load`, polls `GET /health` until `200 {"status":"ok"}`, and **immediately** begins streaming image #1 — eliminating idle gaps between sibling sandboxes without needing `SIGSTOP`/`SIGCONT` worker freezing.
- **Unforgeable timing & cost:** Because `POST /load` → `/health` 200 and the 100 `/inference` requests are timed on the Coordinator's monotonic clock, miner code can never spoof `infer_s = 0.001` or hide loading inside background threads (deferred loading lands inside `host_eval_s`, hurting both `S` and `C`).
- **Single-pass billing:** `host_load_s = median(load_s_1..3)`, `host_eval_s = max(eval_s_1..3)`, and `sandbox_wall_s = host_load_s + host_eval_s` (priced at host-requested GPU/CPU/RAM rates in `sandbox/pricing.py`).

### 2.4 Multi-Layer Anti-Drift Checks (`SCORE_DRIFT`)
Running 3 independently shuffled passes across 3 fresh Miner Sandboxes (zero shared RAM, zero network/DNS) defeats both pixel-hash caching and causal online calibration. The Coordinator enforces five layered checks (`radiant_sdk/coordinator.py`):
1. **Valid/error flip:** Any study alternating between HTTP `200` valid predictions and HTTP `422`/invalid output across passes → `SCORE_DRIFT`.
2. **Absolute raw drift:** Any study/label drifting `> 0.01` (`BATCH_INVARIANCE_TOL`) across passes → `SCORE_DRIFT`.
3. **Full-span & trimmed-span relative drift:** Drift `> 15%` of the label's score span (or trimmed span excluding extreme anchors) with drift `> 1 ULP` → `SCORE_DRIFT`.
4. **Robust clustered micro-band drift:** When a cluster of studies drifts (`>= 15%` with `>= 2 ULP` or `>= 25%` with `>= 1 ULP`), checks **both** full cluster span and trimmed/IQR cluster span (`robust_cluster_span = min(trimmed_span, iqr)`), closing drifting-anchor inflation attacks (`SCORE_DRIFT`).
5. **Pairwise rank-inversion drift:** Catches order-dependent transductive re-ranking across fresh passes (`>= max(10, 5% of study pairs)` inverted by `>= 2 ULP` in opposite directions, zero false positives on benign 1-ULP rounding jitter) → `SCORE_DRIFT`.
6. **Threshold-flip & bidirectional 1-ULP flip guard:** Catches `>= 2` nontrivial crossings of `fbeta.threshold`, collapsed-span crossings, or `>= 2` opposing bidirectional 1-ULP crossings between any pair of passes → `SCORE_DRIFT`.

---

## 3. Fault Attribution Matrix

| Observed Event | Classification | Miner Score | Notes |
| :--- | :--- | :---: | :--- |
| Miner crashes or times out in `load_model()` (`bridge.py` HTTP 500 or Coordinator `load_timeout`) | `failed` (`LOAD_CRASH` / `LOAD_TIMEOUT`) | `0.0` | Measured externally by Coordinator. |
| Miner crashes or times out in `predict()` (`bridge.py` HTTP 500 or Coordinator `per_request_timeout` / `eval_timeout`) | `failed` (`EVAL_CRASH` / `EVAL_TIMEOUT`) | `0.0` | Worker process tree `SIGKILL`ed immediately. |
| Miner container OOM-killed (`returncode == 137`) during Coordinator load/inference | `failed` (`LOAD_CRASH` / `EVAL_CRASH`) | `0.0` | Cross-checked via non-blocking `sb.poll()` before termination; prevents OOM round-voiding. |
| Prolonged edge `504` (`>= 25s`) with failed `/shutdown` or bridge-confirmed `slow_requests[req_id] >= 25s` | `failed` (`EVAL_TIMEOUT`) | `0.0` | Closes precision-sleep proxy 504 abuse. |
| Pairwise, span-normalized, clustered micro-band, or threshold-flip drift across 3 passes | `score_drift` (`SCORE_DRIFT`) | `0.0` | Halts all sandboxes immediately. |
| Modal GPU unavailable, fast edge `502`/`503`/`504`/`429`, `/shutdown`-only transport failure, or Coordinator infra error | `infra_failed` (`GPU_UNAVAILABLE` / `SANDBOX_FAILED`) | Not scored | Challenger requeued (max 1 retry); Leader `infra_failed` voids round without spending DataHive images. |
