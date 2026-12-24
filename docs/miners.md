# Mining on RADiant

You compete in a campaign by submitting a chest X-ray classifier: a small zip
of Python code, with weights on Hugging Face. The owner validator gates and
builds it, runs it offline on fresh DataHive studies against the current
leader, and pays the crown holder. This page covers preparing a solution,
checking it exactly as the validator will, and submitting it on testnet.

For modeling approaches, vision-language embedding techniques (e.g. MAVL),
Project MONAI / 16-bit preprocessing notes, and public CXR datasets, see
[`radiant_sdk/docs/miner-resources.md`](../radiant_sdk/docs/miner-resources.md).

## What you need

| Need | Why | Set up |
| --- | --- | --- |
| Python 3.12 or newer | The SDK targets the sandbox's Python | `uv python install 3.12` |
| [uv](https://docs.astral.sh/uv/) | `radiant-sdk lock` uses it to build the hash-locked lockfile | see uv's install page |
| A Modal account *(optional)* | Recommended: `validate` builds your image and runs a short offline qualification on your account (usually a few cents) before you pay a submission fee. Miners unable to use Modal can test with `validate --local` and submit with `--skip-modal-validate` (see below). | `modal setup`, or set `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` |
| A Hugging Face account | Your weights live in a repo there, pinned by commit | huggingface.co |
| A Bittensor wallet on testnet (R3) | Signing, the fee (testTAO on testnet, netuid 706) and the commitment | `btcli wallet create`, then register a hotkey with `btcli subnet register --netuid 706 --network test` |

## Install

```bash
pip install "radiant-subnet[sdk] @ git+https://github.com/RADiant-subnet/RADiant-subnet"
# or, from a clone:  uv sync --extra sdk
modal setup
```

## Start from the reference miner

Check the active campaign ID on your target API first (`curl -s "https://api.joinradiant.app/v1/campaigns?include_drafts=false"` — the examples below use `testnet-cxr-002`):

```bash
cp -r "$(python -c 'import radiant_sdk, pathlib; print(pathlib.Path(radiant_sdk.__file__).parent / "reference_miner")')" my-miner
cd my-miner
cp .env.template .env
cp miner.env.template miner.env      # API URL, network, wallet; never goes in the zip
radiant-sdk prepare . --out build
radiant-sdk validate build/solution.zip --campaign testnet-cxr-002
```

`validate` prints every gate as it runs and ends with a receipt next to the
zip. By default, `submit` refuses anything without a passing receipt under 24
hours old, for that exact zip and campaign.

### Submitting without Modal (optional)

If you cannot run Modal locally (for example, due to regional billing or
connectivity restrictions), you can validate locally and let the validator run
Modal image build (`g7`) and qualification (`g8`) after intake:

```bash
# 1. Run static checks + local harness qualification (no Modal required; pass --weights-dir to avoid downloading from HF)
radiant-sdk validate build/solution.zip --campaign testnet-cxr-002 --local --weights-dir ./weights

# 2. Submit with --skip-modal-validate (still runs local static checks g1-g4 and HF metadata check g5 before paying)
radiant-sdk submit build/solution.zip --campaign testnet-cxr-002 --skip-modal-validate --dry-run
radiant-sdk submit build/solution.zip --campaign testnet-cxr-002 --skip-modal-validate --wait 300
# Add --skip-hf if huggingface.co is also unreachable from your local machine (validator g5 will still pull from HF).
```

> **Caveats when skipping Modal validation:**
> - **Trusted code only for `--local`:** `validate --local` executes `model.py` directly under your OS user permissions without Modal's network/filesystem sandbox — run it only on your own/audited code and weights, or inside an isolated container with no wallets or secrets mounted.
> - **Non-refundable fee:** Your submission fee is consumed at intake. If Modal image build (`g7`, e.g. missing binary wheel or build timeout) or Modal qualification (`g8`, e.g. cgroup OOM at `memory_mib`, CUDA mismatch, or `model_load_timeout_s`) fails on the validator, the fee is not refunded.
> - **Public gate logs:** Build and qualification logs are served at `GET /v1/submissions/<sha256>/logs` (unauthenticated) so you can debug rejections — avoid printing proprietary details to stdout/stderr.
> - **Hugging Face still required server-side:** The validator's Modal builder downloads weights from `https://huggingface.co/<HF_REPO_ID>/resolve/<HF_REVISION>/...`, so your weights must still be pushed to Hugging Face.

## Submit (testnet)

`miner.env` holds `RADIANT_API_URL`, `RADIANT_NETWORK=test`,
`RADIANT_NETUID=706`, `WALLET_NAME` and `WALLET_HOTKEY`.

```bash
radiant-sdk submit build/solution.zip --campaign testnet-cxr-002 --dry-run   # checks only
radiant-sdk submit build/solution.zip --campaign testnet-cxr-002 --wait 300  # upload, pay, commit, follow intake
radiant-sdk status sha256:<zip hash>
```

Your hotkey must be registered on netuid 706: the validator only issues
upload URLs to registered hotkeys, at most 10 per hour. `submit` refuses to
pay if the validator reports a different network or netuid. It also refuses if the campaign's fee recipient is neither one of the
owner addresses pinned in the SDK nor listed in your
`RADIANT_TRUSTED_FEE_RECIPIENTS`.
It asks before paying, and your coldkey password unlocks the transfer. If the
commitment fails after paying, rerun with the `--payment-block` and
`--payment-tx` it prints, rather than paying again.

## End-to-end sanity check (reference miner)

To verify your wallet, Modal setup, and the live testnet validator end-to-end
before building your own model, you can package, validate, and submit the
bundled reference miner (`radiant_sdk/reference_miner`) directly using CLI
flags (no `miner.env` needed):

```bash
# 1. Confirm an open campaign and validator network/netuid
curl -s "https://api.joinradiant.app/v1/campaigns?include_drafts=false"
curl -s "https://api.joinradiant.app/v1/info"

# 2. Copy the reference miner and package solution.zip
cp -r "$(python -c 'import radiant_sdk, pathlib; print(pathlib.Path(radiant_sdk.__file__).parent / "reference_miner")')" my-miner
# (from a repo clone, you can also run: cp -r radiant_sdk/reference_miner my-miner)
cp my-miner/.env.template my-miner/.env
radiant-sdk prepare my-miner --out my-miner/build

# 3. Validate against the live campaign manifest (downloads HF weights + builds & qualifies on Modal)
radiant-sdk validate my-miner/build/solution.zip \
  --campaign testnet-cxr-002 \
  --api-url https://api.joinradiant.app

# 4. Dry-run submission checks (receipt, chain/netuid, trusted fee recipient, hotkey registration)
radiant-sdk submit my-miner/build/solution.zip \
  --campaign testnet-cxr-002 \
  --api-url https://api.joinradiant.app \
  --network test --netuid 706 \
  --wallet-name <your-coldkey> \
  --wallet-hotkey <your-hotkey> \
  --dry-run

# 5. Upload, pay the campaign fee (testTAO), commit on-chain, and wait for watcher intake
radiant-sdk submit my-miner/build/solution.zip \
  --campaign testnet-cxr-002 \
  --api-url https://api.joinradiant.app \
  --network test --netuid 706 \
  --wallet-name <your-coldkey> \
  --wallet-hotkey <your-hotkey> \
  --wait 300

# 6. Follow validator gating progress (use the sha256 printed by prepare/submit)
radiant-sdk status sha256:<zip hash> --api-url https://api.joinradiant.app
```

For non-interactive runs with an encrypted coldkey, pass `--yes` and point
`BT_WALLET_PASSWORD_FILE` to a file containing the coldkey password (for
example, `BT_WALLET_PASSWORD_FILE=/path/to/pw radiant-sdk submit ... --yes --wait 300`).

## What a solution is

```text
radiant_solution.json   base_class, sdk_version, gpu, cpus, memory_mib
.env                    HF_REPO_ID, HF_REVISION (full 40-char commit), HF_TOKEN (optional)
requirements.lock       hash-locked extras beyond the base image (radiant-sdk lock)
model.py                exactly one subclass of radiant_sdk.models.v1:ChestXRayClassifier
src/                    optional extra .py / .json / .yaml / .txt / .md files
```

- **Weights must be safetensors.** A repo holding `.pt`, `.bin`, `.pkl` or
  any other pickle-based file is refused (`HF_WEIGHTS_FORMAT`). Convert with
  `safetensors.torch.save_file(model.state_dict(), "model.safetensors")`.
- **`HF_TOKEN` travels in your zip.** The validator uses it once to download
  your private weights and strips it before any reveal. Because it leaves
  your machine, make it a fine-grained token with read access to that one
  repo only (huggingface.co/settings/tokens → Fine-grained → Repositories →
  read). `validate` refuses a token that can write anything
  (`HF_TOKEN_WRITE_SCOPE`). Public weights need no token at all.
- **The base image** for SDK 1.0.0 has Python 3.12, torch 2.5.1,
  torchvision 0.20.1, numpy 2.2.6, pillow 11.3.0 and safetensors 0.8.0. List
  anything else in `requirements.in` and run `radiant-sdk lock`. Extras
  install from binary wheels only (`--only-binary=:all:`), so a package that
  ships only a source distribution is refused; unsafe archive paths and
  `radiant_sdk` shadowing are also refused. `radiant-subnet` and `radiant-sdk`
  themselves can't be locked.
- **Your code runs offline.** No network or secrets; network and process
  modules (`socket`, `requests`, `subprocess`, ...) can't be imported.
- **Inputs are raw.** Each image is a 2-D `uint16` array (raw pixels,
  MONOCHROME2). Preprocessing is yours, and its time counts toward speed.
- **Outputs** from `map_to_labels` must be a probability in [0, 1] for exactly
  the campaign's labels; they are rounded to 3 decimals.
- **The load clock** runs from importing your `model.py` until `load_model`
  returns (default limit 60 s). GPU queueing and container start never count.
- **Hardware (`gpu`, `cpus`, `memory_mib` in `radiant_solution.json`):**
  - **GPU-less / CPU-only solutions (`"gpu": null`):** You do not have to use a GPU. Setting `"gpu": null` in `radiant_solution.json` is **always allowed** on every campaign (including campaigns whose `hardware.allowed_gpus` lists GPUs like `["L40S", "T4"]`, and CPU-only campaigns where `allowed_gpus` is `null`). CPU-only sandboxes pay `$0` GPU cost, avoid GPU queue waits and CUDA init time, and receive `device="cpu"` in `load_model`.
  - **Torchless fast-start optimization (GPU and CPU):** The validator bridge **never imports `torch` or `numpy`** before loading your `model.py` — on either CPU-only (`"gpu": null`) or GPU sandboxes (GPU detection runs via `nvidia-smi` in the pure-stdlib root bridge before `STARTED_MARKER`). You control what runtime your solution imports (for example `safetensors.numpy.load_file` with `onnxruntime`, `openvino`, `tensorrt`, `jax`, or pure `numpy`, or `import torch` inside `load_model` if you use PyTorch), letting torchless solutions skip PyTorch's cold-start import cost entirely and directly improving `model_load_timeout_s` headroom and `sandbox_wall_s` speed/cost scores.
  - Otherwise `gpu` must be a tier listed in the campaign's `hardware.allowed_gpus` (`GPU_NOT_ALLOWED`; when `allowed_gpus` is `null`, only `gpu: null` is accepted).
  - `cpus` (physical cores; 1 core = 2 vCPUs on Modal) must be an integer from `1` to `hardware.max_cpus` (`CPUS_OVER_LIMIT`).
  - `memory_mib` (RAM in MiB, e.g. `4096` for 4 GiB) must be an integer from `128` to `hardware.max_memory_mib` (`MEMORY_INVALID`), pinned as both reservation and hard limit on Modal.
  - Round cost (`cost_usd`) uses locked Modal Sandbox rates (disclosed live at `GET /v1/pricing`), including Modal's **3× Sandbox multiplier** on CPU (`$0.00003942/core-s` = `$0.1419/core-hr`) and RAM (`$0.00000667/GiB-s` = `$0.024/GiB-hr`) alongside the GPU tier (`null`: `$0/s`, `T4`: `$0.000150/s`, `L40S`: `$0.000553/s`), multiplied by external `sandbox_wall_s`. Right-size `cpus` and `memory_mib` to avoid hurting your cost score (`Q * w_c * C` under `weighted_quality_speed_cost_v2`, default `w_c = 0.15`; see [docs/incentive_mechanism.md](incentive_mechanism.md) for the full scoring specification).
- **Single-image HTTP `/inference` API (no `batch_size`):**
  Miner sandboxes mount **no `/inputs` volume** and receive one metadata-stripped base64 16-bit PNG at a time over the SDK-owned `/inference` endpoint (fronted by the pure-stdlib root netns bridge) from the validator's CPU Coordinator Sandbox across **3 independently shuffled passes** of the round. Any score drift across passes (raw `> 0.01`, span-normalized, clustered micro-band, or threshold-flip) scores **`0.0`** with status **`score_drift`** (`SCORE_DRIFT`). Implement `predict(image: np.ndarray)` cleanly and statelessly; you can also serve your solution locally or in production via `radiant-sdk serve`. See [Round Execution & Sandbox Isolation Architecture](round-execution-architecture.md).

## When validate says no

Every rejection has a stable code, and the validator gives the same one
(`radiant_sdk/reasons.py`). `GPU_UNAVAILABLE` (exit status 4) is not your
solution: Modal had no free GPU of the type you chose. Retry, wait longer
with `--gpu-wait`, pick another GPU the campaign allows, or submit a CPU-only
solution with `"gpu": null`.

## When Rounds Run

Once your submission passes all gates (g0–g9), it enters the campaign's `queued` pool. Rounds are batched to evaluate multiple challengers on the same fresh DataHive draw (default `100` studies) alongside the current leader:

- **Launch trigger:** a round starts once **`round_size`** challengers are queued (default **10**) **or** the earliest queued submission has waited **`round_max_wait_s`** (default **36 hours**).
- **Batch cap & ordering:** each round pulls up to **`round_max_size`** challengers (default **15**) in FIFO order by on-chain `commit_block`. Any extra queued submissions remain queued for the next round.
- **Daily cap:** the validator enforces a global rolling 24-hour cap (`MAX_ROUNDS_PER_24H`, default **1 round / 24h** across all campaigns). If a round has already started within the last 24 hours, queued submissions wait until that 24-hour window clears.

Check live queue depth and exact per-campaign thresholds with `radiant-sdk rounds --campaign <campaign_id>` or `GET /v1/campaigns/<campaign_id>/rounds`.

## Reveals, Leaderboard & Forking

Every evaluated submission (winner or loser) is revealed after its first
completed round settles:

- **Standard reveal delay:** 48 hours (`visibility.reveal_delay_s`), unless the
  campaign sets `visibility.mode = "private"`.
- **Fast reveal:** if the round's leader scored below the campaign's
  `fast_reveal_quality_threshold`, every submission scored in that round uses
  the shorter `fast_reveal_delay_s` instead.
- **What is revealed:** your stripped code zip (with `.env` removed and verified
  against your committed `code_sha256`) is published to the public storage
  prefix, and your validator-pinned Hugging Face weights repo is switched from
  private to public. Once revealed, a submission stays public permanently.

Inspect rounds, check your submission's scores, or fork any revealed solution:

```bash
# Monitor recent rounds + queued challenger count
radiant-sdk rounds --campaign testnet-cxr-002

# Full per-round scorecard (Quality / Speed / Cost / Final / per-label AUROC & F-beta)
radiant-sdk rounds --campaign testnet-cxr-002 --round latest
radiant-sdk rounds --campaign testnet-cxr-002 --round <round_id>

# Submission status, gating events, and round scores
radiant-sdk status sha256:<hash>

# Raw JSON endpoints (also usable with curl)
curl -s "$RADIANT_API_URL/v1/campaigns/testnet-cxr-002/rounds"
curl -s "$RADIANT_API_URL/v1/campaigns/testnet-cxr-002/rounds/latest"
curl -s "$RADIANT_API_URL/v1/campaigns/testnet-cxr-002/leader"
curl -s "$RADIANT_API_URL/v1/campaigns/testnet-cxr-002/leader-history"
curl -s "$RADIANT_API_URL/v1/weights"

# Check reveal status & presigned download URL for a submission
curl -s "$RADIANT_API_URL/v1/campaigns/testnet-cxr-002/submissions/sha256:<hash>/solution"

# Fork a revealed solution into a clean directory with a pre-filled .env.template
radiant-sdk prepare --from sha256:<hash> --campaign testnet-cxr-002 --api-url "$RADIANT_API_URL" --out my-fork
```
