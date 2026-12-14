# Native Inference Engines & `radiant-v2` Gate Architecture

**Status:** Phase 1 (safe foundations) implemented in this PR; Phase 2 (offline native build sandbox & curated PyPI allowlist) specified below for follow-up.

---

## 1. Context & Design Goals

Miners submitting to RADiant implement `radiant_sdk.models.v1:ChestXRayClassifier` ([`radiant_sdk/models/v1.py`](../../radiant_sdk/models/v1.py)), which is already **framework-agnostic** at the Python boundary: inputs are raw 2-D `numpy.uint16` arrays and outputs are `{label: float}` probabilities.

To let miners compete on bare-metal inference engines (C, C++, CUDA, PTX/SASS, Rust, Zig, Assembly, TensorRT, ONNX Runtime, `ggml`/`llama.cpp`-style engines) without compromising validator security or exploding Modal bills, we align the gate pipeline with RADiant's actual security boundaries:

1. **Modal Serverless isolation is the real runtime boundary:** Both validators (`g8`/`R6`) and end-users/coding agents (`radiant-sdk validate`, documented in [`radiant_sdk/AGENTS.md`](../../radiant_sdk/AGENTS.md)) execute untrusted miner code inside offline Modal Sandboxes (`block_network=True`, `secrets=[]`, `include_oidc_identity_token=False`, unprivileged `nobody` worker, hermetic `/opt/radiant-venv` parent harness, label-free `/inputs` volume).
2. **Core invariants that must NEVER weaken:**
   - **Zero credential/data leakage:** No miner code or miner build script may ever run in a context that holds validator secrets (`HF_PIN_TOKEN`, Modal tokens, DataHive keys, S3/DB credentials) or can modify the root filesystem of an image later booted with secrets.
   - **Bounded Modal bills:** Every build, qualification, and round phase remains bounded by explicit CPU, RAM, disk, and wall-clock caps (`modal_build_timeout_s`, `native_build_timeout_s`, `max_weights_mb`, `model_load_timeout_s`, `eval_timeout`).
   - **Archive / DoS hygiene (`g2`):** Zip-bomb streaming decompression limits, symlink bans, path-escape bans, encrypted-entry bans, and nested-archive bans stay strictly enforced.
   - **Reproducible, open R7 reveals:** Revealed solutions remain auditable source + immutable pinned weights, rather than opaque personal `.so` wheels hosted on PyPI that can hide logic or be yanked after winning.

### Timing Boundary Clarification (`0.15 S` and `0.15 C`)
- **Excluded from `sandbox_wall_s`:** Container image build (`g7`), Modal GPU scheduling/cold-boot, image pull, parent harness startup, and `--check-isolation` probes.
- **Included in `sandbox_wall_s`:** Worker startup + `import model.py` + `load_model()` + batched inference (`STARTED_MARKER` -> process exit). `0.15 S` intentionally scores on `sandbox_wall_s` (not post-`LOADED_MARKER` `host_eval_s`) per Red-Team Finding #2 ([`docs/security/redteam-2026-12-06.md`](../security/redteam-2026-12-06.md)): `/inputs` is mounted read-only for the entire sandbox lifetime, so timing only post-`load_model()` would allow miners to precompute predictions inside `load_model()`.

---

## 2. Phase 1 — Safe Foundations (Implemented in This PR)

All Phase 1 changes are **100% backwards-compatible** with existing `radiant-v1` campaigns and auditor replay (`radiant-v1` + `["safetensors"]` remain the defaults):

1. **Torch-free GPU probing in the trusted parent (`radiant_sdk/harness.py`):**
   - Added `_probe_host_device()` using `nvidia-smi --query-gpu=name --format=csv,noheader` (respecting `CUDA_VISIBLE_DEVICES`, with Linux `/dev/nvidia0` fallback) before `STARTED_MARKER` is emitted.
   - `_spawn_and_load()` passes `--device` to `_worker_main()`, which **never imports `torch`**.
   - **Impact:** Non-PyTorch models (ONNX Runtime, TensorRT, OpenVINO, JAX, C/Rust/CUDA/Assembly engines) no longer pay PyTorch's ~1.5–2.5s cold-import tax inside `sandbox_wall_s`, and `device`/`observed_gpu` are measured directly by the trusted parent instead of being self-reported by the untrusted worker.

2. **Opt-in `weights_formats: ["any"]` (`campaign/models.py`, `radiant_sdk/checks.py`):**
   - Campaigns can now opt into `gates.weights_formats: ["any"]` (while `"safetensors"` remains the default and `"any"` cannot be combined with specific formats).
   - Unlocks `.gguf`, `.onnx`, TensorRT `.engine`/`.plan`, `.pt`/`.pth`, raw quantized `.bin`/`.q4`/`.fp8`, etc., since end-users and validators both execute inside Modal Sandboxes.
   - Path-escape, symlink, `max_weights_mb` streaming cap, exact 40-char HF commit SHA, and LFS SHA-256 verification remain strictly enforced in `check_weights_metadata()` / `fetch_weights()`.

3. **Opt-in `obfuscation_rules: "radiant-v2"` (`campaign/models.py`, `radiant_sdk/checks.py`, `radiant_sdk/obfuscation.py`):**
   - Campaigns opting into `"radiant-v2"` lift runtime-only static bans (`subprocess`, `multiprocessing`, `ctypes`, `cffi`, `load_inline`, `cpp_extension`, `nvrtc`, `RawKernel`, `RawModule`, `torch.ops.load_library`, `os.system`/`exec*`/`spawn*`) so miners have full runtime freedom inside Modal's `block_network=True` sandbox.
   - Preserves `g2` archive safety, `ChestXRayClassifier` contract verification, and `reviewer_directed_text` prompt-injection tripwires across all text files.
   - Existing `radiant-v1` behavior is unchanged.

4. **Fork-safety guidance for coding agents (`radiant_sdk/AGENTS.md` — already landed in PR #45):**
   - Documents prompt-injection hygiene, never executing forked code / installing `requirements.lock` / loading non-safetensors checkpoints on the host machine, using `radiant-sdk validate` (offline Modal Sandbox), and keeping secrets out of networked Modal fine-tuning jobs.

---

## 3. Phase 2 — Native Build Pipeline & PyPI Allowlist (Follow-Up Spec)

### Critical Security Invariant: Never Run Miner Build Scripts in Modal `image.run_commands()`
Modal's image builder (`image.run_commands()`) runs as **`root` with full internet access**. Running miner build scripts (`build.sh`, `Makefile`, `setup.py`, `Cargo.toml` build scripts) inside `image.run_commands()` creates **two severe vulnerabilities**:
1. **`HF_PIN_TOKEN` theft at `g9` & parent harness takeover at `R6`:** A root build step can backdoor `/opt/radiant-venv/bin/python`, `/etc/ld.so.preload`, or `/lib/*` inside `image_id`. Gate `g9` (`build/hf_pin.py:pin_from_image`) boots `image_id` with **network access + `HF_PIN_TOKEN` (org write token)**, and `g8`/`R6` run the trusted parent harness as root inside `image_id`.
2. **Networked compute abuse:** A miner could pay the campaign submission fee to run arbitrary networked workloads inside the validator's Modal org for up to `modal_build_timeout_s`.

### Safe 3-Stage Build & Pin Architecture

```text
g7a (Trusted networked Modal image build — ZERO miner code executes)
  ├── base_image ("default" or opt-in "native" toolchain image)
  ├── allowlisted PyPI wheels (--only-binary=:all: --require-hashes + _WHEEL_SCAN_PY)
  ├── stream & verify /weights from HF (any allowed weight format, <= max_weights_mb)
  └── copy /opt/radiant/radiant_sdk + unpack verified /solution
         │
         ├──► clean_image_id ─────────────────────────────────────────► g9: pin_from_image(clean_image_id)
         │                                                              (HF_PIN_TOKEN NEVER touches miner-built layers)
         ▼
g7b (Optional offline compile sandbox — ONLY if submission includes build.sh)
  ├── Modal Sandbox from clean_image_id
  ├── block_network=True, secrets=[], include_oidc_identity_token=False
  ├── user=nobody (cannot touch /opt/radiant-venv, /usr, /lib, /etc, or /weights)
  ├── fixed bill caps: native_build_timeout_s (e.g. 600s), cpu=4, memory=8192 MiB, output <= 256 MB
  ├── executes /solution/build.sh -> writes compiled .so / binaries to /solution/build/
  └── sb.snapshot_filesystem() -> final_image_id ─────────────────────► g8 qualification & R6 rounds
```

### Phase 2 Implementation Checklist
- [ ] **Curated PyPI allowlist in `check_lock()`:** Campaign-configurable trusted package allowlist (e.g., `torch`, `torchvision`, `numpy`, `scipy`, `pillow`, `safetensors`, `timm`, `transformers`, `monai`, `albumentations`, `opencv-python-headless`, `scikit-learn`, `einops`, `open-clip-torch`, `onnxruntime-gpu`, `tensorrt`, `openvino`, `triton`, `jax`, `jaxlib`, `numba`, `pybind11`, `nanobind`, `cython`, `maturin`, etc. + pinned transitive deps). Closes opaque personal `.so` wheels and prevents vanished PyPI packages from breaking R7 reproducibility.
- [ ] **Expanded UTF-8 source extensions under `src/` (v2 layout):** Allow `.c`, `.cc`, `.cpp`, `.cxx`, `.h`, `.hh`, `.hpp`, `.cu`, `.cuh`, `.ptx`, `.s`, `.S`, `.asm`, `.rs`, `.zig`, `.go`, `.toml`, `.cmake`, `.mk`, `.sh`, plus `Makefile`, `CMakeLists.txt`, `Cargo.toml`, `Cargo.lock`, and top-level `build.sh` (still strictly UTF-8 text, no NUL bytes, no pre-compiled binaries, no symlinks/path escapes/zip bombs). Bump `MAX_FILES` (e.g., `200 -> 1500`) and allow larger zip caps for vendored C/Rust sources.
- [ ] **Opt-in `"toolchain": "default" | "native"` in `radiant_solution.json`:** Keep default Python image lean; `"native"` pre-installs `gcc`/`g++`/`clang`, CUDA toolkit (`nvcc` for `sm_75`/`sm_89` cross-compilation without needing a GPU during build), `rustc`/`cargo`, `nasm`, `cmake`, `ninja`, `make`, `pybind11`/`nanobind`, plus an optional offline Cargo vendor cache (`pyo3`, `safetensors`, `memmap2`, `ndarray`, `rayon`, `cudarc`, `half`, `bytemuck`).
- [ ] **Implement `g7b` offline `nobody` compile sandbox (`build/modal_image.py`, `radiant_sdk/validate.py`, `worker/pipeline.py`):** Run `/solution/build.sh` inside a `block_network=True`, `secrets=[]`, `user=nobody` Modal Sandbox with hard CPU/RAM/timeout/output caps, snapshot via `sb.snapshot_filesystem()`, and return `(clean_image_id, final_image_id)`.
- [ ] **Wire `g9` (`build/hf_pin.py` + `worker/pipeline.py`) to `clean_image_id`:** Ensure `pin_from_image()` always mounts `HF_PIN_TOKEN` against `clean_image_id` (pre-`g7b`) and never `final_image_id`.
- [ ] **Enforce `limits.image_cap_gb`:** Check built image/snapshot size against manifest cap before advancing to `g8`.
- [ ] **End-to-end tests:** Add integration tests for a minimal C/Rust/CUDA `ChestXRayClassifier` fixture built in `g7b` + negative security tests verifying `build.sh` has no network, no secrets, and cannot modify `/opt/radiant-venv` or `/weights`.
