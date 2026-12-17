# RADiant reference miner

DenseNet-121 from torchxrayvision (`densenet121-res224-all`), wrapped in the
single-image HTTP `/inference` contract (`radiant_sdk.models.v1:ChestXRayClassifier`).
It is a working starting point, not a competitive entry: labels DenseNet has no
output for, such as tuberculosis and silicosis, always get 0.0.

You need a Modal account: `validate` builds your image and runs a short
offline qualification there, usually a few cents. Log in once with
`modal setup`, or set `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`.

```bash
modal setup
cp -r "$(python -c 'import radiant_sdk, pathlib; print(pathlib.Path(radiant_sdk.__file__).parent / "reference_miner")')" my-miner
cd my-miner
cp .env.template .env
radiant-sdk prepare . --out build
radiant-sdk validate build/solution.zip --campaign testnet-cxr-002
```

To test or deploy the same solution locally as a production HTTP `/inference` service, first download the pinned weights from `.env` into `./weights` (or pass `--weights` pointing at your local weights directory):

```bash
python -c 'from huggingface_hub import snapshot_download; snapshot_download("radiant-bittensor/densenet121-res224-all-safetensors", revision="22f17963d9f9f3dc48045cadce33f4a4f41f237b", local_dir="./weights")'
radiant-sdk serve . --weights ./weights --labels tuberculosis,silicosis,pneumonia,fibrosis --port 8000
```

To improve it, fine-tune on your own data, push the weights to a private
Hugging Face repo, point `.env` at that repo's commit with a fine-grained
read-only token, and change `map_to_labels`.

Tune your Modal Sandbox hardware in `radiant_solution.json` (`gpu`, `cpus`,
`memory_mib`) within the campaign manifest's `hardware` caps. Single-image
inference campaigns do not use `batch_size` — the round coordinator sends one
base64-encoded 16-bit PNG at a time to `/inference`. You may also set
`"gpu": null` for a GPU-less CPU-only submission (always allowed, with `$0` GPU
cost). The validator harness never pre-imports `torch` on either GPU or CPU
sandboxes, so you only pay for the frameworks your `model.py` actually imports.
Round cost accounts for GPU + 3× Modal Sandbox CPU and RAM rates, so keep `cpus`
and `memory_mib` right-sized for your model.
