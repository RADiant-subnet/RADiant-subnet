# RADiant reference miner (EmbeddingGemma-Biomed MAVL-lite)

Multi-aspect vision-language + Tip-Adapter + domain-debiased linear classifier
built on [`google/embeddinggemma-biomed`](https://huggingface.co/google/embeddinggemma-biomed)
(440M text+vision backbone, `audio_config=None`, BF16 on Modal `L40S`), wrapped
in RADiant's single-image HTTP `/inference` contract
(`radiant_sdk.models.v1:ChestXRayClassifier`).

Unlike the previous DenseNet-121 skeleton (which returned `0.0` for
`tuberculosis` and `silicosis`), this reference miner scores all four
`testnet-cxr-002` pathologies (`tuberculosis`, `silicosis`, `pneumonia`,
`fibrosis`). See the full experiment report, public benchmark audit, and
4-disease ROC / confusion-matrix visuals in
[`../docs/embeddinggemma-mavl-lite-experiment.md`](../docs/embeddinggemma-mavl-lite-experiment.md).

## Quickstart

You need a Modal account (`validate` builds your image and runs a short offline
qualification there, usually a few cents). Log in once with `modal setup`, or
set `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`.

```bash
modal setup
cp -r "$(python -c 'import radiant_sdk, pathlib; print(pathlib.Path(radiant_sdk.__file__).parent / "reference_miner")')" my-miner
cd my-miner
cp .env.template .env
radiant-sdk prepare . --out build
radiant-sdk validate build/solution.zip --campaign testnet-cxr-002
```

## Weights & HAI-DEF notice

The pre-stripped, gate-`g5`-compliant reference weights (~911 MB BF16, with
the unused 300M audio encoder and non-`g5` files removed, plus
`prototypes.safetensors` and `mavl_config.json` trained on commercially
permissive public CXR datasets: NIH ChestX-ray14, RSNA Pneumonia, TBX11K
CC BY 4.0 core split, and XML-verified CC BY/CC0 PMC-OA silicosis) are pinned
in `.env.template` at
[`radiant-bittensor/embeddinggemma-biomed-mavl-lite`](https://huggingface.co/radiant-bittensor/embeddinggemma-biomed-mavl-lite)
(commit `b2a30446b109bbbcbbc76e8c89c7d047daa5cd41`).

To retrain the MAVL-lite prototypes (`prototypes.safetensors` and `mavl_config.json`) on Modal from commercially permissive public CXR datasets and republish:

1. Accept Google's [HAI-DEF Terms of Use](https://developers.google.com/health-ai-developer-foundations/terms) on Hugging Face (and review public-redistribution requirements before submitting to `public_after_reveal` campaigns).
2. Retrain prototypes on Modal (`L40S`): `uv run --extra sdk --with scipy modal run scripts/reference_miner/train_prototypes.py --out-dir /tmp/mavl-artifacts`.
3. From the repository root, run `uv run --extra sdk python scripts/reference_miner/publish_reference_weights.py --artifacts-dir /tmp/mavl-artifacts --out /tmp/ref-weights --repo <your-user>/embeddinggemma-biomed-mavl-lite` (or pass `--update-artifacts-only` when updating an existing stripped repo) to verify gate `g5` and upload.
4. Pin your repo and exact 40-character commit SHA in `.env` with a fine-grained read-only `HF_TOKEN` scoped to that repo.

To test or deploy the same solution locally as a production HTTP `/inference`
service, download the pinned weights into `./weights` and run:

```bash
python -c 'from huggingface_hub import snapshot_download; snapshot_download("radiant-bittensor/embeddinggemma-biomed-mavl-lite", revision="b2a30446b109bbbcbbc76e8c89c7d047daa5cd41", local_dir="./weights")'
radiant-sdk serve . --weights ./weights --labels tuberculosis,silicosis,pneumonia,fibrosis --port 8000
```

## Hardware & dependency notes

- `radiant_solution.json` defaults to `"gpu": "L40S"`, `"cpus": 2`,
  `"memory_mib": 8192` for native BF16 inference (`~9.5 s` cold load,
  `~105 ms` median per study, `~$0.014` for a 100-study round).
- Regenerate `requirements.lock` whenever `requirements.in` changes using
  `radiant-sdk lock requirements.in --out requirements.lock` (or
  `scripts/reference_miner/lock_reference_miner.sh`).
- Single-image inference campaigns do not use `batch_size` — the round
  coordinator sends one base64-encoded 16-bit PNG at a time to `/inference`.
  Round cost accounts for GPU + 3× Modal Sandbox CPU and RAM rates, so keep
  `cpus` and `memory_mib` right-sized for your model.
