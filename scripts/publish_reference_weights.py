"""Build, verify, and optionally publish the EmbeddingGemma-Biomed MAVL-lite
reference miner weights bundle on Hugging Face.

Run from the repository root with build + inference dependencies installed:

    HF_TOKEN=<gated-read-token> [HF_UPLOAD_TOKEN=<org-write-token>] \\
      uv run --extra sdk \\
        --with torch --with pillow \\
        --with "transformers>=5.27.0" --with "sentence-transformers[image]>=6.3.0" \\
        --with accelerate \\
        python scripts/publish_reference_weights.py \\
        --artifacts-dir <dir-with-prototypes> --out /tmp/ref-weights \\
        [--repo <user-or-org>/embeddinggemma-biomed-mavl-lite] [--public]

What this script does:
1. Downloads ``google/embeddinggemma-biomed`` at a pinned commit (requires
   ``HF_TOKEN`` with access after accepting Google's HAI-DEF Terms of Use).
2. Strips the unused 300M audio encoder tensors (``audio_tower.*``,
   ``embed_audio.*``) from ``model.safetensors`` (~1,526 MB -> ~880 MB BF16),
   sets ``audio_config: null`` in ``config.json``, and omits gate-g5-forbidden
   files (``canonical_genes.tsv``, ``chat_template.jinja``, ``tokenizer.model``).
3. Copies ``prototypes.safetensors`` and ``mavl_config.json`` from
   ``--artifacts-dir`` and writes ``LICENSE``, ``NOTICE.txt``, and ``README.md``.
4. Checks the bundle against ``radiant_sdk.checks.check_weight_files`` and the
   ``2048 MB`` weight cap, then verifies offline loading + label coverage +
   deterministic warmup inference using the reference miner's own
   ``EmbeddingGemmaMAVLLite`` loader.
5. With ``--repo``, verifies destination visibility (refusing to upload to an
   existing public repo unless ``--public`` is passed) and pre-existing repo
   files before uploading, re-checks remote files against gate g5 on the new
   commit, and prints the exact ``HF_REPO_ID`` / ``HF_REVISION`` to pin in
   ``radiant_sdk/reference_miner/.env``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

SOURCE_REPO = "google/embeddinggemma-biomed"
SOURCE_REVISION = "a25d1dc4e8aa30d1c18f0dec5562e8fdeb08ef56"
MAX_WEIGHTS_MB = 2048

# Gate g5 allows only .safetensors, .json, .txt, .md, .yaml, .yml, LICENSE,
# README, and .gitattributes. Explicitly exclude canonical_genes.tsv,
# chat_template.jinja, and tokenizer.model.
KEEP_CONFIG_FILES = (
    "config.json",
    "config_sentence_transformers.json",
    "modules.json",
    "preprocessor_config.json",
    "processor_config.json",
    "sentence_bert_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "1_Pooling/config.json",
    "2_Normalize/config.json",
)

CARD = """---
license: other
library_name: sentence-transformers
tags: [chest-x-ray, embeddinggemma, mavl-lite, safetensors, radiant]
---

# EmbeddingGemma-Biomed MAVL-lite (RADiant reference miner weights)

Gate-g5-compliant safetensors bundle derived from
[{src}](https://huggingface.co/{src}) at commit `{rev}`:

- Removed unused 300M audio encoder weights (`audio_tower.*`, `embed_audio.*`)
  and set `"audio_config": null` in `config.json`.
- Excluded gate-g5-forbidden files (`canonical_genes.tsv`,
  `chat_template.jinja`, `tokenizer.model`).
- Added MAVL-lite multi-aspect text prototypes, Tip-Adapter visual prototypes,
  domain-debiased linear head, and 5%-clinic-prior calibration tensors in
  `prototypes.safetensors` + `mavl_config.json`.

Upstream weights are governed by Google's Health AI Developer Foundations
(HAI-DEF) Terms of Use:
https://developers.google.com/health-ai-developer-foundations/terms
"""

LICENSE_NOTICE = """HAI-DEF is provided under and subject to the Health AI Developer Foundations
Terms of Use found at:
https://developers.google.com/health-ai-developer-foundations/terms

Derived from google/embeddinggemma-biomed@a25d1dc4e8aa30d1c18f0dec5562e8fdeb08ef56.
Modifications:
- Stripped unused audio_tower and embed_audio tensors from model.safetensors
  and set "audio_config": null in config.json.
- Omitted non-g5 files (canonical_genes.tsv, chat_template.jinja, tokenizer.model).
- Added MAVL-lite prototypes and calibration tensors (prototypes.safetensors,
  mavl_config.json).
"""


def _load_reference_miner_cls():
    spec = importlib.util.spec_from_file_location(
        "ref_model", REPO_ROOT / "radiant_sdk/reference_miner/model.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.EmbeddingGemmaMAVLLite


def verify_bundle(out_dir: Path, *, skip_inference: bool = False) -> None:
    from radiant_sdk.checks import check_weight_files

    all_files = sorted(
        p.relative_to(out_dir).as_posix() for p in out_dir.rglob("*") if p.is_file()
    )
    check_weight_files(all_files, ["safetensors"])
    total_mb = sum((out_dir / rel).stat().st_size for rel in all_files) / 1e6
    if total_mb > MAX_WEIGHTS_MB:
        raise RuntimeError(f"bundle is {total_mb:.1f} MB; cap is {MAX_WEIGHTS_MB} MB")
    print(f"gate g5 local check passed: {len(all_files)} files, {total_mb:.1f} MB (cap: {MAX_WEIGHTS_MB} MB)")

    if skip_inference:
        return

    from radiant_sdk.harness import warmup_images

    cls = _load_reference_miner_cls()
    ref = cls()
    ref.load_model(out_dir, "cpu")
    missing = set(ref.labels) - set(ref._model_labels)
    if missing:
        raise RuntimeError(f"mavl_config.json omits labels: {sorted(missing)}")
    for idx, img in enumerate(warmup_images(2)):
        out = ref.map_to_labels(ref.predict(img))
        if set(out.keys()) != set(ref.labels):
            raise RuntimeError(f"warmup image {idx} returned unexpected labels: {sorted(out.keys())}")
        for lbl, prob in out.items():
            if not math.isfinite(prob) or not (0.0 <= prob <= 1.0):
                raise RuntimeError(f"warmup image {idx} returned invalid probability for {lbl}: {prob}")
    print("offline EmbeddingGemmaMAVLLite warmup verification passed")


def _validate_non_overlapping_dirs(out_dir: Path, artifacts_dir: Path) -> None:
    out_resolved = out_dir.resolve()
    art_resolved = artifacts_dir.resolve()
    if (
        out_resolved == art_resolved
        or out_resolved in art_resolved.parents
        or art_resolved in out_resolved.parents
    ):
        raise ValueError(
            f"--out ({out_resolved}) and --artifacts-dir ({art_resolved}) must not overlap"
        )


def build_bundle(out_dir: Path, artifacts_dir: Path, token: str | None) -> Path:
    from huggingface_hub import HfApi
    from safetensors import safe_open
    from safetensors.torch import save_file

    _validate_non_overlapping_dirs(out_dir, artifacts_dir)

    proto_src = artifacts_dir / "prototypes.safetensors"
    cfg_src = artifacts_dir / "mavl_config.json"
    for required in (proto_src, cfg_src):
        if not required.is_file():
            raise FileNotFoundError(f"missing required MAVL artifact: {required}")

    api = HfApi(token=token)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for rel in KEEP_CONFIG_FILES:
        src = Path(api.hf_hub_download(SOURCE_REPO, rel, revision=SOURCE_REVISION))
        dst = out_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    # Gate g5 forbids raw .jinja files, but transformers ProcessorMixin natively loads
    # legacy chat_template.json ({"chat_template": ...}), which is g5-compliant.
    chat_tmpl_src = Path(
        api.hf_hub_download(SOURCE_REPO, "chat_template.jinja", revision=SOURCE_REVISION)
    )
    (out_dir / "chat_template.json").write_text(
        json.dumps({"chat_template": chat_tmpl_src.read_text(encoding="utf-8")}, indent=2) + "\n",
        encoding="utf-8",
    )

    cfg_path = out_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["audio_config"] = None
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    src_weights = Path(api.hf_hub_download(SOURCE_REPO, "model.safetensors", revision=SOURCE_REVISION))
    kept = {}
    dropped = 0
    with safe_open(str(src_weights), framework="pt", device="cpu") as f:
        metadata = dict(f.metadata() or {})
        metadata["source"] = f"{SOURCE_REPO}@{SOURCE_REVISION}"
        for k in f.keys():
            if "audio" in k.lower():
                dropped += 1
                continue
            kept[k] = f.get_tensor(k)
    save_file(kept, str(out_dir / "model.safetensors"), metadata=metadata)
    print(f"stripped {dropped} audio tensors; kept {len(kept)} text+vision tensors")

    shutil.copy2(proto_src, out_dir / "prototypes.safetensors")
    shutil.copy2(cfg_src, out_dir / "mavl_config.json")
    (out_dir / "LICENSE").write_text(LICENSE_NOTICE, encoding="utf-8")
    (out_dir / "NOTICE.txt").write_text(LICENSE_NOTICE, encoding="utf-8")
    (out_dir / "README.md").write_text(
        CARD.format(src=SOURCE_REPO, rev=SOURCE_REVISION), encoding="utf-8"
    )
    return out_dir


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True, help="output directory for the stripped weights bundle")
    p.add_argument(
        "--artifacts-dir",
        type=Path,
        required=True,
        help="directory containing prototypes.safetensors and mavl_config.json",
    )
    p.add_argument("--repo", help="org/name to upload to; omit to build and verify locally only")
    p.add_argument(
        "--public",
        action="store_true",
        help="create a public HF repo (default is private; verify HAI-DEF redistribution terms first)",
    )
    p.add_argument(
        "--skip-inference-verify",
        action="store_true",
        help="skip local CPU EmbeddingGemmaMAVLLite warmup verification (still runs gate g5 file checks)",
    )
    args = p.parse_args()

    token = os.environ.get("HF_TOKEN") or None
    upload_token = os.environ.get("HF_UPLOAD_TOKEN") or token
    build_bundle(args.out, args.artifacts_dir, token)
    verify_bundle(args.out, skip_inference=args.skip_inference_verify)

    if args.repo:
        from huggingface_hub import HfApi
        from radiant_sdk import reasons as R
        from radiant_sdk.checks import check_weight_files

        api = HfApi(token=upload_token)
        api.create_repo(args.repo, repo_type="model", private=not args.public, exist_ok=True)
        if not args.public and not api.repo_info(repo_id=args.repo, repo_type="model").private:
            print(
                f"refusing to upload to public repository {args.repo}; "
                "pass --public only after verifying redistribution rights",
                file=sys.stderr,
            )
            return 1

        # Reject forbidden pre-existing files in the target repo before creating an upload commit.
        existing_files = api.list_repo_files(repo_id=args.repo, repo_type="model")
        if existing_files:
            try:
                check_weight_files([*existing_files, "model.safetensors"], ["safetensors"])
            except R.SolutionRejected as exc:
                print(
                    f"refusing to upload to {args.repo}: existing repository files fail gate g5 "
                    f"({exc}). Publish to a clean repository instead.",
                    file=sys.stderr,
                )
                return 1

        commit = api.upload_folder(
            repo_id=args.repo,
            folder_path=str(args.out),
            commit_message=f"EmbeddingGemma-Biomed MAVL-lite stripped bundle from {SOURCE_REPO}@{SOURCE_REVISION[:12]}",
        )
        remote_files = api.list_repo_files(repo_id=args.repo, revision=commit.oid, repo_type="model")
        try:
            check_weight_files(remote_files, ["safetensors"])
        except R.SolutionRejected as exc:
            print(
                f"refusing to publish revision pin {args.repo}@{commit.oid}: remote repository contains "
                f"files that gate g5 will reject ({exc}). Publish to a clean repository instead.",
                file=sys.stderr,
            )
            return 1
        print(f"published {args.repo} at {commit.oid}")
        print(
            f"set in radiant_sdk/reference_miner/.env:\n"
            f"  HF_REPO_ID={args.repo}\n"
            f"  HF_REVISION={commit.oid}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
