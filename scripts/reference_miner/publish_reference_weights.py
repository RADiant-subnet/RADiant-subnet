"""Build, verify, and optionally publish the EmbeddingGemma-Biomed MAVL-lite
reference miner weights bundle on Hugging Face.

Run from the repository root with build + inference dependencies installed:

    HF_TOKEN=<gated-read-token> [HF_UPLOAD_TOKEN=<org-write-token>] \\
      uv run --extra sdk \\
        --with torch --with pillow \\
        --with "transformers>=5.27.0" --with "sentence-transformers[image]>=6.3.0" \\
        --with accelerate \\
        python scripts/reference_miner/publish_reference_weights.py \\
        --artifacts-dir <dir-with-prototypes> --out /tmp/ref-weights \\
        [--repo <user-or-org>/embeddinggemma-biomed-mavl-lite] [--public]

Or refresh ONLY ``LICENSE``, ``NOTICE.txt``, and ``README.md`` on an existing
Hugging Face repository (no torch/transformers or 880 MB weight re-upload):

    HF_UPLOAD_TOKEN=<org-write-token> \\
      uv run --extra sdk python scripts/reference_miner/publish_reference_weights.py \\
        --update-legal-only \\
        --repo radiant-bittensor/embeddinggemma-biomed-mavl-lite --public

Or update ONLY MAVL artifacts (``prototypes.safetensors``, ``mavl_config.json``)
plus legal files (``LICENSE``, ``NOTICE.txt``, ``README.md``) on an existing
Hugging Face repository without re-uploading ``model.safetensors``:

    HF_UPLOAD_TOKEN=<org-write-token> \\
      uv run --extra sdk python scripts/reference_miner/publish_reference_weights.py \\
        --update-artifacts-only \\
        --artifacts-dir <dir-with-prototypes> \\
        --repo radiant-bittensor/embeddinggemma-biomed-mavl-lite --public

What this script does:
1. Downloads ``google/embeddinggemma-biomed`` at a pinned commit (requires
   ``HF_TOKEN`` with access after accepting Google's HAI-DEF Terms of Use).
2. Strips the unused 300M audio encoder tensors (``audio_tower.*``,
   ``embed_audio.*``) from ``model.safetensors`` (~1,526 MB -> ~880 MB BF16),
   sets ``audio_config: null`` in ``config.json``, converts ``chat_template.jinja``
   into ``chat_template.json``, and omits gate-g5-forbidden files
   (``canonical_genes.tsv``, ``chat_template.jinja``, ``tokenizer.model``).
3. Copies ``prototypes.safetensors`` and ``mavl_config.json`` from
   ``--artifacts-dir`` and writes HAI-DEF Section 3.1-compliant ``LICENSE``
   (full HAI-DEF Terms of Use + Section 3.2 flow-down notice), ``NOTICE.txt``,
   and ``README.md``.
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
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

SOURCE_REPO = "google/embeddinggemma-biomed"
SOURCE_REVISION = "a25d1dc4e8aa30d1c18f0dec5562e8fdeb08ef56"
MAX_WEIGHTS_MB = 2048
HAI_DEF_TERMS_URL = "https://developers.google.com/health-ai-developer-foundations/terms"
HAI_DEF_PROHIBITED_USE_URL = (
    "https://developers.google.com/health-ai-developer-foundations/prohibited-use-policy"
)
REQUIRED_HAI_DEF_NOTICE = (
    "HAI-DEF is provided under and subject to the Health AI Developer Foundations "
    f"Terms of Use found at {HAI_DEF_TERMS_URL}"
)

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
license_name: health-ai-developer-foundations
license_link: LICENSE
library_name: sentence-transformers
tags: [chest-x-ray, embeddinggemma, mavl-lite, safetensors, radiant]
---

# EmbeddingGemma-Biomed MAVL-lite (RADiant reference miner weights)

Gate-g5-compliant safetensors **Model Derivative** derived from
[{src}](https://huggingface.co/{src}) at commit `{rev}`:

## Modifications to Upstream Files

- **`model.safetensors`**: Stripped unused 300M audio encoder weights
  (`audio_tower.*`, `embed_audio.*`); recorded upstream source commit in
  safetensors metadata.
- **`config.json`**: Set `"audio_config": null`.
- **`chat_template.json`**: Converted from upstream `chat_template.jinja` into
  gate-g5-compliant JSON format.
- **Omitted non-g5 files**: Excluded `canonical_genes.tsv`,
  `chat_template.jinja`, and `tokenizer.model`.
- **Added MAVL-lite artifacts**: Added multi-aspect text prototypes,
  Tip-Adapter visual prototypes, domain-debiased linear head, and
  5%-clinic-prior calibration tensors in `prototypes.safetensors` and
  `mavl_config.json`.

## License & Use Restrictions (HAI-DEF Terms of Use)

{required_notice}.

By using, reproducing, modifying, distributing, performing, or displaying any
portion of this repository or any derivative thereof, you agree to be bound by
the **Health AI Developer Foundations (HAI-DEF) Terms of Use** (included in full
in [`LICENSE`](./LICENSE) and referenced in [`NOTICE.txt`](./NOTICE.txt)),
including the enforceable **Section 3.2 Use Restrictions**:

- You must **not** use these weights or any Model Derivative for any restricted
  use in the [HAI-DEF Prohibited Use Policy]({prohibited_url}) (which
  includes making automated decisions in domains affecting individual rights or
  well-being such as healthcare, or engaging in unlicensed medical practice).
- You must **not** use these weights or any Model Derivative in any way that
  could cause a Health Regulatory Authority to deem Google a "manufacturer" of a
  medical device.
- You must **not** use these weights or any Model Derivative in violation of
  applicable laws and regulations, and you must seek Health Regulatory
  Authorization when applicable (Section 3.1).
- Any further redistribution of these weights or any Model Derivative
  (including fine-tunes and models distilled from intermediate representations
  or outputs under Section 1.1(h)) must preserve the Section 3.2 use
  restrictions, include a copy of `LICENSE`, include `NOTICE.txt`, and carry
  prominent notices on modified files.

{provenance_section}"""


def _render_provenance_section(training_sources: list[str] | None) -> str:
    """Render an optional provenance section only when backed by actual artifact metadata."""
    if not training_sources:
        return (
            "## Prototype Provenance\n\n"
            "See `mavl_config.json` in this repository (and "
            "`radiant_sdk/docs/embeddinggemma-mavl-lite-experiment.md` for the RADiant "
            "reference revision) for the training and calibration dataset provenance "
            "associated with `prototypes.safetensors`.\n"
        )
    bullets = "\n".join(f"- {src}" for src in training_sources)
    return (
        "## Prototype Training & Calibration Provenance\n\n"
        "`prototypes.safetensors` and `mavl_config.json` declare the following "
        "training/calibration sources:\n\n"
        f"{bullets}\n\n"
        "See `radiant_sdk/docs/embeddinggemma-mavl-lite-experiment.md` in the RADiant "
        "repository for evaluation methodology, split-disjointness scope, and audit metrics.\n"
    )

MODIFICATIONS_SUMMARY = """Derived from {src}@{rev}.

Modified / derived files in this distribution:
- model.safetensors: Stripped unused audio_tower and embed_audio tensors and
  added upstream source metadata.
- config.json: Set "audio_config": null.
- chat_template.json: Converted from upstream chat_template.jinja into
  gate-g5-compliant JSON format.
- Omitted non-g5 files: canonical_genes.tsv, chat_template.jinja,
  tokenizer.model.
- Added files: prototypes.safetensors, mavl_config.json (MAVL-lite prototypes
  and calibration tensors).
"""

NOTICE_TEXT = (
    f"{REQUIRED_HAI_DEF_NOTICE}\n\n"
    + MODIFICATIONS_SUMMARY.format(src=SOURCE_REPO, rev=SOURCE_REVISION)
    + "\n"
    + "Use and redistribution of these weights and any Model Derivatives are\n"
    + "governed by the full Health AI Developer Foundations Terms of Use in\n"
    + "LICENSE, including the enforceable Section 3.2 Use Restrictions and the\n"
    + f"HAI-DEF Prohibited Use Policy ({HAI_DEF_PROHIBITED_USE_URL}).\n"
)

HAI_DEF_TERMS_FULL_TEXT = """Health AI Developer Foundations Terms of Use
Last modified: November 15, 2024
Source: https://developers.google.com/health-ai-developer-foundations/terms

By using, reproducing, modifying, distributing, performing, or displaying any
portion or element of the HAI-DEF Services (as defined below), or otherwise
accepting these Health AI Developer Foundations Terms of Use (the
"Agreement"), you agree to be bound by this Agreement.

Section 1: DEFINITIONS

1.1 Definitions

(a) "Clinical Use" means, any use in diagnosis or treatment of patients
(including as part of a research study).

(b) "Distribution" or "Distribute" means any transmission, publication, or
other sharing of HAI-DEF or Model Derivatives to a third party, including by
providing or making HAI-DEF or its functionality available as a hosted service
via API, web access, or any other electronic or remote means ("Hosted
Service").

(c) "Google" means Google LLC.

(d) "Health AI Developer Foundations" or "HAI-DEF" means the set of machine
learning language models, trained model weights, and parameters identified at
developers.google.com/health-ai-developer-foundations, regardless of the
source that you obtained it from.

(e) "Health AI Developer Foundations Services" or "HAI-DEF Services" means
collectively HAI-DEF or Model Derivatives, including as may be accessed or
used via a Hosted Service.

(f) "Health Regulatory Authority" means any regulatory authority that oversees
health-related products and services, including any national, supra national,
regional, state, or local regulatory authority, department, bureau,
commission, council, or other authority that is responsible for granting
Health Regulatory Authorizations allowing distribution of products, or
overseeing the development, use, manufacture, transport, storage, or
commercialization of products and services for the diagnosis, cure,
prevention, treatment, and/or mitigation of disorders, diseases, or conditions
in humans.

(g) "Health Regulatory Authorization" means, with respect to any country or
jurisdiction, all approvals, registrations, licenses, or authorizations from
the relevant Regulatory Authority in a country or jurisdiction for conducting
research, Clinical Use, marketing and/or commercializing of a product or
service in such country or jurisdiction.

(h) "Model Derivatives" means (i) all modifications to HAI-DEF, (ii) all works
based on HAI-DEF, or (iii) any other machine learning model which is created
by transfer of patterns of the weights, parameters, operations, or Output of
HAI-DEF, to that model in order to cause that model to perform similarly to
HAI-DEF, including distillation methods that use intermediate data
representations or methods based on the generation of synthetic data Outputs
by HAI-DEF for training that model. Outputs are not deemed Model Derivatives.

(i) "Output" means the information content output of HAI-DEF or a Model
Derivative that results from operating or otherwise using HAI-DEF or the Model
Derivative, including via a Hosted Service.

1.2

In this Agreement, "including" means "including but not limited to".

Section 2: ELIGIBILITY AND USAGE

2.1 Eligibility

You represent and warrant that you have the legal capacity to enter into this
Agreement (including being of sufficient age of consent). If you are accessing
or using any of the HAI-DEF Services for or on behalf of a legal entity, (a)
you are entering into this Agreement on behalf of yourself and that legal
entity, (b) you represent and warrant that you have the authority to act on
behalf of and bind that entity to this Agreement, and (c) references to "you"
or "your" in the remainder of this Agreement refers to both you (as an
individual) and that entity.

2.2 Use

You may use, reproduce, modify, Distribute, perform, or display any of the
HAI-DEF Services only in accordance with the terms of this Agreement, and must
not violate (or encourage or permit anyone else to violate) any term of this
Agreement. HAI-DEF's recipe source code, model inference code, model training
code, utility code, and other source code deliverables are licensed under
Apache 2.0 available at https://www.apache.org/licenses/LICENSE-2.0.

Section 3: DISTRIBUTION AND RESTRICTIONS

3.1 Distribution and Redistribution

You may reproduce or Distribute copies of HAI-DEF or Model Derivatives if you
meet all of the following conditions:

- You must include the use restrictions in Section 3.2 as an enforceable
  provision in any agreement (e.g., license agreement, terms of use, etc.)
  governing the use and/or Distribution of HAI-DEF or Model Derivatives and
  you must notify subsequent users you Distribute to that HAI-DEF or Model
  Derivatives are subject to the use restrictions in Section 3.2.
- You must provide all third party recipients of HAI-DEF or Model Derivatives
  a copy of this Agreement.
- You must, when applicable, seek Health Regulatory Authorization from the
  relevant Health Regulatory Authority.
- You must cause any modified files to carry prominent notices stating that
  you modified the files.
- All Distributions (other than through a Hosted Service) must be accompanied
  by a "Notice" text file that contains the following notice: "HAI-DEF is
  provided under and subject to the Health AI Developer Foundations Terms of
  Use found at
  https://developers.google.com/health-ai-developer-foundations/terms".

You may add your own intellectual property statement to your modifications
and, except as set forth in this Section, may provide additional or different
terms and conditions for use, reproduction, or Distribution of your
modifications, or for any such Model Derivatives as a whole, provided your
use, reproduction, modification, Distribution, performance, and display of
HAI-DEF otherwise complies with the terms and conditions of this Agreement. Any
additional or different terms and conditions you impose must not conflict with
the terms of this Agreement.

3.2 Use Restrictions

You must not use any of the HAI-DEF Services:

- for the restricted uses described in the Health AI Developer Foundations
  Prohibited Use Policy at
  https://developers.google.com/health-ai-developer-foundations/prohibited-use-policy
  ("Prohibited Use Policy"), which is hereby incorporated by reference into
  this Agreement;
- for any use that could cause a Health Regulatory Authority to deem Google to
  be a "manufacturer" of a medical device; or
- in violation of applicable laws and regulations.

To the maximum extent permitted by law and without limiting any of Google's
other rights, Google reserves the right to restrict (remotely or otherwise)
usage of any of the HAI-DEF Services that Google reasonably believes are in
violation of this Agreement.

3.3 Generated Output

Google will not claim ownership over any original Outputs you generate using
HAI-DEF. You acknowledge that Google or HAI-DEF may generate the same or
similar Outputs for others, including Google, and that Google reserves all of
Google's rights in the Outputs it generates independently of you. You and your
users are solely responsible for Outputs and their subsequent uses.

Section 4: ADDITIONAL PROVISIONS

4.1 Updates

Google may update HAI-DEF from time to time.

4.2 Trademarks

Nothing in this Agreement grants you any rights to use Google's trademarks,
trade names, logos or to otherwise suggest endorsement or misrepresent the
relationship between you and Google. Google reserves any rights not expressly
granted herein.

4.3 DISCLAIMER OF WARRANTY

UNLESS REQUIRED BY APPLICABLE LAW, THE HAI-DEF SERVICES AND OUTPUTS ARE
PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING ANY WARRANTIES OR CONDITIONS OF TITLE,
NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. YOU
ARE SOLELY RESPONSIBLE FOR DETERMINING THE APPROPRIATENESS OF USING,
REPRODUCING, MODIFYING, PERFORMING, DISPLAYING, OR DISTRIBUTING ANY OF THE
HAI-DEF SERVICES OR OUTPUTS AND ASSUME ANY AND ALL RISKS ASSOCIATED WITH YOUR
USE OR DISTRIBUTION OF ANY OF THE HAI-DEF SERVICES OR OUTPUTS AND YOUR
EXERCISE OF RIGHTS AND PERMISSIONS UNDER THIS AGREEMENT. YOU AGREE THAT GOOGLE
WILL NOT BE DEEMED TO BE FURNISHING ANY MEDICAL ADVICE OR HEALTH CARE SERVICES
BY VIRTUE OF PROVIDING THE HAI-DEF SERVICES.

4.4 LIMITATION OF LIABILITY

TO THE MAXIMUM EXTENT PERMITTED BY APPLICABLE LAW, IN NO EVENT AND UNDER NO
LEGAL THEORY, WHETHER IN TORT (INCLUDING NEGLIGENCE), PRODUCT LIABILITY,
CONTRACT, OR OTHERWISE, UNLESS REQUIRED BY APPLICABLE LAW, WILL GOOGLE OR ITS
AFFILIATES BE LIABLE TO YOU FOR DAMAGES, INCLUDING ANY DIRECT, INDIRECT,
SPECIAL, INCIDENTAL, EXEMPLARY, CONSEQUENTIAL, OR PUNITIVE DAMAGES, OR LOST
PROFITS OF ANY KIND ARISING FROM THIS AGREEMENT OR RELATED TO ANY OF THE
HAI-DEF SERVICES OR OUTPUTS EVEN IF GOOGLE OR ITS AFFILIATES HAVE BEEN ADVISED
OF THE POSSIBILITY OF SUCH DAMAGES.

4.5 Indemnification

Unless prohibited by applicable law, you will defend and indemnify Google, and
its affiliates, directors, officers, employees, and contractors against all
liabilities, damages, losses, costs, fees (including legal fees), and expenses
relating to any allegations or third-party legal proceeding (including
regulatory proceedings) to the extent arising from: (a) your violation of any
term of this Agreement; (b) damage or injury to any person or property as a
result of your use of HAI-DEF (including your modification, Distribution,
reproduction, performance, display, or adaptation of HAI-DEF); (c) your gross
negligence or willful misconduct in connection with HAI-DEF; or (d) any claim
that any modifications or combinations to HAI-DEF made by you, including Model
Derivatives, infringe or violate a third party's intellectual property or
other rights, including applicable privacy or data protection rights.

4.6 Term, Termination, and Survival

The term of this Agreement will commence upon your acceptance of this
Agreement (including acceptance by your use, modification, or Distribution,
reproduction, performance, or display of any portion or element of the HAI-DEF
Services) and will continue in full force and effect until terminated in
accordance with the terms of this Agreement. Google may terminate this
Agreement if you are in breach of any term of this Agreement or if Google
reasonably determines that a Health Regulatory Authority may deem that Google
is, or is reasonably likely to be considered a "manufacturer" of a medical
device in connection with your use of the HAI-DEF Services. Upon termination
of this Agreement, you must delete and cease use and Distribution of all
copies of HAI-DEF and Model Derivatives in your possession or control.
Sections 1, 2.1, 3.3, and 4.2 to 4.7 will survive the termination of this
Agreement.

4.7 General Legal Terms

This Agreement states all terms agreed between the parties and supersedes all
other agreements between the parties relating to its subject matter. If any
provision of this Agreement is held to be invalid, illegal or unenforceable,
the rest of the Agreement will remain in effect. Google's delay or omission in
exercising any right under this Agreement will not be treated as a waiver of
that right. CALIFORNIA LAW WILL GOVERN ALL DISPUTES ARISING OUT OF OR RELATING
TO THIS AGREEMENT AND THE HAI-DEF SERVICES, REGARDLESS OF ANY CONFLICT OF LAWS
RULES. THESE DISPUTES WILL BE RESOLVED EXCLUSIVELY IN THE FEDERAL OR STATE
COURTS OF SANTA CLARA COUNTY, CALIFORNIA, USA, AND THE PARTIES CONSENT TO
PERSONAL JURISDICTION IN THOSE COURTS.
"""

LICENSE_TEXT = (
    f"{REQUIRED_HAI_DEF_NOTICE}\n\n"
    + "DISTRIBUTION & ENFORCEABLE USE RESTRICTIONS NOTICE (HAI-DEF SECTION 3.1 / 3.2)\n"
    + "===============================================================================\n"
    + "By using, reproducing, modifying, distributing, performing, or displaying any\n"
    + "portion of this Model Derivative repository, you agree to be bound by the\n"
    + "Health AI Developer Foundations (HAI-DEF) Terms of Use reproduced in full\n"
    + "below, including the enforceable Use Restrictions in Section 3.2 and the\n"
    + f"HAI-DEF Prohibited Use Policy ({HAI_DEF_PROHIBITED_USE_URL}).\n\n"
    + MODIFICATIONS_SUMMARY.format(src=SOURCE_REPO, rev=SOURCE_REVISION)
    + "\n===============================================================================\n\n"
    + HAI_DEF_TERMS_FULL_TEXT
)


def _validate_mavl_config(cfg_path: Path) -> dict[str, object]:
    """Parse and validate ``mavl_config.json`` before staging or uploading."""
    try:
        parsed = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid mavl_config.json ({cfg_path}): {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"invalid mavl_config.json ({cfg_path}): expected JSON object")
    labels = parsed.get("labels")
    if not isinstance(labels, list) or not labels or not all(isinstance(x, str) and x.strip() for x in labels):
        raise ValueError(f"invalid mavl_config.json ({cfg_path}): 'labels' must be a non-empty list of strings")
    return parsed


def write_legal_files(out_dir: Path, *, training_sources: list[str] | None = None) -> list[Path]:
    """Write HAI-DEF-compliant LICENSE, NOTICE.txt, and README.md into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    license_path = out_dir / "LICENSE"
    notice_path = out_dir / "NOTICE.txt"
    readme_path = out_dir / "README.md"
    license_path.write_text(LICENSE_TEXT, encoding="utf-8")
    notice_path.write_text(NOTICE_TEXT, encoding="utf-8")
    readme_path.write_text(
        CARD.format(
            src=SOURCE_REPO,
            rev=SOURCE_REVISION,
            required_notice=REQUIRED_HAI_DEF_NOTICE,
            prohibited_url=HAI_DEF_PROHIBITED_USE_URL,
            provenance_section=_render_provenance_section(training_sources),
        ),
        encoding="utf-8",
    )
    return [license_path, notice_path, readme_path]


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

    cfg_parsed = _validate_mavl_config(cfg_src)
    raw_sources = cfg_parsed.get("training_sources")
    training_sources = (
        [str(s) for s in raw_sources if isinstance(s, str) and s.strip()]
        if isinstance(raw_sources, list)
        else None
    )
    shutil.copy2(proto_src, out_dir / "prototypes.safetensors")
    shutil.copy2(cfg_src, out_dir / "mavl_config.json")
    write_legal_files(out_dir, training_sources=training_sources)
    return out_dir


def _upload_folder_checked(
    *,
    repo: str,
    folder_path: Path,
    public: bool,
    upload_token: str | None,
    commit_message: str,
    create_repo: bool = True,
) -> tuple[int, str | None]:
    from huggingface_hub import HfApi
    from radiant_sdk import reasons as R
    from radiant_sdk.checks import check_weight_files

    api = HfApi(token=upload_token)
    if create_repo:
        api.create_repo(repo, repo_type="model", private=not public, exist_ok=True)
    if not public and not api.repo_info(repo_id=repo, repo_type="model").private:
        print(
            f"refusing to upload to public repository {repo}; "
            "pass --public only after verifying redistribution rights",
            file=sys.stderr,
        )
        return 1, None

    # Reject forbidden pre-existing files in the target repo before creating an upload commit.
    existing_files = api.list_repo_files(repo_id=repo, repo_type="model")
    if existing_files:
        try:
            check_weight_files([*existing_files, "model.safetensors"], ["safetensors"])
        except R.SolutionRejected as exc:
            print(
                f"refusing to upload to {repo}: existing repository files fail gate g5 "
                f"({exc}). Publish to a clean repository instead.",
                file=sys.stderr,
            )
            return 1, None

    commit = api.upload_folder(
        repo_id=repo,
        folder_path=str(folder_path),
        commit_message=commit_message,
    )
    remote_files = api.list_repo_files(repo_id=repo, revision=commit.oid, repo_type="model")
    try:
        check_weight_files(remote_files, ["safetensors"])
    except R.SolutionRejected as exc:
        print(
            f"refusing to publish revision pin {repo}@{commit.oid}: remote repository contains "
            f"files that gate g5 will reject ({exc}). Publish to a clean repository instead.",
            file=sys.stderr,
        )
        return 1, None
    print(f"published {repo} at {commit.oid}")
    print(
        f"set in radiant_sdk/reference_miner/.env:\n"
        f"  HF_REPO_ID={repo}\n"
        f"  HF_REVISION={commit.oid}"
    )
    return 0, commit.oid


def stage_artifacts_and_legal(out_dir: Path, artifacts_dir: Path) -> list[Path]:
    """Validate & copy ``prototypes.safetensors`` + ``mavl_config.json`` and write legal files into ``out_dir``."""
    proto_src = artifacts_dir / "prototypes.safetensors"
    cfg_src = artifacts_dir / "mavl_config.json"
    for required in (proto_src, cfg_src):
        if not required.is_file():
            raise FileNotFoundError(f"missing required MAVL artifact: {required}")
    cfg_parsed = _validate_mavl_config(cfg_src)
    raw_sources = cfg_parsed.get("training_sources")
    training_sources = (
        [str(s) for s in raw_sources if isinstance(s, str) and s.strip()]
        if isinstance(raw_sources, list)
        else None
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    proto_dst = out_dir / "prototypes.safetensors"
    cfg_dst = out_dir / "mavl_config.json"
    shutil.copy2(proto_src, proto_dst)
    shutil.copy2(cfg_src, cfg_dst)
    legal = write_legal_files(out_dir, training_sources=training_sources)
    return [proto_dst, cfg_dst, *legal]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output directory for the stripped weights bundle (optional with --update-legal-only / --update-artifacts-only)",
    )
    p.add_argument(
        "--artifacts-dir",
        type=Path,
        default=None,
        help="directory containing prototypes.safetensors and mavl_config.json (required unless --update-legal-only)",
    )
    p.add_argument(
        "--update-legal-only",
        action="store_true",
        help="write/upload only LICENSE, NOTICE.txt, and README.md without downloading or re-uploading weights",
    )
    p.add_argument(
        "--update-artifacts-only",
        action="store_true",
        help="write/upload only prototypes.safetensors, mavl_config.json, and legal files without re-uploading model.safetensors",
    )
    p.add_argument("--repo", help="org/name to upload to; omit to build and verify locally only")
    p.add_argument(
        "--public",
        action="store_true",
        help="allow uploading to a public HF repo (default is private; verify HAI-DEF redistribution terms first)",
    )
    p.add_argument(
        "--skip-inference-verify",
        action="store_true",
        help="skip local CPU EmbeddingGemmaMAVLLite warmup verification (still runs gate g5 file checks)",
    )
    args = p.parse_args(argv)

    if args.update_legal_only and args.update_artifacts_only:
        p.error("--update-legal-only and --update-artifacts-only are mutually exclusive")

    token = os.environ.get("HF_TOKEN") or None
    upload_token = os.environ.get("HF_UPLOAD_TOKEN") or token

    if args.update_legal_only:
        if not args.repo and args.out is None:
            p.error("--update-legal-only requires --repo and/or --out")
        if args.out is not None:
            written = write_legal_files(args.out)
            print(f"wrote legal files to {args.out}: {', '.join(fp.name for fp in written)}")
            if not args.repo:
                return 0
        with tempfile.TemporaryDirectory(prefix="radiant-hai-def-legal-") as tmpdir:
            tmp_path = Path(tmpdir)
            written = write_legal_files(tmp_path)
            print(f"staged legal files: {', '.join(fp.name for fp in written)}")
            rc, _ = _upload_folder_checked(
                repo=args.repo,
                folder_path=tmp_path,
                public=args.public,
                upload_token=upload_token,
                commit_message="docs(license): add full HAI-DEF Terms of Use, Section 3.2 notices, and exact NOTICE.txt",
                create_repo=False,
            )
            return rc

    if args.update_artifacts_only:
        if args.artifacts_dir is None:
            p.error("--update-artifacts-only requires --artifacts-dir")
        if not args.repo and args.out is None:
            p.error("--update-artifacts-only requires --repo and/or --out")
        if args.out is not None:
            _validate_non_overlapping_dirs(args.out, args.artifacts_dir)
            written = stage_artifacts_and_legal(args.out, args.artifacts_dir)
            print(f"wrote artifacts + legal files to {args.out}: {', '.join(fp.name for fp in written)}")
            if not args.repo:
                return 0
        with tempfile.TemporaryDirectory(prefix="radiant-mavl-artifacts-") as tmpdir:
            tmp_path = Path(tmpdir)
            written = stage_artifacts_and_legal(tmp_path, args.artifacts_dir)
            print(f"staged artifacts + legal files: {', '.join(fp.name for fp in written)}")
            rc, _ = _upload_folder_checked(
                repo=args.repo,
                folder_path=tmp_path,
                public=args.public,
                upload_token=upload_token,
                commit_message="feat(weights): retrain MAVL-lite prototypes on commercially permissive CXR datasets",
                create_repo=False,
            )
            return rc

    if args.out is None or args.artifacts_dir is None:
        p.error("--out and --artifacts-dir are required unless --update-legal-only is set")

    build_bundle(args.out, args.artifacts_dir, token)
    verify_bundle(args.out, skip_inference=args.skip_inference_verify)

    if args.repo:
        rc, _ = _upload_folder_checked(
            repo=args.repo,
            folder_path=args.out,
            public=args.public,
            upload_token=upload_token,
            commit_message=f"EmbeddingGemma-Biomed MAVL-lite stripped bundle from {SOURCE_REPO}@{SOURCE_REVISION[:12]}",
            create_repo=True,
        )
        return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
