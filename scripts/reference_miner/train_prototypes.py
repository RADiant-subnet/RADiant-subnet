"""End-to-end Modal training & audit pipeline for the RADiant reference miner
(EmbeddingGemma-Biomed MAVL-lite `prototypes.safetensors` + `mavl_config.json`).

Uses ONLY commercially permissive public chest X-ray datasets:
  1. NIH ChestX-ray14 (NIH Open Access) — fibrosis, pneumonia, healthy, other-disease
  2. RSNA Pneumonia (RSNA Terms, NIH base) — radiologist-adjudicated pneumonia + normals
  3. TBX11K core split (CC BY 4.0; excludes bundled Montgomery/Shenzhen) — TB + healthy
  4. PMC Open Access Commercial Subset (EuropePMC/NCBI JATS XML-verified CC BY / CC0
     with per-figure third-party rights filtering) — silicosis / silicotuberculosis

Examples:
    # Full pipeline on Modal (build commercial dataset -> L40S embeddings -> train & audit):
    uv run --extra sdk --with scipy modal run scripts/reference_miner/train_prototypes.py \\
        --stage all --cache-dir /tmp/mavl-cache --out-dir /tmp/mavl-artifacts

    # Re-run local 5-fold CV training & testnet-cxr-002 audit on cached embeddings only:
    uv run --extra sdk --with scipy python scripts/reference_miner/train_prototypes.py \\
        --cache-dir /tmp/mavl-cache/st280 --out-dir /tmp/mavl-artifacts

    # Publish resulting artifacts to Hugging Face:
    HF_UPLOAD_TOKEN=<token> uv run --extra sdk python scripts/reference_miner/publish_reference_weights.py \\
        --update-artifacts-only --artifacts-dir /tmp/mavl-artifacts \\
        --repo <org>/embeddinggemma-biomed-mavl-lite --public
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import random
import re
import sys
import tarfile
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import modal
import numpy as np

APP_NAME = "radiant-reference-miner-train"
VOL_NAME = "radiant-cxr-commercial"
VOL_ROOT = Path("/vol/cxr_commercial")
MODEL_ID = "radiant-bittensor/embeddinggemma-biomed-mavl-lite"
MODEL_REVISION = "b2a30446b109bbbcbbc76e8c89c7d047daa5cd41"
LABELS = ("tuberculosis", "silicosis", "pneumonia", "fibrosis")


def _repo_root() -> Path:
    """Resolve repository root lazily for local stages (safe when mounted at /root in Modal)."""
    p = Path(__file__).resolve()
    for candidate in p.parents:
        if (candidate / "campaign" / "fixtures" / "testnet-cxr-002.json").is_file():
            return candidate
    if len(p.parents) > 2:
        return p.parents[2]
    return p.parent

TBX11K_TAR_URL = (
    "https://assets.supervisely.com/remote/"
    "eyJsaW5rIjogInMzOi8vc3VwZXJ2aXNlbHktZGF0YXNldHMvMjA2MV9UQlgxMUsvdGJ4MTFrLURhdGFzZXROaW5qYS50YXIiLCAic2lnIjogInRld05hYnlMM3lTK2tFUmI3S3ZkaEEwL3ZkVWtTa1FBc0lka25QTCs4K289In0="
    "?response-content-disposition=attachment%3B%20filename%3D%22tbx11k-DatasetNinja.tar%22"
)

MAVL_ASPECT_PROMPTS: dict[str, dict[str, list[str]]] = {
    "tuberculosis": {
        "positive": [
            "Chest X-ray showing pulmonary tuberculosis with upper lobe cavitary lesions and patchy airspace opacities",
            "Active pulmonary tuberculosis characterized by thick-walled cavities in the apical and upper lung zones",
            "Posteroanterior chest radiograph demonstrating fibronodular infiltrates and apical scarring classic for tuberculosis",
            "Tuberculosis on chest radiograph with miliary micronodules distributed diffusely across both lungs",
            "Chest X-ray with unilateral or bilateral upper lobe consolidation, tree-in-bud centrilobular nodules, and hilar lymphadenopathy due to tuberculosis",
            "Reactivation pulmonary tuberculosis presenting as cavitary upper lobe opacity with volume loss and tracheal deviation",
            "Primary pulmonary tuberculosis showing lobar consolidation with ipsilateral hilar and mediastinal lymphadenopathy and pleural effusion",
            "Radiology report impression: findings highly suspicious for active or post-primary pulmonary tuberculosis",
        ],
        "negative": [
            "Normal chest radiograph with clear lung fields, no upper lobe infiltrates, no cavitation, and no evidence of tuberculosis",
            "Clear lung apices without focal consolidation, cavities, or fibronodular opacities",
            "Normal frontal chest X-ray with sharp costophrenic angles and unremarkable hila and mediastinum",
        ],
    },
    "silicosis": {
        "positive": [
            "Chest X-ray showing silicosis with bilateral symmetric small rounded nodular opacities predominantly in the upper and mid lung zones",
            "Occupational pneumoconiosis and silicosis characterized by diffuse profusion of well-circumscribed 1 to 10 mm rounded nodules in upper and middle zones",
            "Complicated silicosis demonstrating progressive massive fibrosis with bilateral upper lobe conglomerate masses and upward hilar retraction",
            "Chest radiograph of silicosis with bilateral hilar and mediastinal lymphadenopathy showing peripheral eggshell calcification",
            "Chronic simple silicosis presenting with profuse small rounded p, q, or r nodular opacities sparing the lower lung bases",
            "Coal workers pneumoconiosis or silicosis with bilateral upper-zone coalescent nodules, paracicatricial emphysema, and apical conglomerate masses",
            "Mining occupational lung disease silicosis on frontal chest radiograph with upper-mid zone nodular shadowing and calcified hilar nodes",
            "Radiology report impression: bilateral upper and mid-zone small rounded nodules and eggshell hilar calcification consistent with silicosis pneumoconiosis",
        ],
        "negative": [
            "Normal chest radiograph with clear lung fields, no small rounded nodules, no hilar calcification, and no pneumoconiosis or silicosis",
            "Lungs are clear without bilateral upper-zone nodular profusion or conglomerate masses",
            "Normal frontal chest X-ray without occupational interstitial nodular lung disease",
        ],
    },
    "pneumonia": {
        "positive": [
            "Chest X-ray showing acute bacterial pneumonia with dense lobar or segmental airspace consolidation and air bronchograms",
            "Community-acquired pneumonia presenting as focal patchy alveolar opacity and silhouette sign obscuring the heart border or hemidiaphragm",
            "Frontal chest radiograph with lower-lobe homogeneous consolidation typical of acute pneumonia",
            "Bronchopneumonia on chest X-ray with multifocal ill-defined fluffy patchy airspace opacities in the lower and mid lung zones",
            "Acute infectious pneumonia characterized by hazy ground-glass and confluent airspace infiltrates with parapneumonic pleural effusion",
            "Right or left lower lobe airspace consolidation with blurred margins consistent with acute pneumonia",
            "Atypical or viral pneumonia showing bilateral patchy perihilar and basilar interstitial-alveolar infiltrates",
            "Radiology report impression: focal airspace consolidation and infiltrate consistent with acute pneumonia",
        ],
        "negative": [
            "Normal chest radiograph with clear lungs and no focal airspace consolidation, infiltrate, or pneumonia",
            "No acute cardiopulmonary process, no lobar consolidation, and no infectious airspace opacity",
            "Normal frontal chest X-ray with well-aerated lung fields and sharp diaphragmatic contours",
        ],
    },
    "fibrosis": {
        "positive": [
            "Chest X-ray showing pulmonary fibrosis with bilateral basilar and subpleural reticular opacities and honeycombing",
            "Interstitial lung disease and pulmonary fibrosis characterized by coarse linear and reticulonodular interstitial thickening with reduced lung volumes",
            "Idiopathic pulmonary fibrosis on chest radiograph with lower-zone predominant peripheral reticulation, traction bronchiectasis, and shaggy heart borders",
            "Chronic pulmonary fibrosis demonstrating architectural distortion, elevated hemidiaphragms, and persistent linear fibrotic bands",
            "Frontal chest X-ray showing diffuse interstitial fibrotic markings, honeycombing cysts, and loss of lung volume",
            "Post-inflammatory or interstitial pulmonary fibrosis with coarse irregular linear strands and thickened interlobular septa",
            "Chronic fibrosing interstitial lung disease with symmetric lower-lobe reticular shadowing and indistinct diaphragmatic margins",
            "Radiology report impression: bilateral reticular interstitial opacities and volume loss consistent with pulmonary fibrosis",
        ],
        "negative": [
            "Normal chest radiograph with normal lung volumes, no reticular interstitial thickening, no honeycombing, and no pulmonary fibrosis",
            "Clear lung parenchyma without linear fibrotic bands or chronic interstitial lung disease",
            "Normal frontal chest X-ray with crisp bronchovascular markings and no fibrotic architectural distortion",
        ],
    },
    "normal": {
        "positive": [
            "Normal frontal chest X-ray with clear lungs, normal cardiomediastinal silhouette, sharp costophrenic angles, and no acute cardiopulmonary abnormality",
            "No active pulmonary disease; lungs are well-expanded and clear without consolidation, nodules, cavities, interstitial reticulation, or effusion",
            "Healthy chest radiograph with no tuberculosis, no silicosis, no pneumonia, and no pulmonary fibrosis",
            "Radiology report impression: normal chest radiograph, no finding",
        ],
        "negative": [
            "Abnormal chest X-ray showing pulmonary pathology such as consolidation, cavitation, nodules, masses, infiltrates, or interstitial fibrosis",
        ],
    },
}

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

data_image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "huggingface_hub>=0.30.0",
    "pyarrow>=18.0.0",
    "pillow>=11.0.0",
    "numpy>=2.0.0",
    "pydicom>=2.4.4",
    "remotezip>=0.12.3",
    "requests>=2.31.0",
)

gpu_image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "torch",
    "torchvision",
    "transformers>=5.27.0",
    "sentence-transformers[image]>=6.3.0",
    "safetensors>=0.5.0",
    "pillow>=11.0.0",
    "numpy>=2.0.0",
    "accelerate",
)

# ── Image & PMC XML rights helpers ───────────────────────────────────────────

_CC_BY_OK_RE = re.compile(
    r"(?:creativecommons\.org/licenses/by/(?:\d+\.\d+/?)?(?!-?nc|-?nd)|"
    r"creativecommons\.org/publicdomain/zero/|"
    r"\bcc[\s-]?by\s*(?:2\.0|3\.0|4\.0)\b(?!\s*[-/]?\s*(?:nc|nd))|\bcc0\b)",
    re.I,
)
_CC_RESTRICTED_RE = re.compile(
    r"(?:by-nc|by-nd|nc-sa|nc-nd|non-?commercial|no\s+derivatives|all\s+rights\s+reserved)",
    re.I,
)
_THIRD_PARTY_FIG_RE = re.compile(
    r"(?:reproduced\s+(?:from|with)|reprinted\s+(?:from|with)|with\s+permission|"
    r"adapted\s+from|courtesy\s+of|copyright|©|\(c\)\s*\d{4}|all\s+rights\s+reserved|"
    r"used\s+with\s+permission|from\s+ref\.|modified\s+from)",
    re.I,
)


def _to_uint16_png_bytes(img: Any) -> bytes:
    from PIL import Image

    arr = np.asarray(img)
    if arr.ndim == 3:
        arr = np.asarray(img.convert("L"), dtype=np.uint16) * 257
    elif arr.dtype == np.uint8:
        arr = arr.astype(np.uint16) * 257
    elif arr.dtype != np.uint16:
        a = arr.astype(np.float32)
        lo, hi = float(a.min()), float(a.max())
        if hi > lo:
            a = (a - lo) / (hi - lo) * 65535.0
        arr = np.clip(a, 0, 65535).astype(np.uint16)
    arr_le = np.ascontiguousarray(arr, dtype="<u2")
    out = Image.frombytes("I;16", (arr_le.shape[1], arr_le.shape[0]), arr_le.tobytes())
    buf = io.BytesIO()
    out.save(buf, format="PNG")
    return buf.getvalue()


def _array_to_uint16_png_bytes(arr: np.ndarray) -> bytes:
    from PIL import Image

    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 3:
        a = a.mean(axis=2)
    lo, hi = float(a.min()), float(a.max())
    if hi > lo:
        if lo < 0.0 or hi > 65535.0:
            a = (a - lo) / (hi - lo) * 65535.0
        elif hi <= 255.0:
            a = a * 257.0
    u16 = np.clip(np.rint(a), 0, 65535).astype("<u2")
    out = Image.frombytes("I;16", (u16.shape[1], u16.shape[0]), np.ascontiguousarray(u16).tobytes())
    buf = io.BytesIO()
    out.save(buf, format="PNG")
    return buf.getvalue()


def _dhash(img: Any) -> str:
    """64-bit difference hash normalized across 8-bit, 16-bit (I;16), and RGB images.

    Pillow's ``Image.convert("L")`` clips ``I;16`` pixels above 255 rather than
    scaling them, so we linearly normalize to ``uint8`` luminance first.
    """
    from PIL import Image

    arr = np.asarray(img)
    if arr.ndim == 3:
        arr = np.asarray(img.convert("L"), dtype=np.float32)
    else:
        arr = arr.astype(np.float32)
    lo, hi = float(arr.min()), float(arr.max())
    if hi > lo:
        u8 = np.clip(np.rint((arr - lo) / (hi - lo) * 255.0), 0.0, 255.0).astype(np.uint8)
    else:
        u8 = np.zeros(arr.shape, dtype=np.uint8)
    thumb = Image.fromarray(u8, mode="L").resize((9, 8), Image.Resampling.BILINEAR)
    t_arr = np.asarray(thumb, dtype=np.int16)
    bits = "".join("1" if b else "0" for b in (t_arr[:, 1:] > t_arr[:, :-1]).ravel())
    return f"{int(bits, 2):016x}"


def _is_clean_single_cxr(img: Any) -> bool:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    h, w, _ = arr.shape
    if min(h, w) < 160 or max(h, w) / max(1, min(h, w)) > 1.60:
        return False
    if max(
        float(np.abs(arr[:, :, 0] - arr[:, :, 1]).mean()),
        float(np.abs(arr[:, :, 0] - arr[:, :, 2]).mean()),
        float(np.abs(arr[:, :, 1] - arr[:, :, 2]).mean()),
    ) > 13.0:
        return False
    gray = arr.mean(axis=2)
    return float(gray.mean()) <= 208.0 and float(gray.std()) >= 20.0


def _verify_pmc_commercial_rights(pmcid: str) -> tuple[bool, str]:
    """Verify via EuropePMC/NCBI JATS XML that article is CC BY / CC0 and figures lack third-party caveats."""
    norm_id = pmcid if pmcid.upper().startswith("PMC") else f"PMC{pmcid}"
    xml = ""
    for url in (
        f"https://www.ebi.ac.uk/europepmc/webservices/rest/{norm_id}/fullTextXML",
        f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id={norm_id[3:]}&retmode=xml",
    ):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "RADiant-DatasetAudit/1.0"})
            with urllib.request.urlopen(req, timeout=15) as r:
                xml = r.read().decode("utf-8", "ignore")
            if "<license" in xml:
                break
        except Exception:
            continue
    if not xml:
        return False, "xml_unavailable"
    lic_blocks = re.findall(r"<license\b[^>]*>.*?</license>", xml, re.S)
    if not lic_blocks:
        return False, "no_license_tag"
    lic_joined = " ".join(lic_blocks)
    if _CC_RESTRICTED_RE.search(lic_joined):
        return False, "restricted_nc_or_nd"
    if not _CC_BY_OK_RE.search(lic_joined):
        return False, "not_cc_by_or_cc0"
    url_m = re.search(r"https?://creativecommons\.org/[^\s\"<>]+", lic_joined)
    lic_label = url_m.group(0).rstrip(".,)") if url_m else "CC-BY/CC0"
    for fg in re.findall(r"<fig\b.*?</fig>", xml, re.S):
        if "<permissions" in fg.lower() or "<copyright" in fg.lower():
            return False, "fig_has_separate_permissions"
        if _THIRD_PARTY_FIG_RE.search(re.sub(r"<[^>]+>", " ", fg)):
            return False, "fig_xml_third_party_caveat"
    return True, lic_label


# ── Stage 1 (Modal CPU): Build 4-source commercial CXR dataset ───────────────


@app.function(image=data_image, volumes={"/vol": vol}, cpu=8, memory=24576, timeout=1800)
def build_commercial_dataset(seed: int = 42) -> dict[str, Any]:
    import shutil
    import pyarrow.parquet as pq
    import pydicom
    import requests
    from huggingface_hub import HfApi, HfFileSystem, hf_hub_download, hf_hub_url
    from PIL import Image
    from remotezip import RemoteZip

    rng = random.Random(seed)
    api, fs = HfApi(), HfFileSystem()
    if VOL_ROOT.exists():
        shutil.rmtree(VOL_ROOT)
    img_dir = VOL_ROOT / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    source_stats: dict[str, Any] = {}
    nih_dhashes: set[str] = set()

    # 1. NIH ChestX-ray14 (NIH Open Access)
    print("[1/4] Sampling timm/nih-chest-xray-14...", flush=True)
    nih_stats: dict[str, Any] = {}
    for split_name, target_split, quotas, max_shards in [
        ("train", "train", {"fibrosis": 120, "pneumonia": 80, "both": 10, "normal": 160, "other": 100}, 28),
        ("test", "eval", {"fibrosis": 90, "pneumonia": 60, "both": 8, "normal": 120, "other": 60}, 24),
    ]:
        shards = sorted(fs.glob(f"datasets/timm/nih-chest-xray-14/data/{split_name}-*.parquet"))
        rng.shuffle(shards)
        counts = {k: 0 for k in quotas}
        used_patients: set[int] = set()
        for pf in shards[:max_shards]:
            if all(counts[k] >= quotas[k] for k in quotas):
                break
            rel_pf = pf.split("datasets/timm/nih-chest-xray-14/", 1)[-1]
            local_pf = hf_hub_download("timm/nih-chest-xray-14", rel_pf, repo_type="dataset")
            meta = pq.read_table(local_pf, columns=["image_id", "label_names", "patient_id", "view_position"])
            img_ids, lnames = meta["image_id"].to_pylist(), meta["label_names"].to_pylist()
            pids, views = meta["patient_id"].to_pylist(), meta["view_position"].to_pylist()
            order = list(range(len(img_ids)))
            rng.shuffle(order)
            picks: list[tuple[int, str, int, bool, bool, str]] = []
            for i in order:
                pid = int(pids[i])
                if pid in used_patients or str(views[i]).upper() not in ("PA", "AP"):
                    continue
                ls = set(lnames[i] or [])
                has_fib, has_pneu, is_norm = "Fibrosis" in ls, "Pneumonia" in ls, len(ls) == 0
                bucket = None
                if has_fib and has_pneu and counts["both"] < quotas["both"]:
                    bucket = "both"
                elif has_fib and not has_pneu and counts["fibrosis"] < quotas["fibrosis"]:
                    bucket = "fibrosis"
                elif has_pneu and not has_fib and counts["pneumonia"] < quotas["pneumonia"]:
                    bucket = "pneumonia"
                elif is_norm and counts["normal"] < quotas["normal"]:
                    bucket = "normal"
                elif (not has_fib and not has_pneu and not is_norm) and counts["other"] < quotas["other"]:
                    bucket = "other"
                if bucket is not None:
                    counts[bucket] += 1
                    used_patients.add(pid)
                    picks.append((i, str(img_ids[i]), pid, has_fib, has_pneu, ",".join(sorted(ls)) or "normal"))
                if all(counts[k] >= quotas[k] for k in quotas):
                    break
            if picks:
                imgs_t = pq.read_table(local_pf, columns=["image"]).take([p[0] for p in picks])
                for (_, iid, pid, has_fib, has_pneu, raw_lbls), img_obj in zip(picks, imgs_t["image"].to_pylist()):
                    pil = Image.open(io.BytesIO(img_obj["bytes"] if isinstance(img_obj, dict) else img_obj))
                    nih_dhashes.add(_dhash(pil))
                    sid = f"nih14_{split_name}_{iid}"
                    (img_dir / f"{sid}.png").write_bytes(_to_uint16_png_bytes(pil))
                    records.append({
                        "study_id": sid, "source": f"nih14_{split_name}", "license": "NIH Open Access",
                        "group_id": f"nih14_p{pid}", "split": target_split,
                        "is_other_disease": raw_lbls != "normal" and not has_fib and not has_pneu,
                        "labels": {"tuberculosis": False, "silicosis": False, "pneumonia": has_pneu, "fibrosis": has_fib},
                        "caption": f"nih14 {raw_lbls}",
                    })
            Path(local_pf).unlink(missing_ok=True)
        nih_stats[split_name] = counts
    source_stats["nih14"] = nih_stats

    # 2. RSNA Pneumonia (RSNA Terms, NIH base — dhash-deduped against NIH14)
    print("[2/4] Sampling Baldezo313/rsna-pneumonia-dataset...", flush=True)
    csv_path = hf_hub_download("Baldezo313/rsna-pneumonia-dataset", "stage_2_detailed_class_info.csv", repo_type="dataset")
    rsna_cls: dict[str, str] = {}
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            pid, cls = row["patientId"].strip(), row["class"].strip()
            if pid not in rsna_cls or cls == "Lung Opacity":
                rsna_cls[pid] = cls
    rsna_paths = {
        Path(s.rfilename).stem: s.rfilename
        for s in api.dataset_info("Baldezo313/rsna-pneumonia-dataset").siblings
        if s.rfilename.startswith("stage_2_train_images_") and s.rfilename.endswith(".dcm")
        and Path(s.rfilename).stem in rsna_cls
    }
    rsna_buckets: dict[tuple[str, str], list[str]] = {}
    for pid in sorted(rsna_paths):
        sp = "train" if (int(hashlib.sha256(f"rsna:{seed}:{pid}".encode()).hexdigest()[:8], 16) % 100) < 62 else "eval"
        rsna_buckets.setdefault((sp, rsna_cls[pid]), []).append(pid)
    rsna_quotas = {
        ("train", "Lung Opacity"): 160, ("train", "Normal"): 120, ("train", "No Lung Opacity / Not Normal"): 100,
        ("eval", "Lung Opacity"): 90, ("eval", "Normal"): 80, ("eval", "No Lung Opacity / Not Normal"): 60,
    }
    rsna_jobs = []
    for (sp, cls), q in rsna_quotas.items():
        cands = list(rsna_buckets.get((sp, cls), []))
        rng.shuffle(cands)
        rsna_jobs.extend((pid, rsna_paths[pid], sp, cls) for pid in cands[: int(q * 1.35)])

    def _dl_rsna(job: tuple[str, str, str, str]) -> dict[str, Any] | None:
        pid, rf, sp, cls = job
        try:
            ds = pydicom.dcmread(hf_hub_download("Baldezo313/rsna-pneumonia-dataset", rf, repo_type="dataset"))
            arr = ds.pixel_array.astype(np.float32) * float(getattr(ds, "RescaleSlope", 1.0) or 1.0) + float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
            if str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2")).upper() == "MONOCHROME1":
                arr = arr.max() - arr
            png_bytes = _array_to_uint16_png_bytes(arr)
            return {"pid": pid, "sp": sp, "cls": cls, "dh": _dhash(Image.open(io.BytesIO(png_bytes))), "png": png_bytes}
        except Exception:
            return None

    rsna_kept: dict[str, dict[str, int]] = {"train": {}, "eval": {}}
    with ThreadPoolExecutor(max_workers=16) as ex:
        for res in ex.map(_dl_rsna, rsna_jobs):
            if res is None or res["dh"] in nih_dhashes:
                continue
            sp, cls, pid = res["sp"], res["cls"], res["pid"]
            if rsna_kept[sp].get(cls, 0) >= rsna_quotas[(sp, cls)]:
                continue
            sid = f"rsna_{sp}_{pid}"
            (img_dir / f"{sid}.png").write_bytes(res["png"])
            records.append({
                "study_id": sid, "source": f"rsna_{sp}", "license": "RSNA Pneumonia Terms (NIH base)",
                "group_id": f"rsna_{pid}", "split": sp, "is_other_disease": cls == "No Lung Opacity / Not Normal",
                "labels": {"tuberculosis": False, "silicosis": False, "pneumonia": cls == "Lung Opacity", "fibrosis": False},
                "caption": f"rsna {cls}",
            })
            rsna_kept[sp][cls] = rsna_kept[sp].get(cls, 0) + 1
    source_stats["rsna"] = rsna_kept

    # 3. TBX11K CC BY 4.0 core split only (strictly excludes Montgomery/Shenzhen/extra)
    print("[3/4] Downloading & sampling TBX11K CC BY 4.0 core...", flush=True)
    tar_path = Path("/tmp/tbx11k.tar")
    with requests.get(TBX11K_TAR_URL, stream=True, timeout=180) as r:
        r.raise_for_status()
        with open(tar_path, "wb") as fh:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    fh.write(chunk)
    core_re = re.compile(r"^(h|tb)\d+\.png$", re.I)
    tbx_members: dict[tuple[str, str], list[tarfile.TarInfo]] = {}
    with tarfile.open(tar_path, "r") as tf:
        for m in tf.getmembers():
            parts = Path(m.name).parts
            if not m.isfile() or len(parts) < 3 or parts[-2] != "img" or parts[-3].lower() not in ("train", "val"):
                continue
            cm = core_re.match(parts[-1])
            if cm:
                tbx_members.setdefault(("train" if parts[-3].lower() == "train" else "eval", cm.group(1).lower()), []).append(m)
        tbx_kept: dict[str, dict[str, int]] = {"train": {}, "eval": {}}
        for (sp, pfx), q in {("train", "tb"): 220, ("train", "h"): 160, ("eval", "tb"): 140, ("eval", "h"): 100}.items():
            cands = list(tbx_members.get((sp, pfx), []))
            rng.shuffle(cands)
            for m in cands[:q]:
                fobj = tf.extractfile(m)
                if fobj is None:
                    continue
                stem = Path(m.name).stem
                sid = f"tbx11k_{sp}_{stem}"
                (img_dir / f"{sid}.png").write_bytes(_to_uint16_png_bytes(Image.open(io.BytesIO(fobj.read()))))
                records.append({
                    "study_id": sid, "source": f"tbx11k_{sp}", "license": "CC BY 4.0 (TBX11K core)",
                    "group_id": f"tbx11k_{stem}", "split": sp, "is_other_disease": False,
                    "labels": {"tuberculosis": pfx == "tb", "silicosis": False, "pneumonia": False, "fibrosis": False},
                    "caption": f"tbx11k {'tb' if pfx == 'tb' else 'healthy'}",
                })
                tbx_kept[sp][pfx] = tbx_kept[sp].get(pfx, 0) + 1
    tar_path.unlink(missing_ok=True)
    source_stats["tbx11k_core"] = tbx_kept

    # 4. PMC Open Access Commercial Subset (EuropePMC CC-BY/CC0 PMCIDs x axiong/pmc_oa + JATS XML check)
    print("[4/4] Curating XML-verified CC BY / CC0 PMC-OA silicosis CXRs...", flush=True)
    epmc_pmcids: dict[str, str] = {}
    for q in [
        'OPEN_ACCESS:y AND (LICENSE:"cc by" OR LICENSE:"cc0") AND (TITLE:silicosis OR TITLE:silicotuberculosis OR TITLE:pneumoconiosis)',
        'OPEN_ACCESS:y AND (LICENSE:"cc by" OR LICENSE:"cc0") AND (ABSTRACT:silicosis OR ABSTRACT:silicotuberculosis) AND ("chest radiograph" OR "chest x-ray" OR "CXR")',
    ]:
        cursor = "*"
        for _ in range(15):
            url = (
                "https://www.ebi.ac.uk/europepmc/webservices/rest/search?query="
                + urllib.parse.quote(q) + "&format=json&pageSize=100&cursorMark=" + urllib.parse.quote(cursor)
            )
            try:
                with urllib.request.urlopen(url, timeout=20) as r:
                    d = json.loads(r.read())
            except Exception:
                break
            results = (d.get("resultList") or {}).get("result") or []
            for item in results:
                pid = str(item.get("pmcid") or "").strip()
                if pid.startswith("PMC"):
                    epmc_pmcids[pid] = str(item.get("title") or "")
            nxt = d.get("nextCursorMark")
            if not nxt or nxt == cursor or len(results) < 100:
                break
            cursor = nxt

    sil_re = re.compile(r"\b(silicos\w*|silicotuberculos\w*|pneumoconios\w*|anthracosilic\w*)\b", re.I)
    rad_re = re.compile(r"\b(chest\s+x-?ray|chest\s+radiograph\w*|cxr|pa\s+chest|frontal\s+chest|posteroanterior|chest\s+film|radiograph\w*|x-?ray|roentgenogram)\b", re.I)
    bad_re = re.compile(r"\b(histopath|biopsy|microscop|h&e|bronchoscop|autopsy|stain\w*|mouse|mice|rat\b|plot|graph|curve|diagram|schematic|lateral\s+view|abdomen|spine|hand|knee|barium|esophag|segnet|u-net|prediction\s+mask|normal\s+chest)\b", re.I)
    tb_re = re.compile(r"\b(tuberculos\w*|silicotuberculos\w*|\btb\b)\b", re.I)
    fib_re = re.compile(r"\b(fibros\w*|progressive\s+massive\s+fibrosis|\bpmf\b)\b", re.I)
    pneu_re = re.compile(r"\b(pneumonia|pneumonitis)\b", re.I)

    cands: dict[str, tuple[str, str, str]] = {}
    for jname in ("pmc_oa.jsonl", "pmc_oa_beta.jsonl"):
        jpath = hf_hub_download("axiong/pmc_oa", jname, repo_type="dataset")
        with open(jpath, encoding="utf-8", errors="ignore") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                img_name, cap = str(obj.get("image") or "").strip(), str(obj.get("caption") or "").strip()
                pmcid = img_name.split("_", 1)[0]
                if not img_name or not cap or not pmcid.startswith("PMC"):
                    continue
                if (pmcid not in epmc_pmcids and not sil_re.search(cap)) or not rad_re.search(cap):
                    continue
                if bad_re.search(cap) or _THIRD_PARTY_FIG_RE.search(cap):
                    continue
                if not sil_re.search(cap) and not re.search(r"\b(chest|lung|thorax|thoracic|pulmonary|cxr|nodul|opacit|hilar|apical)\b", cap, re.I):
                    continue
                cands.setdefault(img_name, (cap, pmcid, epmc_pmcids.get(pmcid, "")))

    rights: dict[str, tuple[bool, str]] = {}
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = {ex.submit(_verify_pmc_commercial_rights, pid): pid for pid in sorted({v[1] for v in cands.values()})}
        for fut in as_completed(futs):
            rights[futs[fut]] = fut.result()

    seen_pmc: dict[str, int] = {}
    if cands:
        with RemoteZip(hf_hub_url("axiong/pmc_oa", "images.zip", repo_type="dataset")) as rzip:
            members = set(rzip.namelist())
            sample_m = next((m for m in members if m.endswith(".jpg")), "")
            prefix = sample_m.rsplit("/", 1)[0] + "/" if "/" in sample_m else ""
            for img_name, (cap, pmcid, title) in sorted(cands.items()):
                ok_lic, lic_label = rights.get(pmcid, (False, "unverified"))
                if not ok_lic or seen_pmc.get(pmcid, 0) >= 2:
                    continue
                member = img_name if img_name in members else (prefix + img_name)
                if member not in members:
                    continue
                try:
                    pil = Image.open(io.BytesIO(rzip.read(member)))
                    if not _is_clean_single_cxr(pil):
                        continue
                    sid = f"pmcoa_ccby_{Path(img_name).stem}"
                    (img_dir / f"{sid}.png").write_bytes(_to_uint16_png_bytes(pil))
                    records.append({
                        "study_id": sid, "source": "pmc_oa_commercial", "license": lic_label, "pmcid": pmcid,
                        "group_id": f"pmc_{pmcid}", "split": "eval", "is_other_disease": False,
                        "labels": {
                            "tuberculosis": bool(tb_re.search(f"{title} {cap}")), "silicosis": True,
                            "pneumonia": bool(pneu_re.search(cap)), "fibrosis": bool(fib_re.search(cap)),
                        },
                        "caption": cap.replace("\n", " ").strip()[:240],
                    })
                    seen_pmc[pmcid] = seen_pmc.get(pmcid, 0) + 1
                except Exception:
                    continue

    # Article-disjoint 40/60 train/eval split for silicosis
    sil_recs = [r for r in records if r["labels"]["silicosis"]]
    sil_groups = sorted({r["group_id"] for r in sil_recs})
    rng.shuffle(sil_groups)
    tr_groups = set(sil_groups[: max(1, int(round(0.40 * len(sil_groups))))]) if sil_groups else set()
    for r in sil_recs:
        r["split"] = "train" if r["group_id"] in tr_groups else "eval"

    summary = {
        "sources": source_stats,
        "splits": {
            sp: {
                "total": len([r for r in records if r["split"] == sp]),
                "per_label": {l: sum(1 for r in records if r["split"] == sp and r["labels"][l]) for l in LABELS},
            }
            for sp in ("train", "eval")
        },
    }
    (VOL_ROOT / "manifest.json").write_text(json.dumps({"summary": summary, "records": records}, indent=2))
    vol.commit()
    return summary


# ── Stage 2 (Modal L40S GPU): Extract EmbeddingGemma-Biomed embeddings ───────


@app.function(image=gpu_image, gpu="L40S", volumes={"/vol": vol}, cpu=4, memory=16384, timeout=1200)
def extract_embeddings(max_soft_tokens: int = 280) -> dict[str, Any]:
    import torch
    from huggingface_hub import snapshot_download
    from PIL import Image
    from safetensors.numpy import save_file
    from sentence_transformers import SentenceTransformer

    t0 = time.perf_counter()
    local_dir = snapshot_download(MODEL_ID, revision=MODEL_REVISION)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
    model = SentenceTransformer(
        local_dir, model_kwargs={"dtype": dtype, "local_files_only": True}, config_kwargs={"audio_config": None}
    )
    model.eval()
    try:
        proc = model[0].tokenizer
        if hasattr(proc, "image_processor") and hasattr(proc.image_processor, "max_soft_tokens"):
            proc.image_processor.max_soft_tokens = max_soft_tokens
    except Exception:
        pass
    load_s = time.perf_counter() - t0

    text_tensors: dict[str, np.ndarray] = {}
    with torch.inference_mode():
        for pm, prompt_name in [("search_query", "SearchQuery"), ("document", "Document"), ("raw", None)]:
            for lbl, groups in MAVL_ASPECT_PROMPTS.items():
                for pol in ("positive", "negative"):
                    kw: dict[str, Any] = {"normalize_embeddings": True, "convert_to_numpy": True}
                    if prompt_name is not None:
                        kw["prompt_name"] = prompt_name
                    text_tensors[f"{pm}.{lbl}.{pol}"] = model.encode(groups[pol], **kw).astype(np.float32)
        text_tensors["modality.anchors"] = model.encode(
            [
                "Frontal posteroanterior chest X-ray radiograph of human lungs and ribcage",
                "Axial or coronal computed tomography CT scan slice of the chest",
                "Histopathology tissue biopsy microscope slide",
                "Scientific chart, graph, or diagram",
            ],
            prompt_name="SearchQuery", normalize_embeddings=True, convert_to_numpy=True,
        ).astype(np.float32)

    manifest = json.loads((VOL_ROOT / "manifest.json").read_text())
    records = manifest["records"]
    img_dir = VOL_ROOT / "images"

    def _u16_to_rgb(u16: np.ndarray) -> Any:
        arr = np.asarray(u16, dtype=np.float32)
        lo, hi = float(np.percentile(arr, 0.5)), float(np.percentile(arr, 99.5))
        if hi - lo < 1e-6:
            lo, hi = float(arr.min()), float(arr.max())
        u8 = np.zeros(arr.shape, dtype=np.uint8) if hi - lo < 1e-6 else np.round(np.clip((arr - lo) / (hi - lo), 0.0, 1.0) * 255.0).astype(np.uint8)
        return Image.fromarray(u8, mode="L").convert("RGB")

    single_times, all_embs, study_ids = [], [], []
    with torch.inference_mode():
        _ = model.encode({"image": _u16_to_rgb(np.asarray(Image.open(img_dir / f"{records[0]['study_id']}.png")))}, normalize_embeddings=True, convert_to_numpy=True)
        torch.cuda.synchronize()
        for i, rec in enumerate(records):
            sid = rec["study_id"]
            raw = np.asarray(Image.open(img_dir / f"{sid}.png"))
            t_s = time.perf_counter()
            emb = model.encode({"image": _u16_to_rgb(raw)}, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
            if i < 60:
                torch.cuda.synchronize()
                single_times.append(time.perf_counter() - t_s)
            all_embs.append(emb.reshape(-1))
            study_ids.append(sid)

    out_dir = VOL_ROOT / f"embeddings_st{max_soft_tokens}"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file({"image_embeddings": np.stack(all_embs, axis=0)}, str(out_dir / "image_embeddings.safetensors"))
    save_file(text_tensors, str(out_dir / "text_aspects.safetensors"))
    meta = {
        "model_id": MODEL_ID, "model_revision": MODEL_REVISION, "max_soft_tokens": max_soft_tokens,
        "load_s": round(load_s, 3), "single_image_median_ms": round(float(np.median(single_times) * 1000), 2),
        "single_image_mean_ms": round(float(np.mean(single_times) * 1000), 2), "study_ids": study_ids,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    vol.commit()
    return {
        "meta": meta, "manifest": manifest,
        "image_embeddings_bytes": (out_dir / "image_embeddings.safetensors").read_bytes(),
        "text_aspects_bytes": (out_dir / "text_aspects.safetensors").read_bytes(),
    }


# ── Stage 3 (Local): 5-fold Group CV MAVL-lite Training & Audit ──────────────


def _l2_norm(x: np.ndarray, axis: int = -1) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=axis, keepdims=True), 1e-12)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _logsumexp(x: np.ndarray, tau: float = 12.0, axis: int = -1) -> np.ndarray:
    z = x * tau
    m = np.max(z, axis=axis, keepdims=True)
    return (m.squeeze(axis) + np.log(np.mean(np.exp(z - m), axis=axis))) / tau


def _group_source(src: str) -> str:
    for prefix in ("tbx11k", "rsna", "nih14"):
        if src.startswith(prefix):
            return prefix
    return "pmc_oa_commercial"


def _compute_text_scores(img_embs: np.ndarray, text_aspects: dict[str, np.ndarray]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    modes = ("search_query", "document", "raw")
    pos_s = np.zeros((len(img_embs), len(LABELS)), dtype=np.float32)
    neg_s = np.zeros((len(img_embs), len(LABELS)), dtype=np.float32)
    packed: dict[str, np.ndarray] = {}
    for pm in modes:
        packed[f"text.{pm}.normal.positive"] = _l2_norm(text_aspects[f"{pm}.normal.positive"]).astype(np.float32)
        for j, lbl in enumerate(LABELS):
            p_mat = _l2_norm(text_aspects[f"{pm}.{lbl}.positive"]).astype(np.float32)
            n_mat = _l2_norm(text_aspects[f"{pm}.{lbl}.negative"]).astype(np.float32)
            packed[f"text.{pm}.{lbl}.positive"] = p_mat
            packed[f"text.{pm}.{lbl}.negative"] = n_mat
            sim_p = img_embs @ p_mat.T
            pos_s[:, j] += (0.60 * _logsumexp(sim_p, tau=12.0, axis=1) + 0.40 * sim_p.mean(axis=1)) / len(modes)
            neg_s[:, j] += (img_embs @ n_mat.T).mean(axis=1) / len(modes)
    raw = np.zeros_like(pos_s)
    for j in range(len(LABELS)):
        comp = np.max(pos_s[:, [k for k in range(len(LABELS)) if k != j]], axis=1)
        raw[:, j] = pos_s[:, j] - 0.35 * neg_s[:, j] - 0.20 * (comp - pos_s[:, j])
    return raw, packed


def _fit_tip_adapter(emb: np.ndarray, y: np.ndarray, pure_h: np.ndarray, srcs: list[str], max_ex: int = 48) -> dict[str, np.ndarray]:
    protos: dict[str, np.ndarray] = {"visual.normal.centroid": _l2_norm(emb[pure_h].mean(axis=0, keepdims=True)).astype(np.float32)}
    src_arr = np.array(srcs)
    for j, lbl in enumerate(LABELS):
        pos_e = emb[y[:, j] == 1]
        same_neg = (y[:, j] == 0) & np.isin(src_arr, list(set(src_arr[y[:, j] == 1].tolist())))
        neg_e = emb[same_neg] if same_neg.sum() >= 10 else emb[y[:, j] == 0]
        pos_c = _l2_norm(pos_e.mean(axis=0, keepdims=True)).astype(np.float32)
        protos[f"visual.{lbl}.pos_centroid"] = pos_c
        protos[f"visual.{lbl}.neg_centroid"] = _l2_norm(neg_e.mean(axis=0, keepdims=True)).astype(np.float32)
        if len(pos_e) <= max_ex:
            ex = pos_e
        else:
            order = np.argsort(pos_e @ pos_c.T, axis=0).reshape(-1)
            ex = pos_e[order[np.linspace(0, len(order) - 1, max_ex, dtype=int)]]
        protos[f"visual.{lbl}.pos_exemplars"] = _l2_norm(ex).astype(np.float32)
    return protos


def _score_tip_adapter(emb: np.ndarray, protos: dict[str, np.ndarray]) -> np.ndarray:
    pos_v = np.zeros((len(emb), len(LABELS)), dtype=np.float32)
    neg_v = np.zeros((len(emb), len(LABELS)), dtype=np.float32)
    for j, lbl in enumerate(LABELS):
        pos_v[:, j] = 0.55 * (emb @ protos[f"visual.{lbl}.pos_centroid"].T).reshape(-1) + 0.45 * _logsumexp(emb @ protos[f"visual.{lbl}.pos_exemplars"].T, tau=12.0, axis=1)
        neg_v[:, j] = (emb @ protos[f"visual.{lbl}.neg_centroid"].T).reshape(-1)
    out = np.zeros_like(pos_v)
    for j in range(len(LABELS)):
        comp = np.max(pos_v[:, [k for k in range(len(LABELS)) if k != j]], axis=1)
        out[:, j] = pos_v[:, j] - neg_v[:, j] - 0.15 * (comp - pos_v[:, j])
    return out


def _fit_clinic_prior_cal(raw: np.ndarray, y_mat: np.ndarray, is_all_zero: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scales, biases = np.zeros(len(LABELS), dtype=np.float32), np.zeros(len(LABELS), dtype=np.float32)
    logit_thr = math.log(0.20 / 0.80)
    for j in range(len(LABELS)):
        s, y = raw[:, j].astype(np.float64), y_mat[:, j].astype(np.int32)
        pos_m, neg_m = y == 1, y == 0
        h_m, o_m = neg_m & is_all_zero, neg_m & (~is_all_zero)
        w = np.ones_like(s)
        n_h, n_o = int(h_m.sum()), int(o_m.sum())
        if n_h > 0 and n_o > 0:
            w[h_m] = (n_h + n_o) * 0.55 / n_h
            w[o_m] = (n_h + n_o) * 0.45 / n_o
        pw, nw = float(w[pos_m].sum()), float(w[neg_m].sum())
        best_obj, best_cut = -1.0, float(np.median(s[pos_m])) if pos_m.any() else 0.0
        for cut in np.unique(np.quantile(s, np.linspace(0.05, 0.98, 120))):
            pred = s >= cut
            tpr, fpr = float(w[pos_m & pred].sum()) / max(pw, 1e-12), float(w[neg_m & pred].sum()) / max(nw, 1e-12)
            fb = (5.0 * 0.05 * tpr) / (4.0 * 0.05 + 0.05 * tpr + 0.95 * fpr) if tpr > 0 else 0.0
            obj = fb + 0.015 * (1.0 - float((h_m & pred).sum()) / max(n_h, 1))
            if obj > best_obj:
                best_obj, best_cut = obj, float(cut)
        slope = float(np.clip(2.0 / max(float(np.std(s)), 1e-4), 1.0, 60.0))
        scales[j], biases[j] = slope, logit_thr - slope * best_cut
    return scales, biases


def _sample_weights(y: np.ndarray, is_all_zero: np.ndarray, src_arr: np.ndarray) -> np.ndarray:
    pos_m, neg_m = y == 1, y == 0
    same_src = np.isin(src_arr, list(set(src_arr[pos_m].tolist())))
    c_neg, o_neg = neg_m & is_all_zero, neg_m & (~is_all_zero)
    sw = np.zeros_like(y, dtype=np.float64)
    sw[pos_m] = 1.0 / max(1, int(pos_m.sum()))
    c_same, c_diff = c_neg & same_src, c_neg & (~same_src)
    if c_same.sum() >= 5 and c_diff.sum() > 0:
        sw[c_same], sw[c_diff] = (0.55 * 0.65) / int(c_same.sum()), (0.55 * 0.35) / int(c_diff.sum())
    elif c_neg.sum() > 0:
        sw[c_neg] = 0.55 / int(c_neg.sum())
    o_same, o_diff = o_neg & same_src, o_neg & (~same_src)
    if o_same.sum() >= 5 and o_diff.sum() > 0:
        sw[o_same], sw[o_diff] = (0.45 * 0.55) / int(o_same.sum()), (0.45 * 0.45) / int(o_diff.sum())
    elif o_neg.sum() > 0:
        sw[o_neg] = 0.45 / int(o_neg.sum())
    return sw * (len(y) / max(float(sw.sum()), 1e-12))


def _fit_logreg(X: np.ndarray, y: np.ndarray, sw: np.ndarray, l2_reg: float) -> tuple[np.ndarray, float]:
    from scipy.optimize import minimize

    X64, y64, sw64 = X.astype(np.float64), y.astype(np.float64), sw.astype(np.float64)
    n, d = X64.shape
    inv_n = 1.0 / max(n, 1)

    def _fn(params: np.ndarray) -> tuple[float, np.ndarray]:
        w, b = params[:d], params[d]
        z = X64 @ w + b
        loss = float(np.dot(sw64, np.logaddexp(0.0, z) - y64 * z)) * inv_n + 0.5 * l2_reg * float(np.dot(w, w))
        diff = sw64 * (_sigmoid(z) - y64) * inv_n
        grad = np.empty(d + 1, dtype=np.float64)
        grad[:d], grad[d] = X64.T @ diff + l2_reg * w, float(diff.sum())
        return loss, grad

    res = minimize(_fn, np.zeros(d + 1, dtype=np.float64), method="L-BFGS-B", jac=True, options={"maxiter": 300, "ftol": 1e-9})
    return res.x[:d].astype(np.float32), float(res.x[d])


def _group_folds(records: list[dict[str, Any]], k: int = 5, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    g2i: dict[str, list[int]] = {}
    for i, r in enumerate(records):
        g2i.setdefault(str(r["group_id"]), []).append(i)
    buckets: dict[str, list[str]] = {}
    for gid, idxs in sorted(g2i.items()):
        tag = next((l for l in ("silicosis", "fibrosis", "tuberculosis", "pneumonia") if any(records[i]["labels"][l] for i in idxs)), "normal")
        buckets.setdefault(tag, []).append(gid)
    folds = np.zeros(len(records), dtype=np.int32)
    for _, gids in sorted(buckets.items()):
        rng.shuffle(gids)
        for idx, gid in enumerate(gids):
            for i in g2i[gid]:
                folds[i] = idx % k
    return folds


def train_and_audit(cache_dir: Path, out_dir: Path) -> dict[str, Any]:
    repo_root = _repo_root()
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from safetensors.numpy import load_file, save_file
    from campaign.manifest import normalise_pins
    from round.quality import binary_auroc, compute_entry_quality

    manifest_data = json.loads((cache_dir / "manifest.json").read_text())
    meta = json.loads((cache_dir / "meta.json").read_text())
    emb_by_row = load_file(str(cache_dir / "image_embeddings.safetensors"))["image_embeddings"]
    text_aspects = load_file(str(cache_dir / "text_aspects.safetensors"))
    sid_to_idx = {sid: i for i, sid in enumerate(meta["study_ids"])}

    # Drop accidental non-CXR PMC figures via zero-shot modality anchors
    mod_anchors = text_aspects.get("modality.anchors")
    filtered: list[dict[str, Any]] = []
    for r in manifest_data["records"]:
        if r["study_id"] not in sid_to_idx:
            continue
        if r.get("source") == "pmc_oa_commercial" and mod_anchors is not None:
            sims = emb_by_row[sid_to_idx[r["study_id"]]] @ _l2_norm(mod_anchors).T
            if float(sims[0]) < float(np.max(sims[1:])):
                continue
        filtered.append(r)

    tr_recs = [r for r in filtered if r["split"] == "train"]
    ev_recs = [r for r in filtered if r["split"] == "eval"]

    # Defense-in-depth cross-source image deduplication between NIH14 and RSNA
    # (drops any eval study whose normalized embedding cosine similarity to an
    # opposite-source train study is >= 0.99, catching exact/re-windowed duplicates).
    tr_nih_list = [emb_by_row[sid_to_idx[r["study_id"]]] for r in tr_recs if r["source"].startswith("nih14")]
    tr_rsna_list = [emb_by_row[sid_to_idx[r["study_id"]]] for r in tr_recs if r["source"].startswith("rsna")]
    tr_nih_n = _l2_norm(np.stack(tr_nih_list, axis=0)) if tr_nih_list else None
    tr_rsna_n = _l2_norm(np.stack(tr_rsna_list, axis=0)) if tr_rsna_list else None
    deduped_ev: list[dict[str, Any]] = []
    dropped_cross_dups = 0
    for r in ev_recs:
        e = _l2_norm(emb_by_row[sid_to_idx[r["study_id"]]].reshape(1, -1))[0]
        if tr_nih_n is not None and r["source"].startswith("rsna") and float(np.max(tr_nih_n @ e)) >= 0.99:
            dropped_cross_dups += 1
            continue
        if tr_rsna_n is not None and r["source"].startswith("nih14") and float(np.max(tr_rsna_n @ e)) >= 0.99:
            dropped_cross_dups += 1
            continue
        deduped_ev.append(r)
    ev_recs = deduped_ev

    emb_tr = np.stack([emb_by_row[sid_to_idx[r["study_id"]]] for r in tr_recs], axis=0)
    emb_ev = np.stack([emb_by_row[sid_to_idx[r["study_id"]]] for r in ev_recs], axis=0)
    y_tr = np.array([[int(bool(r["labels"][l])) for l in LABELS] for r in tr_recs], dtype=np.int32)
    is_az_tr = np.array([not any(r["labels"].values()) for r in tr_recs], dtype=bool)
    is_ph_tr = np.array([not any(r["labels"].values()) and not r.get("is_other_disease") for r in tr_recs], dtype=bool)
    src_tr = [_group_source(r["source"]) for r in tr_recs]
    src_arr = np.array(src_tr)
    folds = _group_folds(tr_recs, k=5, seed=42)

    raw_txt_tr, packed_txt = _compute_text_scores(emb_tr, text_aspects)
    raw_txt_ev, _ = _compute_text_scores(emb_ev, text_aspects)
    sc_a, bi_a = _fit_clinic_prior_cal(raw_txt_tr, y_tr, is_az_tr)

    oof_vis = np.zeros_like(raw_txt_tr)
    for f in range(5):
        tm, vm = folds != f, folds == f
        oof_vis[vm] = _score_tip_adapter(emb_tr[vm], _fit_tip_adapter(emb_tr[tm], y_tr[tm], is_ph_tr[tm], [src_tr[i] for i in np.where(tm)[0]]))
    protos = _fit_tip_adapter(emb_tr, y_tr, is_ph_tr, src_tr)
    raw_vis_ev = _score_tip_adapter(emb_ev, protos)

    txt_mu, txt_sd = raw_txt_tr.mean(axis=0), np.maximum(raw_txt_tr.std(axis=0), 1e-4)
    vis_mu, vis_sd = oof_vis.mean(axis=0), np.maximum(oof_vis.std(axis=0), 1e-4)
    alpha_text = np.array([0.40, 0.80, 0.40, 0.40], dtype=np.float32)
    sc_b, bi_b = _fit_clinic_prior_cal(
        alpha_text * ((raw_txt_tr - txt_mu) / txt_sd) + (1.0 - alpha_text) * ((oof_vis - vis_mu) / vis_sd),
        y_tr, is_az_tr,
    )

    oof_lin = np.zeros_like(raw_txt_tr)
    W_lin = np.zeros((len(LABELS), emb_tr.shape[1]), dtype=np.float32)
    b_lin = np.zeros((len(LABELS),), dtype=np.float32)
    for j, lbl in enumerate(LABELS):
        best_reg, best_pauc, best_col = 0.001, -1.0, np.zeros(len(tr_recs), dtype=np.float32)
        mask = (src_arr == "tbx11k") if lbl == "tuberculosis" else (np.isin(src_arr, ["rsna", "nih14"]) if lbl == "pneumonia" else ((src_arr == "nih14") if lbl == "fibrosis" else np.ones(len(tr_recs), dtype=bool)))
        for reg in (0.0003, 0.0005, 0.001, 0.002, 0.005, 0.01):
            col = np.zeros(len(tr_recs), dtype=np.float32)
            for f in range(5):
                tm, vm = folds != f, folds == f
                if y_tr[tm, j].sum() == 0:
                    continue
                wf, bf = _fit_logreg(emb_tr[tm], y_tr[tm, j], _sample_weights(y_tr[tm, j], is_az_tr[tm], src_arr[tm]), reg)
                col[vm] = (emb_tr[vm] @ wf + bf).astype(np.float32)
            sc = 0.65 * (binary_auroc(y_tr[mask, j].tolist(), col[mask].tolist(), max_fpr=0.30) or 0.0) + 0.35 * (binary_auroc(y_tr[:, j].tolist(), col.tolist(), max_fpr=0.30) or 0.0)
            if sc > best_pauc:
                best_pauc, best_reg, best_col = sc, reg, col
        oof_lin[:, j] = best_col
        W_lin[j], b_lin[j] = _fit_logreg(emb_tr, y_tr[:, j], _sample_weights(y_tr[:, j], is_az_tr, src_arr), best_reg)

    lin_mu, lin_sd = oof_lin.mean(axis=0), np.maximum(oof_lin.std(axis=0), 1e-4)
    z_txt_oof, z_vis_oof, z_lin_oof = (raw_txt_tr - txt_mu) / txt_sd, (oof_vis - vis_mu) / vis_sd, (oof_lin - lin_mu) / lin_sd
    w_txt, w_vis, w_lin = np.zeros(len(LABELS), dtype=np.float32), np.zeros(len(LABELS), dtype=np.float32), np.zeros(len(LABELS), dtype=np.float32)
    for j, lbl in enumerate(LABELS):
        if lbl == "silicosis":
            w_txt[j], w_vis[j], w_lin[j] = 0.70, 0.15, 0.15
            continue
        best_w, best_cv = (0.25, 0.10, 0.65), -1.0
        mask = (src_arr == "tbx11k") if lbl == "tuberculosis" else (np.isin(src_arr, ["rsna", "nih14"]) if lbl == "pneumonia" else (src_arr == "nih14"))
        for wt in (0.20, 0.25, 0.30, 0.40):
            for wv in (0.05, 0.10, 0.15, 0.20):
                wl = round(1.0 - wt - wv, 4)
                if wl < 0.30:
                    continue
                s = wt * z_txt_oof[:, j] + wv * z_vis_oof[:, j] + wl * z_lin_oof[:, j]
                sc = 0.60 * (binary_auroc(y_tr[mask, j].tolist(), s[mask].tolist(), max_fpr=0.30) or 0.0) + 0.40 * (binary_auroc(y_tr[:, j].tolist(), s.tolist(), max_fpr=0.30) or 0.0)
                if sc > best_cv:
                    best_cv, best_w = sc, (wt, wv, wl)
        w_txt[j], w_vis[j], w_lin[j] = best_w

    oof_c = w_txt * z_txt_oof + w_vis * z_vis_oof + w_lin * z_lin_oof
    ev_c = w_txt * ((raw_txt_ev - txt_mu) / txt_sd) + w_vis * ((raw_vis_ev - vis_mu) / vis_sd) + w_lin * (((emb_ev @ W_lin.T + b_lin[None, :]) - lin_mu) / lin_sd)
    sc_c, bi_c = _fit_clinic_prior_cal(oof_c, y_tr, is_az_tr)
    probs_c = _sigmoid(ev_c * sc_c[None, :] + bi_c[None, :])

    # Audit against exact testnet-cxr-002 manifest via round.quality.compute_entry_quality
    manifest_cfg = normalise_pins(json.loads((repo_root / "campaign/fixtures/testnet-cxr-002.json").read_text()))
    items = [{"study_id": r["study_id"], "labels": {l: int(bool(r["labels"][l])) for l in LABELS}} for r in ev_recs]
    preds = {r["study_id"]: {l: float(probs_c[i, j]) for j, l in enumerate(LABELS)} for i, r in enumerate(ev_recs)}
    qr_all = compute_entry_quality(items=items, predictions_by_key=preds, key_field="study_id", manifest=manifest_cfg, eligible_labels=LABELS)
    pure_items = [it for it, r in zip(items, ev_recs) if not r.get("is_other_disease")]
    qr_pure = compute_entry_quality(items=pure_items, predictions_by_key=preds, key_field="study_id", manifest=manifest_cfg, eligible_labels=LABELS)

    out_dir.mkdir(parents=True, exist_ok=True)
    tensors = {
        **packed_txt, **protos,
        "linear.weight": W_lin, "linear.bias": b_lin,
        "norm.txt_mu": txt_mu.astype(np.float32), "norm.txt_sd": txt_sd.astype(np.float32),
        "norm.vis_mu": vis_mu.astype(np.float32), "norm.vis_sd": vis_sd.astype(np.float32),
        "norm.lin_mu": lin_mu.astype(np.float32), "norm.lin_sd": lin_sd.astype(np.float32),
        "cal.a.scale": sc_a, "cal.a.bias": bi_a,
        "cal.b.scale": sc_b, "cal.b.bias": bi_b, "cal.b.alpha_text": alpha_text,
        "cal.c.scale": sc_c, "cal.c.bias": bi_c, "cal.c.w_txt": w_txt, "cal.c.w_vis": w_vis, "cal.c.w_lin": w_lin,
    }
    save_file(tensors, str(out_dir / "prototypes.safetensors"))
    cfg = {
        "active_variant": "variant_c", "labels": list(LABELS), "prefix_modes": ["search_query", "document", "raw"],
        "tau": 12.0, "neg_weight": 0.35, "competing_weight": 0.20, "beta_tip": 12.0,
        "max_soft_tokens": int(meta["max_soft_tokens"]),
        "training_sources": [
            "NIH ChestX-ray14 (NIH Open Access)",
            "RSNA Pneumonia Detection (RSNA Terms, NIH base)",
            "TBX11K core split (CC BY 4.0)",
            "PMC Open Access Commercial Subset (XML-verified CC BY / CC0 + figure rights)",
        ],
    }
    (out_dir / "mavl_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    report = {
        "train_n": len(tr_recs), "eval_n": len(ev_recs),
        "dropped_cross_source_dups": dropped_cross_dups,
        "quality_q_all_eval": round(float(qr_all.quality), 4),
        "quality_q_pure_normal_eval": round(float(qr_pure.quality), 4),
        "per_label_all_eval": {
            l: {
                "pauroc": round(float(m.get("auroc") or 0), 4),
                "fbeta": round(float(m.get("fbeta") or 0), 4),
                "q_auroc": round(float(m.get("q_auroc") or 0), 4),
                "q_fbeta": round(float(m.get("q_fbeta") or 0), 4),
                "q": round(float(m.get("q") or 0), 4),
            }
            for l, m in qr_all.per_label.items()
        },
    }
    (out_dir / "audit_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return report


@app.local_entrypoint()
def modal_main(
    stage: str = "all",
    seed: int = 42,
    max_soft_tokens: int = 280,
    cache_dir: str = "/tmp/mavl-commercial-cache",
    out_dir: str = "/tmp/mavl-commercial-artifacts",
) -> None:
    if stage in ("all", "dataset"):
        print("Stage 1/3: Building commercial CXR dataset on Modal...")
        print(json.dumps(build_commercial_dataset.remote(seed=seed), indent=2))
    cache_st = Path(cache_dir) / f"st{max_soft_tokens}"
    if stage in ("all", "embed"):
        print("Stage 2/3: Extracting EmbeddingGemma-Biomed embeddings on Modal L40S...")
        res = extract_embeddings.remote(max_soft_tokens=max_soft_tokens)
        cache_st.mkdir(parents=True, exist_ok=True)
        (cache_st / "meta.json").write_text(json.dumps(res["meta"], indent=2))
        (cache_st / "manifest.json").write_text(json.dumps(res["manifest"], indent=2))
        (cache_st / "image_embeddings.safetensors").write_bytes(res["image_embeddings_bytes"])
        (cache_st / "text_aspects.safetensors").write_bytes(res["text_aspects_bytes"])
    if stage in ("all", "train"):
        print("Stage 3/3: Training & auditing MAVL-lite prototypes locally...")
        train_and_audit(cache_st, Path(out_dir))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Run local Stage 3 MAVL-lite training & audit on cached embeddings.")
    p.add_argument("--cache-dir", type=Path, required=True, help="Directory with manifest.json, meta.json, and *.safetensors")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for prototypes.safetensors & mavl_config.json")
    args = p.parse_args()
    train_and_audit(args.cache_dir, args.out_dir)
