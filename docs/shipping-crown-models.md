# Shipping Crown-Holder Models for Clinical Pre-Screening

This guide explains how the **owner validator** (or a downstream clinical integrator) retrieves a RADiant campaign's winning crown-holder model, verifies its provenance, and turns its per-label continuous scores into safe **`true / false`** (or **3-band**) chest X-ray pre-screening decisions — specifically accounting for the **`F₂ @ 0.20`** scoring threshold used on new campaigns as well as legacy `F₂ @ 0.50` campaigns.

> **Clinical safety notice:** RADiant crown-holder models are evaluated as **pre-screening / triage aids** (flagging studies for confirmatory radiologist or microbiological follow-up), not standalone diagnostic devices. Any patient-facing deployment requires local site validation, fail-closed error handling, and applicable clinical/regulatory governance.

---

## 1. Retrieving and Verifying the Crown Artifact

Never deploy a model from an unverified branch or miner-supplied ZIP. Always pull the exact evaluated artifact pinned by the settled round:

1. **Fetch the campaign manifest and current crown holder:**
   ```bash
   export API="https://api.joinradiant.app"
   export CAMPAIGN="testnet-cxr-002"

   curl -fsS "$API/v1/campaigns/$CAMPAIGN" > campaign.json
   curl -fsS "$API/v1/campaigns/$CAMPAIGN/leader" > leader.json
   ```
2. **Verify quality & multi-label coverage before shipping:**
   - Confirm `leader.quality >= manifest.scoring_rule.min_crown_quality` (e.g. `>= 0.40` on `testnet-cxr-002`; note `/leader` exposes `quality`, not `quality_score`).
   - Fetch the winning round's settled evidence (`GET /v1/campaigns/$CAMPAIGN/rounds/<round_ordinal>/evidence`) and confirm:
     - All target labels were in `eligible_labels` (none skipped due to unmet quotas).
     - Using the evidence payload's `items[].labels` and the crown entry's `predictions` (the API publishes per-item ground-truth labels and predictions rather than precomputed ROC arrays or confusion matrices), compute per-label ROC curves and the confusion matrix at the pinned `manifest.scoring_rule.fbeta.threshold` to verify sensitivity, specificity, pAUROC (`auroc.max_fpr`), and chance-adjusted $F_2$ across **every** pathology (`tuberculosis`, `silicosis`, `pneumonia`, `fibrosis`), not just on average. **Retain items whose prediction is `null`/missing** and assign each a maximally wrong score per label (`0.0` if positive, `1.0` if negative), matching [`round/quality.py`](../round/quality.py) — dropping nulls will not match validator scores.
     - Under `metric_aggregation: "geometric"` and `label_aggregation: "geometric"` (`testnet-cxr-002`), a zero `q_auroc` or zero `q_fbeta` (e.g., `0%` sensitivity or `100%` FPR at `0.20`) on **any** eligible label already forces `Q = 0.0`, but you should still inspect per-label ROC/confusion matrices computed from the evidence payload.
     - Audit the revealed `model.py` to confirm stateless single-image `predict()` (`model.eval()`, no cross-request running statistics). Miner sandboxes have **no `/inputs` volume** and are queried across **3 independently shuffled passes** one base64 PNG at a time over HTTP `/inference` by the CPU Coordinator Sandbox (any drift `> 0.01` yields `status = "score_drift"` and score `0.0`), making batch-coupled, `/inputs` lookahead, and online stateful drift gaming architecturally impossible.
3. **Download the pinned code & weights:**
   - Download the revealed `.code.zip` (`model.py`, `requirements.lock`, `radiant_solution.json`) via `GET /v1/campaigns/$CAMPAIGN/submissions/<sha256>/solution?raw=1` (without `?raw=1`, `/solution` returns JSON metadata containing `download_url`; or use `radiant-sdk prepare --from <sha256> --campaign $CAMPAIGN`) and verify its `sha256` matches `leader.json`.
   - Download the exact pinned `safetensors` weights from the Hugging Face `(weights_repo, weights_revision)` recorded on the submission (never a floating `main` ref, and never pickle `.pt`/`.bin` checkpoints).
   - Install dependencies strictly from `requirements.lock` with `--require-hashes` into an isolated, non-root runtime container with outbound network access disabled.

---

## 2. What the Model's Output Scores Actually Mean

Every chest X-ray solution subclasses `ChestXRayClassifier` ([`radiant_sdk/models/v1.py`](../radiant_sdk/models/v1.py)) — which exposes a production-ready single-image HTTP `/inference` API (and `/health` probe) directly out of the box — and returns `{label: score}` with `score ∈ [0, 1]`. The harness rounds each output to `prediction_decimals` (default `3`) before scoring.

How you interpret `score` depends on the campaign's pinned `scoring_rule.fbeta.threshold`:

| Campaign profile | `fbeta.threshold` | Meaning of `score ∈ [0, 1]` | Built-in pre-screen cutoff |
| --- | :---: | --- | :---: |
| **New clinical screening campaigns** (`testnet-cxr-002`) | **`0.20`** | Scored with **geometric intra-label (`metric_aggregation = "geometric"`) and cross-label (`label_aggregation = "geometric"`) blending** of **prevalence-adjusted $F_2(\pi^* = 0.05)$** and **`pAUROC(max_fpr=0.30)`**, with **healthy-stratified negative weighting (`healthy_negative_weight = 0.55`, leaving `45% = 1.5× max_fpr` on other-disease negatives)** and a hard `min_normal_studies = 35` floor. Because the Bayes-optimal cutoff for $F_2(\pi^*=0.05)$ on 5%-calibrated probabilities is $t^* = F_2^*/5 \approx 0.15\text{–}0.18$, `0.20` avoids the upward logit warping forced by `0.50`, and geometric `metric_aggregation` requires non-zero chance-adjusted $F_2$ at `0.20` on every eligible label for any positive `Q` (blocking `0%`-sensitivity or `100%`-FPR dead heads from winning the crown). However, campaign scoring still does not enforce full-range probability calibration, so independent local calibration evidence is required before interpreting scores as literal probabilities. | **`>= 0.20`** |
| **Legacy campaigns** (`0.50` threshold, no `target_prevalence`) | **`0.50`** | Triage decision score shifted upward toward `0.50` to satisfy $F_2$'s 4:1 recall-vs-precision cost ratio at `0.50` under empirical round prevalence. **Not** a literal disease probability — scores are systematically inflated relative to true posterior risk. | **`>= 0.50`** |

### Key caveats even under prevalence-adjusted `F₂(π*=0.05) @ 0.20`

1. **Local clinic prevalence may still differ from `target_prevalence` (`5%`):**
   When `scoring_rule.fbeta.target_prevalence = 0.05` is pinned, the `0.20` operating point is already aligned to a **`5%` screening prevalence** (not the round's `15%` empirical positive rate). However, if your deployment clinic has a substantially lower (`0.5–1%` mass community screening) or higher (`15–30%` specialty pulmonology clinic) prevalence, you should still adjust per-label thresholds $\tau_l$ to your local operating policy (see Section 4). *(For campaigns that do **not** pin `target_prevalence`, the effective reference prior is the round's empirical prevalence $\pi_{\text{round}} = P / (P + N)$.)*
2. **Ground truth pools active `definite` + `probable` + `possible` → `1.0` on `testnet-cxr-002`:**
   Because `testnet-cxr-002` pins `data_pool.positive_certainty = ["definite", "probable", "possible"]` (legacy campaigns default to `["definite", "probable"]`), `score` estimates the likelihood that a study merits pre-screening escalation (`definite`, `probable`, or `possible` active pathology), while `normal` / `no finding` and inactive (`previous`/`resolved`) findings map to `0.0`. The score does not distinguish urgent cavitary `definite` TB from a subtle `probable`/`possible` infiltrate except via score magnitude (which is why 3-band triage in Section 4.3 is recommended).
3. **Operating-point optimization does not enforce full-range calibration:**
   Weighted `pAUROC` is rank-invariant and $F_2$ only inspects which side of `0.20` a score lands on. A miner can still apply a monotonic transform that fixes `0.20 → 0.20` while stretching `0.35 → 0.85`. Before displaying numeric probabilities to clinicians, run post-hoc Platt/isotonic calibration on local data.

---

## 3. Deploying the Crown Model as a Production `/inference` API

Because RADiant evaluates every miner through the **exact same single-image HTTP `/inference` contract** (`radiant_sdk.models.v1:ChestXRayClassifier`) used in clinical production, you do **not** need to write custom batching wrappers, rewrite preprocessing, or bridge a batch-eval interface into an HTTP server. Production clinics send **one X-ray at a time** — and the Crown model was already qualified, timed, and scored serving one X-ray at a time.

### 3.1 One-Command Production Server (`radiant-sdk serve`)

Inside an isolated, network-egress-blocked container (non-root user, read-only weights mount, dependencies installed from the pinned `requirements.lock` with `--require-hashes`):

```bash
export RADIANT_INFERENCE_TOKEN="$(openssl rand -hex 32)"

radiant-sdk serve /solution \
  --weights /weights \
  --campaign testnet-cxr-002 \
  --manifest /etc/radiant/campaign.json \
  --host 0.0.0.0 \
  --port 8000
```

*(You can also pass `--labels tuberculosis,silicosis,pneumonia,fibrosis --decimals 3` explicitly instead of `--campaign` / `--manifest`.)*

The built-in single-concurrency HTTP/1.1 Keep-Alive server (owned by `ChestXRayClassifier`, not miner code) exposes:

- **`GET /health`** → `200 {"labels": [...], "ready": true, "status": "ok"}` (unauthenticated readiness probe for Kubernetes / Modal / reverse proxies).
- **`POST /inference`** (authenticated with `Authorization: Bearer $RADIANT_INFERENCE_TOKEN` when configured):
  - **Request JSON:** `{"image_base64": "<base64-encoded 16-bit grayscale PNG>"}`
  - **Response JSON (`200`):** `{"labels": [...], "predictions": {"fibrosis": 0.041, "pneumonia": 0.112, "silicosis": 0.018, "tuberculosis": 0.742}}`
  - **Error codes:** `401` (unauthorized), `400`/`413` (malformed or oversized JSON), `422` (invalid PNG or bad model output — fail closed to `MANUAL_REVIEW`), `500` (fatal inference error — fail closed to `MANUAL_REVIEW`).

### 3.2 Calling `/inference` from a PACS / DICOM Ingestion Service

A leading cause of silent accuracy collapse when shipping CXR models is preprocessing drift between evaluation and clinical DICOM ingestion. Match [`radiant_sdk/models/v1.py`](../radiant_sdk/models/v1.py) and [`radiant_sdk/png_codec.py`](../radiant_sdk/png_codec.py) bit-for-bit:

- **Array shape & dtype:** 2-D `numpy.uint16` grayscale array `(H, W)` encoded as a metadata-free 16-bit grayscale PNG (`radiant_sdk.png_codec.encode_uint16_png_b64(pixels)` strips all DICOM/EXIF/text chunks and emits only `IHDR` + `IDAT` + `IEND`).
- **Photometric polarity (`MONOCHROME2`):** Higher pixel values must mean **brighter / denser tissue** (bones white, air black). If a DICOM has `PhotometricInterpretation == "MONOCHROME1"`, invert it (`max_val - pixels`, using `(1 << BitsStored) - 1` or `65535`) *before* encoding.
- **Orientation:** Upright PA/AP chest view (apply DICOM orientation/flip tags if present).
- **No external windowing, CLAHE, 8-bit quantization, or resizing:** Send raw `uint16` PNG pixels directly — the miner's `model.py` owns all resizing, normalization, and windowing.

```python
import os
import requests
from radiant_sdk.png_codec import encode_uint16_png_b64

# pixels: 2-D numpy.uint16 array in MONOCHROME2 orientation from your DICOM reader.
# Always terminate TLS on the network boundary (HTTPS with certificate verification);
# if a reverse proxy terminates TLS, bind `radiant-sdk serve` to 127.0.0.1 on the same host.
try:
    resp = requests.post(
        "https://crown-model.internal/inference",
        headers={"Authorization": f"Bearer {os.environ['RADIANT_INFERENCE_TOKEN']}"},
        json={"image_base64": encode_uint16_png_b64(pixels)},
        timeout=30.0,
        verify=True,
    )
except requests.RequestException:
    triage = "MANUAL_REVIEW"  # fail closed on network/timeout errors
else:
    if resp.status_code in (422, 500) or not resp.ok:
        triage = "MANUAL_REVIEW"  # fail closed per error table above
    else:
        scores = resp.json()["predictions"]  # -> pass directly to triage_xray_scores(...) below
```

*(Note: For a quick smoke test from the shell with any stripped 16-bit PNG file: `printf '{"image_base64":"%s"}' "$(base64 < scan.png | tr -d '\n')" | curl -fsS -H "Authorization: Bearer $RADIANT_INFERENCE_TOKEN" -H "Content-Type: application/json" -d @- http://127.0.0.1:8000/inference`.)*

---

## 4. Turning Model Scores into `true / false` Decisions

Always read the campaign's pinned threshold and rounding precision from `campaign.json` rather than hardcoding `0.50` or `3`:

```python
manifest_threshold = float(manifest["scoring_rule"]["fbeta"]["threshold"])
prediction_decimals = int(manifest["harness"]["prediction_decimals"])
```

> **Warning:** Never apply `>= 0.50` to a crown model won under `fbeta.threshold = 0.20`. Because `0.20` sits near the low-prevalence $F_2$ operating region, thresholding at `0.50` drops recall dramatically and will miss a large fraction of positive screening cases.

### Tier 1 — Out-of-the-Box Pre-Screening (`true / false`, zero local calibration data)

Use this immediately for staging pipelines, batch backfills, or initial shadow-mode deployments where you do not yet have a local labeled validation set:

- **Per-pathology flag:** `flag[label] = (round(score[label], prediction_decimals) >= manifest_threshold)` (`0.20` on new campaigns; `0.50` on legacy).
- **Study-level pre-screen decision (`true` = refer for radiologist / confirmatory workup, `false` = screen negative):**
  ```python
  refer = any(round(score[label], prediction_decimals) >= manifest_threshold for label in labels)
  ```

### Tier 2 — Site-Calibrated Operating Point (Recommended for Real Clinics)

For any live clinical deployment, **calibrate per-label thresholds $\tau_l$ to your target site** without retraining the frozen weights:

1. **Collect a local calibration set:** Run the frozen crown model on `200–500` consecutive de-identified local X-rays from the target clinic/scanners with reference labels (minimum ~30–50 positives per condition where feasible).
2. **Select $\tau_l$ from the local ROC curve to meet clinical policy:**
   - **Sensitivity-first screening (e.g., WHO CAD4TB target: ≥90% sensitivity at ≥70% specificity):** choose the highest $\tau_l$ whose empirical local sensitivity is `>= 0.90` (ideally using the lower 95% Wilson confidence bound or bootstrap margin so true sensitivity stays above target).
   - **Capacity-constrained triage:** if radiologists can review at most `R%` of daily scans, choose $\tau_l$ so the combined OR referral rate `P(any(score[l] >= τ_l))` stays within `R%` while maximizing per-label recall.
3. **Optional — Bayes prior-odds adjustment (only *after* independent probability calibration, when transferring to a clinic with different prevalence $\pi_{\text{clinic}}$):**
   Campaign scoring alone does **not** establish probability calibration. First calibrate raw model scores via Platt scaling or isotonic regression on a labeled reference dataset with known prevalence $\pi_{\text{ref}}$ (use the **calibration dataset's actual prevalence** as $\pi_{\text{ref}}$, *not* `scoring_rule.fbeta.target_prevalence`). Then, **only if you have evidence that the class-conditional score distributions $P(s \mid Y=1)$ and $P(s \mid Y=0)$ remain stable** between the calibration population and target clinic (note that label quotas and `normal_first` selection in subnet draws alter sample composition), you may shift calibrated probabilities $p_{\text{ref}}$ to clinic prevalence $\pi_{\text{clinic}}$ via:
   $$\text{odds}_{\text{clinic}} = \frac{p_{\text{ref}}}{1 - p_{\text{ref}}} \cdot \frac{\pi_{\text{clinic}} / (1 - \pi_{\text{clinic}})}{\pi_{\text{ref}} / (1 - \pi_{\text{ref}})}, \qquad p_{\text{clinic}} = \frac{\text{odds}_{\text{clinic}}}{1 + \text{odds}_{\text{clinic}}}$$
   When $\pi_{\text{clinic}} \approx \pi_{\text{ref}}$, no shift is needed (`p_clinic ≈ p_ref`). When $\pi_{\text{clinic}} < \pi_{\text{ref}}$, keeping the same posterior threshold raises the required score cutoff, reducing false referrals. Never apply Bayes prior-odds adjustment directly to uncalibrated raw outputs (whether from `0.20` or `0.50` campaigns).

### Tier 3 — 3-Band Clinical Safety Triage (Safest Production Pattern)

Instead of a single sharp `true / false` cliff, map each study into three operational bands using two per-label thresholds `τ_low < τ_high`:

| Band | Condition | Clinical Action |
| --- | --- | --- |
| **`CLEAR`** (`false`) | `all(score[l] < τ_low[l])` | Low risk — routine archival / batch QA audit sample (`τ_low` set for high sensitivity, e.g. `>= 95%`, or `<= manifest_threshold`). |
| **`REVIEW`** (`true`) | Not `CLEAR` and not `URGENT` | Standard radiologist queue (captures borderline / `probable`-like findings around `0.20–0.60`). |
| **`URGENT`** (`true`) | `any(score[l] >= τ_high[l])` | Priority workup / confirmatory testing (e.g., rapid molecular TB test or priority read; `τ_high` set for high PPV / `>= 95%` specificity). |

### Reference Python Wrapper (Fail-Closed)

```python
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence


@dataclass(frozen=True)
class TriageDecision:
    refer: bool                       # binary true/false pre-screening output
    band: str                         # "CLEAR" | "REVIEW" | "URGENT" | "MANUAL_REVIEW"
    flagged_labels: tuple[str, ...]
    urgent_labels: tuple[str, ...]
    scores: dict[str, float]
    error: str | None = None


def triage_xray_scores(
    scores: Mapping[str, float] | None,
    *,
    labels: Sequence[str],
    thresholds_low: Mapping[str, float],
    thresholds_high: Mapping[str, float] | None = None,
    prediction_decimals: int,
) -> TriageDecision:
    """Convert per-label model scores into a fail-closed pre-screening decision.

    Always pass ``prediction_decimals=int(manifest["harness"]["prediction_decimals"])``
    from ``campaign.json`` so score rounding matches the validator harness bit-for-bit
    (campaigns may pin values other than 3). Default ``thresholds_low`` should come
    from ``manifest['scoring_rule']['fbeta']['threshold']`` (0.20 on new
    campaigns; 0.50 on legacy) or from local site ROC calibration.
    """
    if not isinstance(scores, Mapping):
        # Fail CLOSED: never auto-clear a failed/errored study.
        return TriageDecision(
            refer=True,
            band="MANUAL_REVIEW",
            flagged_labels=(),
            urgent_labels=(),
            scores={},
            error="missing_model_output",
        )

    cleaned: dict[str, float] = {}
    for lbl in labels:
        raw = scores.get(lbl)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return TriageDecision(
                refer=True, band="MANUAL_REVIEW", flagged_labels=(), urgent_labels=(),
                scores={}, error=f"invalid_score:{lbl}",
            )
        val = float(raw)
        if not math.isfinite(val) or not (0.0 <= val <= 1.0):
            return TriageDecision(
                refer=True, band="MANUAL_REVIEW", flagged_labels=(), urgent_labels=(),
                scores={}, error=f"out_of_range:{lbl}",
            )
        cleaned[lbl] = round(val, prediction_decimals)

    flagged = tuple(lbl for lbl in labels if cleaned[lbl] >= float(thresholds_low[lbl]))
    urgent = (
        tuple(lbl for lbl in labels if cleaned[lbl] >= float(thresholds_high[lbl]))
        if thresholds_high is not None
        else ()
    )

    if urgent:
        band = "URGENT"
    elif flagged:
        band = "REVIEW"
    else:
        band = "CLEAR"

    return TriageDecision(
        refer=bool(flagged or urgent),
        band=band,
        flagged_labels=flagged,
        urgent_labels=urgent,
        scores=cleaned,
    )
```

---

## 5. Production Guardrails, Shadow Rollout & Monitoring

1. **Always fail closed:** Any sandbox crash, timeout, `NaN`, missing label, or malformed DICOM must return `refer = True` (`MANUAL_REVIEW`), never `CLEAR`.
2. **Keep runtime isolation:** Run the crown container with no outbound network access, read-only weights mount, non-root user, and bounded memory/CPU limits — matching the validator's evaluation boundary.
3. **Shadow-mode upgrades on crown changes:** When a new challenger takes the crown, do not hot-swap thresholds blindly. Run the new crown in **shadow mode** alongside the incumbent for a burn-in window (e.g., 500–1,000 studies or 7 days), compare:
   - Per-label referral rate delta (`flagged %`),
   - Disagreement rate (`old=True, new=False` studies audited by a radiologist),
   - End-to-end latency and GPU memory headroom.
   Recalibrate $\tau_l$ for the new crown before promoting it to live triage.
4. **Continuous drift & false-negative auditing:**
   - Alert on sudden shifts in daily referral rate or score quantiles per X-ray machine (often indicates a scanner software update, flipped `MONOCHROME1` tag, or cropping change).
   - Continuously route a random `2–5%` QA sample of `CLEAR` studies to radiologist review so sensitivity degradation is caught early.
5. **Seed-leader note for geometric campaigns:**
   On campaigns with `label_aggregation: "geometric"` and `metric_aggregation: "geometric"`, any model that lacks heads for one or more **eligible** campaign labels (e.g., an off-the-shelf 2-label backbone returning `0.0` for `tuberculosis` and `silicosis`) **or** fails to beat chance-adjusted $F_2$ at `fbeta.threshold` (`0.20`) on any eligible label scores **`Q = 0.0`** (labels that miss round quota are skipped and do not trigger the zero). If the owner validator seeds an initial leader on such a campaign, ensure the seed model outputs real discriminative scores that cross `fbeta.threshold` meaningfully on **all** campaign labels.
