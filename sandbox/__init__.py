"""Isolated Modal execution helpers and locked hardware pricing."""

from __future__ import annotations

import re

MODAL_APP_NAME_MAX = 64
MODAL_APP_PHASES = frozenset({"unzip", "build", "eval"})
_NON_APP_CHARS = re.compile(r"[^a-zA-Z0-9._-]+")


def submission_app_name(campaign_id: str, submission_id: int, phase: str) -> str:
    """Return the dedicated Modal App name for one miner submission phase.

    Each miner submission uses three distinct Modal Apps in the Modal
    environment so billing and run history stay separated per submission and
    per phase:

    - ``unzip``: g1–g4 untrusted zip extraction & static gates (``build/modal_gate.py``)
    - ``build``: g7 CPU image build (``build/modal_image.py``) & g9 HF weight pin (``build/hf_pin.py``)
    - ``eval``:  g8 GPU qualification & R6 round evaluation runs (``worker/pipeline.py``, ``sandbox/modal_runner.py``)
    """
    if isinstance(submission_id, bool) or not isinstance(submission_id, int) or submission_id < 0:
        raise ValueError(f"submission_id must be a non-negative int, got {submission_id!r}")
    if phase not in MODAL_APP_PHASES:
        raise ValueError(f"phase must be one of {sorted(MODAL_APP_PHASES)}, got {phase!r}")
    slug = _NON_APP_CHARS.sub("-", str(campaign_id).strip()).strip("-._")
    if not slug:
        raise ValueError(f"campaign_id must contain at least one alphanumeric character, got {campaign_id!r}")
    prefix = "radiant-"
    suffix = f"-s{submission_id}-{phase}"
    max_slug = MODAL_APP_NAME_MAX - len(prefix) - len(suffix)
    if max_slug < 1:
        raise ValueError(f"submission_id {submission_id} is too long for Modal App name limit")
    if len(slug) > max_slug:
        slug = slug[:max_slug].rstrip("-._") or slug[:max_slug]
    return f"{prefix}{slug}{suffix}"

