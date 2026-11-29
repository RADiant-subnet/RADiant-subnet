"""On-chain weight submission helper for Bittensor 11.x (used by weights/loop.py and scripts/auditor.py)."""

from __future__ import annotations

import logging
from typing import Any, Mapping

logger = logging.getLogger("radiant.chain.weights")


def validate_weight_vector(weights: Mapping[int | str, float]) -> dict[int, float]:
    """Validate and normalise ``{uid: weight}`` before any on-chain set_weights call."""
    if not weights:
        raise ValueError("weight vector is empty")
    parsed: dict[int, float] = {}
    for raw_uid, raw_w in weights.items():
        uid = int(raw_uid)
        w = float(raw_w)
        if uid < 0:
            raise ValueError(f"negative UID: {uid}")
        if w < 0 or w > 1.000001:
            raise ValueError(f"weight out of [0, 1] for UID {uid}: {w}")
        if w > 0:
            parsed[uid] = w
    total = sum(parsed.values())
    if not parsed or abs(total - 1.0) > 1e-3:
        raise ValueError(f"weight vector must sum to 1.0, got {total}")
    return dict(sorted(parsed.items()))


def submit_weights_on_chain(
    *,
    network: str,
    netuid: int,
    wallet_name: str,
    wallet_hotkey: str,
    weights: Mapping[int | str, float],
    subtensor: Any = None,
    wallet: Any = None,
) -> tuple[bool, str]:
    """Submit normalised weights via Bittensor's ``Subtensor.set_weights``."""
    clean = validate_weight_vector(weights)
    uids = list(clean.keys())
    vals = [clean[u] for u in uids]

    if subtensor is None or wallet is None:
        import bittensor as bt

        subtensor = subtensor or bt.Subtensor(network=network)
        wallet = wallet or bt.Wallet(name=wallet_name, hotkey=wallet_hotkey)

    res = subtensor.set_weights(
        wallet=wallet,
        netuid=netuid,
        uids=uids,
        weights=vals,
        wait_for_inclusion=True,
    )
    if isinstance(res, tuple):
        ok, msg = bool(res[0]), str(res[1])
    else:
        ok = bool(getattr(res, "success", res))
        msg = str(getattr(res, "message", getattr(res, "extrinsic_id", "")))
    logger.info("set_weights netuid=%d uids=%s ok=%s msg=%s", netuid, uids, ok, msg)
    return ok, msg
