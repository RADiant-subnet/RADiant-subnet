"""On-chain weight submission helper for Bittensor 11.x (used by weights/loop.py and scripts/auditor.py)."""

from __future__ import annotations

import logging
import math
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
        if not math.isfinite(w) or w < 0 or w > 1.000001:
            raise ValueError(f"weight out of [0, 1] for UID {uid}: {w}")
        if w > 0:
            parsed[uid] = w
    total = sum(parsed.values())
    if not parsed or abs(total - 1.0) > 1e-3:
        raise ValueError(f"weight vector must sum to 1.0, got {total}")
    return dict(sorted(parsed.items()))


def verify_burn_uid_owner(
    *,
    network: str,
    netuid: int,
    burn_uid: int,
    expected_hotkey: str = "",
    metagraph: Any = None,
) -> tuple[str, str]:
    """Verify ``burn_uid`` belongs to the subnet owner on-chain before signing weights.

    Prevents a misconfigured or placeholder ``RADIANT_BURN_UID=0`` from sending
    residual (or 100%) emissions to a non-owner UID. When ``expected_hotkey``
    (``RADIANT_BURN_HOTKEY``) is also set, requires an exact hotkey match as well.
    """
    if metagraph is None:
        import asyncio
        import bittensor as bt
        import bittensor.metagraph as mg

        async def _fetch():
            async with bt.Client(network) as client:
                return await mg.fetch(client, netuid, commitments=False)

        metagraph = asyncio.run(_fetch())
    if metagraph is None:
        raise RuntimeError(f"subnet {netuid} does not exist on {network}")

    hotkeys = list(getattr(metagraph, "hotkeys", []) or [])
    coldkeys = list(getattr(metagraph, "coldkeys", []) or [])
    if burn_uid < 0 or burn_uid >= len(hotkeys):
        raise RuntimeError(
            f"RADIANT_BURN_UID={burn_uid} is out of range for netuid {netuid} (n={len(hotkeys)})"
        )

    uid_hk = str(hotkeys[burn_uid])
    uid_ck = str(coldkeys[burn_uid]) if burn_uid < len(coldkeys) else ""
    owner_hk = str(getattr(metagraph, "owner_hotkey", "") or "")
    owner_ck = str(getattr(metagraph, "owner_coldkey", "") or "")

    if expected_hotkey and uid_hk != expected_hotkey:
        raise RuntimeError(
            f"RADIANT_BURN_UID={burn_uid} hotkey {uid_hk} does not match RADIANT_BURN_HOTKEY={expected_hotkey}"
        )
    if not owner_hk and not owner_ck:
        raise RuntimeError(f"metagraph for netuid {netuid} has no owner_hotkey/owner_coldkey; refusing to sign")
    owned = (bool(owner_hk) and uid_hk == owner_hk) or (bool(owner_ck) and uid_ck == owner_ck)
    if not owned:
        raise RuntimeError(
            f"RADIANT_BURN_UID={burn_uid} (hotkey={uid_hk}, coldkey={uid_ck}) does not belong to "
            f"subnet {netuid} owner (owner_hotkey={owner_hk}, owner_coldkey={owner_ck}); refusing to sign weights"
        )
    return uid_hk, uid_ck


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
    """Submit normalised weights via Bittensor 11.x ``bt.SetWeights`` (auto-handles commit-reveal)."""
    import bittensor as bt

    clean = validate_weight_vector(weights)
    uids = list(clean.keys())
    vals = [clean[u] for u in uids]

    owned_subtensor = subtensor is None
    if subtensor is None:
        subtensor = bt.Subtensor(network=network)
    if wallet is None:
        wallet = bt.Wallet(name=wallet_name, hotkey=wallet_hotkey)

    try:
        intent = bt.SetWeights(netuid=netuid, uids=uids, weights=vals)
        res = subtensor.execute(intent, wallet)
    finally:
        if owned_subtensor and hasattr(subtensor, "close"):
            try:
                subtensor.close()
            except Exception:
                pass

    if isinstance(res, tuple):
        ok, msg = bool(res[0]), str(res[1])
    else:
        ok = bool(getattr(res, "success", res))
        msg = str(getattr(res, "extrinsic_id", None) or getattr(res, "message", ""))
    logger.info("set_weights netuid=%d uids=%s ok=%s msg=%s", netuid, uids, ok, msg)
    return ok, msg
