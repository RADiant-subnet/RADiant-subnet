"""Thread-safe, memory-bounded in-process HTTP JSON response cache.

Designed for the single-process FastAPI API (`api/server.py`) backed by Neon
Postgres:
- Stores pre-serialized UTF-8 JSON bytes (immutable, zero re-encoding on hits,
  exact memory accounting).
- Enforces both entry-count and total-byte LRU ceilings plus a per-entry byte
  ceiling so oversized responses cannot thrash the cache.
- Coalesces concurrent cache misses on the same key (single-flight) so bursts
  from 20+ concurrent dashboard users trigger at most ONE database query per
  TTL window instead of a thundering herd of Neon connections.
- Never caches exceptions / 4xx / 5xx responses (e.g. 404, 409, 503).
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
import json
import threading
import time
from typing import Any

from fastapi import HTTPException, Response
from fastapi.encoders import jsonable_encoder

CacheKey = tuple[Any, ...]


@dataclass(frozen=True, slots=True)
class CacheResult:
    """Value returned by a route loader to describe how its payload may be cached."""

    payload: Any
    ttl_s: float
    cache_control: str


@dataclass(frozen=True, slots=True)
class CacheEntry:
    """Immutable pre-encoded JSON response stored in the LRU cache."""

    body: bytes
    cache_control: str
    stored_at: float
    expires_at: float


class _InFlight:
    """Coalescing barrier shared by concurrent threads requesting the same uncached key."""

    __slots__ = ("event", "entry", "error")

    def __init__(self) -> None:
        self.event = threading.Event()
        self.entry: CacheEntry | None = None
        self.error: BaseException | None = None


def encode_json_bytes(payload: Any) -> bytes:
    """Serialize payload to compact UTF-8 JSON matching FastAPI's JSONResponse."""
    try:
        text = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    except TypeError:
        text = json.dumps(
            jsonable_encoder(payload),
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )
    return text.encode("utf-8")


def _clone_for_waiter(exc: BaseException) -> BaseException:
    """Return a fresh HTTPException instance per waiter thread to avoid shared traceback mutation."""
    if isinstance(exc, HTTPException):
        headers = dict(exc.headers) if exc.headers else None
        return HTTPException(status_code=exc.status_code, detail=exc.detail, headers=headers)
    return exc


class ResponseCache:
    """Bounded LRU + TTL response cache with per-key single-flight coalescing."""

    def __init__(
        self,
        *,
        max_entries: int = 1024,
        max_bytes: int = 64 * 1024 * 1024,
        max_entry_bytes: int = 4 * 1024 * 1024,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_entries = max_entries
        self._max_bytes = max_bytes
        self._max_entry_bytes = max_entry_bytes
        self._clock = clock
        self._lock = threading.Lock()
        self._entries: OrderedDict[CacheKey, CacheEntry] = OrderedDict()
        self._inflight: dict[CacheKey, _InFlight] = {}
        self._total_bytes = 0
        self._generation = 0
        self._hits = 0
        self._misses = 0
        self._coalesced = 0
        self._evictions = 0

    def reset(self) -> None:
        """Drop all cached entries and reset counters (intended for tests and admin reloads)."""
        with self._lock:
            self._entries.clear()
            self._total_bytes = 0
            self._generation += 1
            self._hits = 0
            self._misses = 0
            self._coalesced = 0
            self._evictions = 0

    def stats(self) -> dict[str, int]:
        """Return a snapshot of cache counters and current occupancy."""
        with self._lock:
            return {
                "entries": len(self._entries),
                "bytes": self._total_bytes,
                "hits": self._hits,
                "misses": self._misses,
                "coalesced": self._coalesced,
                "evictions": self._evictions,
            }

    def _delete_locked(self, key: CacheKey) -> None:
        old = self._entries.pop(key, None)
        if old is not None:
            self._total_bytes -= len(old.body)

    def _evict_locked(self, now: float, *, max_entries: int, max_bytes: int) -> None:
        # Remove expired entries first to preserve hot live keys.
        expired = [k for k, v in self._entries.items() if v.expires_at <= now]
        for k in expired:
            self._delete_locked(k)
        # Enforce count and memory ceilings in LRU order.
        while self._entries and (len(self._entries) > max_entries or self._total_bytes > max_bytes):
            _, oldest = self._entries.popitem(last=False)
            self._total_bytes -= len(oldest.body)
            self._evictions += 1

    def get_or_compute(
        self,
        key: CacheKey,
        loader: Callable[[], CacheResult],
        *,
        enabled: bool = True,
        max_entries: int | None = None,
        max_bytes: int | None = None,
        max_entry_bytes: int | None = None,
    ) -> tuple[CacheEntry, str, int]:
        """Return ``(entry, cache_status, age_s)`` for ``key``.

        ``cache_status`` is ``"HIT"``, ``"MISS"``, or ``"BYPASS"``.
        Concurrent misses for the same ``key`` coalesce onto a single ``loader()`` call.
        """
        if not enabled:
            res = loader()
            now = self._clock()
            body = encode_json_bytes(res.payload)
            entry = CacheEntry(
                body=body,
                cache_control=res.cache_control,
                stored_at=now,
                expires_at=now,
            )
            return entry, "BYPASS", 0

        eff_max_entries = self._max_entries if max_entries is None else max_entries
        eff_max_bytes = self._max_bytes if max_bytes is None else max_bytes
        eff_max_entry_bytes = self._max_entry_bytes if max_entry_bytes is None else max_entry_bytes

        waiter: _InFlight | None = None
        flight: _InFlight | None = None
        start_gen = 0

        with self._lock:
            now = self._clock()
            cached = self._entries.get(key)
            if cached is not None:
                if cached.expires_at > now:
                    self._entries.move_to_end(key)
                    self._hits += 1
                    age_s = max(0, int(now - cached.stored_at))
                    return cached, "HIT", age_s
                self._delete_locked(key)

            existing = self._inflight.get(key)
            if existing is not None:
                waiter = existing
            else:
                flight = _InFlight()
                self._inflight[key] = flight
                start_gen = self._generation
                self._misses += 1

        if waiter is not None:
            waiter.event.wait()
            if waiter.error is not None:
                raise _clone_for_waiter(waiter.error)
            assert waiter.entry is not None
            with self._lock:
                self._coalesced += 1
                self._hits += 1
                age_s = max(0, int(self._clock() - waiter.entry.stored_at))
            return waiter.entry, "HIT", age_s

        assert flight is not None
        try:
            res = loader()
            now = self._clock()
            body = encode_json_bytes(res.payload)
            ttl_s = max(0.0, float(res.ttl_s))
            entry = CacheEntry(
                body=body,
                cache_control=res.cache_control,
                stored_at=now,
                expires_at=now + ttl_s,
            )
        except BaseException as exc:
            with self._lock:
                flight.error = exc
                if self._inflight.get(key) is flight:
                    del self._inflight[key]
                flight.event.set()
            raise

        with self._lock:
            if (
                ttl_s > 0.0
                and len(body) <= eff_max_entry_bytes
                and len(body) <= eff_max_bytes
                and self._generation == start_gen
            ):
                self._delete_locked(key)
                self._entries[key] = entry
                self._total_bytes += len(body)
                self._evict_locked(now, max_entries=eff_max_entries, max_bytes=eff_max_bytes)
            flight.entry = entry
            if self._inflight.get(key) is flight:
                del self._inflight[key]
            flight.event.set()

        return entry, "MISS", 0


def cached_json_response(
    cache: ResponseCache,
    key: CacheKey,
    loader: Callable[[], CacheResult],
    *,
    enabled: bool = True,
    max_entries: int | None = None,
    max_bytes: int | None = None,
    max_entry_bytes: int | None = None,
) -> Response:
    """Execute ``loader`` through ``cache`` and return a FastAPI JSON ``Response``."""
    entry, status, age_s = cache.get_or_compute(
        key,
        loader,
        enabled=enabled,
        max_entries=max_entries,
        max_bytes=max_bytes,
        max_entry_bytes=max_entry_bytes,
    )
    headers = {
        "Cache-Control": entry.cache_control,
        "X-Cache": status,
    }
    if status == "HIT":
        headers["Age"] = str(age_s)
    return Response(content=entry.body, media_type="application/json", headers=headers)
