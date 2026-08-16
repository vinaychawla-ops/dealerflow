"""Analysis service: cached, store-backed reads with an explicit refresh path.

The central design decision of the web layer
--------------------------------------------
**Pages read from the snapshot store; they do not fetch from the provider.**

Measured on a live SPX chain: fetching is 1.34 s and ~13 MB, while ``analyze_snapshot`` is
0.49 s of pure computation and the resulting JSON is 6 KB. If every page load fetched, three
open browser tabs would mean three 13 MB pulls of *identical* delayed data, and a handful of
users would turn the server into an abusive scraper against a free CDN.

So the responsibilities split cleanly:

* the ``watch`` loop is the **ingester** — it fetches on a schedule and writes to the store;
* the web app is a **reader** — it loads the latest stored snapshot and recomputes analytics,
  which is fast, deterministic, and safe to do per request;
* "Refresh now" is an **explicit, rate-limited action**, not a side effect of navigation.

Caching
-------
Analyses are cached on ``(underlying, snapshot_id, config fingerprint)``. Because
``analyze_snapshot`` is a pure function of exactly those inputs, the key is complete: a cache
hit is guaranteed identical to a recomputation. New snapshot or changed assumptions produce a
new key rather than a stale read, so there is no invalidation logic to get wrong.

Threading
---------
Every store call and every analysis runs in a worker thread via ``run_in_threadpool``. A 0.49 s
synchronous computation on the event loop would block *all* concurrent requests including the
SSE heartbeat; this keeps the loop responsive.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from starlette.concurrency import run_in_threadpool

from ..analysis import AnalysisResult, analyze_snapshot, fetch_snapshot
from ..config import MarketConfig, Settings
from ..errors import DealerflowError
from ..logging_setup import get_logger
from ..store import SnapshotStore
from ..strategy import StrategyCandidate, StrategyConfig, recommend_strategies

__all__ = ["AnalysisService", "CachedAnalysis", "MarketOverrides"]

log = get_logger(__name__)


@dataclass(frozen=True)
class MarketOverrides:
    """Per-session pricing assumptions the browser may vary.

    Exposing these is the single most valuable interactive feature: flipping the dealer
    convention re-runs the whole read under the opposite assumption, which is how you discover
    how much of a conclusion rests on it.

    Every field is validated **server-side** against the same bounds :class:`MarketConfig`
    enforces. A client-supplied rate changes every number on the page, so it is never trusted.
    """

    risk_free_rate: Optional[float] = None
    dividend_yield: Optional[float] = None
    dealer_convention: Optional[str] = None
    max_dte: Optional[int] = None
    strike_window: Optional[float] = None

    @classmethod
    def from_session(cls, raw: Optional[Dict[str, Any]]) -> MarketOverrides:
        if not raw:
            return cls()
        return cls(
            risk_free_rate=raw.get("risk_free_rate"),
            dividend_yield=raw.get("dividend_yield"),
            dealer_convention=raw.get("dealer_convention"),
            max_dte=raw.get("max_dte"),
            strike_window=raw.get("strike_window"),
        )

    def is_empty(self) -> bool:
        return all(
            getattr(self, f) is None
            for f in (
                "risk_free_rate",
                "dividend_yield",
                "dealer_convention",
                "max_dte",
                "strike_window",
            )
        )

    def apply(self, settings: Settings) -> Settings:
        """Return a copy of ``settings`` with the overrides applied and re-validated.

        Uses pydantic's own validation rather than trusting the values: an out-of-range rate
        raises here instead of silently producing exposures that are wrong by a factor of 100.
        """
        if self.is_empty():
            return settings

        market = settings.market.model_dump()
        if self.risk_free_rate is not None:
            market["risk_free_rate"] = self.risk_free_rate
        if self.dividend_yield is not None:
            market["dividend_yield"] = self.dividend_yield
        if self.dealer_convention is not None:
            market["dealer_convention"] = self.dealer_convention
        if self.max_dte is not None:
            market["max_dte"] = self.max_dte
        if self.strike_window is not None:
            market["strike_window"] = self.strike_window

        validated = MarketConfig(**market)  # raises on anything out of bounds
        return settings.model_copy(update={"market": validated})

    def describe(self) -> Dict[str, Any]:
        return {
            k: v
            for k, v in {
                "risk_free_rate": self.risk_free_rate,
                "dividend_yield": self.dividend_yield,
                "dealer_convention": self.dealer_convention,
                "max_dte": self.max_dte,
                "strike_window": self.strike_window,
            }.items()
            if v is not None
        }


@dataclass
class CachedAnalysis:
    """An analysis plus the provenance a page needs to render honestly."""

    result: AnalysisResult
    snapshot_id: int
    overrides: MarketOverrides

    @property
    def is_overridden(self) -> bool:
        return not self.overrides.is_empty()


def _fingerprint(settings: Settings, extra: Optional[Dict[str, Any]] = None) -> str:
    """Stable hash of everything that changes the numbers."""
    payload = {
        "market": settings.market.model_dump(),
        **(extra or {}),
    }
    blob = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


class AnalysisService:
    """Store-backed analysis with caching, plus the rate-limited refresh path."""

    def __init__(self, settings: Settings, *, cache_size: int = 32) -> None:
        self.settings = settings
        self.store = SnapshotStore(settings.store_path, parquet_dir=settings.parquet_dir)
        self._cache: OrderedDict[Tuple[str, int, str], AnalysisResult] = OrderedDict()
        self._cache_size = cache_size
        # One lock per symbol: two tabs clicking Refresh must not launch two fetches.
        self._refresh_locks: Dict[str, asyncio.Lock] = {}
        self._cache_lock = asyncio.Lock()

    # ------------------------------------------------------------------ reading
    async def latest_snapshot_id(self, symbol: str) -> Optional[int]:
        return await run_in_threadpool(self.store.latest_snapshot_id, symbol.upper())

    async def get_analysis(
        self,
        symbol: str,
        overrides: Optional[MarketOverrides] = None,
        *,
        charm_horizon_days: int = 10,
    ) -> Optional[CachedAnalysis]:
        """Latest stored analysis for ``symbol``, or ``None`` when nothing is stored yet.

        ``None`` is a normal first-run state, not an error: the store is empty until the watch
        loop or an explicit refresh has run. Callers render a "no data yet" panel rather than
        a 500.
        """
        symbol = symbol.upper()
        overrides = overrides or MarketOverrides()
        settings = overrides.apply(self.settings)

        snapshot_id = await self.latest_snapshot_id(symbol)
        if snapshot_id is None:
            return None

        key = (symbol, snapshot_id, _fingerprint(settings, {"charm": charm_horizon_days}))

        async with self._cache_lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                return CachedAnalysis(cached, snapshot_id, overrides)

        def _compute() -> AnalysisResult:
            snapshot = self.store.load_snapshot(snapshot_id)
            return analyze_snapshot(
                snapshot,
                settings,
                charm_horizon_days=charm_horizon_days,
                snapshot_id=snapshot_id,
            )

        result = await run_in_threadpool(_compute)

        async with self._cache_lock:
            self._cache[key] = result
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)

        return CachedAnalysis(result, snapshot_id, overrides)

    async def get_strategies(
        self,
        symbol: str,
        overrides: Optional[MarketOverrides] = None,
        *,
        config: Optional[StrategyConfig] = None,
        max_candidates: int = 4,
    ) -> Tuple[Optional[CachedAnalysis], List[StrategyCandidate]]:
        """Candidates for ``symbol``, widening the DTE horizon so calendars can build."""
        config = config or StrategyConfig()

        # Calendars need a back month beyond the front expiry; without widening, the archetype
        # is silently unbuildable. Mirrors what the CLI does.
        base = (overrides or MarketOverrides()).apply(self.settings)
        required = config.required_chain_days()
        widened = overrides or MarketOverrides()
        if base.market.max_dte is not None and base.market.max_dte < required:
            from dataclasses import replace as _replace

            widened = _replace(widened, max_dte=required)

        cached = await self.get_analysis(symbol, widened)
        if cached is None:
            return None, []

        candidates = await run_in_threadpool(
            recommend_strategies, cached.result, config=config, max_candidates=max_candidates
        )
        return cached, candidates

    async def history(self, symbol: str, *, limit: int = 200) -> List[Dict[str, Any]]:
        """Stored metric history as JSON-safe records, oldest first."""

        def _load() -> List[Dict[str, Any]]:
            frame = self.store.metric_history(
                symbol.upper(),
                [
                    "spot",
                    "net_gex",
                    "net_vex",
                    "net_chex",
                    "zero_gamma",
                    "call_wall",
                    "put_wall",
                    "regime",
                    "front_atm_iv",
                ],
                limit=limit,
            )
            if frame.empty:
                return []
            records: List[Dict[str, Any]] = []
            for row in frame.to_dict("records"):
                clean: Dict[str, Any] = {}
                for key, value in row.items():
                    name = str(key)
                    if name in {"as_of", "regime"}:
                        clean[name] = None if value is None else str(value)
                        continue
                    try:
                        clean[name] = float(value)
                    except (TypeError, ValueError):
                        clean[name] = None
                records.append(clean)
            return records

        return await run_in_threadpool(_load)

    async def store_stats(self) -> Dict[str, Any]:
        return await run_in_threadpool(self.store.stats)

    # ------------------------------------------------------------------ writing
    async def refresh(self, symbol: str) -> Tuple[bool, str]:
        """Fetch a fresh chain and store it. Returns ``(changed, message)``.

        Serialised per symbol: if two tabs click Refresh simultaneously, the second waits and
        then sees the first one's result rather than launching a duplicate 13 MB fetch.

        ``changed`` is ``False`` when the provider returned a snapshot we already have — the
        store is idempotent on ``(underlying, source, as_of)`` and a delayed feed republishes
        the same timestamp for up to 15 minutes, so this is the common case when refreshing
        eagerly.
        """
        symbol = symbol.upper()
        lock = self._refresh_locks.setdefault(symbol, asyncio.Lock())

        async with lock:
            before = await self.latest_snapshot_id(symbol)

            def _fetch_and_store() -> int:
                snapshot = fetch_snapshot(symbol, self.settings)
                return self.store.save_snapshot(snapshot)

            try:
                snapshot_id = await run_in_threadpool(_fetch_and_store)
            except DealerflowError as exc:
                log.warning("refresh failed for %s: %s", symbol, exc)
                return False, str(exc)

            if before == snapshot_id:
                return False, "Provider returned the same snapshot — the feed has not updated yet."

            # Persist metrics so the history view and alert cooldowns stay consistent with the
            # CLI's behaviour.
            cached = await self.get_analysis(symbol)
            if cached is not None:
                await run_in_threadpool(
                    self.store.save_metrics, snapshot_id, cached.result.metrics()
                )
            return True, f"Stored snapshot #{snapshot_id}."

    async def prune(self, retain_days: int) -> int:
        removed = await run_in_threadpool(self.store.prune, retain_days)
        async with self._cache_lock:
            self._cache.clear()
        return removed

    async def clear_cache(self) -> None:
        async with self._cache_lock:
            self._cache.clear()
