"""High-level orchestration: one call from ticker to complete dealer-flow read.

This is the API most users should touch. It wires the pipeline together in the right order,
persists what should be persisted, and returns one object containing every analytic.

    fetch -> store -> exposures -> levels -> term structure -> charm -> vanna -> regime

Library usage
-------------
>>> from dealerflow import analyze          # doctest: +SKIP
>>> result = analyze("SPX")                # doctest: +SKIP
>>> result.regime.regime                   # doctest: +SKIP
'supportive_flow_regime'
>>> result.levels.zero_gamma               # doctest: +SKIP
7712.4

Everything on :class:`AnalysisResult` is a plain object or DataFrame, so a notebook can go
straight to ``result.report.by_strike`` or ``result.charm.frame`` without ceremony.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from .config import Settings, load_settings
from .expirations import cycle_context
from .exposure import ExposureReport, compute_exposures
from .flows import CharmProjection, VannaScenarios, project_charm_decay, vanna_scenarios
from .levels import KeyLevels, compute_levels
from .logging_setup import get_logger
from .models import ChainSnapshot
from .providers import fetch_with_fallback, get_provider
from .regime import RegimeRead, classify_regime
from .store import SnapshotStore
from .termstructure import TermStructure, compute_term_structure

__all__ = ["AnalysisResult", "analyze", "analyze_snapshot", "fetch_snapshot"]

log = get_logger(__name__)


@dataclass(frozen=True)
class AnalysisResult:
    """Everything computed for one underlying at one point in time."""

    snapshot: ChainSnapshot
    report: ExposureReport
    levels: KeyLevels
    term: TermStructure
    charm: Optional[CharmProjection]
    vanna: Optional[VannaScenarios]
    regime: RegimeRead
    snapshot_id: Optional[int] = None

    @property
    def underlying(self) -> str:
        return self.snapshot.underlying

    @property
    def spot(self) -> float:
        return self.snapshot.spot

    @property
    def as_of(self) -> dt.datetime:
        return self.snapshot.as_of

    def summary(self) -> Dict[str, Any]:
        """Complete JSON-safe summary — the payload used by reports and alerts."""
        out: Dict[str, Any] = {
            "snapshot": self.snapshot.describe(),
            "snapshot_id": self.snapshot_id,
            "exposures": self.report.summary(),
            "levels": self.levels.summary(),
            "term_structure": self.term.summary(),
            "regime": self.regime.summary(),
            "cycle": self.regime.cycle.summary(),
        }
        if self.charm is not None:
            out["charm_projection"] = self.charm.summary()
        if self.vanna is not None:
            out["vanna_scenarios"] = self.vanna.summary()
        return out

    def metrics(self) -> Dict[str, Any]:
        """Flat scalar metrics for the store's ``metrics`` table and time-series charts."""
        m: Dict[str, Any] = {
            "spot": self.spot,
            "net_gex": self.report.totals["gex"],
            "net_vex": self.report.totals["vex"],
            "net_chex": self.report.totals["chex"],
            "net_dex": self.report.totals["dex"],
            "gross_gex": self.report.gross["gex"],
            "gamma_balance": self.report.gamma_balance,
            "vanna_balance": self.report.vanna_balance,
            "zero_gamma": self.levels.zero_gamma,
            "call_wall": self.levels.call_wall,
            "put_wall": self.levels.put_wall,
            "vanna_flip": self.levels.vanna_flip,
            "max_pain": self.levels.max_pain,
            "regime": self.regime.regime,
            "flow_bias": self.regime.bias,
            "conviction": self.regime.conviction,
            "cycle_phase": self.regime.cycle.phase,
            "days_to_vix_expiry": self.regime.cycle.days_to_vix,
            "days_to_opex": self.regime.cycle.days_to_opex,
            "contracts_used": len(self.report.contracts),
        }
        if self.term.front is not None:
            m["front_atm_iv"] = self.term.front.atm_iv
        if self.term.slope is not None:
            m["term_slope"] = self.term.slope
        if self.term.vix_spot is not None:
            m["vix_spot"] = self.term.vix_spot
        if self.charm is not None:
            m["charm_flow_horizon"] = self.charm.total_flow
        if self.vanna is not None:
            flow = self.vanna.flow_at(-1.0)
            if flow is not None:
                m["vanna_flow_1pt_drop"] = flow
        return m

    def headline(self) -> str:
        """One-line summary suitable for a console table or an alert subject."""
        gex = self.report.totals["gex"] / 1e6
        vex = self.report.totals["vex"] / 1e6
        zg = f"{self.levels.zero_gamma:,.0f}" if self.levels.zero_gamma else "n/a"
        return (
            f"{self.underlying} {self.spot:,.2f} | {self.regime.regime} | "
            f"GEX {gex:+,.0f}M/1% | VEX {vex:+,.0f}M/volpt | zero-gamma {zg} | "
            f"{self.regime.cycle.phase}"
        )


def fetch_snapshot(
    underlying: str,
    settings: Optional[Settings] = None,
    *,
    provider: Optional[str] = None,
) -> ChainSnapshot:
    """Fetch a chain using the configured provider chain (or a single named provider)."""
    settings = settings or load_settings()
    providers: List[str] = [provider] if provider else list(settings.providers)
    return fetch_with_fallback(underlying, providers, provider_kwargs=settings.provider_kwargs())


def analyze_snapshot(
    snapshot: ChainSnapshot,
    settings: Optional[Settings] = None,
    *,
    charm_horizon_days: int = 10,
    include_charm: bool = True,
    include_vanna: bool = True,
    vix_spot: Optional[float] = None,
    snapshot_id: Optional[int] = None,
) -> AnalysisResult:
    """Run the full analytic pipeline over an existing snapshot.

    Pure with respect to I/O — no fetching, no storing. This is the function to call when
    replaying a stored snapshot, and the one every test exercises.
    """
    settings = settings or load_settings()
    config = settings.exposure_config()
    convention = settings.dealer_convention_obj()

    report = compute_exposures(snapshot, config=config, convention=convention)
    levels = compute_levels(report)
    term = compute_term_structure(snapshot, vix_spot=vix_spot)

    charm = (
        project_charm_decay(snapshot, report, horizon_days=charm_horizon_days)
        if include_charm
        else None
    )
    vanna = vanna_scenarios(snapshot, report) if include_vanna else None

    regime = classify_regime(report, levels, term, charm, reference=snapshot.trade_date())

    return AnalysisResult(
        snapshot=snapshot,
        report=report,
        levels=levels,
        term=term,
        charm=charm,
        vanna=vanna,
        regime=regime,
        snapshot_id=snapshot_id,
    )


def analyze(
    underlying: str,
    settings: Optional[Settings] = None,
    *,
    provider: Optional[str] = None,
    store: Optional[SnapshotStore] = None,
    persist: bool = True,
    charm_horizon_days: int = 10,
    fetch_vix: bool = True,
) -> AnalysisResult:
    """Fetch, persist, and fully analyse one underlying.

    Parameters
    ----------
    underlying:
        Plain ticker (``SPX``, ``SPY``, ``QQQ``).
    provider:
        Force a single provider instead of the configured fallback chain.
    store:
        Existing store to write to. One is opened from settings when omitted.
    persist:
        Set ``False`` for a read-only run that touches no database (useful in tests and
        one-off exploration).
    charm_horizon_days:
        Calendar days for the charm decay projection.
    fetch_vix:
        Also fetch the VIX index level for reporting context. Failure is non-fatal.
    """
    settings = settings or load_settings()
    snapshot = fetch_snapshot(underlying, settings, provider=provider)

    snapshot_id: Optional[int] = None
    if persist:
        store = store or SnapshotStore(settings.store_path, parquet_dir=settings.parquet_dir)
        snapshot_id = store.save_snapshot(snapshot)

    vix_spot: Optional[float] = None
    if fetch_vix and snapshot.underlying != "VIX":
        try:
            vix_provider = get_provider("cboe")
            vix_spot = vix_provider.fetch_spot("VIX")
        except Exception as exc:  # context only — never fail an analysis over it
            log.debug("could not fetch VIX level: %s", exc)

    result = analyze_snapshot(
        snapshot,
        settings,
        charm_horizon_days=charm_horizon_days,
        vix_spot=vix_spot,
        snapshot_id=snapshot_id,
    )

    if persist and store is not None and snapshot_id is not None:
        store.save_metrics(snapshot_id, result.metrics())

    return result


def cycle_today(reference: Optional[dt.date] = None) -> Dict[str, Any]:
    """Expiration-cycle context for a date, with no market data required."""
    ref = reference or dt.date.today()
    ctx = cycle_context(ref)
    return {**ctx.summary(), "narrative": ctx.narrative()}
