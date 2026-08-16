"""JSON API routes.

Everything the browser charts read, plus a machine-readable surface for scripting. All routes
require a session — there is no anonymous data access.

Payloads are small by design (a full analysis summary is ~6 KB, an exposure profile ~20 KB), so
there is no pagination or field selection. If that changes, add it here rather than trimming
what the analytics produce.
"""

from __future__ import annotations

import datetime as dt
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from ...expirations import cycle_context, expiration_calendar
from ...logging_setup import get_logger
from ...strategy import DISCLAIMER, StrategyConfig
from ..deps import get_service, get_settings, require_session, session_overrides
from ..series import (
    METRIC_META,
    charm_series,
    exposure_series,
    history_series,
    payoff_series,
    term_structure_series,
    vanna_series,
)

router = APIRouter(dependencies=[Depends(require_session)], tags=["api"])
log = get_logger(__name__)


def _not_found(symbol: str) -> HTTPException:
    return HTTPException(
        status_code=404,
        detail=(
            f"No stored snapshot for {symbol}. Run a refresh, or start the watch loop to "
            "collect data."
        ),
    )


@router.get("/symbols")
async def symbols(request: Request) -> Dict[str, Any]:
    """Watchlist plus what the store actually holds, so the UI can show coverage gaps."""
    settings = get_settings(request)
    service = get_service(request)
    stats = await service.store_stats()
    return {
        "watchlist": list(settings.watchlist),
        "stored": stats.get("by_symbol", []),
        "snapshots": stats.get("snapshots", 0),
        "latest": stats.get("latest"),
    }


@router.get("/analysis/{symbol}")
async def analysis(request: Request, symbol: str) -> Dict[str, Any]:
    """Full analysis summary for a symbol — the same payload the CLI's ``--json`` emits."""
    service = get_service(request)
    cached = await service.get_analysis(symbol, session_overrides(request))
    if cached is None:
        raise _not_found(symbol.upper())
    payload = cached.result.summary()
    payload["snapshot_id"] = cached.snapshot_id
    payload["overrides"] = cached.overrides.describe()
    return payload


@router.get("/series/exposure/{symbol}")
async def series_exposure(
    request: Request,
    symbol: str,
    metric: str = Query("gex", description="gex | vex | chex | dex"),
    window: float = Query(
        0.08, ge=0.005, le=0.5, description="Strike window as a fraction of spot"
    ),
    expiry: Optional[str] = Query(None, description="ISO date; omit to aggregate all expiries"),
) -> Dict[str, Any]:
    """Exposure by strike, ready for a two-colour bar chart."""
    if metric.lower() not in METRIC_META:
        raise HTTPException(status_code=400, detail=f"unknown metric {metric!r}")
    service = get_service(request)
    cached = await service.get_analysis(symbol, session_overrides(request))
    if cached is None:
        raise _not_found(symbol.upper())
    return exposure_series(cached.result, metric, strike_window=window, expiry=expiry)


@router.get("/series/term/{symbol}")
async def series_term(request: Request, symbol: str) -> Dict[str, Any]:
    service = get_service(request)
    cached = await service.get_analysis(symbol, session_overrides(request))
    if cached is None:
        raise _not_found(symbol.upper())
    return term_structure_series(cached.result)


@router.get("/series/charm/{symbol}")
async def series_charm(
    request: Request,
    symbol: str,
    days: int = Query(10, ge=1, le=60),
) -> Dict[str, Any]:
    service = get_service(request)
    cached = await service.get_analysis(symbol, session_overrides(request), charm_horizon_days=days)
    if cached is None:
        raise _not_found(symbol.upper())
    return charm_series(cached.result)


@router.get("/series/vanna/{symbol}")
async def series_vanna(request: Request, symbol: str) -> Dict[str, Any]:
    service = get_service(request)
    cached = await service.get_analysis(symbol, session_overrides(request))
    if cached is None:
        raise _not_found(symbol.upper())
    return vanna_series(cached.result)


@router.get("/series/history/{symbol}")
async def series_history(
    request: Request,
    symbol: str,
    limit: int = Query(200, ge=2, le=2000),
) -> Dict[str, Any]:
    service = get_service(request)
    records = await service.history(symbol, limit=limit)
    return history_series(records)


@router.get("/expiries/{symbol}")
async def expiries(request: Request, symbol: str) -> Dict[str, Any]:
    """Expiries present in the analysed chain, for the filter dropdown."""
    service = get_service(request)
    cached = await service.get_analysis(symbol, session_overrides(request))
    if cached is None:
        raise _not_found(symbol.upper())
    frame = cached.result.report.contracts
    today = cached.result.snapshot.trade_date()
    seen = sorted(set(frame["expiry"]))
    return {
        "expiries": [
            {"date": e.isoformat(), "dte": (e - today).days, "label": e.strftime("%b %d")}
            for e in seen
        ]
    }


@router.get("/strategies/{symbol}")
async def strategies(
    request: Request,
    symbol: str,
    dte: int = Query(30, ge=1, le=365),
    width: float = Query(2.0, ge=0.1, le=25.0, description="Wing width, percent of spot"),
    min_oi: float = Query(100.0, ge=0.0),
    min_dte: int = Query(7, ge=0, le=365, description="Never build closer than this"),
    top: int = Query(4, ge=1, le=10),
) -> Dict[str, Any]:
    """Candidate structures.

    The response always carries the disclaimer and each candidate's full ``risks`` and
    ``invalidation`` lists. A client that renders only the headline numbers is misusing this
    endpoint — see the note in the strategy module.
    """
    service = get_service(request)
    config = StrategyConfig(
        target_dte=dte,
        min_dte=min(min_dte, dte),
        wing_width_pct=width / 100.0,
        min_open_interest=min_oi,
    )
    cached, candidates = await service.get_strategies(
        symbol, session_overrides(request), config=config, max_candidates=top
    )
    if cached is None:
        raise _not_found(symbol.upper())
    return {
        "underlying": cached.result.underlying,
        "spot": cached.result.spot,
        "as_of": cached.result.as_of.isoformat(),
        "regime": cached.result.regime.summary(),
        "config": config.describe(),
        "disclaimer": DISCLAIMER,
        "candidates": [c.summary() for c in candidates],
    }


@router.get("/series/payoff/{symbol}/{archetype}")
async def series_payoff(
    request: Request,
    symbol: str,
    archetype: str,
    dte: int = Query(30, ge=1, le=365),
    width: float = Query(2.0, ge=0.1, le=25.0),
    min_oi: float = Query(100.0, ge=0.0),
    min_dte: int = Query(7, ge=0, le=365),
    window: float = Query(0.10, ge=0.01, le=0.5),
) -> Dict[str, Any]:
    """Payoff curve for one candidate, identified by its archetype."""
    service = get_service(request)
    config = StrategyConfig(
        target_dte=dte,
        min_dte=min(min_dte, dte),
        wing_width_pct=width / 100.0,
        min_open_interest=min_oi,
    )
    cached, candidates = await service.get_strategies(
        symbol, session_overrides(request), config=config, max_candidates=10
    )
    if cached is None:
        raise _not_found(symbol.upper())
    match = next((c for c in candidates if c.archetype == archetype), None)
    if match is None:
        raise HTTPException(
            status_code=404,
            detail=f"no {archetype} candidate for {symbol.upper()} under the current conditions",
        )
    return payoff_series(match, cached.result, window=window)


@router.get("/calendar")
async def calendar(
    start: Optional[str] = Query(None, description="ISO date; defaults to today"),
    months: int = Query(4, ge=1, le=24),
) -> Dict[str, Any]:
    """Expiration calendar and cycle position. Needs no market data at all."""
    try:
        reference = dt.date.fromisoformat(start) if start else dt.date.today()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="start must be YYYY-MM-DD") from exc

    ctx = cycle_context(reference)
    end = reference + dt.timedelta(days=31 * months)
    events: List[Dict[str, Any]] = [
        e.summary(reference) for e in expiration_calendar(reference, end)
    ]
    return {"cycle": {**ctx.summary(), "narrative": ctx.narrative()}, "events": events}


@router.get("/store")
async def store_info(request: Request) -> Dict[str, Any]:
    service = get_service(request)
    return await service.store_stats()
