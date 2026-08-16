"""HTML page routes.

Server-rendered with Jinja2; interactivity comes from HTMX (partial swaps) and a small amount
of Alpine for local UI state. The charts are the only place with real JavaScript.

Pages fetch their data through :class:`AnalysisService`, which reads the store — so navigating
never triggers a provider fetch. The one exception is the explicit Refresh action, which lives
in ``actions.py`` behind a rate limiter.
"""

from __future__ import annotations

import datetime as dt
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, Form, Query, Request
from fastapi.responses import HTMLResponse, RedirectResponse

from ...expirations import cycle_context, expiration_calendar
from ...logging_setup import get_logger
from ...strategy import DISCLAIMER, StrategyConfig
from ..deps import (
    SESSION_AUTH_KEY,
    client_key,
    ensure_csrf,
    get_service,
    get_settings,
    get_templates,
    is_htmx,
    page_context,
    require_csrf,
    require_session,
    session_overrides,
)
from ..security import verify_password

log = get_logger(__name__)
router = APIRouter(tags=["pages"])

# Routes that must stay reachable without a session.
public = APIRouter(tags=["auth"])


# --------------------------------------------------------------------------- auth
@public.get("/login", response_class=HTMLResponse)
async def login_form(request: Request, next: str = Query("/")) -> Any:
    templates = get_templates(request)
    if request.app.state.open_mode:
        return RedirectResponse("/", status_code=303)
    return templates.TemplateResponse(
        request,
        "login.html",
        {"csrf_token": ensure_csrf(request), "next": next, "error": None},
    )


@public.post("/login", response_class=HTMLResponse, dependencies=[Depends(require_csrf)])
async def login_submit(
    request: Request,
    password: str = Form(...),
    next: str = Form("/"),
) -> Any:
    """Verify the password with per-IP exponential backoff on failure."""
    templates = get_templates(request)
    throttle = request.app.state.login_throttle
    key = client_key(request)

    blocked = throttle.blocked_for(key)
    if blocked > 0:
        return templates.TemplateResponse(
            request,
            "login.html",
            {
                "csrf_token": ensure_csrf(request),
                "next": next,
                "error": f"Too many attempts. Try again in {blocked:.0f} seconds.",
            },
            status_code=429,
        )

    if not verify_password(password, request.app.state.password_hash or ""):
        delay = throttle.record_failure(key)
        log.warning("failed login from %s", key)
        message = "Incorrect password."
        if delay:
            message += f" Locked out for {delay:.0f} seconds."
        return templates.TemplateResponse(
            request,
            "login.html",
            {"csrf_token": ensure_csrf(request), "next": next, "error": message},
            status_code=401,
        )

    throttle.record_success(key)
    request.session[SESSION_AUTH_KEY] = True
    # Rotate the CSRF token on privilege change to prevent session fixation.
    request.session.pop("csrf", None)
    ensure_csrf(request)
    # Only ever redirect to a local path.
    destination = next if next.startswith("/") and not next.startswith("//") else "/"
    return RedirectResponse(destination, status_code=303)


@public.post("/logout", dependencies=[Depends(require_csrf)])
async def logout(request: Request) -> Any:
    request.session.clear()
    return RedirectResponse("/login", status_code=303)


# --------------------------------------------------------------------------- pages
@router.get("/", response_class=HTMLResponse, dependencies=[Depends(require_session)])
async def overview(request: Request) -> Any:
    """Watchlist overview: one card per symbol with the headline read."""
    templates = get_templates(request)
    settings = get_settings(request)
    service = get_service(request)
    overrides = session_overrides(request)

    cards: List[Dict[str, Any]] = []
    for symbol in settings.watchlist:
        cached = await service.get_analysis(symbol, overrides)
        if cached is None:
            cards.append({"underlying": symbol.upper(), "empty": True})
            continue
        result = cached.result
        cards.append(
            {
                "underlying": result.underlying,
                "empty": False,
                "spot": result.spot,
                "as_of": result.as_of,
                "source": result.snapshot.source,
                "regime": result.regime.regime,
                "bias": result.regime.bias,
                "conviction": result.regime.conviction,
                "totals": result.report.totals,
                "levels": result.levels,
                "cycle": result.regime.cycle,
                "contracts": len(result.report.contracts),
            }
        )

    stats = await service.store_stats()
    reference = dt.date.today()
    return templates.TemplateResponse(
        request,
        "overview.html",
        page_context(
            request,
            active="overview",
            cards=cards,
            stats=stats,
            cycle=cycle_context(reference),
        ),
    )


@router.get(
    "/symbol/{symbol}", response_class=HTMLResponse, dependencies=[Depends(require_session)]
)
async def symbol_detail(
    request: Request,
    symbol: str,
    metric: str = Query("gex"),
    charm_days: int = Query(10, ge=1, le=60),
) -> Any:
    """Deep dive on one underlying: exposures, levels, term structure, projections."""
    templates = get_templates(request)
    service = get_service(request)
    symbol = symbol.upper()

    cached = await service.get_analysis(
        symbol, session_overrides(request), charm_horizon_days=charm_days
    )
    if cached is None:
        return templates.TemplateResponse(
            request,
            "no_data.html",
            page_context(request, active="symbol", symbol=symbol),
        )

    result = cached.result
    return templates.TemplateResponse(
        request,
        "symbol.html",
        page_context(
            request,
            active="symbol",
            symbol=symbol,
            result=result,
            snapshot_id=cached.snapshot_id,
            metric=metric if metric in {"gex", "vex", "chex", "dex"} else "gex",
            charm_days=charm_days,
            excluded=result.report.excluded,
        ),
    )


@router.get(
    "/strategy/{symbol}", response_class=HTMLResponse, dependencies=[Depends(require_session)]
)
async def strategy_page(
    request: Request,
    symbol: str,
    dte: int = Query(30, ge=1, le=365),
    width: float = Query(2.0, ge=0.1, le=25.0),
    min_oi: float = Query(100.0, ge=0.0),
    min_dte: int = Query(7, ge=0, le=365),
) -> Any:
    """Candidate structures with full risk arithmetic and invalidation triggers."""
    templates = get_templates(request)
    service = get_service(request)
    symbol = symbol.upper()

    config = StrategyConfig(
        target_dte=dte,
        min_dte=min(min_dte, dte),
        wing_width_pct=width / 100.0,
        min_open_interest=min_oi,
    )
    cached, candidates = await service.get_strategies(
        symbol, session_overrides(request), config=config, max_candidates=6
    )
    if cached is None:
        return templates.TemplateResponse(
            request,
            "no_data.html",
            page_context(request, active="strategy", symbol=symbol),
        )

    context = page_context(
        request,
        active="strategy",
        symbol=symbol,
        result=cached.result,
        candidates=candidates,
        disclaimer=DISCLAIMER,
        dte=dte,
        width=width,
        min_oi=min_oi,
        min_dte=min_dte,
    )
    template = "partials/strategy_list.html" if is_htmx(request) else "strategy.html"
    return templates.TemplateResponse(request, template, context)


@router.get(
    "/history/{symbol}", response_class=HTMLResponse, dependencies=[Depends(require_session)]
)
async def history_page(
    request: Request, symbol: str, limit: int = Query(200, ge=2, le=2000)
) -> Any:
    """How the exposures and structural levels have migrated over time."""
    templates = get_templates(request)
    service = get_service(request)
    symbol = symbol.upper()
    records = await service.history(symbol, limit=limit)
    return templates.TemplateResponse(
        request,
        "history.html",
        page_context(request, active="history", symbol=symbol, records=records, limit=limit),
    )


@router.get("/calendar", response_class=HTMLResponse, dependencies=[Depends(require_session)])
async def calendar_page(
    request: Request, months: int = Query(4, ge=1, le=24), start: Optional[str] = Query(None)
) -> Any:
    """Expiration cycle. The one page that works with an empty store."""
    templates = get_templates(request)
    try:
        reference = dt.date.fromisoformat(start) if start else dt.date.today()
    except ValueError:
        reference = dt.date.today()
    ctx = cycle_context(reference)
    events = expiration_calendar(reference, reference + dt.timedelta(days=31 * months))
    return templates.TemplateResponse(
        request,
        "calendar.html",
        page_context(
            request,
            active="calendar",
            cycle=ctx,
            events=events,
            reference=reference,
            months=months,
        ),
    )


@router.get("/settings", response_class=HTMLResponse, dependencies=[Depends(require_session)])
async def settings_page(request: Request) -> Any:
    """Effective configuration (secrets masked) plus the market assumption overrides."""
    templates = get_templates(request)
    settings = get_settings(request)
    service = get_service(request)
    stats = await service.store_stats()

    masked: Dict[str, Any] = {
        "watchlist": list(settings.watchlist),
        "providers": list(settings.providers),
        "store_path": str(settings.store_path),
        "parquet_dir": str(settings.parquet_dir) if settings.parquet_dir else None,
        "market": settings.market.model_dump(),
        "watch": settings.watch.model_dump(),
        "tradier_token": "***set***" if settings.tradier_token else None,
        "polygon_key": "***set***" if settings.polygon_key else None,
        "web": {
            "password_hash": "***set***" if settings.web.password_hash else None,
            "secret_key": "***set***" if settings.web.secret_key else None,
            "secure_cookies": settings.web.secure_cookies,
            "refresh_max_per_window": settings.web.refresh_max_per_window,
            "refresh_window_seconds": settings.web.refresh_window_seconds,
        },
    }
    return templates.TemplateResponse(
        request,
        "settings.html",
        page_context(request, active="settings", config=masked, stats=stats),
    )


# --------------------------------------------------------------------------- partials
@router.get(
    "/partials/overview-cards",
    response_class=HTMLResponse,
    dependencies=[Depends(require_session)],
)
async def overview_cards(request: Request) -> Any:
    """HTMX target: re-render just the cards when a new snapshot lands."""
    response = await overview(request)
    templates = get_templates(request)
    context = getattr(response, "context", {})
    return templates.TemplateResponse(request, "partials/overview_cards.html", context)


@router.get(
    "/partials/symbol-summary/{symbol}",
    response_class=HTMLResponse,
    dependencies=[Depends(require_session)],
)
async def symbol_summary(request: Request, symbol: str) -> Any:
    """HTMX target: the numeric summary block on the symbol page."""
    templates = get_templates(request)
    service = get_service(request)
    cached = await service.get_analysis(symbol.upper(), session_overrides(request))
    if cached is None:
        return HTMLResponse("<p class='muted'>No stored snapshot yet.</p>")
    return templates.TemplateResponse(
        request,
        "partials/symbol_summary.html",
        page_context(
            request,
            symbol=symbol.upper(),
            result=cached.result,
            snapshot_id=cached.snapshot_id,
            excluded=cached.result.report.excluded,
        ),
    )


router.include_router(public)
