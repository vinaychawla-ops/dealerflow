"""State-changing routes.

Every route here requires a session **and** a valid CSRF token, and the ones that touch the
upstream provider are rate limited. These are the only endpoints in the app that write.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse

from ...logging_setup import get_logger
from ..deps import (
    SESSION_OVERRIDES_KEY,
    client_key,
    get_service,
    get_settings,
    require_csrf,
    require_session,
)
from ..events import ServerEvent
from ..services import MarketOverrides

log = get_logger(__name__)
router = APIRouter(dependencies=[Depends(require_session), Depends(require_csrf)], tags=["actions"])


def _toast(message: str, kind: str = "ok", status_code: int = 200) -> HTMLResponse:
    """A small HTML fragment HTMX swaps into the toast area."""
    safe = message.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return HTMLResponse(f'<div class="toast toast-{kind}">{safe}</div>', status_code=status_code)


@router.post("/refresh/{symbol}")
async def refresh(request: Request, symbol: str) -> Any:
    """Fetch a fresh chain from the provider and store it.

    Rate limited **per symbol**, because the cost being controlled is upstream: an SPX fetch is
    ~13 MB from a free CDN. Without this, a held-down refresh button would turn the server into
    an abusive scraper — and the operator would never see it, because the page would just look
    responsive.
    """
    symbol = symbol.upper()
    limiter = request.app.state.refresh_limiter
    allowed, retry_after = limiter.check(f"refresh:{symbol}")
    if not allowed:
        log.info("refresh rate-limited for %s from %s", symbol, client_key(request))
        return _toast(
            f"Refresh for {symbol} is rate limited — try again in {retry_after:.0f}s. "
            "The limit protects the upstream feed, not the server.",
            kind="warn",
            status_code=429,
        )

    service = get_service(request)
    changed, message = await service.refresh(symbol)

    if changed:
        snapshot_id = await service.latest_snapshot_id(symbol)
        broker = request.app.state.broker
        if snapshot_id is not None:
            broker.note_snapshot(symbol, snapshot_id)
            broker.publish(
                ServerEvent("snapshot", {"underlying": symbol, "snapshot_id": snapshot_id})
            )
        return _toast(f"{symbol}: {message}")

    return _toast(f"{symbol}: {message}", kind="info")


@router.post("/overrides")
async def set_overrides(
    request: Request,
    risk_free_rate: Optional[str] = Form(None),
    dividend_yield: Optional[str] = Form(None),
    dealer_convention: Optional[str] = Form(None),
    max_dte: Optional[str] = Form(None),
    strike_window: Optional[str] = Form(None),
) -> Any:
    """Set per-session market assumptions.

    **Validated server-side, always.** These values change every number on every page — a bad
    rate would silently produce exposures wrong by orders of magnitude — so they are pushed
    through the same :class:`MarketConfig` validation the config file uses, and rejected
    loudly rather than clamped.
    """

    def num(raw: Optional[str]) -> Optional[float]:
        if raw is None or raw.strip() == "":
            return None
        return float(raw)

    def integer(raw: Optional[str]) -> Optional[int]:
        if raw is None or raw.strip() == "":
            return None
        return int(raw)

    settings = get_settings(request)
    try:
        overrides = MarketOverrides(
            risk_free_rate=num(risk_free_rate),
            dividend_yield=num(dividend_yield),
            dealer_convention=(dealer_convention or None),
            max_dte=integer(max_dte),
            strike_window=num(strike_window),
        )
        overrides.apply(settings)  # raises on anything out of bounds
    except (ValueError, TypeError) as exc:
        return _toast(f"Rejected: {exc}", kind="error", status_code=400)

    if overrides.is_empty():
        request.session.pop(SESSION_OVERRIDES_KEY, None)
        return _toast("Assumptions reset to the configured defaults.", kind="info")

    request.session[SESSION_OVERRIDES_KEY] = overrides.describe()
    log.info("session overrides set: %s", overrides.describe())
    return _toast(
        "Assumptions applied to this session: "
        + ", ".join(f"{k}={v}" for k, v in overrides.describe().items())
    )


@router.post("/overrides/reset")
async def reset_overrides(request: Request) -> Any:
    request.session.pop(SESSION_OVERRIDES_KEY, None)
    return _toast("Assumptions reset to the configured defaults.", kind="info")


@router.post("/convention/toggle")
async def toggle_convention(request: Request) -> Any:
    """One-click stress test: flip the dealer sign convention for this session.

    The most useful button in the app. If a conclusion survives inverting the convention it
    rests on something other than the assumption; if it flips, you have learned exactly how
    much of the read was assumed rather than measured.
    """
    settings = get_settings(request)
    current = request.session.get(SESSION_OVERRIDES_KEY) or {}
    active = current.get("dealer_convention") or settings.market.dealer_convention
    flipped = "inverted" if active == "standard" else "standard"

    if flipped == settings.market.dealer_convention:
        current.pop("dealer_convention", None)
    else:
        current["dealer_convention"] = flipped

    if current:
        request.session[SESSION_OVERRIDES_KEY] = current
    else:
        request.session.pop(SESSION_OVERRIDES_KEY, None)

    return _toast(f"Dealer convention for this session: {flipped}.")


@router.post("/prune")
async def prune(request: Request, days: str = Form("400")) -> Any:
    """Delete old snapshots. Bounded so a typo cannot wipe the store."""
    limiter = request.app.state.action_limiter
    allowed, _ = limiter.check(f"prune:{client_key(request)}")
    if not allowed:
        return _toast("Too many actions, slow down.", kind="warn", status_code=429)

    try:
        retain = int(days)
    except ValueError:
        return _toast("Retention must be a whole number of days.", kind="error", status_code=400)
    if retain < 1:
        return _toast(
            "Refusing to prune with retention below 1 day — that would delete everything.",
            kind="error",
            status_code=400,
        )

    service = get_service(request)
    removed = await service.prune(retain)
    return _toast(f"Removed {removed} snapshot(s) older than {retain} days.")


@router.post("/cache/clear")
async def clear_cache(request: Request) -> Any:
    service = get_service(request)
    await service.clear_cache()
    return _toast("Analysis cache cleared.", kind="info")


@router.post("/api/refresh/{symbol}")
async def refresh_json(request: Request, symbol: str) -> JSONResponse:
    """JSON variant of refresh, for scripting. Same rate limit applies."""
    symbol = symbol.upper()
    limiter = request.app.state.refresh_limiter
    allowed, retry_after = limiter.check(f"refresh:{symbol}")
    if not allowed:
        return JSONResponse(
            {"error": "rate limited", "retry_after_seconds": round(retry_after, 1)},
            status_code=429,
            headers={"Retry-After": str(int(retry_after) + 1)},
        )
    service = get_service(request)
    changed, message = await service.refresh(symbol)
    payload: Dict[str, Any] = {"underlying": symbol, "changed": changed, "message": message}
    return JSONResponse(payload)
