"""Shared request helpers: auth guard, CSRF enforcement, context building.

Kept out of the route modules so the security decisions live in one file that is easy to audit,
and so a new route cannot accidentally be written without a guard by simply forgetting to
import one — every router declares the guard as a dependency.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import Depends, HTTPException, Request, status

from ..config import Settings
from ..logging_setup import get_logger
from .security import csrf_matches, new_csrf_token
from .services import AnalysisService, MarketOverrides

__all__ = [
    "client_key",
    "get_broker",
    "get_service",
    "get_settings",
    "get_templates",
    "is_htmx",
    "page_context",
    "require_csrf",
    "require_session",
    "session_overrides",
]

log = get_logger(__name__)

SESSION_AUTH_KEY = "authenticated"
SESSION_CSRF_KEY = "csrf"
SESSION_OVERRIDES_KEY = "market_overrides"


def get_settings(request: Request) -> Settings:
    return request.app.state.settings  # type: ignore[no-any-return]


def get_service(request: Request) -> AnalysisService:
    return request.app.state.service  # type: ignore[no-any-return]


def get_broker(request: Request) -> Any:
    return request.app.state.broker


def get_templates(request: Request) -> Any:
    return request.app.state.templates


def client_key(request: Request) -> str:
    """Best-effort client identity for rate limiting.

    Behind nginx the socket peer is always the proxy, so ``X-Forwarded-For`` is consulted
    first. That header is client-controllable when the app is exposed directly, which is why
    the deployment puts nginx in front and has it overwrite the header. Treat this as a
    throttling key, never as an authentication signal.
    """
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def is_htmx(request: Request) -> bool:
    """True when HTMX issued the request, so we can return a fragment instead of a page."""
    return request.headers.get("hx-request") == "true"


def _authenticated(request: Request) -> bool:
    if request.app.state.open_mode:
        return True
    return bool(request.session.get(SESSION_AUTH_KEY))


async def require_session(request: Request) -> None:
    """Guard every page and API route.

    HTML requests get a redirect to the login page (with ``next`` preserved); API requests get
    a 401 so a stale browser tab's background fetch fails loudly instead of silently rendering
    the login page into a chart.
    """
    if _authenticated(request):
        return

    if request.url.path.startswith("/api/") or is_htmx(request):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="authentication required",
            headers={"HX-Redirect": "/login"},
        )

    target = request.url.path
    if request.url.query:
        target = f"{target}?{request.url.query}"
    raise HTTPException(
        status_code=status.HTTP_303_SEE_OTHER,
        detail="authentication required",
        headers={"Location": f"/login?next={target}"},
    )


async def require_csrf(request: Request) -> None:
    """Enforce a session-bound CSRF token on every state-changing request.

    The token is read from the ``X-CSRF-Token`` header (HTMX sends it via ``hx-headers``) or a
    ``csrf_token`` form field, so both fetch-style and plain-form posts are covered.
    """
    submitted = request.headers.get("x-csrf-token")
    if not submitted:
        try:
            form = await request.form()
            raw = form.get("csrf_token")
            submitted = str(raw) if raw is not None else None
        except Exception:
            submitted = None

    if not csrf_matches(request.session.get(SESSION_CSRF_KEY), submitted):
        log.warning("CSRF rejection on %s from %s", request.url.path, client_key(request))
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="invalid CSRF token")


def ensure_csrf(request: Request) -> str:
    """Return the session's CSRF token, minting one on first use."""
    token = request.session.get(SESSION_CSRF_KEY)
    if not token:
        token = new_csrf_token()
        request.session[SESSION_CSRF_KEY] = token
    return str(token)


def session_overrides(request: Request) -> MarketOverrides:
    """Per-session market assumption overrides, if the user set any."""
    return MarketOverrides.from_session(request.session.get(SESSION_OVERRIDES_KEY))


def page_context(
    request: Request,
    *,
    active: str = "",
    **extra: Any,
) -> Dict[str, Any]:
    """Context every template needs: nav state, CSRF token, override banner, watchlist."""
    settings: Settings = request.app.state.settings
    overrides = session_overrides(request)
    watchlist: List[str] = list(settings.watchlist)

    context: Dict[str, Any] = {
        "active": active,
        "csrf_token": ensure_csrf(request),
        "watchlist": watchlist,
        "default_symbol": settings.web.default_symbol or (watchlist[0] if watchlist else "SPX"),
        "overrides": overrides,
        "overrides_active": not overrides.is_empty(),
        "overrides_summary": overrides.describe(),
        "open_mode": request.app.state.open_mode,
        "dealer_convention": settings.market.dealer_convention,
    }
    context.update(extra)
    return context


#: Reusable dependency bundle for authenticated routes.
AuthedService = Depends(get_service)
AuthedSettings = Depends(get_settings)


def optional_symbol(symbol: Optional[str], settings: Settings) -> str:
    """Resolve a symbol argument, falling back to the configured default."""
    if symbol:
        return symbol.strip().upper()
    if settings.web.default_symbol:
        return settings.web.default_symbol.upper()
    return settings.watchlist[0].upper() if settings.watchlist else "SPX"
