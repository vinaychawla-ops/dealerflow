"""FastAPI application factory.

Wires together the service layer, the event broker, security middleware, templates, and the
route modules. Everything the routes need hangs off ``app.state`` so nothing reaches for a
module-level global — which is what makes the app constructible multiple times in tests.

Auth model
----------
A single operator, authenticated with a password whose scrypt hash lives in configuration.
When no hash is configured the app runs in **open mode**, which is refused unless it is bound
to a loopback address: convenient for local use, impossible to deploy to a VPS by accident.
"""

from __future__ import annotations

import asyncio
import contextlib
import secrets
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Dict, Optional

from ..config import Settings
from ..errors import DealerflowError
from ..logging_setup import get_logger
from .events import EventBroker
from .security import SECURITY_HEADERS, LoginThrottle, RateLimiter
from .services import AnalysisService

__all__ = ["STATIC_DIR", "TEMPLATES_DIR", "WEB_ROOT", "build_app", "create_app"]

log = get_logger(__name__)

WEB_ROOT = Path(__file__).parent
TEMPLATES_DIR = WEB_ROOT / "templates"
STATIC_DIR = WEB_ROOT / "static"


def _loopback(host: str) -> bool:
    return host in {"127.0.0.1", "localhost", "::1", ""}


def build_app(
    settings: Settings,
    *,
    host: str = "127.0.0.1",
    enable_poller: bool = True,
) -> Any:
    """Construct the FastAPI application.

    Parameters
    ----------
    host:
        The bind address this app will be served on. Used only to decide whether running
        without a password is acceptable — see :func:`_loopback`.
    enable_poller:
        Start the background snapshot poller that drives live updates. Disabled in tests so
        they do not spawn a task that outlives the test.
    """
    from fastapi import FastAPI, Request
    from fastapi.responses import HTMLResponse, JSONResponse
    from fastapi.staticfiles import StaticFiles
    from fastapi.templating import Jinja2Templates
    from starlette.middleware.sessions import SessionMiddleware

    from .routes import actions, api, pages, stream

    # ------------------------------------------------------------------ auth posture
    password_hash = settings.web.password_hash
    open_mode = not password_hash
    if open_mode and not _loopback(host):
        raise DealerflowError(
            f"refusing to serve on {host} without authentication.\n"
            "Set a password first:\n"
            "    dealerflow hash-password\n"
            "then put the result in DEALERFLOW_WEB__PASSWORD_HASH (or web.password_hash in "
            "config.yaml). Running open on a non-loopback address would expose the app to "
            "anyone who can reach the port."
        )
    if open_mode:
        log.warning(
            "no web password configured — running in OPEN MODE on %s. "
            "Anyone who can reach this port has full access. Run 'dealerflow hash-password' "
            "before exposing it.",
            host,
        )

    secret = settings.web.secret_key or secrets.token_urlsafe(48)
    if not settings.web.secret_key:
        log.warning(
            "no web.secret_key configured — generating an ephemeral one. Sessions will be "
            "invalidated on every restart. Set DEALERFLOW_WEB__SECRET_KEY to persist them."
        )

    # ------------------------------------------------------------------ lifespan
    service = AnalysisService(settings)
    broker = EventBroker()

    @contextlib.asynccontextmanager
    async def lifespan(app: Any) -> AsyncIterator[None]:
        task: Optional[asyncio.Task[None]] = None
        if enable_poller:
            task = asyncio.create_task(
                broker.watch_store(service, list(settings.watchlist), interval=15.0)
            )
            log.info("snapshot poller started for %s", ", ".join(settings.watchlist))
        try:
            yield
        finally:
            if task is not None:
                task.cancel()
                # Shutdown must not be blocked by however the poller happened to fail.
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task

    app = FastAPI(
        title="dealerflow",
        version=_version(),
        docs_url="/api/docs" if settings.web.enable_api_docs else None,
        redoc_url=None,
        openapi_url="/api/openapi.json" if settings.web.enable_api_docs else None,
        lifespan=lifespan,
    )

    # ------------------------------------------------------------------ state
    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
    templates.env.globals["app_version"] = _version()
    templates.env.filters["money"] = _money_filter
    templates.env.filters["bn"] = _bn_filter
    templates.env.filters["signed"] = _signed_filter

    app.state.settings = settings
    app.state.service = service
    app.state.broker = broker
    app.state.templates = templates
    app.state.open_mode = open_mode
    app.state.password_hash = password_hash
    app.state.login_throttle = LoginThrottle()
    # The refresh limiter protects the upstream provider, not the server: a 13 MB fetch per
    # click would make this VPS an abusive scraper against a free CDN.
    app.state.refresh_limiter = RateLimiter(
        max_events=settings.web.refresh_max_per_window,
        window_seconds=settings.web.refresh_window_seconds,
    )
    app.state.action_limiter = RateLimiter(max_events=30, window_seconds=60.0)

    # ------------------------------------------------------------------ middleware
    app.add_middleware(
        SessionMiddleware,
        secret_key=secret,
        session_cookie="dealerflow_session",
        max_age=settings.web.session_max_age_seconds,
        same_site="lax",
        https_only=settings.web.secure_cookies,
    )

    @app.middleware("http")
    async def security_headers(request: Request, call_next: Callable[..., Any]) -> Any:
        response = await call_next(request)
        for header, value in SECURITY_HEADERS.items():
            response.headers.setdefault(header, value)
        return response

    # ------------------------------------------------------------------ error handling
    @app.exception_handler(DealerflowError)
    async def dealerflow_error(request: Request, exc: DealerflowError) -> Any:
        """Domain errors become clean messages, never stack traces in the browser."""
        log.warning("%s on %s: %s", type(exc).__name__, request.url.path, exc)
        if request.url.path.startswith("/api/"):
            return JSONResponse({"error": str(exc), "type": type(exc).__name__}, status_code=400)
        return templates.TemplateResponse(
            request,
            "error.html",
            {"message": str(exc), "kind": type(exc).__name__},
            status_code=400,
        )

    @app.exception_handler(404)
    async def not_found(request: Request, exc: Any) -> Any:
        # Preserve a route's own message. Routes raise 404 with actionable guidance
        # ("no stored snapshot for SPX — run a refresh"); replacing that with a generic
        # "not found" would throw away the only useful part of the response.
        detail = getattr(exc, "detail", None)
        if request.url.path.startswith("/api/"):
            return JSONResponse(
                {"error": detail or "not found", "detail": detail or "not found"},
                status_code=404,
            )
        return templates.TemplateResponse(
            request,
            "error.html",
            {"message": detail or "That page does not exist.", "kind": "Not found"},
            status_code=404,
        )

    # ------------------------------------------------------------------ static + routes
    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    app.include_router(pages.router)
    app.include_router(api.router, prefix="/api")
    app.include_router(actions.router, prefix="/actions")
    app.include_router(stream.router)

    @app.get("/healthz", include_in_schema=False)
    async def healthz() -> Dict[str, Any]:
        """Unauthenticated liveness probe for nginx, Docker, and uptime monitors.

        Deliberately reveals nothing beyond liveness and version — no symbols, no store
        contents, no positioning.
        """
        return {"status": "ok", "version": _version()}

    @app.get("/favicon.ico", include_in_schema=False)
    async def favicon() -> Any:
        icon = STATIC_DIR / "favicon.svg"
        if icon.exists():
            from fastapi.responses import FileResponse

            return FileResponse(icon, media_type="image/svg+xml")
        return HTMLResponse(status_code=204)

    return app


def create_app() -> Any:
    """Zero-argument factory for ``uvicorn dealerflow.web.app:create_app --factory``.

    Reads configuration from the environment, which is how the Docker image starts the app.
    Binds conceptually to 0.0.0.0, so a missing password is a hard error rather than a warning.
    """
    import os

    from ..config import load_settings
    from ..logging_setup import configure_logging

    settings = load_settings()
    configure_logging(
        settings.log_level, log_format=settings.log_format, log_file=settings.log_file
    )
    host = os.environ.get("DEALERFLOW_WEB_HOST", "0.0.0.0")
    return build_app(settings, host=host)


def _version() -> str:
    from .. import __version__

    return __version__


# --------------------------------------------------------------------------- template filters
def _money_filter(value: Optional[float], digits: int = 0) -> str:
    if value is None:
        return "—"
    return f"${value:,.{digits}f}"


def _bn_filter(value: Optional[float], digits: int = 2) -> str:
    """Dollars → billions, signed. The unit belongs in the label, not repeated per cell."""
    if value is None:
        return "—"
    return f"{value / 1e9:+,.{digits}f}bn"


def _signed_filter(value: Optional[float], digits: int = 2) -> str:
    if value is None:
        return "—"
    return f"{value:+,.{digits}f}"
