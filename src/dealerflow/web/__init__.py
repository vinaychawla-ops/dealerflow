"""Interactive web application for dealerflow.

Server-rendered HTML (Jinja2 + HTMX) with ECharts for the interactive charts. No JavaScript
build step: assets are vendored locally by ``dealerflow vendor-assets`` so the content security
policy can forbid remote script origins entirely.

Entry points:

* ``dealerflow serve`` — the CLI command
* ``dealerflow.web.app:create_app`` — a zero-argument factory for uvicorn/gunicorn

The web layer is strictly additive: it sits above :mod:`dealerflow.analysis` exactly the way
:mod:`dealerflow.strategy` does, and changes nothing about the CLI or the library API.
"""

from __future__ import annotations

from .app import build_app, create_app

__all__ = ["build_app", "create_app"]
