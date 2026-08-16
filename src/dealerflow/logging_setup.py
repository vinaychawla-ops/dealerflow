"""Logging configuration.

Two output modes:

* **Console** (default) — Rich-formatted, human-readable, for interactive CLI use.
* **JSON lines** — one structured record per line, for a ``watch`` loop whose output is
  shipped somewhere or grepped later. Enable with ``--log-format json`` or
  ``DEALERFLOW_LOG_FORMAT=json``.

Call :func:`configure_logging` exactly once, from the CLI entry point. Library modules only
ever call :func:`get_logger` — they never configure handlers, so importing dealerflow into
someone else's application does not hijack their logging.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, Optional

__all__ = ["configure_logging", "get_logger"]

_CONFIGURED = False


class JsonFormatter(logging.Formatter):
    """Format records as single-line JSON, including any ``extra`` fields."""

    RESERVED = {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "module",
        "msecs",
        "message",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "thread",
        "threadName",
        "taskName",
    }

    def format(self, record: logging.LogRecord) -> str:
        payload: Dict[str, Any] = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in self.RESERVED and not key.startswith("_"):
                try:
                    json.dumps(value)
                except (TypeError, ValueError):
                    value = repr(value)
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(
    level: str = "INFO",
    *,
    log_format: str = "console",
    log_file: Optional[Path] = None,
) -> None:
    """Configure root logging for the CLI. Idempotent.

    Parameters
    ----------
    level:
        ``DEBUG``/``INFO``/``WARNING``/``ERROR``.
    log_format:
        ``console`` (Rich, human) or ``json`` (one record per line).
    log_file:
        Optional path to also append records to. Always JSON-formatted regardless of
        ``log_format``, because a file is read by machines more often than by people.
    """
    global _CONFIGURED
    root = logging.getLogger()
    numeric = getattr(logging, level.upper(), logging.INFO)
    root.setLevel(numeric)

    if _CONFIGURED:
        for existing in root.handlers:
            existing.setLevel(numeric)
        return

    root.handlers.clear()

    handler: logging.Handler
    if log_format == "json":
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(JsonFormatter())
    else:
        try:
            from rich.console import Console
            from rich.logging import RichHandler

            # stderr, not stdout: `dealerflow analyze --json` must emit nothing but JSON on
            # stdout so it can be piped into jq or read by another process.
            handler = RichHandler(
                console=Console(stderr=True),
                rich_tracebacks=True,
                show_path=False,
                markup=False,
            )
            handler.setFormatter(logging.Formatter("%(message)s", datefmt="%H:%M:%S"))
        except ImportError:  # pragma: no cover
            handler = logging.StreamHandler(sys.stderr)
            handler.setFormatter(
                logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s")
            )
    handler.setLevel(numeric)
    root.addHandler(handler)

    if log_file is not None:
        log_file = Path(log_file).expanduser()
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(JsonFormatter())
        file_handler.setLevel(numeric)
        root.addHandler(file_handler)

    # Third-party noise: httpx logs every request at INFO, which drowns a watch loop.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("apscheduler").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)

    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Get a module logger. Never configures handlers."""
    return logging.getLogger(name)
