"""Alert delivery. Every notifier is optional and fails soft.

A notifier failure must never kill a watch loop — if Discord is down, you still want the
snapshot stored, the metrics computed, and the console line printed. Failures are logged and
swallowed by :func:`dispatch`, which returns per-notifier success so the caller can report
degraded delivery.

Available notifiers
-------------------
``console``  Rich-formatted terminal output (colour-coded by severity).
``file``     Appends JSON lines to ``alert_log_file`` — the audit trail.
``discord``  Incoming webhook.
``slack``    Incoming webhook.
``email``    SMTP with STARTTLS.
"""

from __future__ import annotations

import json
import smtplib
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Sequence

import httpx

from ..config import Settings
from ..logging_setup import get_logger
from .rules import AlertEvent

__all__ = [
    "ConsoleNotifier",
    "DiscordNotifier",
    "EmailNotifier",
    "FileNotifier",
    "Notifier",
    "SlackNotifier",
    "build_notifiers",
    "dispatch",
]

log = get_logger(__name__)

SEVERITY_COLORS = {"info": "cyan", "warning": "yellow", "critical": "bold red"}
SEVERITY_EMOJI = {"info": "ℹ️", "warning": "⚠️", "critical": "🚨"}


class Notifier(Protocol):
    """Delivery target for alerts."""

    name: str

    def send(self, events: Sequence[AlertEvent]) -> None:
        """Deliver a batch of alerts. May raise; callers use :func:`dispatch`."""
        ...


class ConsoleNotifier:
    """Print alerts to the terminal."""

    name = "console"

    def send(self, events: Sequence[AlertEvent]) -> None:
        if not events:
            return
        try:
            from rich.console import Console

            console = Console()
            for event in events:
                colour = SEVERITY_COLORS.get(event.severity, "white")
                console.print(
                    f"[{colour}]{SEVERITY_EMOJI.get(event.severity, '')} "
                    f"[{event.severity.upper()}] {event.rule}[/{colour}] — {event.message}"
                )
        except ImportError:  # pragma: no cover
            for event in events:
                print(f"[{event.severity.upper()}] {event.rule} — {event.message}")


class FileNotifier:
    """Append alerts as JSON lines. The durable audit trail."""

    name = "file"

    def __init__(self, path: Path) -> None:
        self.path = Path(path).expanduser()

    def send(self, events: Sequence[AlertEvent]) -> None:
        if not events:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            for event in events:
                handle.write(json.dumps(event.summary(), default=str) + "\n")


class DiscordNotifier:
    """Post alerts to a Discord incoming webhook."""

    name = "discord"

    def __init__(self, webhook_url: str, *, timeout: float = 15.0) -> None:
        self.webhook_url = webhook_url
        self.timeout = timeout

    def send(self, events: Sequence[AlertEvent]) -> None:
        if not events:
            return
        lines = [
            f"{SEVERITY_EMOJI.get(e.severity, '')} **{e.severity.upper()}** "
            f"`{e.rule}` — {e.message}"
            for e in events
        ]
        # Discord hard-caps a message at 2000 characters.
        content = "\n".join(lines)[:1990]
        response = httpx.post(self.webhook_url, json={"content": content}, timeout=self.timeout)
        response.raise_for_status()


class SlackNotifier:
    """Post alerts to a Slack incoming webhook."""

    name = "slack"

    def __init__(self, webhook_url: str, *, timeout: float = 15.0) -> None:
        self.webhook_url = webhook_url
        self.timeout = timeout

    def send(self, events: Sequence[AlertEvent]) -> None:
        if not events:
            return
        blocks: List[Dict[str, Any]] = []
        for event in events:
            blocks.append(
                {
                    "type": "section",
                    "text": {
                        "type": "mrkdwn",
                        "text": (
                            f"{SEVERITY_EMOJI.get(event.severity, '')} "
                            f"*{event.severity.upper()}* `{event.rule}`\n{event.message}"
                        ),
                    },
                }
            )
        payload = {"text": events[0].message, "blocks": blocks[:45]}
        response = httpx.post(self.webhook_url, json=payload, timeout=self.timeout)
        response.raise_for_status()


class EmailNotifier:
    """Send alerts via SMTP (STARTTLS)."""

    name = "email"

    def __init__(
        self,
        *,
        host: str,
        port: int,
        sender: str,
        recipients: Sequence[str],
        user: Optional[str] = None,
        password: Optional[str] = None,
        timeout: float = 30.0,
    ) -> None:
        self.host = host
        self.port = port
        self.sender = sender
        self.recipients = list(recipients)
        self.user = user
        self.password = password
        self.timeout = timeout

    def send(self, events: Sequence[AlertEvent]) -> None:
        if not events or not self.recipients:
            return
        worst = max(events, key=lambda e: ("info", "warning", "critical").index(e.severity))
        message = EmailMessage()
        message["Subject"] = (
            f"[dealerflow/{worst.severity}] {worst.underlying}: {worst.message[:90]}"
        )
        message["From"] = self.sender
        message["To"] = ", ".join(self.recipients)
        body = "\n\n".join(
            f"[{e.severity.upper()}] {e.rule}\n{e.message}\n"
            + json.dumps(e.payload, indent=2, default=str)
            for e in events
        )
        message.set_content(body)

        with smtplib.SMTP(self.host, self.port, timeout=self.timeout) as smtp:
            smtp.starttls()
            if self.user and self.password:
                smtp.login(self.user, self.password)
            smtp.send_message(message)


def build_notifiers(settings: Settings) -> List[Notifier]:
    """Instantiate the notifiers named in ``settings.notifiers``.

    Misconfigured notifiers (a webhook name with no URL) are skipped with a warning rather
    than raising — the rest of the pipeline is more valuable than strictness here.
    """
    out: List[Notifier] = []
    for name in settings.notifiers:
        key = name.strip().lower()
        if key == "console":
            out.append(ConsoleNotifier())
        elif key == "file":
            out.append(FileNotifier(settings.alert_log_file))
        elif key == "discord":
            if settings.discord_webhook_url:
                out.append(DiscordNotifier(settings.discord_webhook_url))
            else:
                log.warning(
                    "notifier 'discord' enabled but DEALERFLOW_DISCORD_WEBHOOK_URL is unset"
                )
        elif key == "slack":
            if settings.slack_webhook_url:
                out.append(SlackNotifier(settings.slack_webhook_url))
            else:
                log.warning("notifier 'slack' enabled but DEALERFLOW_SLACK_WEBHOOK_URL is unset")
        elif key == "email":
            if settings.smtp_host and settings.email_from and settings.email_to:
                out.append(
                    EmailNotifier(
                        host=settings.smtp_host,
                        port=settings.smtp_port,
                        sender=settings.email_from,
                        recipients=settings.email_to,
                        user=settings.smtp_user,
                        password=settings.smtp_password,
                    )
                )
            else:
                log.warning(
                    "notifier 'email' enabled but smtp_host/email_from/email_to are incomplete"
                )
        else:
            log.warning("unknown notifier %r — skipped", name)
    return out


def dispatch(notifiers: Sequence[Notifier], events: Sequence[AlertEvent]) -> Dict[str, bool]:
    """Send ``events`` through every notifier. Returns ``{notifier_name: succeeded}``."""
    results: Dict[str, bool] = {}
    if not events:
        return results
    for notifier in notifiers:
        try:
            notifier.send(events)
            results[notifier.name] = True
        except Exception as exc:  # delivery must never break the pipeline
            log.error("notifier %s failed: %s", notifier.name, exc)
            results[notifier.name] = False
    return results
