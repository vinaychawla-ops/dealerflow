"""Alerting: declarative rules plus pluggable delivery.

>>> from dealerflow.alerts import load_rules, evaluate_rules, RuleContext   # doctest: +SKIP
"""

from __future__ import annotations

from .notifiers import (
    ConsoleNotifier,
    DiscordNotifier,
    EmailNotifier,
    FileNotifier,
    Notifier,
    SlackNotifier,
    build_notifiers,
    dispatch,
)
from .rules import (
    RULE_KINDS,
    AlertEvent,
    AlertRule,
    RuleContext,
    evaluate_rules,
    load_rules,
)

__all__ = [
    "RULE_KINDS",
    "AlertEvent",
    "AlertRule",
    "ConsoleNotifier",
    "DiscordNotifier",
    "EmailNotifier",
    "FileNotifier",
    "Notifier",
    "RuleContext",
    "SlackNotifier",
    "build_notifiers",
    "dispatch",
    "evaluate_rules",
    "load_rules",
]
