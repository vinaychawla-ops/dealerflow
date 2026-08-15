"""Declarative alert rules.

Rules live in ``alerts.yaml`` so adding a condition never requires touching Python. Each
rule names a ``kind`` (which evaluator to run), the parameters that evaluator needs, and
optional scoping/cooldown.

Example
-------
.. code-block:: yaml

    rules:
      - name: gamma_flip_breached
        kind: zero_gamma_cross
        severity: critical
        cooldown_minutes: 120
        message: "{underlying} crossed its zero-gamma level — dealer hedging now amplifies moves"

      - name: approaching_call_wall
        kind: near_level
        level: call_wall
        within_pct: 0.4
        symbols: [SPX, SPY]

      - name: vanna_sign_flip
        kind: metric_sign_change
        metric: net_vex

      - name: vix_expiry_imminent
        kind: cycle
        phase: vixpiration_week

Available kinds
---------------
``metric_threshold``     compare any metric from ``AnalysisResult.metrics()`` to a value
``metric_sign_change``   metric changed sign versus the previous stored snapshot
``metric_change_pct``    metric moved more than N% versus the previous snapshot
``zero_gamma_cross``     spot moved across the zero-gamma level since the last snapshot
``near_level``           spot is within N% of a named structural level
``regime_change``        the classified regime changed since the last snapshot
``cycle``                the expiration-cycle phase matches (or days-to-event is within N)
``term_structure``       the term structure shape matches (e.g. backwardation)

Every rule is evaluated against a :class:`RuleContext` holding the current result plus the
previous snapshot's metrics, so "changed since last time" conditions are first-class rather
than something the user has to script.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set

import yaml
from pydantic import BaseModel, Field, field_validator

from ..analysis import AnalysisResult
from ..errors import ConfigError
from ..logging_setup import get_logger

__all__ = ["RULE_KINDS", "AlertEvent", "AlertRule", "RuleContext", "evaluate_rules", "load_rules"]

log = get_logger(__name__)

SEVERITIES = ("info", "warning", "critical")


class AlertRule(BaseModel):
    """One declarative alert rule."""

    name: str = Field(description="Unique rule id, used for dedup and cooldown.")
    kind: str = Field(description="Which evaluator to run. See module docstring.")
    severity: str = Field("warning", description="info | warning | critical")
    enabled: bool = Field(True, description="Set false to keep a rule on file but inactive.")
    symbols: Optional[List[str]] = Field(
        None, description="Restrict to these underlyings. Omit to apply to all."
    )
    cooldown_minutes: int = Field(
        60, description="Suppress re-firing within this many minutes (per symbol per rule)."
    )
    message: Optional[str] = Field(
        None,
        description="Override message. Supports {underlying}, {spot}, {value}, {previous}, "
        "{level}, {metric}, {regime}, {phase} placeholders.",
    )

    # kind-specific parameters
    metric: Optional[str] = None
    op: Optional[str] = Field(None, description="lt | lte | gt | gte | eq | ne")
    value: Optional[float] = None
    level: Optional[str] = Field(
        None, description="zero_gamma | call_wall | put_wall | vanna_flip | max_pain"
    )
    within_pct: Optional[float] = None
    change_pct: Optional[float] = None
    phase: Optional[str] = None
    days_to: Optional[str] = Field(None, description="vix_expiry | opex")
    within_days: Optional[int] = None
    shape: Optional[str] = Field(None, description="contango | backwardation | flat")

    @field_validator("severity")
    @classmethod
    def _check_severity(cls, v: str) -> str:
        if v not in SEVERITIES:
            raise ValueError(f"severity must be one of {SEVERITIES}")
        return v

    @field_validator("kind")
    @classmethod
    def _check_kind(cls, v: str) -> str:
        if v not in RULE_KINDS:
            raise ValueError(f"unknown rule kind {v!r}. Available: {sorted(RULE_KINDS)}")
        return v

    def applies_to(self, underlying: str) -> bool:
        if not self.enabled:
            return False
        if self.symbols is None:
            return True
        return underlying.upper() in {s.upper() for s in self.symbols}


@dataclass(frozen=True)
class AlertEvent:
    """A fired alert."""

    rule: str
    underlying: str
    severity: str
    message: str
    payload: Dict[str, Any] = field(default_factory=dict)
    fired_at: Optional[dt.datetime] = None

    def summary(self) -> Dict[str, Any]:
        return {
            "rule": self.rule,
            "underlying": self.underlying,
            "severity": self.severity,
            "message": self.message,
            "payload": self.payload,
            "fired_at": self.fired_at.isoformat() if self.fired_at else None,
        }


@dataclass
class RuleContext:
    """Everything an evaluator can see: the current result and the previous snapshot's state."""

    result: AnalysisResult
    previous_metrics: Dict[str, Any] = field(default_factory=dict)

    @property
    def metrics(self) -> Dict[str, Any]:
        return self.result.metrics()

    def previous(self, name: str) -> Optional[float]:
        raw = self.previous_metrics.get(name)
        try:
            return float(raw)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return None


Evaluator = Callable[[AlertRule, RuleContext], Optional[Dict[str, Any]]]

_OPS: Dict[str, Callable[[float, float], bool]] = {
    "lt": lambda a, b: a < b,
    "lte": lambda a, b: a <= b,
    "gt": lambda a, b: a > b,
    "gte": lambda a, b: a >= b,
    "eq": lambda a, b: a == b,
    "ne": lambda a, b: a != b,
}


def _eval_metric_threshold(rule: AlertRule, ctx: RuleContext) -> Optional[Dict[str, Any]]:
    if not rule.metric or rule.op is None or rule.value is None:
        raise ConfigError(f"rule {rule.name}: metric_threshold needs 'metric', 'op' and 'value'")
    op = _OPS.get(rule.op)
    if op is None:
        raise ConfigError(f"rule {rule.name}: unknown op {rule.op!r}. Use {sorted(_OPS)}")
    raw = ctx.metrics.get(rule.metric)
    try:
        current = float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if op(current, rule.value):
        return {"metric": rule.metric, "value": current, "threshold": rule.value}
    return None


def _eval_metric_sign_change(rule: AlertRule, ctx: RuleContext) -> Optional[Dict[str, Any]]:
    if not rule.metric:
        raise ConfigError(f"rule {rule.name}: metric_sign_change needs 'metric'")
    prev = ctx.previous(rule.metric)
    raw = ctx.metrics.get(rule.metric)
    try:
        current = float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if prev is None or prev == 0 or current == 0:
        return None
    if (prev > 0) != (current > 0):
        return {"metric": rule.metric, "value": current, "previous": prev}
    return None


def _eval_metric_change_pct(rule: AlertRule, ctx: RuleContext) -> Optional[Dict[str, Any]]:
    if not rule.metric or rule.change_pct is None:
        raise ConfigError(f"rule {rule.name}: metric_change_pct needs 'metric' and 'change_pct'")
    prev = ctx.previous(rule.metric)
    raw = ctx.metrics.get(rule.metric)
    try:
        current = float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if prev is None or prev == 0:
        return None
    move = (current - prev) / abs(prev) * 100.0
    if abs(move) >= rule.change_pct:
        return {
            "metric": rule.metric,
            "value": current,
            "previous": prev,
            "change_pct": round(move, 2),
        }
    return None


def _eval_zero_gamma_cross(rule: AlertRule, ctx: RuleContext) -> Optional[Dict[str, Any]]:
    """Did spot move from one side of the zero-gamma level to the other?

    Uses the *previous* snapshot's zero-gamma level for the previous side, because the level
    itself migrates. Comparing today's spot to today's level only tells you which side you
    are on, not that anything changed.
    """
    level_now = ctx.result.levels.zero_gamma
    if level_now is None:
        return None
    spot_now = ctx.result.spot
    spot_prev = ctx.previous("spot")
    level_prev = ctx.previous("zero_gamma")
    if spot_prev is None or level_prev is None:
        return None
    was_above = spot_prev > level_prev
    is_above = spot_now > level_now
    if was_above != is_above:
        return {
            "level": level_now,
            "previous_level": level_prev,
            "spot": spot_now,
            "previous_spot": spot_prev,
            "direction": "up_into_long_gamma" if is_above else "down_into_short_gamma",
        }
    return None


def _eval_near_level(rule: AlertRule, ctx: RuleContext) -> Optional[Dict[str, Any]]:
    if not rule.level or rule.within_pct is None:
        raise ConfigError(f"rule {rule.name}: near_level needs 'level' and 'within_pct'")
    value = getattr(ctx.result.levels, rule.level, None)
    if value is None:
        return None
    distance = (value - ctx.result.spot) / ctx.result.spot * 100.0
    if abs(distance) <= rule.within_pct:
        return {
            "level": rule.level,
            "value": value,
            "spot": ctx.result.spot,
            "distance_pct": round(distance, 3),
        }
    return None


def _eval_regime_change(rule: AlertRule, ctx: RuleContext) -> Optional[Dict[str, Any]]:
    previous = ctx.previous_metrics.get("regime")
    current = ctx.result.regime.regime
    if previous is None or str(previous) == current:
        return None
    return {"regime": current, "previous": str(previous)}


def _eval_cycle(rule: AlertRule, ctx: RuleContext) -> Optional[Dict[str, Any]]:
    cycle = ctx.result.regime.cycle
    if rule.phase:
        if cycle.phase == rule.phase:
            return {
                "phase": cycle.phase,
                "days_to_vix": cycle.days_to_vix,
                "days_to_opex": cycle.days_to_opex,
            }
        return None
    if rule.days_to and rule.within_days is not None:
        days = cycle.days_to_vix if rule.days_to == "vix_expiry" else cycle.days_to_opex
        if 0 <= days <= rule.within_days:
            return {"days_to": rule.days_to, "days": days, "phase": cycle.phase}
        return None
    raise ConfigError(
        f"rule {rule.name}: cycle needs either 'phase' or both 'days_to' and 'within_days'"
    )


def _eval_term_structure(rule: AlertRule, ctx: RuleContext) -> Optional[Dict[str, Any]]:
    if not rule.shape:
        raise ConfigError(f"rule {rule.name}: term_structure needs 'shape'")
    shape = ctx.result.term.shape
    if shape == rule.shape:
        return {"shape": shape, "slope": ctx.result.term.slope}
    return None


#: kind -> evaluator. Add an entry here and a docstring line to support a new rule kind.
RULE_KINDS: Dict[str, Evaluator] = {
    "metric_threshold": _eval_metric_threshold,
    "metric_sign_change": _eval_metric_sign_change,
    "metric_change_pct": _eval_metric_change_pct,
    "zero_gamma_cross": _eval_zero_gamma_cross,
    "near_level": _eval_near_level,
    "regime_change": _eval_regime_change,
    "cycle": _eval_cycle,
    "term_structure": _eval_term_structure,
}

_DEFAULT_MESSAGES = {
    "metric_threshold": "{underlying}: {metric} is {value:,.0f} (threshold {threshold:,.0f})",
    "metric_sign_change": "{underlying}: {metric} flipped sign — now {value:,.0f}, was {previous:,.0f}",
    "metric_change_pct": "{underlying}: {metric} moved {change_pct:+.1f}% to {value:,.0f}",
    "zero_gamma_cross": "{underlying} crossed its zero-gamma level ({level:,.0f}) — {direction}",
    "near_level": "{underlying} is {distance_pct:+.2f}% from its {level} at {value:,.0f}",
    "regime_change": "{underlying}: regime changed from {previous} to {regime}",
    "cycle": "{underlying}: expiration cycle phase is {phase}",
    "term_structure": "{underlying}: term structure is {shape}",
}


def load_rules(path: Optional[Path]) -> List[AlertRule]:
    """Load rules from a YAML file. Missing file yields an empty list (alerting disabled).

    Raises
    ------
    ConfigError
        On malformed YAML or an invalid rule definition, naming the offending rule.
    """
    if path is None:
        return []
    p = Path(path).expanduser()
    if not p.exists():
        log.info("no alert rules at %s — alerting disabled", p)
        return []
    try:
        payload = yaml.safe_load(p.read_text()) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"could not parse {p}: {exc}") from exc

    raw_rules = payload.get("rules") if isinstance(payload, dict) else payload
    if not isinstance(raw_rules, list):
        raise ConfigError(f"{p} must contain a top-level 'rules:' list")

    rules: List[AlertRule] = []
    seen: Set[str] = set()
    for entry in raw_rules:
        if not isinstance(entry, dict):
            raise ConfigError(f"{p}: every rule must be a mapping, got {type(entry).__name__}")
        try:
            rule = AlertRule(**entry)
        except Exception as exc:
            raise ConfigError(f"{p}: invalid rule {entry.get('name', '<unnamed>')}: {exc}") from exc
        if rule.name in seen:
            raise ConfigError(f"{p}: duplicate rule name {rule.name!r}")
        seen.add(rule.name)
        rules.append(rule)

    log.info("loaded %d alert rule(s) from %s", len(rules), p)
    return rules


def evaluate_rules(
    rules: List[AlertRule],
    ctx: RuleContext,
    *,
    now: Optional[dt.datetime] = None,
    last_fired: Optional[Dict[str, dt.datetime]] = None,
) -> List[AlertEvent]:
    """Evaluate every applicable rule and return the alerts that fired.

    Parameters
    ----------
    last_fired:
        ``{rule_name: last_fire_time}`` used to enforce per-rule cooldown. Pass the store's
        ``last_alert_time`` lookups here so cooldowns survive process restarts — an hourly
        watch loop that forgets its cooldowns on restart is an alert spammer.
    """
    from ..marketcal import now_utc

    now = now or now_utc()
    last_fired = last_fired or {}
    events: List[AlertEvent] = []
    underlying = ctx.result.underlying

    for rule in rules:
        if not rule.applies_to(underlying):
            continue

        previous_fire = last_fired.get(rule.name)
        if previous_fire is not None and rule.cooldown_minutes > 0:
            if previous_fire.tzinfo is None:
                previous_fire = previous_fire.replace(tzinfo=now.tzinfo)
            elapsed = (now - previous_fire).total_seconds() / 60.0
            if elapsed < rule.cooldown_minutes:
                log.debug(
                    "rule %s suppressed for %s (%.0f of %d cooldown minutes elapsed)",
                    rule.name,
                    underlying,
                    elapsed,
                    rule.cooldown_minutes,
                )
                continue

        evaluator = RULE_KINDS[rule.kind]
        payload = evaluator(rule, ctx)
        if payload is None:
            continue

        template = rule.message or _DEFAULT_MESSAGES.get(rule.kind, "{underlying}: {rule} fired")
        fields = {
            "underlying": underlying,
            "rule": rule.name,
            "spot": ctx.result.spot,
            "regime": ctx.result.regime.regime,
            "phase": ctx.result.regime.cycle.phase,
            **payload,
        }
        try:
            message = template.format(**fields)
        except (KeyError, IndexError, ValueError) as exc:
            log.warning("rule %s has an unusable message template (%s)", rule.name, exc)
            message = f"{underlying}: {rule.name} fired"

        events.append(
            AlertEvent(
                rule=rule.name,
                underlying=underlying,
                severity=rule.severity,
                message=message,
                payload=fields,
                fired_at=now,
            )
        )

    return events
