"""Regime synthesis: turn exposures, levels, term structure and the calendar into a read.

This is the layer that answers "so what?". It combines five independent signals into a
single named regime plus a plain-English narrative, and — importantly — reports the signals
separately so a user can see *which* ones are driving the conclusion and disagree with any
of them.

The five inputs
---------------
1. **Gamma regime** — sign and lopsidedness of net dealer gamma. Determines whether hedging
   suppresses or amplifies moves.
2. **Vanna regime** — sign of net dealer vanna. Determines whether an IV decline generates
   dealer buying or selling.
3. **Charm regime** — size and direction of the mechanical daily flow from time decay, as a
   fraction of the book's total delta.
4. **Term structure** — contango implies front IV bleeds lower into expiry, which is the
   condition that *activates* the vanna tailwind. Backwardation implies the opposite.
5. **Cycle position** — how much of this flow is about to roll off at expiration, and
   whether we are in the post-OpEx flow vacuum.

Honest limitations
------------------
This is a **conditional probability shading tool**, not a signal generator. The regime says
what the mechanical flows favour if nothing else changes. A macro shock, a credit event, or
a large discretionary seller overrides all of it — the flows are a tailwind or headwind, not
a floor or ceiling. The classifier deliberately outputs "conflicted" rather than forcing a
directional call when the signals disagree, because that is genuinely the most common state
and pretending otherwise is where flow analysis goes wrong.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from .expirations import CycleContext, cycle_context
from .exposure import ExposureReport
from .flows import CharmProjection
from .levels import KeyLevels
from .termstructure import TermStructure

__all__ = ["RegimeRead", "classify_regime"]


@dataclass(frozen=True)
class Signal:
    """One component signal with its own direction, strength and reasoning."""

    name: str
    state: str
    direction: str  # "supportive" | "pressuring" | "neutral"
    strength: float  # 0..1
    detail: str

    def summary(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "state": self.state,
            "direction": self.direction,
            "strength": round(self.strength, 3),
            "detail": self.detail,
        }


@dataclass(frozen=True)
class RegimeRead:
    """Synthesised dealer-flow regime for one snapshot."""

    underlying: str
    spot: float
    as_of: dt.datetime
    regime: str
    bias: str
    conviction: float
    signals: List[Signal]
    cycle: CycleContext
    notes: List[str]

    def signal(self, name: str) -> Optional[Signal]:
        return next((s for s in self.signals if s.name == name), None)

    def summary(self) -> Dict[str, Any]:
        return {
            "underlying": self.underlying,
            "spot": round(self.spot, 2),
            "as_of": self.as_of.isoformat(),
            "regime": self.regime,
            "flow_bias": self.bias,
            "conviction": round(self.conviction, 3),
            "cycle_phase": self.cycle.phase,
            "signals": [s.summary() for s in self.signals],
            "notes": self.notes,
        }

    def narrative(self) -> str:
        """Multi-paragraph plain-English read, suitable for a report or an alert body."""
        lines = [
            f"{self.underlying} at {self.spot:,.2f} — {self.regime.replace('_', ' ')}, "
            f"flow bias {self.bias} (conviction {self.conviction:.0%}).",
            "",
            self.cycle.narrative(),
            "",
        ]
        for s in self.signals:
            lines.append(f"• {s.name}: {s.detail}")
        if self.notes:
            lines.append("")
            lines.extend(f"! {n}" for n in self.notes)
        return "\n".join(lines)


def classify_regime(
    report: ExposureReport,
    levels: KeyLevels,
    term: TermStructure,
    charm: Optional[CharmProjection] = None,
    *,
    reference: Optional[dt.date] = None,
) -> RegimeRead:
    """Combine all analytics into a single regime read.

    Parameters
    ----------
    report, levels, term:
        Outputs of :func:`~dealerflow.exposure.compute_exposures`,
        :func:`~dealerflow.levels.compute_levels`, and
        :func:`~dealerflow.termstructure.compute_term_structure` for the same snapshot.
    charm:
        Optional charm projection. Without it the charm signal is derived from the
        instantaneous CHEX total instead of the projected path.
    reference:
        Date used for cycle classification. Defaults to the report's own trading date.
    """
    reference = reference or report.as_of.date()
    cycle = cycle_context(reference)
    signals: List[Signal] = []
    notes: List[str] = []

    # ------------------------------------------------------------------ 1. gamma
    net_gex = report.totals["gex"]
    balance = report.gamma_balance
    if net_gex > 0:
        gamma_state = "long_gamma"
        gamma_dir = "supportive"
        gamma_detail = (
            f"Dealers are net long gamma (${net_gex / 1e6:,.0f}M per 1% move, balance "
            f"{balance:+.2f}). Hedging is counter-trend: they sell into strength and buy "
            "weakness, which suppresses realised volatility and favours mean reversion."
        )
    else:
        gamma_state = "short_gamma"
        gamma_dir = "pressuring"
        gamma_detail = (
            f"Dealers are net short gamma (${net_gex / 1e6:,.0f}M per 1% move, balance "
            f"{balance:+.2f}). Hedging is pro-trend: they sell into weakness and buy "
            "strength, which amplifies moves in both directions and raises realised vol."
        )
    if levels.zero_gamma is not None:
        dist = levels.distance_pct(levels.zero_gamma)
        gamma_detail += (
            f" Zero-gamma level sits at {levels.zero_gamma:,.0f} ({dist:+.2f}% from spot)."
        )
    signals.append(Signal("gamma", gamma_state, gamma_dir, min(abs(balance), 1.0), gamma_detail))

    # ------------------------------------------------------------------ 2. vanna
    net_vex = report.totals["vex"]
    vanna_balance = report.vanna_balance
    if net_vex > 0:
        vanna_state = "positive_vanna"
        vanna_detail = (
            f"Net dealer vanna is positive (${net_vex / 1e6:,.0f}M of delta per vol point). "
            "A decline in implied volatility mechanically forces dealer buying; a spike "
            "forces selling."
        )
        vanna_dir = "supportive" if term.shape != "backwardation" else "pressuring"
    else:
        vanna_state = "negative_vanna"
        vanna_detail = (
            f"Net dealer vanna is negative (${net_vex / 1e6:,.0f}M of delta per vol point). "
            "A decline in implied volatility mechanically forces dealer selling — the "
            "usual vol-compression tailwind is absent or inverted here."
        )
        vanna_dir = "pressuring" if term.shape != "backwardation" else "supportive"
    signals.append(
        Signal("vanna", vanna_state, vanna_dir, min(abs(vanna_balance), 1.0), vanna_detail)
    )

    # ------------------------------------------------------------------ 3. charm
    if charm is not None:
        flow = charm.total_flow
        base = abs(charm.base_dealer_delta) or 1.0
        strength = min(abs(flow) / base, 1.0)
        horizon = charm.horizon_days
        charm_state = "charm_tailwind" if flow > 0 else "charm_headwind"
        charm_dir = "supportive" if flow > 0 else "pressuring"
        peak = charm.summary().get("peak_day") or {}
        charm_detail = (
            f"Time decay alone implies ${flow / 1e6:,.0f}M of net dealer "
            f"{'buying' if flow > 0 else 'selling'} over the next {horizon} calendar days "
            f"({strength:.1%} of the book's gross delta), with the largest single day around "
            f"{peak.get('date', 'n/a')}."
        )
    else:
        chex = report.totals["chex"]
        strength = 0.3
        charm_state = "charm_tailwind" if -chex > 0 else "charm_headwind"
        charm_dir = "supportive" if -chex > 0 else "pressuring"
        charm_detail = (
            f"Instantaneous charm exposure implies ${-chex / 1e6:,.0f}M of dealer "
            f"{'buying' if -chex > 0 else 'selling'} per calendar day, holding spot and IV "
            "fixed. (Run a charm projection for the non-linear path into expiry.)"
        )
    signals.append(Signal("charm", charm_state, charm_dir, strength, charm_detail))

    # ------------------------------------------------------------------ 4. vol term structure
    slope = term.slope
    if slope is None:
        ts_signal = Signal(
            "term_structure",
            "unknown",
            "neutral",
            0.0,
            "Not enough usable ATM quotes to build a term structure.",
        )
        notes.append("Term structure unavailable — vanna conditionality could not be assessed.")
    elif term.shape == "contango":
        ts_signal = Signal(
            "term_structure",
            "contango",
            "supportive",
            min(abs(slope) / 3.0, 1.0),
            f"Term structure is in contango ({slope:+.2f} vol points front-to-second). Front "
            "implied vol should bleed lower into expiration absent a shock, which is the "
            "condition that activates the vanna flow above.",
        )
    elif term.shape == "backwardation":
        ts_signal = Signal(
            "term_structure",
            "backwardation",
            "pressuring",
            min(abs(slope) / 3.0, 1.0),
            f"Term structure is backwardated ({slope:+.2f} vol points front-to-second). Front "
            "vol is bid, which signals live stress; vol compression from here is possible but "
            "usually follows a violent path rather than a grind.",
        )
    else:
        ts_signal = Signal(
            "term_structure",
            "flat",
            "neutral",
            0.2,
            f"Term structure is flat ({slope:+.2f} vol points). Little directional pull from "
            "vol carry in either direction.",
        )
    signals.append(ts_signal)

    # ------------------------------------------------------------------ 5. cycle position
    if cycle.in_flow_vacuum:
        cycle_signal = Signal(
            "cycle",
            "post_opex_vacuum",
            "pressuring",
            0.7,
            f"{cycle.days_since_opex} days past OpEx: the expiring open interest that was "
            "generating the mechanical bid has settled and left the book. Supportive flow is "
            "at its weakest point in the cycle.",
        )
    elif cycle.phase in {"pre_vixpiration", "vixpiration_week", "opex_window"}:
        cycle_signal = Signal(
            "cycle",
            cycle.phase,
            "supportive",
            0.6,
            f"Inside the expiration window ({cycle.days_to_vix}d to VIX expiration, "
            f"{cycle.days_to_opex}d to SPX OpEx). Charm is accelerating and expiring open "
            "interest is still on the book, so mechanical flow is near its cycle peak.",
        )
    else:
        cycle_signal = Signal(
            "cycle",
            "mid_cycle",
            "neutral",
            0.2,
            f"Mid-cycle ({cycle.days_to_opex}d to OpEx). Monthly-cycle flow is not dominant; "
            "weekly and 0DTE positioning carries more of the intraday behaviour.",
        )
    signals.append(cycle_signal)

    # ------------------------------------------------------------------ synthesis
    score = 0.0
    weights = {"gamma": 0.30, "vanna": 0.25, "charm": 0.20, "term_structure": 0.10, "cycle": 0.15}
    for s in signals:
        w = weights.get(s.name, 0.0)
        sign = (
            1.0 if s.direction == "supportive" else (-1.0 if s.direction == "pressuring" else 0.0)
        )
        score += w * sign * max(s.strength, 0.15 if sign else 0.0)

    supportive = sum(1 for s in signals if s.direction == "supportive")
    pressuring = sum(1 for s in signals if s.direction == "pressuring")

    if supportive >= 4 and score > 0.25:
        regime, bias = "supportive_flow_regime", "positive"
    elif pressuring >= 4 and score < -0.25:
        regime, bias = "pressuring_flow_regime", "negative"
    elif abs(score) < 0.12 or (supportive >= 2 and pressuring >= 2):
        regime, bias = "conflicted", "neutral"
    elif score > 0:
        regime, bias = "mildly_supportive", "positive"
    else:
        regime, bias = "mildly_pressuring", "negative"

    if gamma_state == "short_gamma":
        regime = "short_gamma_" + ("vacuum" if cycle.in_flow_vacuum else "regime")
        notes.append(
            "Short-gamma book: hedging amplifies moves, so position sizing matters more than "
            "direction here. Gap risk is materially higher than in a long-gamma regime."
        )
    candidates = report.excluded.get("candidates_before_iv", 0)
    if candidates and report.excluded.get("dropped_no_iv", 0) > 0.5 * candidates:
        notes.append(
            "More than half the otherwise-usable chain was dropped for missing implied vol. "
            "Treat magnitudes with suspicion and check the feed."
        )
    notes.append(report.convention.describe() + " — the dominant modelling assumption.")

    conviction = min(abs(score) / 0.6, 1.0)

    return RegimeRead(
        underlying=report.underlying,
        spot=report.spot,
        as_of=report.as_of,
        regime=regime,
        bias=bias,
        conviction=conviction,
        signals=signals,
        cycle=cycle,
        notes=notes,
    )
