"""Candidate strategy expressions consistent with the dealer-flow read.

What this module is
-------------------
Given a completed :class:`~dealerflow.analysis.AnalysisResult`, it proposes option structures
whose payoff profile is **structurally aligned with the mechanics the flow analysis found** —
built from real strikes in the live chain, priced off real bid/ask, with complete risk
arithmetic and explicit invalidation triggers.

What this module is emphatically NOT
-----------------------------------
* **Not advice.** It answers "which structures express this read?", never "what should I
  trade?". Those are different questions and only you can answer the second one.
* **Not a sizing engine.** There is no Kelly fraction, no "risk 2% of account", no contract
  count. Sizing depends on your capital, concurrent positions, tax situation, and risk
  tolerance — none of which this program knows. Every candidate reports **capital at risk per
  spread** so you can do that arithmetic yourself.
* **Not an edge claim.** Alignment with dealer flow shades a probability distribution. It does
  not make a trade profitable, and the highest-alignment candidate is not the "best trade".
* **Not a substitute for the risk section.** Read "What this cannot tell you" in the README.
  Every caveat there applies with more force here, because a structure commits capital.

How candidates are generated
----------------------------
1. Each **archetype** declares the flow conditions it needs (e.g. a put credit spread wants a
   long-gamma book, a supportive cycle, and contango) and the conditions that would break it.
2. Conditions are checked against the five regime signals plus the structural levels. An
   archetype whose *required* conditions fail is **discarded entirely**, not merely
   down-ranked — a premium-selling structure in a short-gamma flow vacuum should not appear at
   all.
3. Surviving archetypes are built into concrete structures by snapping to real, liquid strikes
   anchored on the structural levels the analysis produced (short strikes outside the walls,
   long strikes a configurable width beyond).
4. Risk metrics are derived **numerically from the payoff curve**, which handles calendars and
   diagonals correctly rather than only two-leg verticals.
5. Candidates are ranked by ``alignment`` — how well the structure's own greeks match the
   direction of the flows, not by expected profit.

Pricing honesty
---------------
Legs are priced at the **bid/ask midpoint**, which is optimistic: you will not always fill
there, and on a wide market you may give up a meaningful fraction of the credit. Every
candidate reports its worst leg spread as a percentage of the structure's own price
(``spread_cost_pct``) so the fill risk is visible rather than buried. Structures whose
quotes are too wide to price meaningfully are dropped.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import numpy.typing as npt
import pandas as pd

from .analysis import AnalysisResult
from .greeks import bs_price
from .logging_setup import get_logger
from .marketcal import expiry_moment

__all__ = [
    "ARCHETYPES",
    "Leg",
    "StrategyCandidate",
    "StrategyConfig",
    "payoff_curve",
    "recommend_strategies",
]

log = get_logger(__name__)

DISCLAIMER = (
    "Candidate expressions only — not investment advice and not a sizing recommendation. "
    "Dealer-flow alignment shades a probability distribution; it does not make a trade "
    "profitable. Prices are bid/ask midpoints you may not fill at. You are responsible for "
    "position sizing, and for the possibility that the flow read is simply wrong."
)


@dataclass(frozen=True)
class StrategyConfig:
    """Construction parameters for candidate structures.

    Attributes
    ----------
    target_dte:
        Preferred days to expiry for the primary expiry. The nearest available expiry is used.
        Defaults to 30 — long enough that charm and vanna are meaningful, short enough to sit
        inside the current cycle.
    min_dte:
        Never build in an expiry closer than this. Sub-week structures are dominated by pin
        and gap risk rather than by the flows this tool measures.
    wing_width_pct:
        Distance from the short strike to the long strike, as a fraction of spot. ``0.02``
        on a 7,800 index is ~155 points.
    short_strike_buffer_pct:
        How far beyond the anchoring level to place the short strike, as a fraction of spot.
        Placing it *at* the wall means the wall is the breakeven; a buffer puts the level
        between spot and your short strike, where it can do some work for you.
    min_open_interest / min_volume:
        Liquidity floors for every leg. A structure you cannot exit is not a structure.
    max_spread_pct:
        Reject a structure whose worst leg bid/ask spread exceeds this fraction of the
        structure's own net price. Guards against candidates that look profitable only at an
        unfillable midpoint.
    """

    target_dte: int = 30
    min_dte: int = 7
    wing_width_pct: float = 0.02
    short_strike_buffer_pct: float = 0.005
    min_open_interest: float = 100.0
    min_volume: float = 0.0
    max_spread_pct: float = 0.35
    prefer_monthly: bool = True
    monthly_tolerance_days: int = 16
    calendar_gap_days: int = 30
    calendar_min_gap_days: int = 12
    calendar_min_decay_ratio: float = 1.12

    def describe(self) -> Dict[str, Any]:
        return {
            "target_dte": self.target_dte,
            "min_dte": self.min_dte,
            "wing_width_pct": self.wing_width_pct,
            "short_strike_buffer_pct": self.short_strike_buffer_pct,
            "min_open_interest": self.min_open_interest,
            "max_spread_pct": self.max_spread_pct,
            "prefer_monthly": self.prefer_monthly,
            "calendar_gap_days": self.calendar_gap_days,
            "required_chain_days": self.required_chain_days(),
        }

    def required_chain_days(self) -> int:
        """Minimum ``market.max_dte`` needed for every archetype to be constructible.

        Calendars need a back month roughly ``calendar_gap_days`` beyond the front expiry, so
        the exposure engine's DTE filter has to reach further than the front expiry alone. With
        the defaults that is 30 + 30 + 14 = 74 days — comfortably beyond the ``max_dte`` default
        of 60, which is why the CLI widens the horizon for strategy runs. Without this, a
        calendar is silently unbuildable and the omission looks like a modelling decision rather
        than a filter artefact.
        """
        return self.target_dte + self.calendar_gap_days + 14


@dataclass(frozen=True)
class Leg:
    """One leg of a structure, priced and with greeks from the snapshot."""

    action: str  # "buy" | "sell"
    opt_type: str  # "C" | "P"
    strike: float
    expiry: dt.date
    quantity: int
    price: float  # per-share midpoint
    bid: float
    ask: float
    iv: float
    tte: float
    delta: float
    gamma: float
    vega: float
    theta: float
    vanna: float
    charm: float
    open_interest: float
    volume: float

    @property
    def sign(self) -> int:
        """+1 if long the contract, −1 if short."""
        return 1 if self.action == "buy" else -1

    @property
    def spread_pct(self) -> Optional[float]:
        """Bid/ask spread as a fraction of the midpoint."""
        if self.price <= 0 or self.bid <= 0 or self.ask <= 0:
            return None
        return (self.ask - self.bid) / self.price

    def describe(self) -> str:
        return (
            f"{self.action.upper()} {self.quantity}x {self.expiry:%Y-%m-%d} "
            f"{self.strike:,.0f}{self.opt_type} @ {self.price:,.2f}"
        )

    def summary(self) -> Dict[str, Any]:
        return {
            "action": self.action,
            "opt_type": self.opt_type,
            "strike": self.strike,
            "expiry": self.expiry.isoformat(),
            "quantity": self.quantity,
            "price": round(self.price, 4),
            "bid": self.bid,
            "ask": self.ask,
            "iv_pct": round(self.iv * 100.0, 2),
            "delta": round(self.delta, 4),
            "open_interest": self.open_interest,
        }


@dataclass(frozen=True)
class StrategyCandidate:
    """A concrete structure, its risk profile, and why the flow read supports it."""

    name: str
    archetype: str
    direction: str  # "neutral" | "bullish" | "bearish" | "long_vol"
    legs: List[Leg]
    multiplier: float
    net_price: float  # per share; positive = debit paid, negative = credit received
    max_profit: Optional[float]  # per structure, in dollars; None = unbounded/path-dependent
    max_loss: Optional[float]  # per structure, in dollars (positive number)
    capital_at_risk: float  # per structure, in dollars
    breakevens: List[float]
    structure_greeks: Dict[str, float]
    probability_otm: Optional[float]
    alignment: float  # 0..1
    thesis: str
    supports: List[str]
    risks: List[str]
    invalidation: List[str]
    management: List[str]
    spread_cost_pct: Optional[float]
    unbounded_loss: bool = False
    notes: List[str] = field(default_factory=list)

    @property
    def is_credit(self) -> bool:
        return self.net_price < 0

    @property
    def credit_received(self) -> float:
        """Dollars of credit per structure (0 for a debit structure)."""
        return -self.net_price * self.multiplier if self.net_price < 0 else 0.0

    @property
    def debit_paid(self) -> float:
        return self.net_price * self.multiplier if self.net_price > 0 else 0.0

    @property
    def risk_reward(self) -> Optional[float]:
        """Max profit divided by max loss. Not an expectancy — it ignores probability."""
        if not self.max_loss or self.max_profit is None or self.max_loss <= 0:
            return None
        return self.max_profit / self.max_loss

    def describe_legs(self) -> str:
        return "  |  ".join(leg.describe() for leg in self.legs)

    def summary(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "archetype": self.archetype,
            "direction": self.direction,
            "alignment": round(self.alignment, 3),
            "legs": [leg.summary() for leg in self.legs],
            "net_price_per_share": round(self.net_price, 4),
            "credit_received": round(self.credit_received, 2),
            "debit_paid": round(self.debit_paid, 2),
            "max_profit": None if self.max_profit is None else round(self.max_profit, 2),
            "max_loss": None if self.max_loss is None else round(self.max_loss, 2),
            "capital_at_risk": round(self.capital_at_risk, 2),
            "risk_reward": None if self.risk_reward is None else round(self.risk_reward, 3),
            "breakevens": [round(b, 2) for b in self.breakevens],
            "probability_otm": None
            if self.probability_otm is None
            else round(self.probability_otm, 3),
            "structure_greeks": {k: round(v, 4) for k, v in self.structure_greeks.items()},
            "spread_cost_pct": None
            if self.spread_cost_pct is None
            else round(self.spread_cost_pct * 100.0, 1),
            "unbounded_loss": self.unbounded_loss,
            "thesis": self.thesis,
            "supports": self.supports,
            "risks": self.risks,
            "invalidation": self.invalidation,
            "management": self.management,
            "notes": self.notes,
        }


# --------------------------------------------------------------------------- flow conditions
@dataclass(frozen=True)
class FlowState:
    """The flow facts an archetype tests against. Derived once, from the analysis."""

    long_gamma: bool
    positive_vanna: bool
    charm_supportive: bool
    contango: bool
    backwardation: bool
    in_expiry_window: bool
    in_flow_vacuum: bool
    above_zero_gamma: Optional[bool]
    gamma_balance: float
    vanna_balance: float
    conviction: float
    spot: float
    zero_gamma: Optional[float]
    call_wall: Optional[float]
    put_wall: Optional[float]
    front_atm_iv: Optional[float]

    @classmethod
    def from_result(cls, result: AnalysisResult) -> FlowState:
        report, levels, term, regime = result.report, result.levels, result.term, result.regime
        charm_flow = result.charm.total_flow if result.charm is not None else -report.totals["chex"]
        return cls(
            long_gamma=report.totals["gex"] > 0,
            positive_vanna=report.totals["vex"] > 0,
            charm_supportive=charm_flow > 0,
            contango=term.shape == "contango",
            backwardation=term.shape == "backwardation",
            in_expiry_window=regime.cycle.phase
            in {"pre_vixpiration", "vixpiration_week", "opex_window"},
            in_flow_vacuum=regime.cycle.in_flow_vacuum,
            above_zero_gamma=levels.above_zero_gamma,
            gamma_balance=report.gamma_balance,
            vanna_balance=report.vanna_balance,
            conviction=regime.conviction,
            spot=result.spot,
            zero_gamma=levels.zero_gamma,
            call_wall=levels.call_wall,
            put_wall=levels.put_wall,
            front_atm_iv=term.front.atm_iv if term.front is not None else None,
        )


# --------------------------------------------------------------------------- payoff maths
def payoff_curve(
    candidate: StrategyCandidate,
    spots: npt.NDArray[np.float64],
    *,
    evaluate_at: Optional[dt.date] = None,
    rate: float = 0.04,
    div_yield: float = 0.013,
    as_of: Optional[dt.datetime] = None,
) -> npt.NDArray[np.float64]:
    """Profit/loss of the structure across ``spots``, in dollars per structure.

    Legs that have expired by ``evaluate_at`` contribute intrinsic value; legs still alive are
    valued with Black-Scholes at their current implied vol and remaining time. That is what
    makes this correct for **calendars and diagonals**, where a payoff-at-expiry diagram is
    meaningless for the back leg — and it is why risk metrics here are derived from this curve
    rather than from vertical-spread formulas.

    The back-month valuation assumes its implied volatility is unchanged, which is a real
    limitation: a calendar's actual P&L is dominated by what the back-month vol does.
    """
    evaluate_at = evaluate_at or min(leg.expiry for leg in candidate.legs)
    spots = np.asarray(spots, dtype=np.float64)
    total = np.zeros_like(spots)

    for leg in candidate.legs:
        value: npt.NDArray[np.float64]
        if leg.expiry <= evaluate_at:
            if leg.opt_type == "C":
                value = np.maximum(spots - leg.strike, 0.0)
            else:
                value = np.maximum(leg.strike - spots, 0.0)
        else:
            if as_of is not None:
                seconds = (
                    expiry_moment(leg.expiry) - _as_datetime(evaluate_at, as_of)
                ).total_seconds()
                remaining = max(seconds / (365.25 * 86_400.0), 1e-6)
            else:
                remaining = max(leg.tte, 1e-6)
            value = np.asarray(
                bs_price(spots, leg.strike, remaining, leg.iv, rate, div_yield, leg.opt_type),
                dtype=np.float64,
            )
        total = total + leg.sign * leg.quantity * value

    entry_cost = candidate.net_price  # per share; positive = debit
    return (total - entry_cost) * candidate.multiplier


def _as_datetime(day: dt.date, reference: dt.datetime) -> dt.datetime:
    """Combine a date with the reference's time-of-day and timezone."""
    return dt.datetime.combine(day, reference.timetz())


def _risk_from_curve(
    legs: Sequence[Leg],
    net_price: float,
    multiplier: float,
    spot: float,
    *,
    rate: float,
    div_yield: float,
    window: float = 0.30,
    steps: int = 1201,
) -> Tuple[Optional[float], Optional[float], List[float], bool]:
    """Derive (max_profit, max_loss, breakevens, unbounded_loss) numerically.

    Evaluated at the **nearest** expiry across ±``window`` of spot. ``None`` for max profit or
    max loss means the profile is still moving at the edge of the window, i.e. unbounded in
    that direction — reported honestly rather than clipped to the window edge, which would
    understate the risk of a naked structure.
    """
    spots = np.linspace(spot * (1 - window), spot * (1 + window), steps)
    evaluate_at = min(leg.expiry for leg in legs)
    total = np.zeros_like(spots)
    for leg in legs:
        value: npt.NDArray[np.float64]
        if leg.expiry <= evaluate_at:
            value = (
                np.maximum(spots - leg.strike, 0.0)
                if leg.opt_type == "C"
                else np.maximum(leg.strike - spots, 0.0)
            )
        else:
            value = np.asarray(
                bs_price(
                    spots, leg.strike, max(leg.tte, 1e-6), leg.iv, rate, div_yield, leg.opt_type
                ),
                dtype=np.float64,
            )
        total = total + leg.sign * leg.quantity * value
    pnl = (total - net_price) * multiplier

    # --- Unboundedness, from the slope at each edge of the window.
    #
    # `slope_low` is dP/d(spot) at the bottom of the window and `slope_high` at the top. A
    # profile still moving at an edge is unbounded in that direction, and saying so is the
    # whole point: clipping to the window edge would quietly report a finite max loss for a
    # naked short, which is the single most dangerous thing this function could do.
    tol = 1.0  # dollars per grid step; a delta-1 leg moves ~$390 per step on an SPX-sized grid
    slope_low = float(pnl[1] - pnl[0])
    slope_high = float(pnl[-1] - pnl[-2])

    unbounded_loss = bool(slope_low > tol or slope_high < -tol)
    unbounded_profit = bool(slope_low < -tol or slope_high > tol)

    worst = float(np.min(pnl))
    max_loss = abs(worst) if worst < 0 else 0.0

    # Breakevens: zero crossings, linearly interpolated.
    #
    # Exact zeros are handled separately from sign changes. Using np.sign alone double-counts a
    # breakeven that lands exactly on a grid point, because sign goes +1 -> 0 -> -1 and both
    # steps register as changes — which reported "breakevens 98, 98" on a textbook vertical.
    step = float(spots[1] - spots[0])
    raw: List[float] = []
    for i in range(len(pnl) - 1):
        y0, y1 = float(pnl[i]), float(pnl[i + 1])
        if y0 == 0.0:
            raw.append(float(spots[i]))
        elif y0 * y1 < 0.0:
            x0, x1 = float(spots[i]), float(spots[i + 1])
            raw.append(x0 - y0 * (x1 - x0) / (y1 - y0))
    if float(pnl[-1]) == 0.0:
        raw.append(float(spots[-1]))

    # Collapse points closer together than the grid resolution can distinguish.
    breakevens: List[float] = []
    for point in sorted(raw):
        if not breakevens or abs(point - breakevens[-1]) > step * 1.5:
            breakevens.append(point)

    return (
        None if unbounded_profit else float(np.max(pnl)),
        None if unbounded_loss else max_loss,
        breakevens,
        unbounded_loss,
    )


# --------------------------------------------------------------------------- chain helpers
class _ChainView:
    """Liquid, priceable contracts for one expiry, indexed for strike snapping."""

    def __init__(self, frame: pd.DataFrame, config: StrategyConfig) -> None:
        usable = frame.loc[
            (frame["open_interest"] >= config.min_open_interest)
            & (frame["volume"] >= config.min_volume)
            & (frame["iv"] > 0)
            & (frame["bid"] > 0)
            & (frame["ask"] > 0)
            & (frame["ask"] >= frame["bid"])
        ]
        self.frame = usable
        self.config = config

    def available(self, opt_type: str) -> npt.NDArray[np.float64]:
        side = self.frame.loc[self.frame["opt_type"] == opt_type, "strike"]
        return np.asarray(np.sort(side.unique()), dtype=np.float64)

    def nearest(self, opt_type: str, target: float) -> Optional[float]:
        strikes = self.available(opt_type)
        if strikes.size == 0:
            return None
        return float(strikes[int(np.argmin(np.abs(strikes - target)))])

    def leg(self, action: str, opt_type: str, strike: float, quantity: int = 1) -> Optional[Leg]:
        rows = self.frame.loc[
            (self.frame["opt_type"] == opt_type) & (self.frame["strike"] == strike)
        ]
        if rows.empty:
            return None
        row = rows.iloc[0]
        bid, ask = float(row["bid"]), float(row["ask"])
        price = (bid + ask) / 2.0
        if price <= 0:
            return None
        return Leg(
            action=action,
            opt_type=opt_type,
            strike=float(strike),
            expiry=row["expiry"],
            quantity=quantity,
            price=price,
            bid=bid,
            ask=ask,
            iv=float(row["iv"]),
            tte=float(row["tte"]),
            delta=float(row["delta"]),
            gamma=float(row["gamma"]),
            vega=float(row["vega"]),
            theta=float(row["theta"]),
            vanna=float(row["vanna"]),
            charm=float(row["charm"]),
            open_interest=float(row["open_interest"]),
            volume=float(row["volume"]),
        )


def _pick_expiry(result: AnalysisResult, config: StrategyConfig) -> Optional[dt.date]:
    """Choose the primary expiry, preferring a monthly near ``target_dte``.

    Monthlies (third-Friday SPX expirations) are preferred within
    ``monthly_tolerance_days`` of the target, for two reasons: that is where open interest
    concentrates, so the structural levels these strategies anchor on are most meaningful
    there; and the entire cycle framework — VIX expiration, OpEx, the post-OpEx flow vacuum —
    is defined by the monthly cycle. Expressing a monthly-cycle thesis in a random weekly
    expiry is a subtle mismatch that would be easy to ship and hard to notice.
    """
    from .expirations import spx_monthly_expiry

    today = result.snapshot.trade_date()
    available = [
        e for e in result.report.contracts["expiry"].unique() if (e - today).days >= config.min_dte
    ]
    if not available:
        return None

    if config.prefer_monthly:
        monthlies = {spx_monthly_expiry(e.year, e.month) for e in available}
        monthly_choices = [
            e
            for e in available
            if e in monthlies
            and abs((e - today).days - config.target_dte) <= config.monthly_tolerance_days
        ]
        if monthly_choices:
            best_monthly: dt.date = min(
                monthly_choices, key=lambda e: abs((e - today).days - config.target_dte)
            )
            return best_monthly

    best: dt.date = min(available, key=lambda e: abs((e - today).days - config.target_dte))
    return best


def _back_expiry_candidates(
    result: AnalysisResult, front: dt.date, config: StrategyConfig
) -> List[dt.date]:
    """Back-month candidates for a calendar, best gap first.

    Ordered by proximity to ``calendar_gap_days`` rather than returning a single date, because
    the decay-differential and liquidity gates can reject the nominally-best gap. The caller
    walks the list until one builds, which keeps a viable calendar from being silently dropped
    just because the ideal expiry happened to be illiquid at that strike.
    """
    candidates = [
        e
        for e in result.report.contracts["expiry"].unique()
        if (e - front).days >= config.calendar_min_gap_days
    ]
    return sorted(candidates, key=lambda e: abs((e - front).days - config.calendar_gap_days))


def _assemble(
    *,
    name: str,
    archetype: str,
    direction: str,
    legs: List[Leg],
    result: AnalysisResult,
    config: StrategyConfig,
    thesis: str,
    supports: List[str],
    risks: List[str],
    invalidation: List[str],
    management: List[str],
    alignment: float,
    probability_otm: Optional[float] = None,
    notes: Optional[List[str]] = None,
) -> Optional[StrategyCandidate]:
    """Price a leg set, compute risk metrics, and apply the quality gates."""
    if not legs or any(leg is None for leg in legs):
        return None

    multiplier = result.report.config.contract_multiplier
    net_price = sum(leg.sign * leg.quantity * leg.price for leg in legs)

    spreads = [leg.spread_pct for leg in legs if leg.spread_pct is not None]
    structure_price = abs(net_price)
    worst_spread: Optional[float] = None
    if structure_price > 0 and spreads:
        widest_dollar = max(
            (leg.ask - leg.bid) * leg.quantity for leg in legs if leg.bid > 0 and leg.ask > 0
        )
        worst_spread = widest_dollar / structure_price
        if worst_spread > config.max_spread_pct:
            log.debug(
                "%s discarded: worst leg spread %.0f%% of structure price (limit %.0f%%)",
                name,
                worst_spread * 100,
                config.max_spread_pct * 100,
            )
            return None

    max_profit, max_loss, breakevens, unbounded = _risk_from_curve(
        legs,
        net_price,
        multiplier,
        result.spot,
        rate=result.report.config.rate,
        div_yield=result.report.config.div_yield,
    )

    capital_at_risk = max_loss if max_loss is not None else abs(net_price) * multiplier

    greeks = _structure_greeks(legs, multiplier, result.spot)

    return StrategyCandidate(
        name=name,
        archetype=archetype,
        direction=direction,
        legs=legs,
        multiplier=multiplier,
        net_price=net_price,
        max_profit=max_profit,
        max_loss=max_loss,
        capital_at_risk=capital_at_risk,
        breakevens=breakevens,
        structure_greeks=greeks,
        probability_otm=probability_otm,
        alignment=alignment,
        thesis=thesis,
        supports=supports,
        risks=risks,
        invalidation=invalidation,
        management=management,
        spread_cost_pct=worst_spread,
        unbounded_loss=unbounded,
        notes=notes or [],
    )


def _structure_greeks(legs: Sequence[Leg], multiplier: float, spot: float) -> Dict[str, float]:
    """Aggregate leg greeks into **trader units**, not raw per-share derivatives.

    Raw per-share greeks multiplied by 100 are technically correct and practically unreadable:
    vega comes out per 1.00 of volatility (i.e. per 100 vol points) and theta per year, so a
    modest spread reports numbers in the tens of thousands. Everything here is rescaled to the
    unit a trader actually quotes, matching the conventions used in
    :mod:`dealerflow.exposure`:

    ``delta_shares``        share-equivalent exposure (100 = long 100 shares of the index)
    ``delta_dollars``       that exposure in dollars of underlying
    ``gamma_shares_per_pct`` change in ``delta_shares`` per **1% move** in spot
    ``vega_per_vol_pt``     dollars of P&L per **1 vol point** of IV
    ``theta_per_day``       dollars of P&L per **calendar day**
    ``vanna_shares_per_vol_pt`` change in ``delta_shares`` per 1 vol point
    ``charm_shares_per_day``    change in ``delta_shares`` per calendar day
    """

    def total(name: str) -> float:
        return float(sum(leg.sign * leg.quantity * float(getattr(leg, name)) for leg in legs))

    delta_shares = total("delta") * multiplier
    return {
        "delta_shares": delta_shares,
        "delta_dollars": delta_shares * spot,
        "gamma_shares_per_pct": total("gamma") * multiplier * spot * 0.01,
        "vega_per_vol_pt": total("vega") * multiplier * 0.01,
        "theta_per_day": total("theta") * multiplier / 365.25,
        "vanna_shares_per_vol_pt": total("vanna") * multiplier * 0.01,
        "charm_shares_per_day": total("charm") * multiplier / 365.25,
    }


def _invalidation_common(state: FlowState) -> List[str]:
    """Triggers that break *any* flow-based thesis. Always included."""
    out: List[str] = []
    if state.zero_gamma is not None:
        side = "below" if state.above_zero_gamma else "above"
        out.append(
            f"Spot closes {side} the zero-gamma level ({state.zero_gamma:,.0f}) — the hedging "
            "regime itself has changed and the thesis is void, not merely losing."
        )
    out.append(
        "Net dealer vanna flips sign — the vol/spot relationship the trade leans on has inverted."
    )
    out.append(
        "Term structure inverts into backwardation — vol compression is off the table and "
        "realised volatility is likely to exceed what the structure was priced for."
    )
    return out


# --------------------------------------------------------------------------- archetypes
def _put_credit_spread(
    result: AnalysisResult, state: FlowState, view: _ChainView, config: StrategyConfig
) -> Optional[StrategyCandidate]:
    """Sell a put spread below the put wall. Premium selling into a supportive flow regime."""
    if not state.long_gamma or state.in_flow_vacuum or state.backwardation:
        return None
    if not (state.positive_vanna and state.charm_supportive):
        return None

    anchor = state.put_wall or (state.zero_gamma or state.spot * 0.97)
    short_target = min(anchor, state.spot * (1 - config.short_strike_buffer_pct))
    short_strike = view.nearest("P", short_target)
    if short_strike is None:
        return None
    long_strike = view.nearest("P", short_strike - state.spot * config.wing_width_pct)
    if long_strike is None or long_strike >= short_strike:
        return None

    short_leg = view.leg("sell", "P", short_strike)
    long_leg = view.leg("buy", "P", long_strike)
    if short_leg is None or long_leg is None:
        return None

    alignment = _score(
        [
            state.long_gamma,
            state.positive_vanna,
            state.charm_supportive,
            state.contango,
            state.in_expiry_window,
            bool(state.above_zero_gamma),
        ],
        weights=[0.25, 0.2, 0.15, 0.15, 0.15, 0.10],
    )
    return _assemble(
        name=f"Put credit spread {short_strike:,.0f}/{long_strike:,.0f}",
        archetype="put_credit_spread",
        direction="bullish",
        legs=[short_leg, long_leg],
        result=result,
        config=config,
        alignment=alignment,
        probability_otm=1.0 - abs(short_leg.delta),
        thesis=(
            "Sell downside premium beneath the put wall while dealer hedging is stabilising. "
            "Long-gamma dealers buy weakness, positive vanna converts vol compression into "
            "index buying, and charm adds a mechanical bid every day the market does nothing — "
            "three forces that all favour the short strike staying out of the money."
        ),
        supports=_supports(state, ["long_gamma", "positive_vanna", "charm", "contango", "cycle"]),
        risks=[
            "Short volatility: the loss is larger than the credit and arrives fastest in "
            "exactly the scenario the flows stop working (a gap through the put wall).",
            "The put wall is support until it breaks, after which its support disappears "
            "abruptly — dealer gamma there flips from cushioning to accelerating.",
            "Capital at risk is the spread width minus the credit, not the credit.",
        ],
        invalidation=[
            *_invalidation_common(state),
            f"Spot trades below the put wall ({state.put_wall:,.0f})"
            if state.put_wall
            else "Spot breaks the structural support the short strike was anchored on",
            "Net dealer gamma turns negative — hedging would then amplify the move against you.",
        ],
        management=[
            "The structural thesis expires with the flows, not with the option: the supportive "
            "regime is strongest before OpEx and weakest immediately after.",
            "Closing before the post-OpEx flow vacuum keeps you out of the window where the "
            "mechanical bid disappears while the position still has gamma exposure.",
        ],
    )


def _call_credit_spread(
    result: AnalysisResult, state: FlowState, view: _ChainView, config: StrategyConfig
) -> Optional[StrategyCandidate]:
    """Sell a call spread at the call wall. Leans on the wall as resistance."""
    if not state.long_gamma or state.in_flow_vacuum:
        return None
    if state.call_wall is None or state.call_wall <= state.spot:
        return None

    short_strike = view.nearest("C", max(state.call_wall, state.spot * 1.005))
    if short_strike is None:
        return None
    long_strike = view.nearest("C", short_strike + state.spot * config.wing_width_pct)
    if long_strike is None or long_strike <= short_strike:
        return None

    short_leg = view.leg("sell", "C", short_strike)
    long_leg = view.leg("buy", "C", long_strike)
    if short_leg is None or long_leg is None:
        return None

    alignment = _score(
        [state.long_gamma, state.contango, state.in_expiry_window, state.charm_supportive],
        weights=[0.4, 0.2, 0.2, 0.2],
    )
    return _assemble(
        name=f"Call credit spread {short_strike:,.0f}/{long_strike:,.0f}",
        archetype="call_credit_spread",
        direction="bearish",
        legs=[short_leg, long_leg],
        result=result,
        config=config,
        alignment=alignment,
        probability_otm=1.0 - abs(short_leg.delta),
        thesis=(
            f"Sell upside premium at the call wall ({state.call_wall:,.0f}), where dealer long "
            "gamma is largest. Hedging there is counter-trend and intensifies as spot rises "
            "into it, which is the mechanism that tends to cap rallies at the wall."
        ),
        supports=_supports(state, ["long_gamma", "call_wall", "contango", "cycle"]),
        risks=[
            "The call wall caps rallies until it does not: a decisive break often precedes "
            "acceleration higher as dealer hedging flips to chasing.",
            "This is the short side of a supportive flow regime — you are fighting the charm "
            "and vanna bid, so it is the least flow-aligned of the premium-selling structures.",
            "Squeeze risk if the wall migrates upward as new call open interest is added.",
        ],
        invalidation=[
            *_invalidation_common(state),
            f"Spot closes above the call wall ({state.call_wall:,.0f})",
            "The call wall migrates materially higher (positioning has changed, not just price).",
        ],
        management=[
            "Watch `dealerflow history` for the call wall moving: a migrating wall invalidates "
            "the anchor even when price has not moved.",
            "Charm and vanna are working against this structure, so time is not on your side "
            "the way it is for the put spread.",
        ],
    )


def _iron_condor(
    result: AnalysisResult, state: FlowState, view: _ChainView, config: StrategyConfig
) -> Optional[StrategyCandidate]:
    """Sell both wings between the walls. The purest expression of a range-suppressing book."""
    if not state.long_gamma or state.in_flow_vacuum or state.backwardation:
        return None
    if state.gamma_balance < 0.10:  # book is not decisively long gamma
        return None
    if state.call_wall is None or state.put_wall is None:
        return None
    if not (state.put_wall < state.spot < state.call_wall):
        return None

    short_put = view.nearest("P", min(state.put_wall, state.spot * 0.99))
    short_call = view.nearest("C", max(state.call_wall, state.spot * 1.01))
    if short_put is None or short_call is None:
        return None
    long_put = view.nearest("P", short_put - state.spot * config.wing_width_pct)
    long_call = view.nearest("C", short_call + state.spot * config.wing_width_pct)
    if long_put is None or long_call is None:
        return None
    if long_put >= short_put or long_call <= short_call:
        return None

    legs = [
        view.leg("sell", "P", short_put),
        view.leg("buy", "P", long_put),
        view.leg("sell", "C", short_call),
        view.leg("buy", "C", long_call),
    ]
    if any(leg is None for leg in legs):
        return None

    alignment = _score(
        [
            state.long_gamma,
            state.gamma_balance > 0.2,
            state.contango,
            state.in_expiry_window,
            state.charm_supportive,
        ],
        weights=[0.3, 0.2, 0.2, 0.15, 0.15],
    )
    # Probability neither short strike finishes in the money, approximated from the two short
    # deltas. Risk-neutral and ignores the (small) probability of both, so treat it as a rough
    # guide rather than a real-world probability - see the note on probability_otm below.
    short_put_leg, short_call_leg = legs[0], legs[2]
    probability_otm = (
        max(0.0, 1.0 - abs(short_put_leg.delta) - abs(short_call_leg.delta))
        if short_put_leg and short_call_leg
        else None
    )
    return _assemble(
        name=f"Iron condor {long_put:,.0f}/{short_put:,.0f} — {short_call:,.0f}/{long_call:,.0f}",
        archetype="iron_condor",
        direction="neutral",
        legs=[leg for leg in legs if leg is not None],
        result=result,
        config=config,
        alignment=alignment,
        probability_otm=probability_otm,
        thesis=(
            f"Sell the range the dealer book is defending. With net gamma decisively long "
            f"(balance {state.gamma_balance:+.2f}), hedging suppresses realised volatility "
            f"between the put wall ({state.put_wall:,.0f}) and call wall "
            f"({state.call_wall:,.0f}) — the structure monetises that suppression directly."
        ),
        supports=_supports(state, ["long_gamma", "walls", "contango", "cycle"]),
        risks=[
            "Two short strikes means two ways to lose, and the loss on either side exceeds "
            "the credit collected on both.",
            "Short gamma AND short vega: a volatility event hurts twice, through spot and "
            "through the vol repricing.",
            "The walls are structural, not physical. Both can be breached, and the put side "
            "usually breaks faster than the call side.",
        ],
        invalidation=[
            *_invalidation_common(state),
            "Either wall is breached on a closing basis.",
            "Gamma balance falls toward zero — the book is no longer defending the range.",
        ],
        management=[
            "This is the structure most exposed to the post-OpEx flow vacuum, because it needs "
            "the range to hold for its whole life.",
            "The walls move. Re-run the analysis rather than assuming entry levels persist.",
        ],
    )


def _long_calendar(
    result: AnalysisResult, state: FlowState, view: _ChainView, config: StrategyConfig
) -> Optional[StrategyCandidate]:
    """Sell the front expiry, buy the back. The most direct expression of the charm/term read."""
    if not state.contango or state.in_flow_vacuum:
        return None
    # A calendar is short gamma around the strike into front expiry: its P&L needs spot to stay
    # near that strike, which is a range assumption. That assumption requires a stabilising
    # book, so a short-gamma regime — where hedging actively amplifies moves — disqualifies it
    # even though the term-structure and decay conditions may look attractive.
    if not state.long_gamma:
        return None
    front = min(view.frame["expiry"]) if not view.frame.empty else None
    if front is None:
        return None

    # Walk candidate back months until one produces a liquid, same-strike pair with a real
    # decay differential.
    #
    # The calendar's harvest is the **decay differential**, not an IV differential. Gating on
    # `front_iv > back_iv` would be wrong and would reject the normal case outright: in contango
    # the back month is the MORE expensive one, so a same-strike calendar is a debit and there is
    # no positive IV carry to collect. What makes it work is that theta accelerates into expiry,
    # so the front leg decays faster than the back — the same acceleration the charm projection
    # measures.
    short_leg: Optional[Leg] = None
    long_leg: Optional[Leg] = None
    back: Optional[dt.date] = None
    strike: Optional[float] = None

    for candidate_back in _back_expiry_candidates(result, front, config):
        back_frame = result.report.contracts.loc[
            result.report.contracts["expiry"] == candidate_back
        ]
        back_view = _ChainView(back_frame, config)
        if back_view.frame.empty:
            continue

        # The strike must exist and be liquid in BOTH expiries.
        for target in (view.nearest("C", state.spot), back_view.nearest("C", state.spot)):
            if target is None:
                continue
            front_leg = view.leg("sell", "C", target)
            back_leg = back_view.leg("buy", "C", target)
            if front_leg is None or back_leg is None:
                continue
            if abs(front_leg.theta) <= abs(back_leg.theta) * config.calendar_min_decay_ratio:
                continue
            short_leg, long_leg, back, strike = front_leg, back_leg, candidate_back, target
            break
        if short_leg is not None:
            break

    if short_leg is None or long_leg is None or back is None or strike is None:
        return None

    front_decay = abs(short_leg.theta)
    back_decay = abs(long_leg.theta)

    alignment = _score(
        [state.contango, state.charm_supportive, state.in_expiry_window, state.long_gamma],
        weights=[0.35, 0.3, 0.2, 0.15],
    )
    return _assemble(
        name=f"Long calendar {strike:,.0f}C {front:%b %d}/{back:%b %d}",
        archetype="long_calendar",
        direction="neutral",
        legs=[short_leg, long_leg],
        result=result,
        config=config,
        alignment=alignment,
        thesis=(
            f"Harvest the decay differential the charm analysis measures. The front leg loses "
            f"${front_decay / 365.25 * result.report.config.contract_multiplier:,.0f}/day against "
            f"${back_decay / 365.25 * result.report.config.contract_multiplier:,.0f}/day on the "
            f"back leg — the same theta acceleration into expiry that generates the mechanical "
            f"charm bid. Contango ({short_leg.iv * 100:.1f}% front vs {long_leg.iv * 100:.1f}% "
            f"back) means front vol should also bleed toward the back, reinforcing it."
        ),
        supports=_supports(state, ["contango", "charm", "cycle"]),
        risks=[
            "You are BUYING the more expensive back month in contango: the IV differential is a "
            "cost you accept for the vega, not carry you collect. The edge is decay, not vol.",
            "Long vega on the back month: the position loses if the whole curve drops, even "
            "when the front-vs-back relationship works as expected.",
            "A short-gamma position around the strike into front expiry — a large move either "
            "way hurts, and the risk peaks exactly when charm is largest.",
            "Max profit is path-dependent, not a formula. The number shown assumes the back "
            "month's implied vol is unchanged at front expiry, which is the main thing that "
            "will not be true.",
        ],
        invalidation=[
            *_invalidation_common(state),
            "Term structure flattens or inverts — the spread being harvested has closed.",
            "A large spot move away from the strike: the structure needs spot to stay near it.",
        ],
        management=[
            "The trade's whole life sits inside the expiration window this tool tracks, which "
            "is the cleanest calendar alignment available.",
            "Front expiry is the decision point, not a hold-to-expiry: the back leg still has "
            "vega and time value to preserve or roll.",
        ],
        notes=[
            "Risk metrics for calendars are evaluated at FRONT expiry with the back leg valued "
            "by Black-Scholes at today's implied vol. Treat them as indicative, not exact."
        ],
    )


def _long_put_vertical(
    result: AnalysisResult, state: FlowState, view: _ChainView, config: StrategyConfig
) -> Optional[StrategyCandidate]:
    """Buy a put spread. Defined-risk downside for a flow vacuum or a short-gamma book."""
    if not (state.in_flow_vacuum or not state.long_gamma or state.backwardation):
        return None

    long_strike = view.nearest("P", state.spot * (1 - config.short_strike_buffer_pct))
    if long_strike is None:
        return None
    short_strike = view.nearest("P", long_strike - state.spot * config.wing_width_pct * 2)
    if short_strike is None or short_strike >= long_strike:
        return None

    long_leg = view.leg("buy", "P", long_strike)
    short_leg = view.leg("sell", "P", short_strike)
    if long_leg is None or short_leg is None:
        return None

    alignment = _score(
        [
            state.in_flow_vacuum,
            not state.long_gamma,
            state.backwardation,
            not state.charm_supportive,
        ],
        weights=[0.4, 0.3, 0.2, 0.1],
    )
    reasons = []
    if state.in_flow_vacuum:
        reasons.append(
            "the expiring open interest has settled, so the mechanical bid that was supporting "
            "the index is gone"
        )
    if not state.long_gamma:
        reasons.append(
            "dealers are short gamma, so hedging amplifies declines rather than cushioning them"
        )
    if state.backwardation:
        reasons.append("the term structure is backwardated, signalling live stress")

    return _assemble(
        name=f"Long put spread {long_strike:,.0f}/{short_strike:,.0f}",
        archetype="long_put_vertical",
        direction="bearish",
        legs=[long_leg, short_leg],
        result=result,
        config=config,
        alignment=alignment,
        thesis=(
            "Defined-risk downside for a market that has lost its mechanical support: "
            + "; ".join(reasons)
            + ". The debit spread caps the cost of being early, which matters because flow "
            "vacuums produce vulnerability rather than a timed catalyst."
        ),
        supports=_supports(state, ["flow_vacuum", "short_gamma", "backwardation"]),
        risks=[
            "Long premium decays. Being right about fragility but early still loses the debit.",
            "A flow vacuum is an absence of support, not a catalyst — nothing forces the market "
            "to use it.",
            "If dealer gamma is long, hedging still cushions declines and this fights the flow.",
        ],
        invalidation=[
            *_invalidation_common(state),
            "A new cycle's open interest builds and the flows turn supportive again.",
            "Term structure re-steepens into contango — the stress signal has passed.",
        ],
        management=[
            "The vulnerability window is the days after OpEx, not open-ended. If it passes "
            "without a move, the thesis has expired even if the option has not.",
        ],
    )


def _long_strangle(
    result: AnalysisResult, state: FlowState, view: _ChainView, config: StrategyConfig
) -> Optional[StrategyCandidate]:
    """Buy volatility. For a short-gamma book, where hedging amplifies moves both ways."""
    if state.long_gamma and not state.backwardation:
        return None

    call_strike = view.nearest("C", state.spot * 1.02)
    put_strike = view.nearest("P", state.spot * 0.98)
    if call_strike is None or put_strike is None:
        return None

    call_leg = view.leg("buy", "C", call_strike)
    put_leg = view.leg("buy", "P", put_strike)
    if call_leg is None or put_leg is None:
        return None

    alignment = _score(
        [not state.long_gamma, state.backwardation, state.in_flow_vacuum, not state.positive_vanna],
        weights=[0.45, 0.25, 0.2, 0.1],
    )
    return _assemble(
        name=f"Long strangle {put_strike:,.0f}P / {call_strike:,.0f}C",
        archetype="long_strangle",
        direction="long_vol",
        legs=[put_leg, call_leg],
        result=result,
        config=config,
        alignment=alignment,
        thesis=(
            "Own volatility while dealer hedging is destabilising. In a short-gamma book "
            "dealers sell into weakness and buy into strength, which mechanically converts "
            "moves into larger moves — the condition under which realised volatility tends to "
            "exceed the implied volatility being paid."
        ),
        supports=_supports(state, ["short_gamma", "backwardation", "flow_vacuum"]),
        risks=[
            "Pays theta on both legs. A quiet tape is the worst outcome and also a common one.",
            "Implied vol is usually already elevated when gamma is short, so you may be paying "
            "for the move you are forecasting.",
            "Needs a move large enough to clear BOTH premiums, not just a directional drift.",
        ],
        invalidation=[
            *_invalidation_common(state),
            "Net dealer gamma turns positive — hedging becomes stabilising and realised vol "
            "should compress below what you paid.",
            "Term structure re-steepens sharply into contango.",
        ],
        management=[
            "Long-vol structures decay fastest when nothing happens; the flow condition that "
            "justifies them (short gamma) can also resolve without any move at all.",
        ],
    )


#: Archetype registry. Each callable returns a candidate or ``None`` if its flow conditions
#: are not met. Add an entry here plus a test; nothing else needs to change.
ARCHETYPES = {
    "put_credit_spread": _put_credit_spread,
    "call_credit_spread": _call_credit_spread,
    "iron_condor": _iron_condor,
    "long_calendar": _long_calendar,
    "long_put_vertical": _long_put_vertical,
    "long_strangle": _long_strangle,
}


def _score(conditions: Sequence[bool], weights: Sequence[float]) -> float:
    """Weighted fraction of satisfied conditions, in ``[0, 1]``."""
    total = sum(weights)
    if total <= 0:
        return 0.0
    hit = sum(w for c, w in zip(conditions, weights) if c)
    return float(hit / total)


#: Penalty applied when a structure's directional exposure contradicts the flow bias.
#:
#: Without this, a call credit spread in a strongly supportive regime could score 1.00 on its
#: own conditions (long gamma, contango, in-cycle) and outrank a put credit spread — while its
#: own risk text admits it is fighting the charm and vanna bid. "Alignment" has to mean
#: alignment with the *read*, so a structure whose P&L needs the flows to fail is discounted.
_COUNTER_FLOW_FACTOR = 0.55
_NEUTRAL_FLOW_FACTOR = 0.85


def _direction_penalty(direction: str, bias: str) -> float:
    """Multiplier reflecting whether the structure's direction agrees with the flow bias."""
    if bias == "positive":
        if direction == "bullish":
            return 1.0
        if direction == "neutral":
            return _NEUTRAL_FLOW_FACTOR
        return _COUNTER_FLOW_FACTOR  # bearish or long_vol against a supportive read
    if bias == "negative":
        if direction in {"bearish", "long_vol"}:
            return 1.0
        if direction == "neutral":
            return _NEUTRAL_FLOW_FACTOR
        return _COUNTER_FLOW_FACTOR
    return _NEUTRAL_FLOW_FACTOR if direction != "neutral" else 1.0


def _supports(state: FlowState, keys: Sequence[str]) -> List[str]:
    """Human-readable support statements for the flow facts an archetype relies on."""
    library = {
        "long_gamma": (
            state.long_gamma,
            f"Dealers are net long gamma (balance {state.gamma_balance:+.2f}) — hedging is "
            "counter-trend and suppresses realised volatility.",
        ),
        "short_gamma": (
            not state.long_gamma,
            f"Dealers are net short gamma (balance {state.gamma_balance:+.2f}) — hedging "
            "amplifies moves in both directions.",
        ),
        "positive_vanna": (
            state.positive_vanna,
            f"Net dealer vanna is positive (balance {state.vanna_balance:+.2f}) — falling "
            "implied vol mechanically forces dealer buying.",
        ),
        "charm": (
            state.charm_supportive,
            "Charm decay implies mechanical dealer buying every day spot and IV hold still.",
        ),
        "contango": (
            state.contango,
            "Term structure is in contango — front implied vol should bleed lower into "
            "expiration absent a shock.",
        ),
        "backwardation": (
            state.backwardation,
            "Term structure is backwardated — front vol is bid, signalling live stress.",
        ),
        "cycle": (
            state.in_expiry_window,
            "Inside the expiration window, where charm is accelerating and the expiring open "
            "interest is still on the book — mechanical flow near its cycle peak.",
        ),
        "flow_vacuum": (
            state.in_flow_vacuum,
            "Post-OpEx flow vacuum: the open interest generating the mechanical bid has "
            "settled and left the book.",
        ),
        "walls": (
            state.call_wall is not None and state.put_wall is not None,
            f"Structural range defined by the put wall ({state.put_wall:,.0f}) and call wall "
            f"({state.call_wall:,.0f})."
            if state.put_wall and state.call_wall
            else "",
        ),
        "call_wall": (
            state.call_wall is not None,
            f"Call wall at {state.call_wall:,.0f} concentrates dealer long gamma, which tends "
            "to cap rallies into it."
            if state.call_wall
            else "",
        ),
    }
    out: List[str] = []
    for key in keys:
        satisfied, text = library.get(key, (False, ""))
        if satisfied and text:
            out.append(text)
    return out


def recommend_strategies(
    result: AnalysisResult,
    *,
    config: Optional[StrategyConfig] = None,
    max_candidates: int = 4,
) -> List[StrategyCandidate]:
    """Return candidate structures aligned with the flow read, best-aligned first.

    An empty list is a legitimate and informative outcome: it means no archetype's flow
    conditions were met, or the chain lacked liquid strikes to build one. That is a better
    answer than a forced suggestion.

    Alignment ranks how well a structure matches the *mechanics*, not how profitable it is
    likely to be. Read every candidate's ``risks`` and ``invalidation`` before its headline.
    """
    config = config or StrategyConfig()
    state = FlowState.from_result(result)

    expiry = _pick_expiry(result, config)
    if expiry is None:
        log.info(
            "no expiry at least %d days out in the filtered chain — widen max_dte",
            config.min_dte,
        )
        return []

    frame = result.report.contracts.loc[result.report.contracts["expiry"] == expiry]
    view = _ChainView(frame, config)
    if view.frame.empty:
        log.info("no liquid contracts in %s after applying liquidity floors", expiry)
        return []

    # Surface a horizon shortfall explicitly: without a back month far enough beyond the front
    # expiry, calendar-style archetypes cannot be built at all, and a silent omission is
    # indistinguishable from a deliberate exclusion.
    #
    # The test is "does a usable back expiry exist", not "is the raw chain horizon >=
    # required_chain_days" — the latter fires spuriously whenever the ideal back month happens
    # to sit a little closer than the target gap, which is the common case.
    if not _back_expiry_candidates(result, expiry, config):
        horizon = max(
            (e - result.snapshot.trade_date()).days for e in result.report.contracts["expiry"]
        )
        log.info(
            "no expiry at least %d days beyond %s (chain horizon %d days) — calendar archetypes "
            "cannot be built; widen market.max_dte",
            config.calendar_min_gap_days,
            expiry,
            horizon,
        )

    candidates: List[StrategyCandidate] = []
    for name, builder in ARCHETYPES.items():
        try:
            candidate = builder(result, state, view, config)
        except Exception as exc:  # one bad archetype must not sink the rest
            log.warning("archetype %s failed to build: %s", name, exc)
            continue
        if candidate is None:
            continue

        # Discount structures whose direction fights the flow read (see _direction_penalty).
        factor = _direction_penalty(candidate.direction, result.regime.bias)
        if factor < 1.0:
            candidate = dataclasses.replace(
                candidate,
                alignment=candidate.alignment * factor,
                notes=[
                    *candidate.notes,
                    f"Alignment discounted {(1 - factor) * 100:.0f}% because a "
                    f"{candidate.direction} structure runs against the regime's "
                    f"{result.regime.bias} flow bias.",
                ],
            )
        candidates.append(candidate)

    candidates.sort(key=lambda c: (-c.alignment, c.name))
    return candidates[:max_candidates]
