r"""Dealer-signed exposure engine: the heart of dealerflow.

Takes a :class:`~dealerflow.models.ChainSnapshot` and produces, for every contract, the
dollar amount of underlying a dealer must trade in response to a unit change in each risk
factor. Aggregating those signed dollars by strike and expiry is what makes hedging flow
visible.

Unit conventions (read this before interpreting any number)
-----------------------------------------------------------
Every exposure below is expressed in **dollars of dealer delta** — i.e. dollars of
underlying that must be bought (positive) or sold (negative) — per one unit of the driving
factor. The unit of the driver differs per greek, and that is deliberate: each is scaled to
the move traders actually quote.

======  ===============================================  ==================================
Metric  Formula                                          Interpretation
======  ===============================================  ==================================
DEX     :math:`\Delta \cdot OI \cdot 100 \cdot S`        $ of dealer delta held outright
GEX     :math:`\Gamma \cdot OI \cdot 100 \cdot S^2 \cdot 0.01`   $ delta change per **1% spot move**
VEX     :math:`\mathrm{vanna} \cdot OI \cdot 100 \cdot S \cdot 0.01`  $ delta change per **1 vol point** of IV
CHEX    :math:`\mathrm{charm} \cdot OI \cdot 100 \cdot S / 365.25`   $ delta change per **1 calendar day**
======  ===============================================  ==================================

The ``100`` is the equity-option contract multiplier (overridable for index/futures
products with different multipliers). ``S^2`` in GEX converts per-share gamma into a dollar
delta sensitivity, and the ``0.01`` rescales to a 1% move rather than a $1 move.

The dealer hedge that follows from an exposure
---------------------------------------------
Exposures are stated as *dealer delta*. The hedging **trade** is the offsetting flow:

.. math::
    \text{hedge flow} = -\,\text{exposure} \times \text{factor move}

So a book with net VEX of ``+$400M`` per vol point, hit by a **2-point IV drop**, implies
``-400M × (-2) = +$800M`` of dealer **buying**. That sign chain is implemented once, in
:func:`hedge_flow`, and every caller uses it rather than re-deriving it.

What is assumed, and therefore what can be wrong
------------------------------------------------
1. **Dealer sign convention** (see :class:`~dealerflow.models.DealerConvention`) — not
   observable; the single biggest source of model risk here.
2. **Open interest is a stale, netted number.** Exchange OI is published once daily for the
   prior session. Intraday snapshots pair yesterday's OI with today's spot and IV.
3. **Every contract's IV is taken as given from the feed.** No surface smoothing, no
   arbitrage repair. Rows without a usable IV are *excluded*, never imputed.
4. **Black-Scholes with continuous rate and dividend yield.** European exercise. Fine for
   SPX/index; an approximation for American single-stock options.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from .errors import InsufficientDataError
from .greeks import DAYS_PER_YEAR, bs_greeks
from .models import STANDARD_CONVENTION, ChainSnapshot, DealerConvention

__all__ = [
    "EXPOSURE_COLUMNS",
    "ExposureConfig",
    "ExposureReport",
    "compute_exposures",
    "hedge_flow",
]

#: The four exposure columns, in canonical display order.
EXPOSURE_COLUMNS = ("dex", "gex", "vex", "chex")


@dataclass(frozen=True)
class ExposureConfig:
    """Pricing and filtering assumptions for an exposure calculation.

    Attributes
    ----------
    rate:
        Continuous risk-free rate as a decimal (``0.042`` == 4.2%). Affects the forward and
        therefore where vanna changes sign; a 100bp error moves the ATM-forward by ~0.1% on
        a monthly, which is immaterial for regime reads but matters for precise flip levels.
    div_yield:
        Continuous dividend yield of the underlying. For SPX ~1.2-1.5%; for SPY use the
        distribution yield. Setting this to zero biases call deltas up and put deltas down.
    contract_multiplier:
        Shares per contract. 100 for listed equity/index options.
    min_open_interest:
        Contracts at or below this OI are dropped before aggregation. Zero-OI rows carry no
        exposure by construction, so the default only removes noise from the frame.
    max_dte:
        Ignore expiries beyond this many calendar days. Dealer flow relevant to short-term
        price action lives in the front of the curve; LEAPS add large, slow-moving DEX that
        swamps the front-month signal. ``None`` keeps everything.
    strike_window:
        Keep strikes within this fractional band of spot (``0.25`` == ±25%). Deep wings hold
        negligible gamma but can distort cumulative flip searches on 0DTE chains.
    """

    rate: float = 0.04
    div_yield: float = 0.013
    contract_multiplier: float = 100.0
    min_open_interest: float = 0.0
    max_dte: Optional[int] = 60
    strike_window: Optional[float] = 0.25

    def describe(self) -> Dict[str, Any]:
        return {
            "rate": self.rate,
            "div_yield": self.div_yield,
            "contract_multiplier": self.contract_multiplier,
            "min_open_interest": self.min_open_interest,
            "max_dte": self.max_dte,
            "strike_window": self.strike_window,
        }


@dataclass(frozen=True)
class ExposureReport:
    """Result of an exposure calculation. Immutable; all frames are freshly built.

    Attributes
    ----------
    underlying, spot, as_of, source:
        Copied from the snapshot for self-contained reporting and serialisation.
    contracts:
        Per-contract frame: the validated input columns plus ``tte``, ``dealer_sign``, the
        six per-share greeks, and the four dollar exposures.
    by_strike:
        Exposures summed across expiries, indexed by strike. The profile you plot.
    by_expiry:
        Exposures summed across strikes, indexed by expiry. Shows which expiration carries
        the book's risk — the input to expiration-cycle reasoning.
    totals:
        Scalar net exposure for each metric across the whole filtered chain.
    gross:
        Sum of absolute exposures, used to normalise "how one-sided is this book".
    excluded:
        Diagnostic counts of rows dropped and why. Always inspect this before trusting a
        thin result; a chain that lost 90% of rows to missing IV is not a signal.
    """

    underlying: str
    spot: float
    as_of: dt.datetime
    source: str
    convention: DealerConvention
    config: ExposureConfig
    contracts: pd.DataFrame
    by_strike: pd.DataFrame
    by_expiry: pd.DataFrame
    totals: Dict[str, float]
    gross: Dict[str, float]
    excluded: Dict[str, int] = field(default_factory=dict)

    # --------------------------------------------------------------- properties
    @property
    def gamma_balance(self) -> float:
        """Net GEX / gross GEX, in ``[-1, 1]``.

        A measure of how *lopsided* the gamma book is, independent of its size. ``+0.8``
        means dealer gamma is overwhelmingly long (strongly vol-suppressing); ``0.0`` means
        the book is balanced and gamma tells you little about the regime.
        """
        g = self.gross.get("gex", 0.0)
        return float(self.totals.get("gex", 0.0) / g) if g else 0.0

    @property
    def vanna_balance(self) -> float:
        """Net VEX / gross VEX, in ``[-1, 1]``."""
        g = self.gross.get("vex", 0.0)
        return float(self.totals.get("vex", 0.0) / g) if g else 0.0

    def grid(self, metric: str = "gex") -> pd.DataFrame:
        """Pivot to a ``strike × expiry`` matrix for heatmaps."""
        metric = metric.lower()
        if metric not in EXPOSURE_COLUMNS:
            raise ValueError(f"metric must be one of {EXPOSURE_COLUMNS}, got {metric!r}")
        pivot = self.contracts.pivot_table(
            index="strike", columns="expiry", values=metric, aggfunc="sum", fill_value=0.0
        )
        return pivot.sort_index()

    def summary(self) -> Dict[str, Any]:
        """JSON-safe summary for reports, alerts, and the store."""
        return {
            "underlying": self.underlying,
            "spot": round(self.spot, 4),
            "as_of": self.as_of.isoformat(),
            "source": self.source,
            "convention": self.convention.describe(),
            "config": self.config.describe(),
            "contracts_used": len(self.contracts),
            "expiries_used": int(self.contracts["expiry"].nunique()),
            "totals": {k: float(v) for k, v in self.totals.items()},
            "gross": {k: float(v) for k, v in self.gross.items()},
            "gamma_balance": round(self.gamma_balance, 4),
            "vanna_balance": round(self.vanna_balance, 4),
            "excluded": dict(self.excluded),
        }


def compute_exposures(
    snapshot: ChainSnapshot,
    *,
    config: Optional[ExposureConfig] = None,
    convention: DealerConvention = STANDARD_CONVENTION,
) -> ExposureReport:
    """Compute dealer-signed exposures for a chain snapshot.

    This is a pure function: same snapshot plus same config always yields the same numbers,
    which is what makes stored snapshots replayable and alerts reproducible.

    Raises
    ------
    InsufficientDataError
        If no contract survives filtering (usually: every row lacked a usable IV, or the
        DTE/strike window excluded the whole chain).
    """
    config = config or ExposureConfig()
    df = snapshot.contracts
    excluded: Dict[str, int] = {"input_rows": len(df)}
    today = snapshot.trade_date()

    # --- filter: drop already-expired contracts, ALWAYS.
    # A chain snapshot routinely contains an expiry that has already settled (the feed keeps
    # publishing its last-known greeks). Those rows have no time value, no hedging
    # requirement, and produce degenerate greeks, so they must never reach the aggregate. This
    # is deliberately not tied to `max_dte`: disabling the DTE window must not re-admit
    # expired contracts.
    before = len(df)
    df = df.loc[df["expiry"].map(lambda d: (d - today).days) >= 0]
    excluded["dropped_expired"] = int(before - len(df))

    # --- filter: DTE window and strike window (cheap, big reduction on SPX)
    before = len(df)
    if config.max_dte is not None:
        df = df.loc[df["expiry"].map(lambda d: (d - today).days) <= config.max_dte]
    if config.strike_window is not None:
        lo = snapshot.spot * (1.0 - config.strike_window)
        hi = snapshot.spot * (1.0 + config.strike_window)
        df = df.loc[(df["strike"] >= lo) & (df["strike"] <= hi)]
    excluded["dropped_dte_or_strike_window"] = int(before - len(df))

    # --- filter: open interest. Zero-OI contracts contribute exactly zero exposure.
    before = len(df)
    df = df.loc[df["open_interest"] > config.min_open_interest]
    excluded["dropped_no_open_interest"] = int(before - len(df))

    # --- filter: usable implied vol. NEVER imputed - see module docstring.
    # `candidates_before_iv` is the honest denominator for "how much of the usable chain did
    # we lose to missing IV?" — measuring against the raw input row count would understate
    # the loss badly, because expired/out-of-window/zero-OI rows were already removed above.
    before = len(df)
    excluded["candidates_before_iv"] = int(before)
    df = df.loc[np.isfinite(df["iv"]) & (df["iv"] > 0.0)]
    excluded["dropped_no_iv"] = int(before - len(df))

    if df.empty:
        raise InsufficientDataError(
            f"{snapshot.underlying}: no contracts survived filtering "
            f"({excluded}). Widen max_dte/strike_window or check the feed's IV field."
        )

    df = df.reset_index(drop=True).copy()

    # --- time to expiry, per contract, from the snapshot's own timestamp
    unique_expiries = {e: snapshot.dte(e) for e in df["expiry"].unique()}
    df["tte"] = df["expiry"].map(unique_expiries).astype("float64")
    df["dte_days"] = df["tte"] * DAYS_PER_YEAR

    # --- greeks, vectorised over the whole chain in one pass
    spot = snapshot.spot
    greeks = bs_greeks(
        spot,
        df["strike"].to_numpy(dtype=np.float64),
        df["tte"].to_numpy(dtype=np.float64),
        df["iv"].to_numpy(dtype=np.float64),
        config.rate,
        config.div_yield,
        df["opt_type"].to_numpy(dtype=object),
    )
    for name, values in greeks.items():
        df[name] = values

    # --- dealer sign, then dollar exposures
    df["dealer_sign"] = convention.signs(df["opt_type"])
    oi_mult = df["open_interest"].to_numpy(dtype=np.float64) * config.contract_multiplier
    sign = df["dealer_sign"].to_numpy(dtype=np.float64)

    df["dex"] = sign * df["delta"].to_numpy() * oi_mult * spot
    df["gex"] = sign * df["gamma"].to_numpy() * oi_mult * spot * spot * 0.01
    df["vex"] = sign * df["vanna"].to_numpy() * oi_mult * spot * 0.01
    df["chex"] = sign * df["charm"].to_numpy() * oi_mult * spot / DAYS_PER_YEAR

    # --- aggregates
    by_strike = _aggregate(df, "strike")
    by_expiry = _aggregate(df, "expiry")
    totals = {m: float(df[m].sum()) for m in EXPOSURE_COLUMNS}
    gross = {m: float(df[m].abs().sum()) for m in EXPOSURE_COLUMNS}
    excluded["rows_used"] = len(df)

    return ExposureReport(
        underlying=snapshot.underlying,
        spot=spot,
        as_of=snapshot.as_of,
        source=snapshot.source,
        convention=convention,
        config=config,
        contracts=df,
        by_strike=by_strike,
        by_expiry=by_expiry,
        totals=totals,
        gross=gross,
        excluded=excluded,
    )


def _aggregate(df: pd.DataFrame, key: str) -> pd.DataFrame:
    """Sum exposures and open interest by ``key``, splitting call/put open interest."""
    grouped = df.groupby(key, sort=True)
    out = grouped[list(EXPOSURE_COLUMNS)].sum()
    out["open_interest"] = grouped["open_interest"].sum()
    out["volume"] = grouped["volume"].sum()
    calls = df.loc[df["opt_type"] == "C"].groupby(key, sort=True)["open_interest"].sum()
    puts = df.loc[df["opt_type"] == "P"].groupby(key, sort=True)["open_interest"].sum()
    out["call_oi"] = calls.reindex(out.index).fillna(0.0)
    out["put_oi"] = puts.reindex(out.index).fillna(0.0)
    return out


def hedge_flow(exposure: float, factor_move: float) -> float:
    """Dollar hedging trade implied by an exposure and a move in its driving factor.

    ``exposure`` is dealer delta *per unit* of the factor; ``factor_move`` is the move in
    that factor's own units (percent for GEX, vol points for VEX, calendar days for CHEX).

    The dealer is delta-neutral, so a change in their delta must be offset in the
    underlying: the trade is the **negative** of the delta change.

    Returns
    -------
    Positive means dealer **buying** of the underlying; negative means selling.

    Examples
    --------
    >>> round(hedge_flow(400e6, -2.0) / 1e6, 1)   # +$400M/vol-pt VEX, IV drops 2 points
    800.0
    """
    return -exposure * factor_move
