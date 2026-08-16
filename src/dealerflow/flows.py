r"""Projected hedging flows: charm decay paths and vanna scenario ladders.

An exposure is a *sensitivity* — dollars per unit of factor move. A flow is what a dealer
actually has to trade. This module turns the former into the latter for the two factors
that move without spot moving at all: **time passing** (charm) and **IV changing** (vanna).
Those are the flows that produce a bid with no news attached to it.

Method: reprice, don't extrapolate
----------------------------------
Both projections work by **recomputing the full chain's dealer delta** under the new
condition and differencing it against the base case:

.. math::
    \text{flow} = -\bigl(\text{DEX}_{\text{new}} - \text{DEX}_{\text{base}}\bigr)

rather than multiplying an exposure by a factor move. The linear estimate
(:math:`-\text{CHEX} \times \text{days}` or :math:`-\text{VEX} \times \Delta\sigma`) is
a first-order Taylor term and is only accurate for small moves. Charm and vanna are both
strongly non-linear in time and vol near the money — charm *accelerates* into expiry, so a
5-day linear projection materially misstates the path. Every function here reports the
linear estimate alongside the repriced number so the divergence is visible; when they
disagree badly, the linear one is the wrong one.

Held fixed, and why that matters
--------------------------------
Both projections hold **spot, open interest and the IV surface** fixed (charm) or hold
**spot, open interest and time** fixed (vanna). That is the point: it isolates the
mechanical component. Real markets move all three at once, and spot-vol correlation means a
vol spike usually arrives *with* a spot decline, which changes the sign of the combined
flow. These are decompositions, not forecasts.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import numpy.typing as npt
import pandas as pd

from .exposure import ExposureReport
from .greeks import DAYS_PER_YEAR, bs_delta
from .marketcal import expiry_moment, is_trading_day
from .models import ChainSnapshot

__all__ = [
    "CharmProjection",
    "VannaScenarios",
    "project_charm_decay",
    "vanna_scenarios",
]


@dataclass(frozen=True)
class CharmProjection:
    """Day-by-day mechanical dealer flow from time decay alone.

    Attributes
    ----------
    frame:
        One row per projected calendar day with columns:

        ``date``            projected date
        ``is_trading_day``  whether US equities trade that day
        ``dealer_delta``    total dealer $delta if nothing but the date changed
        ``daily_flow``      $ the dealer must trade that day (+buy / -sell)
        ``cumulative_flow`` running total from the snapshot date
        ``contracts_live``  contracts not yet expired
        ``linear_estimate`` first-order ``-CHEX × days`` for comparison
    total_flow:
        Cumulative dealer flow across the whole horizon, in dollars.
    horizon_days, base_dealer_delta, spot:
        Inputs echoed for reporting.
    """

    underlying: str
    spot: float
    as_of: dt.datetime
    horizon_days: int
    base_dealer_delta: float
    frame: pd.DataFrame
    total_flow: float

    @property
    def trading_day_flow(self) -> float:
        """Cumulative flow that lands on days the market is actually open."""
        mask = self.frame["is_trading_day"]
        return float(self.frame.loc[mask, "daily_flow"].sum())

    def summary(self) -> Dict[str, Any]:
        peak_idx = self.frame["daily_flow"].abs().idxmax() if not self.frame.empty else None
        peak = self.frame.loc[peak_idx] if peak_idx is not None else None
        return {
            "underlying": self.underlying,
            "spot": round(self.spot, 2),
            "as_of": self.as_of.isoformat(),
            "horizon_days": self.horizon_days,
            "base_dealer_delta": self.base_dealer_delta,
            "total_flow": self.total_flow,
            "total_flow_pct_of_delta": (
                round(self.total_flow / abs(self.base_dealer_delta) * 100.0, 2)
                if self.base_dealer_delta
                else None
            ),
            "peak_day": None
            if peak is None
            else {"date": str(peak["date"]), "flow": float(peak["daily_flow"])},
            "direction": "buying" if self.total_flow > 0 else "selling",
        }


def project_charm_decay(
    snapshot: ChainSnapshot,
    report: ExposureReport,
    *,
    horizon_days: int = 10,
    trading_days_only: bool = False,
) -> CharmProjection:
    """Project the dealer hedging flow caused purely by the passage of time.

    Rolls the clock forward one calendar day at a time, holding spot, IV and open interest
    fixed, recomputing every contract's delta, and differencing the aggregate dealer delta.
    The result answers the question the Vanna/Charm framework is really about: *if nothing
    happens, how much does the dealer community have to buy or sell each day, and when does
    it peak?*

    Contracts drop out of the book as they expire, so the projection naturally shows flow
    concentrating into expiration and then stopping — the "flow vacuum" on the other side.

    Two flows are reported separately, and the distinction matters:

    ``daily_flow``
        Charm proper — re-hedging of the **continuing** book (contracts alive on both the
        prior and current day). This is the mechanical bid the framework is about.
    ``settlement_delta_runoff``
        Dealer delta that leaves the book because contracts **expired**. Real flow, but a
        settlement mechanic rather than decay, and large enough on an OpEx date to bury the
        charm signal if the two were summed.

    Parameters
    ----------
    horizon_days:
        Calendar days to project.
    trading_days_only:
        When ``True``, weekend/holiday flow is aggregated onto the next session rather than
        being reported on the non-trading date. Time decays over a weekend even though
        nobody can hedge it, so the Monday re-hedge carries three days of charm — this
        option shows that explicitly.
    """
    df = report.contracts
    if df.empty:
        raise ValueError("cannot project charm decay from an empty exposure report")

    strikes = df["strike"].to_numpy(dtype=np.float64)
    iv = df["iv"].to_numpy(dtype=np.float64)
    opt_types = df["opt_type"].to_numpy(dtype=object)
    oi_signed = (
        df["open_interest"].to_numpy(dtype=np.float64)
        * df["dealer_sign"].to_numpy(dtype=np.float64)
        * report.config.contract_multiplier
    )
    expiries = list(df["expiry"])
    expiry_seconds = np.array(
        [(expiry_moment(e) - snapshot.as_of).total_seconds() for e in expiries],
        dtype=np.float64,
    )
    spot = snapshot.spot
    rate = report.config.rate
    q = report.config.div_yield
    base_chex = report.totals["chex"]

    def tte_after(days: float) -> npt.NDArray[np.float64]:
        seconds_left = expiry_seconds - days * 86_400.0
        return np.maximum(seconds_left / (DAYS_PER_YEAR * 86_400.0), 0.0)

    def delta_vector(tte: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return np.asarray(bs_delta(spot, strikes, tte, iv, rate, q, opt_types), dtype=np.float64)

    def dealer_delta(
        tte: npt.NDArray[np.float64], mask: Optional[npt.NDArray[np.float64]] = None
    ) -> float:
        """Total dealer $delta over the contracts selected by ``mask``."""
        delta = delta_vector(tte)
        weights = oi_signed if mask is None else oi_signed * mask
        return float(np.sum(delta * weights) * spot)

    base_tte = tte_after(0.0)
    base_live = base_tte > 0
    base_delta = dealer_delta(base_tte, base_live.astype(np.float64))

    rows: List[Dict[str, Any]] = []
    start_date = snapshot.trade_date()
    cumulative = 0.0
    prev_tte = base_tte

    for day in range(1, horizon_days + 1):
        date = start_date + dt.timedelta(days=day)
        tte_now = tte_after(float(day))
        live_now = tte_now > 0
        surviving = (live_now & (prev_tte > 0)).astype(np.float64)

        # Charm flow is measured over the *continuing* book only: contracts alive both
        # yesterday and today. Otherwise an expiring ITM contract's delta collapsing from
        # ±1 to 0 registers as a colossal fake hedge trade, which on an OpEx date swamps
        # the real charm signal by two orders of magnitude.
        delta_prev_surviving = dealer_delta(prev_tte, surviving)
        delta_now_surviving = dealer_delta(tte_now, surviving)
        flow = -(delta_now_surviving - delta_prev_surviving)

        # Delta that leaves the book via settlement rather than via a hedge trade. Reported
        # separately because it is a real event with real flow (index options settle in cash
        # and the hedge is unwound), but it is a *settlement* mechanic, not charm decay.
        expiring = (~live_now) & (prev_tte > 0)
        settlement_delta = (
            dealer_delta(prev_tte, expiring.astype(np.float64)) if expiring.any() else 0.0
        )

        cumulative += flow
        rows.append(
            {
                "date": date,
                "day": day,
                "is_trading_day": is_trading_day(date),
                "dealer_delta": dealer_delta(tte_now, live_now.astype(np.float64)),
                "daily_flow": flow,
                "cumulative_flow": cumulative,
                "settlement_delta_runoff": settlement_delta,
                "contracts_live": int(live_now.sum()),
                "contracts_expiring": int(expiring.sum()),
                "linear_estimate": -base_chex * day,
            }
        )
        prev_tte = tte_now

    frame = pd.DataFrame(rows)

    if trading_days_only and not frame.empty:
        frame = _fold_onto_sessions(frame)

    return CharmProjection(
        underlying=snapshot.underlying,
        spot=spot,
        as_of=snapshot.as_of,
        horizon_days=horizon_days,
        base_dealer_delta=base_delta,
        frame=frame,
        total_flow=float(frame["daily_flow"].sum()) if not frame.empty else 0.0,
    )


def _fold_onto_sessions(frame: pd.DataFrame) -> pd.DataFrame:
    """Aggregate non-trading-day flow onto the following session."""
    out: List[Dict[str, Any]] = []
    carry = 0.0
    for raw in frame.to_dict("records"):
        row: Dict[str, Any] = {str(k): v for k, v in raw.items()}
        if row["is_trading_day"]:
            merged = dict(row)
            merged["daily_flow"] = float(row["daily_flow"]) + carry
            carry = 0.0
            out.append(merged)
        else:
            carry += float(row["daily_flow"])
    folded = pd.DataFrame(out)
    if not folded.empty:
        folded["cumulative_flow"] = folded["daily_flow"].cumsum()
    return folded


@dataclass(frozen=True)
class VannaScenarios:
    """Dealer hedging flow across a ladder of implied-volatility shocks.

    Attributes
    ----------
    frame:
        One row per IV shock with columns ``iv_shift_points``, ``dealer_delta``,
        ``hedge_flow``, ``linear_estimate``, ``flow_pct_of_adv`` (when ADV supplied).
    net_vex:
        Net dealer vanna exposure per vol point, echoed from the report.
    """

    underlying: str
    spot: float
    as_of: dt.datetime
    net_vex: float
    base_dealer_delta: float
    frame: pd.DataFrame

    def flow_at(self, iv_shift_points: float) -> Optional[float]:
        """Interpolated hedge flow for an arbitrary IV shift."""
        if self.frame.empty:
            return None
        xs = self.frame["iv_shift_points"].to_numpy(dtype=np.float64)
        ys = self.frame["hedge_flow"].to_numpy(dtype=np.float64)
        order = np.argsort(xs)
        return float(np.interp(iv_shift_points, xs[order], ys[order]))

    def summary(self) -> Dict[str, Any]:
        return {
            "underlying": self.underlying,
            "spot": round(self.spot, 2),
            "as_of": self.as_of.isoformat(),
            "net_vex_per_vol_point": self.net_vex,
            "implied_direction_on_vol_drop": "buying" if self.net_vex > 0 else "selling",
            "flow_on_1pt_drop": self.flow_at(-1.0),
            "flow_on_2pt_drop": self.flow_at(-2.0),
            "flow_on_5pt_spike": self.flow_at(5.0),
        }


def vanna_scenarios(
    snapshot: ChainSnapshot,
    report: ExposureReport,
    *,
    shifts: Sequence[float] = (-5.0, -4.0, -3.0, -2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0),
    average_daily_volume_usd: Optional[float] = None,
) -> VannaScenarios:
    """Compute dealer hedge flow for a ladder of parallel IV shifts.

    Parameters
    ----------
    shifts:
        IV shocks in **vol points** (``-2.0`` == IV falls two points, e.g. VIX 16 -> 14).
        Applied as a parallel shift to every contract's IV; a real vol move is not
        parallel (skew and term structure both move), so treat this as a decomposition of
        magnitude and sign, not a precise forecast.
    average_daily_volume_usd:
        If supplied, each flow is also expressed as a percentage of the underlying's dollar
        ADV — the only honest way to judge whether a flow is large enough to matter. A
        $2B flow is enormous in a single stock and a rounding error in SPX.

    Notes
    -----
    IV is floored at 0.5 vol points under a large downward shock so contracts do not go
    to zero or negative vol, which would produce meaningless terminal deltas.
    """
    df = report.contracts
    if df.empty:
        raise ValueError("cannot build vanna scenarios from an empty exposure report")

    strikes = df["strike"].to_numpy(dtype=np.float64)
    base_iv = df["iv"].to_numpy(dtype=np.float64)
    tte = df["tte"].to_numpy(dtype=np.float64)
    opt_types = df["opt_type"].to_numpy(dtype=object)
    oi_signed = (
        df["open_interest"].to_numpy(dtype=np.float64)
        * df["dealer_sign"].to_numpy(dtype=np.float64)
        * report.config.contract_multiplier
    )
    spot = snapshot.spot
    rate = report.config.rate
    q = report.config.div_yield
    net_vex = report.totals["vex"]

    def dealer_delta_with(iv: npt.NDArray[np.float64]) -> float:
        delta = bs_delta(spot, strikes, tte, iv, rate, q, opt_types)
        return float(np.sum(delta * oi_signed) * spot)

    base_delta = dealer_delta_with(base_iv)

    rows: List[Dict[str, Any]] = []
    for shift in shifts:
        shifted = np.maximum(base_iv + shift / 100.0, 0.005)
        delta_now = dealer_delta_with(shifted)
        flow = -(delta_now - base_delta)
        row: Dict[str, Any] = {
            "iv_shift_points": float(shift),
            "dealer_delta": delta_now,
            "hedge_flow": flow,
            "linear_estimate": -net_vex * shift,
            "direction": "buying" if flow > 0 else "selling",
        }
        if average_daily_volume_usd:
            row["flow_pct_of_adv"] = flow / average_daily_volume_usd * 100.0
        rows.append(row)

    frame = pd.DataFrame(rows).sort_values("iv_shift_points").reset_index(drop=True)

    return VannaScenarios(
        underlying=snapshot.underlying,
        spot=spot,
        as_of=snapshot.as_of,
        net_vex=net_vex,
        base_dealer_delta=base_delta,
        frame=frame,
    )


def vanna_by_strike(report: ExposureReport, iv_shift_points: float = -1.0) -> pd.Series[Any]:
    """Per-strike dealer hedge flow for a given IV shift, using the linear VEX estimate.

    Useful for seeing *where* on the strike ladder a vol move generates its flow. Uses the
    linear estimate deliberately: the point is attribution across strikes, and repricing
    per strike would not decompose additively.
    """
    return -report.by_strike["vex"] * iv_shift_points


def implied_vanna_notional(
    report: ExposureReport, strikes: Optional[Iterable[float]] = None
) -> float:
    """Total absolute vanna notional, optionally restricted to a set of strikes."""
    series = report.by_strike["vex"]
    if strikes is not None:
        series = series.reindex(list(strikes)).dropna()
    return float(series.abs().sum())
