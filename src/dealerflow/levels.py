"""Key structural levels derived from an exposure profile.

These are the price points where dealer hedging behaviour changes character. They are
*structural* rather than technical: they come from where open interest sits, not from
chart patterns, and they move as positioning and IV move.

Levels produced
---------------
``zero_gamma`` (a.k.a. gamma flip)
    The spot price at which **net dealer gamma changes sign**. Above it dealers are long
    gamma and hedge against the move (buy dips, sell rips) — a vol-suppressing regime.
    Below it they are short gamma and hedge with the move, which amplifies trends.
    Computed by *repricing*: net GEX is recomputed across a ladder of hypothetical spots
    with IV, OI and time held fixed, and the sign change nearest current spot is returned.
    This is materially more accurate than the widely-used cumulative-sum shortcut, which
    conflates "cumulative exposure below a strike" with "exposure if spot were at it".
``call_wall`` / ``put_wall``
    Strikes carrying the largest positive / negative dealer gamma. The call wall tends to
    cap rallies (dealers sell more underlying as spot rises into it) and the put wall tends
    to cushion declines — until it breaks, after which its support disappears abruptly.
``vanna_flip``
    Where cumulative dealer vanna changes sign; separates spot regions where an IV drop
    generates dealer buying from those where it generates selling.
``max_pain``
    Strike minimising the total intrinsic value payable to option holders. A weak magnet,
    much weaker than practitioner folklore suggests. Reported for completeness.
``magnet``
    Strike with the largest absolute gamma in the nearest expiry — the local pin candidate
    on expiration day.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import numpy.typing as npt
import pandas as pd

from .exposure import ExposureReport
from .greeks import bs_gamma

__all__ = ["KeyLevels", "compute_levels", "cumulative_zero_cross", "zero_gamma_level"]


@dataclass(frozen=True)
class KeyLevels:
    """Structural levels for one snapshot, with distances from spot in percent."""

    spot: float
    zero_gamma: Optional[float]
    call_wall: Optional[float]
    put_wall: Optional[float]
    vanna_flip: Optional[float]
    max_pain: Optional[float]
    magnet: Optional[float]
    magnet_expiry: Optional[Any] = None

    def distance_pct(self, level: Optional[float]) -> Optional[float]:
        """Signed distance from spot to ``level``, in percent of spot."""
        if level is None or not np.isfinite(level):
            return None
        return float((level - self.spot) / self.spot * 100.0)

    @property
    def above_zero_gamma(self) -> Optional[bool]:
        """True if spot is in the long-gamma (vol-suppressing) region."""
        if self.zero_gamma is None:
            return None
        return self.spot > self.zero_gamma

    def summary(self) -> Dict[str, Any]:
        def entry(level: Optional[float]) -> Optional[Dict[str, float]]:
            if level is None or not np.isfinite(level):
                return None
            return {
                "level": round(float(level), 2),
                "distance_pct": round(self.distance_pct(level) or 0.0, 2),
            }

        return {
            "spot": round(self.spot, 2),
            "zero_gamma": entry(self.zero_gamma),
            "call_wall": entry(self.call_wall),
            "put_wall": entry(self.put_wall),
            "vanna_flip": entry(self.vanna_flip),
            "max_pain": entry(self.max_pain),
            "magnet": entry(self.magnet),
            "magnet_expiry": str(self.magnet_expiry) if self.magnet_expiry else None,
            "above_zero_gamma": self.above_zero_gamma,
        }


def compute_levels(
    report: ExposureReport,
    *,
    search_window: float = 0.10,
    ladder_steps: int = 201,
) -> KeyLevels:
    """Derive all key levels from an exposure report.

    Parameters
    ----------
    search_window:
        Fractional band around spot to search for the zero-gamma level (``0.10`` == ±10%).
        Widen for a chain whose flip is genuinely far away; a wide window on a thin 0DTE
        chain lets deep-wing noise produce a spurious crossing.
    ladder_steps:
        Number of hypothetical spot levels evaluated when repricing for the flip. 201 over
        ±10% of a 7800 index is ~7.8 index points of resolution.
    """
    by_strike = report.by_strike
    spot = report.spot

    zero_gamma = zero_gamma_level(report, search_window=search_window, ladder_steps=ladder_steps)
    vanna_flip = cumulative_zero_cross(by_strike["vex"], spot, window=search_window * 2.5)

    gex = by_strike["gex"]
    call_wall = float(gex.idxmax()) if len(gex) and gex.max() > 0 else None
    put_wall = float(gex.idxmin()) if len(gex) and gex.min() < 0 else None

    max_pain = _max_pain(by_strike)
    magnet, magnet_expiry = _magnet(report)

    return KeyLevels(
        spot=spot,
        zero_gamma=zero_gamma,
        call_wall=call_wall,
        put_wall=put_wall,
        vanna_flip=vanna_flip,
        max_pain=max_pain,
        magnet=magnet,
        magnet_expiry=magnet_expiry,
    )


def zero_gamma_level(
    report: ExposureReport,
    *,
    search_window: float = 0.10,
    ladder_steps: int = 201,
) -> Optional[float]:
    """Spot level at which net dealer gamma exposure changes sign, by repricing.

    Holds open interest, implied vol and time-to-expiry fixed and asks: *if spot were
    here, what would net dealer GEX be?* The answer is a smooth function of the
    hypothetical spot, and its root nearest current spot is the flip.

    Returns ``None`` when net gamma does not change sign anywhere in the window — a real
    and informative outcome (an unambiguously long- or short-gamma book), not a failure.
    """
    df = report.contracts
    if df.empty:
        return None

    strikes = df["strike"].to_numpy(dtype=np.float64)
    tte = df["tte"].to_numpy(dtype=np.float64)
    iv = df["iv"].to_numpy(dtype=np.float64)
    oi_signed = (
        df["open_interest"].to_numpy(dtype=np.float64)
        * df["dealer_sign"].to_numpy(dtype=np.float64)
        * report.config.contract_multiplier
    )
    rate = report.config.rate
    q = report.config.div_yield

    lo = report.spot * (1.0 - search_window)
    hi = report.spot * (1.0 + search_window)
    ladder = np.linspace(lo, hi, ladder_steps)

    net = np.empty(ladder_steps, dtype=np.float64)
    for i, candidate in enumerate(ladder):
        gamma = bs_gamma(candidate, strikes, tte, iv, rate, q)
        net[i] = float(np.sum(gamma * oi_signed) * candidate * candidate * 0.01)

    return _nearest_root(ladder, net, report.spot)


def _nearest_root(
    x: npt.NDArray[np.float64], y: npt.NDArray[np.float64], target: float
) -> Optional[float]:
    """Linearly interpolate sign changes in ``y(x)`` and return the root nearest ``target``."""
    signs = np.sign(y)
    idx = np.where(np.diff(signs) != 0)[0]
    if idx.size == 0:
        return None
    roots: List[float] = []
    for i in idx:
        y0, y1 = y[i], y[i + 1]
        x0, x1 = x[i], x[i + 1]
        if y1 == y0:
            roots.append(float(x0))
        else:
            roots.append(float(x0 - y0 * (x1 - x0) / (y1 - y0)))
    return min(roots, key=lambda r: abs(r - target))


def cumulative_zero_cross(
    series: pd.Series[Any],
    spot: float,
    *,
    window: float = 0.25,
) -> Optional[float]:
    """Strike at which the cumulative sum of ``series`` (indexed by strike) crosses zero.

    Used for the vanna flip, where repricing is less meaningful than for gamma because
    vanna's sign flips around the ATM-forward by construction. The search is limited to
    ``±window`` of spot so deep-wing open interest cannot drag the crossing into the tails.
    """
    if series.empty:
        return None
    lo, hi = spot * (1.0 - window), spot * (1.0 + window)
    trimmed = series.loc[(series.index >= lo) & (series.index <= hi)]
    if trimmed.empty:
        return None
    strikes = np.asarray(trimmed.index, dtype=np.float64)
    cumulative = np.cumsum(trimmed.to_numpy(dtype=np.float64))
    return _nearest_root(strikes, cumulative, spot)


def _max_pain(by_strike: pd.DataFrame) -> Optional[float]:
    """Strike minimising total intrinsic value payable across all open interest."""
    if by_strike.empty or "call_oi" not in by_strike.columns:
        return None
    strikes = np.asarray(by_strike.index, dtype=np.float64)
    call_oi = by_strike["call_oi"].to_numpy(dtype=np.float64)
    put_oi = by_strike["put_oi"].to_numpy(dtype=np.float64)
    if strikes.size == 0 or (call_oi.sum() + put_oi.sum()) <= 0:
        return None
    # pain[i] = sum over strikes of intrinsic value if settlement were at strikes[i]
    settle = strikes[:, None]
    call_pain = np.maximum(settle - strikes[None, :], 0.0) @ call_oi
    put_pain = np.maximum(strikes[None, :] - settle, 0.0) @ put_oi
    total = call_pain + put_pain
    return float(strikes[int(np.argmin(total))])


def _magnet(report: ExposureReport) -> tuple[Optional[float], Optional[Any]]:
    """Strike with the largest absolute dealer gamma in the nearest expiry."""
    df = report.contracts
    if df.empty:
        return None, None
    nearest = min(df["expiry"].unique())
    front = df.loc[df["expiry"] == nearest]
    if front.empty:
        return None, None
    grouped = front.groupby("strike")["gex"].sum().abs()
    if grouped.empty or grouped.max() <= 0:
        return None, nearest
    return float(grouped.idxmax()), nearest
