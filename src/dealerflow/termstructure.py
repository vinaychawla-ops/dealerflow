"""Implied-volatility term structure derived from the chain itself.

Why compute this from the option chain rather than reading VIX futures?
----------------------------------------------------------------------
VIX futures settlement data is not available on a free feed, and the VIX index alone tells
you nothing about the *shape* of the curve. But the shape is what matters for vanna flow:
a steeply contangoed curve means front-month IV is likely to bleed lower into expiration,
which is precisely the condition that generates supportive dealer buying. And the chain we
already fetched contains the whole surface.

So: ATM implied volatility is extracted per expiry directly from the snapshot, giving a
term structure that is internally consistent with the exposures computed from the same
data — no cross-feed mismatch.

ATM IV definition used here
---------------------------
The **equal-weighted average of call and put implied vol at the strikes nearest spot** —
by default the closest strike plus one on each side.

Two details that are easy to get wrong:

* **Strike count, not a percentage band.** A ±2% band spans a handful of strikes on a
  monthly but a huge multiple of the expected move on a 2-DTE expiry, dragging far-OTM
  quotes into the "ATM" average. Counting strikes is scale-free across maturities.
* **Equal weighting, not open-interest weighting.** OI is heavily skewed toward downside
  puts, which carry higher IV. Weighting by OI therefore biases "ATM IV" upward by a
  meaningful amount and, worse, by an amount that varies with positioning — so the term
  structure would move when only positioning changed. Averaging call and put IV at the same
  strike also cancels most of the put-skew asymmetry.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .models import ChainSnapshot

__all__ = ["TermPoint", "TermStructure", "compute_term_structure"]


@dataclass(frozen=True)
class TermPoint:
    """One point on the ATM term structure."""

    expiry: dt.date
    dte: int
    atm_iv: float
    n_strikes: int
    open_interest: float

    def summary(self) -> Dict[str, Any]:
        return {
            "expiry": self.expiry.isoformat(),
            "dte": self.dte,
            "atm_iv_pct": round(self.atm_iv * 100.0, 2),
            "open_interest": self.open_interest,
        }


@dataclass(frozen=True)
class TermStructure:
    """ATM IV by expiry, plus the slope metrics that drive vanna expectations."""

    underlying: str
    spot: float
    as_of: dt.datetime
    points: List[TermPoint]
    vix_spot: Optional[float] = None

    @property
    def front(self) -> Optional[TermPoint]:
        """Nearest expiry with at least one full session to run.

        0DTE is excluded: its ATM IV is dominated by the pin and is not comparable to the
        rest of the curve.
        """
        for p in self.points:
            if p.dte >= 1:
                return p
        return self.points[0] if self.points else None

    @property
    def second(self) -> Optional[TermPoint]:
        candidates = [p for p in self.points if p.dte >= 1]
        return candidates[1] if len(candidates) > 1 else None

    @property
    def slope(self) -> Optional[float]:
        """Second-minus-front ATM IV in vol points.

        Positive == contango (the normal state; front IV decays into expiry, which is the
        vanna tailwind condition). Negative == backwardation (stress; front IV is bid and
        an IV *decline* is the mean-reverting expectation, but the path there is usually
        violent).
        """
        f, s = self.front, self.second
        if f is None or s is None:
            return None
        return (s.atm_iv - f.atm_iv) * 100.0

    @property
    def shape(self) -> str:
        slope = self.slope
        if slope is None:
            return "unknown"
        if slope > 0.75:
            return "contango"
        if slope < -0.75:
            return "backwardation"
        return "flat"

    def iv_at(self, dte: int) -> Optional[float]:
        """Linearly interpolated ATM IV at an arbitrary day count."""
        usable = [p for p in self.points if p.dte >= 1]
        if not usable:
            return None
        xs = np.array([p.dte for p in usable], dtype=np.float64)
        ys = np.array([p.atm_iv for p in usable], dtype=np.float64)
        return float(np.interp(dte, xs, ys))

    def summary(self) -> Dict[str, Any]:
        return {
            "underlying": self.underlying,
            "as_of": self.as_of.isoformat(),
            "vix_spot": self.vix_spot,
            "shape": self.shape,
            "slope_vol_points": round(self.slope, 3) if self.slope is not None else None,
            "front": self.front.summary() if self.front else None,
            "second": self.second.summary() if self.second else None,
            "points": [p.summary() for p in self.points[:12]],
        }


def compute_term_structure(
    snapshot: ChainSnapshot,
    *,
    strikes_each_side: int = 1,
    max_dte: int = 120,
    min_quotes: int = 2,
    vix_spot: Optional[float] = None,
) -> TermStructure:
    """Extract the ATM implied-volatility term structure from a chain snapshot.

    Parameters
    ----------
    strikes_each_side:
        How many strikes above and below the nearest-to-spot strike to include. ``1`` means
        three strikes total, which is enough to average out one bad quote without reaching
        into the skew.
    max_dte:
        Ignore expiries beyond this horizon.
    min_quotes:
        Skip expiries with fewer than this many usable quotes at the selected strikes — a
        single stale quote should not become a term-structure point.
    vix_spot:
        Current VIX index level, if the caller fetched it. Stored for reporting; the curve
        itself is computed from the chain regardless.
    """
    df = snapshot.contracts
    today = snapshot.trade_date()
    spot = snapshot.spot

    usable = df.loc[np.isfinite(df["iv"]) & (df["iv"] > 0.0)]

    points: List[TermPoint] = []
    for expiry, group in usable.groupby("expiry", sort=True):
        dte = (expiry - today).days
        if dte < 0 or dte > max_dte:
            continue

        # Pick the strike ladder nearest spot for THIS expiry (strike grids differ by expiry).
        available = np.sort(group["strike"].unique())
        if available.size == 0:
            continue
        centre = int(np.argmin(np.abs(available - spot)))
        lo_idx = max(centre - strikes_each_side, 0)
        hi_idx = min(centre + strikes_each_side + 1, available.size)
        selected = set(available[lo_idx:hi_idx].tolist())
        near = group.loc[group["strike"].isin(selected)]
        if len(near) < min_quotes:
            continue

        # Equal-weight the call and put IV at each selected strike, then average across
        # strikes. Averaging within a strike first prevents an expiry that quotes only puts
        # at one strike from tilting the whole point toward put skew.
        per_strike = near.groupby("strike")["iv"].mean()
        atm_iv = float(per_strike.mean())
        if not np.isfinite(atm_iv) or atm_iv <= 0:
            continue

        points.append(
            TermPoint(
                expiry=expiry,
                dte=dte,
                atm_iv=atm_iv,
                n_strikes=int(per_strike.size),
                open_interest=float(near["open_interest"].sum()),
            )
        )

    points.sort(key=lambda p: p.dte)
    return TermStructure(
        underlying=snapshot.underlying,
        spot=snapshot.spot,
        as_of=snapshot.as_of,
        points=points,
        vix_spot=vix_spot,
    )


def term_structure_frame(ts: TermStructure) -> pd.DataFrame:
    """Term structure as a tidy frame for plotting or export."""
    return pd.DataFrame(
        [
            {
                "expiry": p.expiry,
                "dte": p.dte,
                "atm_iv": p.atm_iv,
                "atm_iv_pct": p.atm_iv * 100.0,
                "open_interest": p.open_interest,
            }
            for p in ts.points
        ]
    )
