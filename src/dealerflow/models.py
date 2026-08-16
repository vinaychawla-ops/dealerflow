"""Core data structures.

The single most important object in dealerflow is the :class:`ChainSnapshot`: an
immutable, provenance-tagged, point-in-time picture of one underlying's option chain.
Everything downstream (exposures, levels, charm decay, alerts) is a pure function of a
snapshot. Snapshots are never mutated after construction — analytics return new frames.

Design notes
------------
* Contracts live in a ``pandas.DataFrame``, not a list of objects. A single SPX chain is
  ~30,000 rows; vectorised numpy math over a frame is ~1000x faster than per-row objects,
  and every analytic here is naturally columnar.
* The frame's schema is enforced by :func:`validate_contracts` at construction time, so
  downstream code may assume dtypes and column presence without defensive checks.
* ``source`` is mandatory. Two providers' open interest must never be summed or averaged
  (they are independent snapshots of different books-of-record), so every snapshot carries
  the feed it came from and the store keeps them separable.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field, replace
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from .errors import EmptyChainError, ValidationError

#: Canonical column schema for a contract frame. ``None`` means "nullable float".
CONTRACT_COLUMNS: Dict[str, str] = {
    "contract_symbol": "object",
    "expiry": "object",  # datetime.date — kept as object so dates stay dates, not Timestamps
    "strike": "float64",
    "opt_type": "object",  # "C" or "P"
    "open_interest": "float64",
    "volume": "float64",
    "iv": "float64",  # decimal (0.14 == 14 vol), NOT percent
    "bid": "float64",
    "ask": "float64",
    "last": "float64",
    "vendor_delta": "float64",
    "vendor_gamma": "float64",
}

REQUIRED_COLUMNS = ("expiry", "strike", "opt_type", "open_interest", "iv")


def empty_contracts() -> pd.DataFrame:
    """Return a correctly-typed, zero-row contract frame."""
    return pd.DataFrame({c: pd.Series(dtype=d) for c, d in CONTRACT_COLUMNS.items()})


def validate_contracts(df: pd.DataFrame, *, strict: bool = True) -> pd.DataFrame:
    """Coerce and validate a raw contract frame into the canonical schema.

    Parameters
    ----------
    df:
        Raw frame from a provider. Must contain at least :data:`REQUIRED_COLUMNS`.
    strict:
        When ``True`` (default) raise on structurally invalid rows. When ``False``,
        invalid rows are dropped instead.

    Returns
    -------
    A new frame with exactly :data:`CONTRACT_COLUMNS`, sorted by (expiry, strike, type).

    Notes
    -----
    This function **never fabricates implied volatility**. Rows with ``iv <= 0`` are
    retained here (they are legitimate deep-ITM quotes where the vendor publishes 0), and
    are excluded later by the exposure engine, which is the layer that actually needs IV.
    Silently substituting a "reasonable" IV would corrupt every exposure downstream, so
    the choice is deliberate and enforced by test.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValidationError(f"contract frame missing required columns: {missing}")

    out = pd.DataFrame(index=pd.RangeIndex(len(df)))
    src = df.reset_index(drop=True)

    for col, dtype in CONTRACT_COLUMNS.items():
        series = src[col] if col in src.columns else pd.Series([np.nan] * len(src))
        if dtype == "float64":
            out[col] = pd.to_numeric(series, errors="coerce").astype("float64")
        else:
            out[col] = series.astype("object")

    # --- expiry: normalise anything date-like to datetime.date
    out["expiry"] = _coerce_dates(out["expiry"])

    # --- option type: normalise to "C"/"P"
    out["opt_type"] = out["opt_type"].astype("object").map(_coerce_opt_type)

    bad = out["expiry"].isna() | out["opt_type"].isna() | out["strike"].isna()
    bad |= out["strike"] <= 0
    if bad.any():
        if strict:
            n = int(bad.sum())
            raise ValidationError(
                f"{n} contract row(s) have an invalid expiry, option type, or strike. "
                "Pass strict=False to drop them instead."
            )
        out = out.loc[~bad].reset_index(drop=True)

    # Open interest / volume: missing means zero, not unknown, for aggregation purposes.
    out["open_interest"] = out["open_interest"].fillna(0.0).clip(lower=0.0)
    out["volume"] = out["volume"].fillna(0.0).clip(lower=0.0)

    out = out.sort_values(["expiry", "strike", "opt_type"], kind="mergesort")
    return out.reset_index(drop=True)


def _coerce_dates(series: pd.Series[Any]) -> pd.Series[Any]:
    def one(v: Any) -> Optional[dt.date]:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return None
        if isinstance(v, dt.datetime):
            return v.date()
        if isinstance(v, dt.date):
            return v
        try:
            ts = pd.Timestamp(v)
        except (ValueError, TypeError):
            return None
        if pd.isna(ts):
            return None
        return ts.date()

    return series.map(one)


def _coerce_opt_type(v: Any) -> Optional[str]:
    if not isinstance(v, str) or not v:
        return None
    head = v.strip().upper()[0]
    return head if head in {"C", "P"} else None


@dataclass(frozen=True)
class ChainSnapshot:
    """An immutable point-in-time option chain for one underlying.

    Attributes
    ----------
    underlying:
        Ticker as the user typed it (``SPX``, ``SPY``, ``QQQ``). Provider-specific
        symbology (e.g. CBOE's ``_SPX``) is an implementation detail of the provider.
    spot:
        Underlying price at ``as_of``.
    as_of:
        Timezone-aware UTC timestamp of the *data*, not of the fetch. Providers set this
        from the feed's own timestamp where one is published.
    source:
        Provider id (``cboe``, ``yfinance``, ``tradier``, ``polygon``, ``fixture``).
    contracts:
        Canonical contract frame — see :data:`CONTRACT_COLUMNS`.
    meta:
        Free-form provider extras (feed timestamp, iv30, delay estimate, request URL...).
    """

    underlying: str
    spot: float
    as_of: dt.datetime
    source: str
    contracts: pd.DataFrame
    meta: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.underlying:
            raise ValidationError("snapshot requires a non-empty underlying")
        if not np.isfinite(self.spot) or self.spot <= 0:
            raise ValidationError(f"snapshot requires a positive finite spot, got {self.spot!r}")
        if self.as_of.tzinfo is None:
            raise ValidationError("snapshot.as_of must be timezone-aware (UTC)")
        if not self.source:
            raise ValidationError("snapshot requires a source tag (provenance is mandatory)")
        if len(self.contracts) == 0:
            raise EmptyChainError(f"{self.underlying}: chain contains no contracts")

    # ------------------------------------------------------------------ views
    @property
    def expiries(self) -> List[dt.date]:
        """Sorted unique expiries present in the chain."""
        return sorted({d for d in self.contracts["expiry"] if d is not None})

    @property
    def total_open_interest(self) -> float:
        return float(self.contracts["open_interest"].sum())

    def trade_date(self) -> dt.date:
        """The US/Eastern trading date this snapshot belongs to."""
        from .marketcal import to_eastern

        return to_eastern(self.as_of).date()

    def dte(self, expiry: dt.date, *, basis: float = 365.25) -> float:
        """Year-fraction to ``expiry`` measured from this snapshot's timestamp.

        Uses calendar time to 16:00 ET on the expiration date. Floors at a small positive
        number rather than zero so Black-Scholes stays finite on expiration day; the
        exposure engine treats sub-hour maturities explicitly.
        """
        from .marketcal import expiry_moment

        seconds = (expiry_moment(expiry) - self.as_of).total_seconds()
        return max(seconds / (basis * 86_400.0), 1e-6)

    def filter(
        self,
        *,
        expiries: Optional[Iterable[dt.date]] = None,
        max_dte: Optional[int] = None,
        min_dte: int = 0,
        strike_window: Optional[float] = None,
        min_open_interest: float = 0.0,
    ) -> ChainSnapshot:
        """Return a new snapshot narrowed to a subset of the chain.

        Parameters
        ----------
        expiries:
            Keep only these expiries.
        max_dte / min_dte:
            Keep expiries within a calendar-day window of the snapshot date.
        strike_window:
            Keep strikes within ``±strike_window`` (fractional, e.g. ``0.15`` for ±15%)
            of spot. Deep-wing strikes carry negligible gamma but non-trivial noise, and
            trimming them keeps flip-level searches honest.
        min_open_interest:
            Drop contracts with OI at or below this level.
        """
        df = self.contracts
        today = self.trade_date()

        if expiries is not None:
            keep = set(expiries)
            df = df.loc[df["expiry"].isin(keep)]
        if max_dte is not None or min_dte:
            days = df["expiry"].map(lambda d: (d - today).days)
            mask = days >= min_dte
            if max_dte is not None:
                mask &= days <= max_dte
            df = df.loc[mask]
        if strike_window is not None:
            lo = self.spot * (1.0 - strike_window)
            hi = self.spot * (1.0 + strike_window)
            df = df.loc[(df["strike"] >= lo) & (df["strike"] <= hi)]
        if min_open_interest > 0:
            df = df.loc[df["open_interest"] > min_open_interest]

        return replace(self, contracts=df.reset_index(drop=True))

    def describe(self) -> Dict[str, Any]:
        """Small JSON-safe summary used by the CLI and the store index."""
        return {
            "underlying": self.underlying,
            "spot": round(self.spot, 4),
            "as_of": self.as_of.isoformat(),
            "source": self.source,
            "contracts": len(self.contracts),
            "expiries": len(self.expiries),
            "total_open_interest": self.total_open_interest,
        }


@dataclass(frozen=True)
class DealerConvention:
    """The sign assumption that turns customer positioning into dealer positioning.

    This is the single largest modelling assumption in dealer-flow analysis and it is
    **not** observable from public data. The market-standard convention — and the default
    here — is that dealers are net long calls and net short puts, because structural
    customer demand is for downside protection (customers buy puts) and upside yield
    (customers sell calls via overwriting).

    Under that convention positive net GEX means dealers are long gamma, which is a
    vol-suppressing, mean-reverting regime.

    Set ``call_sign``/``put_sign`` explicitly if you have real positioning data, or invert
    them to stress-test how much of a conclusion rests on the assumption. ``describe()``
    is printed in every report so the assumption is never invisible.
    """

    call_sign: float = 1.0
    put_sign: float = -1.0
    label: str = "long-calls/short-puts (market standard)"

    def sign_for(self, opt_type: str) -> float:
        return self.call_sign if opt_type.upper().startswith("C") else self.put_sign

    def signs(self, opt_types: pd.Series[Any]) -> pd.Series[Any]:
        upper = opt_types.astype("string").str.upper().str[0]
        return pd.Series(
            np.where(upper == "C", self.call_sign, self.put_sign),
            index=opt_types.index,
            dtype="float64",
        )

    def describe(self) -> str:
        return f"dealer sign convention: calls {self.call_sign:+g}, puts {self.put_sign:+g} ({self.label})"


#: The convention used everywhere unless the caller overrides it.
STANDARD_CONVENTION = DealerConvention()

#: Inverted convention, useful for sensitivity analysis.
INVERTED_CONVENTION = DealerConvention(call_sign=-1.0, put_sign=1.0, label="inverted (stress test)")
