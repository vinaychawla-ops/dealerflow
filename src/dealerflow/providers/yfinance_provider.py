"""yfinance fallback provider, plus underlying price history.

Used for two things:

1. **Chain fallback** when the CBOE CDN is unreachable. yfinance chains are usable but
   thinner: implied vol is sometimes missing or stale, and index symbology differs
   (``^SPX``, ``^VIX``). Every snapshot is tagged ``source="yfinance"`` so it is never
   silently compared against a CBOE snapshot.
2. **Daily price history**, which CBOE's quote feed does not provide — needed for the
   moving-average context in reports and for sanity-checking a suspicious spot.

``yfinance`` is an optional dependency; importing this module without it installed raises a
clear, actionable error rather than an ImportError traceback.
"""

from __future__ import annotations

import datetime as dt
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from ..errors import EmptyChainError, ProviderUnavailableError, SymbolNotFoundError
from ..marketcal import now_utc
from ..models import ChainSnapshot, validate_contracts

__all__ = ["YFinanceProvider", "daily_history", "moving_averages"]

#: yfinance uses ``^`` for indices.
YF_INDEX_SYMBOLS = {
    "SPX": "^SPX",
    "VIX": "^VIX",
    "NDX": "^NDX",
    "RUT": "^RUT",
    "DJX": "^DJI",
}


def _import_yfinance() -> Any:
    try:
        import yfinance
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ProviderUnavailableError(
            "yfinance is not installed. Install the extra with:\n"
            "    pip install 'dealerflow[yfinance]'"
        ) from exc
    return yfinance


class YFinanceProvider:
    """Fallback chain provider backed by Yahoo Finance."""

    name = "yfinance"

    def __init__(self, *, max_expiries: int = 12) -> None:
        #: Yahoo requires one HTTP round trip per expiry, so fetching the whole SPX curve is
        #: slow. Default to the front 12 expiries, which covers every flow-relevant maturity.
        self.max_expiries = max_expiries

    @staticmethod
    def resolve_symbol(underlying: str) -> str:
        key = underlying.strip().upper().lstrip("^").lstrip("_")
        return YF_INDEX_SYMBOLS.get(key, key)

    def fetch_chain(self, underlying: str) -> ChainSnapshot:
        yf = _import_yfinance()
        symbol = self.resolve_symbol(underlying)
        ticker = yf.Ticker(symbol)

        try:
            expiries: Tuple[str, ...] = tuple(ticker.options or ())
        except Exception as exc:  # yfinance raises bare Exceptions on network trouble
            raise ProviderUnavailableError(f"yfinance: could not list expiries: {exc}") from exc
        if not expiries:
            raise SymbolNotFoundError(f"yfinance: no option expiries for {underlying} ({symbol})")

        spot = self.fetch_spot(symbol)
        if spot is None:
            raise EmptyChainError(f"yfinance: no usable spot for {underlying}")

        frames: List[pd.DataFrame] = []
        for expiry_str in expiries[: self.max_expiries]:
            try:
                chain = ticker.option_chain(expiry_str)
            except Exception:  # one bad expiry must not kill the whole fetch
                continue
            expiry = dt.datetime.strptime(expiry_str, "%Y-%m-%d").date()
            for side, opt_type in ((chain.calls, "C"), (chain.puts, "P")):
                if side is None or side.empty:
                    continue
                part = pd.DataFrame(
                    {
                        "contract_symbol": side.get("contractSymbol"),
                        "expiry": expiry,
                        "strike": side.get("strike"),
                        "opt_type": opt_type,
                        "open_interest": side.get("openInterest"),
                        "volume": side.get("volume"),
                        "iv": side.get("impliedVolatility"),
                        "bid": side.get("bid"),
                        "ask": side.get("ask"),
                        "last": side.get("lastPrice"),
                    }
                )
                frames.append(part)

        if not frames:
            raise EmptyChainError(f"yfinance: no usable option rows for {underlying}")

        contracts = validate_contracts(pd.concat(frames, ignore_index=True), strict=False)

        return ChainSnapshot(
            underlying=underlying.strip().upper(),
            spot=spot,
            as_of=now_utc(),
            source=self.name,
            contracts=contracts,
            meta={
                "provider_symbol": symbol,
                "expiries_fetched": len(expiries[: self.max_expiries]),
                "expiries_available": len(expiries),
                "delay_note": "Yahoo Finance quotes; IV quality is lower than CBOE's",
            },
        )

    def fetch_spot(self, symbol: str) -> Optional[float]:
        yf = _import_yfinance()
        resolved = self.resolve_symbol(symbol)
        try:
            hist = yf.Ticker(resolved).history(period="5d", interval="1d")
        except Exception:
            return None
        if hist is None or hist.empty or "Close" not in hist:
            return None
        value = float(hist["Close"].iloc[-1])
        return value if value > 0 else None


def daily_history(symbol: str, *, period: str = "6mo") -> Optional[pd.DataFrame]:
    """Daily OHLCV history for ``symbol``, or ``None`` if unavailable.

    Used for report context (moving averages, realised volatility) and to cross-check a
    chain provider's spot. Never used for exposure maths.
    """
    yf = _import_yfinance()
    resolved = YFinanceProvider.resolve_symbol(symbol)
    try:
        hist = yf.Ticker(resolved).history(period=period, interval="1d")
    except Exception:
        return None
    if hist is None or hist.empty:
        return None
    return pd.DataFrame(hist)


def moving_averages(symbol: str, windows: Tuple[int, ...] = (8, 21, 50, 200)) -> Dict[str, float]:
    """Simple moving averages of the daily close. Empty dict when history is unavailable."""
    hist = daily_history(symbol)
    if hist is None or "Close" not in hist:
        return {}
    close = hist["Close"].dropna()
    out: Dict[str, float] = {"last_close": float(close.iloc[-1])}
    for w in windows:
        if len(close) >= w:
            out[f"sma{w}"] = float(close.tail(w).mean())
    return out
