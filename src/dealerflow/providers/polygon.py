"""Polygon.io provider — full-chain snapshots in one paginated call (requires an API key).

Polygon's options snapshot endpoint returns the entire chain including open interest,
implied volatility, and greeks, which makes it the most efficient paid option here: one
cursor-paginated request per underlying rather than one per expiry.

Configuration
-------------
Set ``DEALERFLOW_POLYGON_KEY`` and select ``--provider polygon``.

Notes
-----
* Index underlyings use the ``I:`` prefix (``I:SPX``, ``I:VIX``); equities and ETFs are bare.
* The options plan tier gates greeks and open interest — a Starter key returns rows without
  ``implied_volatility``, and those rows are dropped by the exposure engine (never imputed),
  so a thin result usually means a plan limitation rather than a bug. Check
  ``report.excluded``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd

from ..errors import EmptyChainError, ProviderAuthError, SymbolNotFoundError
from ..marketcal import now_utc
from ..models import ChainSnapshot, validate_contracts
from .base import HttpProviderBase, parse_occ_symbol

__all__ = ["PolygonProvider"]

BASE = "https://api.polygon.io"

INDEX_SYMBOLS = {"SPX", "VIX", "NDX", "RUT", "XSP", "DJX", "OEX"}


class PolygonProvider(HttpProviderBase):
    """Full-chain option snapshots from Polygon.io."""

    name = "polygon"

    def __init__(
        self,
        api_key: Optional[str] = None,
        *,
        max_pages: int = 40,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if not api_key:
            raise ProviderAuthError(
                "Polygon requires an API key. Set DEALERFLOW_POLYGON_KEY in your "
                "environment or .env file."
            )
        self.api_key = api_key
        #: Each page holds 250 contracts; 40 pages covers a 10,000-contract chain.
        self.max_pages = max_pages

    @staticmethod
    def resolve_symbol(underlying: str) -> str:
        key = underlying.strip().upper().lstrip("^").lstrip("_")
        return f"I:{key}" if key in INDEX_SYMBOLS else key

    def fetch_chain(self, underlying: str) -> ChainSnapshot:
        symbol = self.resolve_symbol(underlying)
        url = f"{BASE}/v3/snapshot/options/{symbol}"
        rows: List[Dict[str, Any]] = []
        spot: Optional[float] = None
        cursor: Optional[str] = None

        for _ in range(self.max_pages):
            params: Dict[str, Any] = {"apiKey": self.api_key, "limit": 250}
            if cursor:
                params["cursor"] = cursor
            payload = self.get_json(url, **params)
            results = payload.get("results") or []
            if not results and not rows:
                raise SymbolNotFoundError(f"polygon: no chain returned for {underlying}")

            for row in results:
                details = row.get("details") or {}
                greeks = row.get("greeks") or {}
                quote = row.get("last_quote") or {}
                trade = row.get("last_trade") or {}
                underlying_block = row.get("underlying_asset") or {}
                if spot is None:
                    spot = _positive_float(underlying_block.get("price"))

                ticker = details.get("ticker") or ""
                parsed = parse_occ_symbol(str(ticker).replace("O:", ""))
                expiry = details.get("expiration_date") or (parsed or {}).get("expiry")
                strike = details.get("strike_price") or (parsed or {}).get("strike")
                contract_type = str(
                    details.get("contract_type") or (parsed or {}).get("opt_type") or ""
                )
                rows.append(
                    {
                        "contract_symbol": ticker,
                        "expiry": expiry,
                        "strike": strike,
                        "opt_type": "C" if contract_type.lower().startswith("c") else "P",
                        "open_interest": row.get("open_interest"),
                        "volume": (row.get("day") or {}).get("volume"),
                        "iv": row.get("implied_volatility"),
                        "bid": quote.get("bid"),
                        "ask": quote.get("ask"),
                        "last": trade.get("price"),
                        "vendor_delta": greeks.get("delta"),
                        "vendor_gamma": greeks.get("gamma"),
                    }
                )

            cursor = _cursor_from(payload.get("next_url"))
            if not cursor:
                break

        if not rows:
            raise EmptyChainError(f"polygon: no option rows for {underlying}")
        if spot is None:
            spot = self.fetch_spot(underlying)
        if spot is None:
            raise EmptyChainError(f"polygon: no usable underlying price for {underlying}")

        contracts = validate_contracts(pd.DataFrame(rows), strict=False)
        return ChainSnapshot(
            underlying=underlying.strip().upper(),
            spot=spot,
            as_of=now_utc(),
            source=self.name,
            contracts=contracts,
            meta={"provider_symbol": symbol, "raw_rows": len(rows)},
        )

    def fetch_spot(self, symbol: str) -> Optional[float]:
        resolved = self.resolve_symbol(symbol)
        if resolved.startswith("I:"):
            payload = self.get_json(
                f"{BASE}/v3/snapshot/indices", **{"ticker": resolved, "apiKey": self.api_key}
            )
            results = payload.get("results") or []
            return _positive_float(results[0].get("value")) if results else None
        payload = self.get_json(
            f"{BASE}/v2/snapshot/locale/us/markets/stocks/tickers/{resolved}",
            apiKey=self.api_key,
        )
        ticker = payload.get("ticker") or {}
        day = ticker.get("day") or {}
        prev = ticker.get("prevDay") or {}
        for value in (day.get("c"), prev.get("c")):
            out = _positive_float(value)
            if out is not None:
                return out
        return None


def _positive_float(value: Any) -> Optional[float]:
    """Coerce to a positive float, or ``None``. Polygon omits fields by plan tier."""
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out > 0 else None


def _cursor_from(next_url: Any) -> Optional[str]:
    """Extract the ``cursor`` query parameter from Polygon's ``next_url``."""
    if not isinstance(next_url, str) or "cursor=" not in next_url:
        return None
    return next_url.split("cursor=", 1)[1].split("&", 1)[0]
