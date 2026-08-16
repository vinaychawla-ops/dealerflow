"""CBOE delayed-quotes provider — the default, and free with no API key.

Endpoints (public CDN, no authentication)
-----------------------------------------
``https://cdn.cboe.com/api/global/delayed_quotes/options/{SYMBOL}.json``
    Full option chain: open interest, implied vol, bid/ask, volume, and CBOE's own greeks.
``https://cdn.cboe.com/api/global/delayed_quotes/quotes/{SYMBOL}.json``
    Index/equity quote — used for the underlying spot and for VIX.

Index symbols carry a leading underscore (``_SPX``, ``_VIX``, ``_NDX``, ``_RUT``, ``_XSP``);
equities and ETFs use the bare ticker (``SPY``, ``QQQ``, ``IWM``). The mapping is handled
here so callers always use the plain ticker.

What you get and what you don't
-------------------------------
* Open interest is **exchange official, for the prior session** — the same T+1 number every
  vendor uses. Intraday it pairs yesterday's positioning with today's spot and IV, which is
  correct practice but means the freshest positioning changes are invisible until tomorrow.
* Quotes are **delayed ~15 minutes**. For regime and cycle analysis this is immaterial. For
  0DTE intraday trading it is not — use a real-time provider if that is your use case.
* The SPX chain includes both AM-settled monthlies (root ``SPX``) and PM-settled weeklies
  (root ``SPXW``) in a single payload. Both are kept: they are the same book to a dealer.
* Deep-ITM rows frequently publish ``iv = 0``. Those rows are preserved by the parser and
  excluded downstream by the exposure engine. IV is **never** imputed.
"""

from __future__ import annotations

import datetime as dt
from typing import Any, Dict, List, Optional

import pandas as pd

from ..errors import EmptyChainError, SymbolNotFoundError
from ..marketcal import UTC, to_utc
from ..models import ChainSnapshot, validate_contracts
from .base import HttpProviderBase, parse_occ_symbol

__all__ = ["CBOE_INDEX_SYMBOLS", "CboeProvider"]

BASE = "https://cdn.cboe.com/api/global/delayed_quotes"

#: Underlyings CBOE exposes as indices (leading underscore in the URL).
CBOE_INDEX_SYMBOLS = {
    "SPX": "_SPX",
    "SPXW": "_SPX",
    "VIX": "_VIX",
    "NDX": "_NDX",
    "RUT": "_RUT",
    "XSP": "_XSP",
    "DJX": "_DJX",
    "OEX": "_OEX",
    "XEO": "_XEO",
    "MXEA": "_MXEA",
    "MXEF": "_MXEF",
    "VVIX": "_VVIX",
}


class CboeProvider(HttpProviderBase):
    """Free, delayed CBOE chains. The default provider."""

    name = "cboe"

    @staticmethod
    def resolve_symbol(underlying: str) -> str:
        """Map a plain ticker to CBOE's symbology."""
        key = underlying.strip().upper().lstrip("^").lstrip("_")
        return CBOE_INDEX_SYMBOLS.get(key, key)

    # ------------------------------------------------------------------ chain
    def fetch_chain(self, underlying: str) -> ChainSnapshot:
        symbol = self.resolve_symbol(underlying)
        url = f"{BASE}/options/{symbol}.json"
        payload = self.get_json(url)

        data = payload.get("data")
        if not isinstance(data, dict):
            raise SymbolNotFoundError(f"cboe: no data block for {underlying} ({symbol})")

        options = data.get("options") or []
        if not options:
            raise EmptyChainError(f"cboe: empty option list for {underlying} ({symbol})")

        spot = _first_positive(
            data.get("current_price"),
            data.get("close"),
            data.get("prev_day_close"),
        )
        if spot is None:
            raise EmptyChainError(f"cboe: no usable underlying price for {underlying}")

        as_of = _parse_feed_timestamp(payload.get("timestamp"))
        frame = self._parse_options(options)
        if frame.empty:
            raise EmptyChainError(
                f"cboe: {len(options)} rows returned for {underlying} but none parsed into "
                "valid contracts (unexpected symbol format?)"
            )

        contracts = validate_contracts(frame, strict=False)

        meta: Dict[str, Any] = {
            "provider_symbol": symbol,
            "feed_timestamp": payload.get("timestamp"),
            "security_type": data.get("security_type"),
            "iv30": data.get("iv30"),
            "prev_day_close": data.get("prev_day_close"),
            "price_change_percent": data.get("price_change_percent"),
            "raw_rows": len(options),
            "parsed_rows": len(contracts),
            "delay_note": "CBOE delayed quotes (~15 min); open interest is prior-session official",
            "url": url,
        }

        return ChainSnapshot(
            underlying=underlying.strip().upper(),
            spot=spot,
            as_of=as_of,
            source=self.name,
            contracts=contracts,
            meta=meta,
        )

    @staticmethod
    def _parse_options(options: List[Dict[str, Any]]) -> pd.DataFrame:
        """Turn CBOE's option list into a raw contract frame.

        Expiry, strike and type are parsed out of the OCC symbol because the feed does not
        publish them as separate fields.
        """
        rows: List[Dict[str, Any]] = []
        for row in options:
            symbol = row.get("option")
            if not isinstance(symbol, str):
                continue
            parsed = parse_occ_symbol(symbol)
            if parsed is None:
                continue
            rows.append(
                {
                    "contract_symbol": symbol,
                    "expiry": parsed["expiry"],
                    "strike": parsed["strike"],
                    "opt_type": parsed["opt_type"],
                    "open_interest": row.get("open_interest"),
                    "volume": row.get("volume"),
                    "iv": row.get("iv"),
                    "bid": row.get("bid"),
                    "ask": row.get("ask"),
                    "last": row.get("last_trade_price"),
                    "vendor_delta": row.get("delta"),
                    "vendor_gamma": row.get("gamma"),
                }
            )
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------ quotes
    def fetch_spot(self, symbol: str) -> Optional[float]:
        """Last price for an index or equity via the quotes endpoint."""
        resolved = self.resolve_symbol(symbol)
        try:
            payload = self.get_json(f"{BASE}/quotes/{resolved}.json")
        except (SymbolNotFoundError, EmptyChainError):
            return None
        data = payload.get("data")
        if not isinstance(data, dict):
            return None
        return _first_positive(data.get("current_price"), data.get("close"))

    def fetch_vix(self) -> Optional[float]:
        """Current VIX index level. Convenience wrapper used by the regime layer."""
        return self.fetch_spot("VIX")


def _first_positive(*values: Any) -> Optional[float]:
    for v in values:
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if f > 0:
            return f
    return None


def _parse_feed_timestamp(raw: Any) -> dt.datetime:
    """Parse CBOE's ``"YYYY-MM-DD HH:MM:SS"`` timestamp, which is US/Eastern wall time.

    Falls back to the current UTC time if the field is missing or malformed — the snapshot
    would otherwise be unusable, and a slightly-off timestamp is better than no snapshot.
    """
    from ..marketcal import now_utc

    if isinstance(raw, str):
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
            try:
                naive = dt.datetime.strptime(raw.strip(), fmt)
            except ValueError:
                continue
            return to_utc(naive)  # naive input is treated as US/Eastern
        try:
            parsed = dt.datetime.fromisoformat(raw.strip())
        except ValueError:
            return now_utc()
        return parsed.astimezone(UTC) if parsed.tzinfo else to_utc(parsed)
    return now_utc()
