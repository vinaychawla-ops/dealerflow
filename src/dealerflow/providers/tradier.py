"""Tradier provider — real-time chains with greeks (requires an API token).

Tradier's market-data API is the cheapest realistic route to *real-time* index option
chains with implied vol. A brokerage account gives production access; sandbox tokens work
against ``sandbox.tradier.com`` with delayed data.

Configuration
-------------
Set ``DEALERFLOW_TRADIER_TOKEN`` in the environment (or ``.env``) and select the provider
with ``--provider tradier`` or by putting ``tradier`` first in ``providers`` in
``config.yaml``.

Notes
-----
* One HTTP request per expiry, so the ``max_expiries`` cap matters for SPX. The front of
  the curve is where flow-relevant open interest lives.
* Tradier publishes its own greeks (``greeks.mid_iv`` etc.). We take **implied vol** from
  the feed and compute greeks ourselves, for the consistency reasons in
  :mod:`dealerflow.greeks`.
* Index roots are unprefixed (``SPX``, ``VIX``, ``NDX``, ``RUT``).
"""

from __future__ import annotations

import datetime as dt
from typing import Any, Dict, List, Optional

import pandas as pd

from ..errors import EmptyChainError, ProviderAuthError, SymbolNotFoundError
from ..marketcal import now_utc
from ..models import ChainSnapshot, validate_contracts
from .base import HttpProviderBase

__all__ = ["TradierProvider"]

PRODUCTION_BASE = "https://api.tradier.com/v1"
SANDBOX_BASE = "https://sandbox.tradier.com/v1"


class TradierProvider(HttpProviderBase):
    """Real-time option chains from Tradier."""

    name = "tradier"

    def __init__(
        self,
        token: Optional[str] = None,
        *,
        sandbox: bool = False,
        max_expiries: int = 10,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if not token:
            raise ProviderAuthError(
                "Tradier requires an API token. Set DEALERFLOW_TRADIER_TOKEN in your "
                "environment or .env file."
            )
        self.token = token
        self.base = SANDBOX_BASE if sandbox else PRODUCTION_BASE
        self.max_expiries = max_expiries

    @property
    def client(self) -> Any:
        client = super().client
        client.headers["Authorization"] = f"Bearer {self.token}"
        return client

    def _expirations(self, symbol: str) -> List[dt.date]:
        payload = self.get_json(
            f"{self.base}/markets/options/expirations",
            symbol=symbol,
            includeAllRoots="true",
            strikes="false",
        )
        block = (payload.get("expirations") or {}).get("date") or []
        if isinstance(block, str):
            block = [block]
        out: List[dt.date] = []
        for raw in block:
            try:
                out.append(dt.datetime.strptime(str(raw), "%Y-%m-%d").date())
            except ValueError:
                continue
        return sorted(out)

    def fetch_chain(self, underlying: str) -> ChainSnapshot:
        symbol = underlying.strip().upper().lstrip("^").lstrip("_")
        expiries = self._expirations(symbol)
        if not expiries:
            raise SymbolNotFoundError(f"tradier: no expirations for {symbol}")

        spot = self.fetch_spot(symbol)
        if spot is None:
            raise EmptyChainError(f"tradier: no usable spot for {symbol}")

        frames: List[pd.DataFrame] = []
        for expiry in expiries[: self.max_expiries]:
            payload = self.get_json(
                f"{self.base}/markets/options/chains",
                symbol=symbol,
                expiration=expiry.isoformat(),
                greeks="true",
            )
            options = (payload.get("options") or {}).get("option") or []
            if isinstance(options, dict):
                options = [options]
            rows: List[Dict[str, Any]] = []
            for row in options:
                greeks = row.get("greeks") or {}
                rows.append(
                    {
                        "contract_symbol": row.get("symbol"),
                        "expiry": expiry,
                        "strike": row.get("strike"),
                        "opt_type": "C"
                        if str(row.get("option_type", "")).lower().startswith("c")
                        else "P",
                        "open_interest": row.get("open_interest"),
                        "volume": row.get("volume"),
                        "iv": greeks.get("mid_iv") or greeks.get("smv_vol"),
                        "bid": row.get("bid"),
                        "ask": row.get("ask"),
                        "last": row.get("last"),
                        "vendor_delta": greeks.get("delta"),
                        "vendor_gamma": greeks.get("gamma"),
                    }
                )
            if rows:
                frames.append(pd.DataFrame(rows))

        if not frames:
            raise EmptyChainError(f"tradier: no option rows returned for {symbol}")

        contracts = validate_contracts(pd.concat(frames, ignore_index=True), strict=False)
        return ChainSnapshot(
            underlying=symbol,
            spot=spot,
            as_of=now_utc(),
            source=self.name,
            contracts=contracts,
            meta={
                "provider_symbol": symbol,
                "expiries_fetched": len(expiries[: self.max_expiries]),
                "expiries_available": len(expiries),
                "base_url": self.base,
            },
        )

    def fetch_spot(self, symbol: str) -> Optional[float]:
        payload = self.get_json(f"{self.base}/markets/quotes", symbols=symbol)
        quotes = (payload.get("quotes") or {}).get("quote")
        if isinstance(quotes, list):
            quotes = quotes[0] if quotes else None
        if not isinstance(quotes, dict):
            return None
        for key in ("last", "close", "prevclose"):
            try:
                value = float(quotes.get(key))  # type: ignore[arg-type]
            except (TypeError, ValueError):
                continue
            if value > 0:
                return value
        return None
