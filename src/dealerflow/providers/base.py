"""Provider protocol and shared HTTP plumbing.

A provider's only job is to return a validated :class:`~dealerflow.models.ChainSnapshot`.
All analytics are provider-agnostic, so adding a feed never touches the maths.

The one rule that must never be broken
--------------------------------------
**Never merge two providers' chains.** Open interest from CBOE and open interest from
yfinance are independent observations of different books at different times; summing or
averaging them produces a number that describes no real position. Providers are tried in
order and the *first* one that succeeds wins, whole. Every snapshot records which feed it
came from, and the store keeps sources separable so a day-over-day OI comparison can never
silently straddle two feeds.
"""

from __future__ import annotations

import datetime as dt
from typing import Any, Dict, Optional, Protocol, runtime_checkable

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from ..errors import ProviderUnavailableError
from ..models import ChainSnapshot

DEFAULT_TIMEOUT = 30.0
DEFAULT_USER_AGENT = "dealerflow/1.0 (+https://github.com/your-org/dealerflow) python-httpx"


@runtime_checkable
class ChainProvider(Protocol):
    """Everything dealerflow needs from a market-data source."""

    #: Short, stable identifier recorded on every snapshot (``cboe``, ``tradier``, ...).
    name: str

    def fetch_chain(self, underlying: str) -> ChainSnapshot:
        """Return a validated snapshot for ``underlying``.

        Raises
        ------
        ProviderUnavailableError
            Transport-level failure; the caller may fall back to another provider.
        SymbolNotFoundError
            The feed has no chain for this symbol; falling back is pointless for a
            genuinely unknown ticker but harmless.
        ProviderAuthError
            Credentials rejected. Callers should surface this, not silently fall back.
        """
        ...

    def fetch_spot(self, symbol: str) -> Optional[float]:
        """Return the last price for ``symbol``, or ``None`` if unsupported."""
        ...


class HttpProviderBase:
    """Shared HTTP client with retry, backoff, and consistent error translation.

    Subclasses implement :meth:`fetch_chain`. The client is created lazily and reused so a
    ``watch`` loop running for days does not leak connections.
    """

    name = "http"

    def __init__(
        self,
        *,
        timeout: float = DEFAULT_TIMEOUT,
        user_agent: str = DEFAULT_USER_AGENT,
        max_attempts: int = 3,
        client: Optional[httpx.Client] = None,
    ) -> None:
        self.timeout = timeout
        self.user_agent = user_agent
        self.max_attempts = max_attempts
        self._client = client
        self._owns_client = client is None

    # ------------------------------------------------------------------ client
    @property
    def client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(
                timeout=self.timeout,
                headers={"User-Agent": self.user_agent, "Accept": "application/json"},
                follow_redirects=True,
            )
        return self._client

    def close(self) -> None:
        if self._client is not None and self._owns_client:
            self._client.close()
            self._client = None

    def __enter__(self) -> HttpProviderBase:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # ------------------------------------------------------------------ fetching
    def get_json(self, url: str, **params: Any) -> Dict[str, Any]:
        """GET a URL and parse JSON, with retry on transient failures.

        Retries on timeouts, connection errors, and 5xx/429 responses with exponential
        backoff. Does **not** retry 4xx (other than 429) — a bad symbol will not fix itself
        and retrying wastes the user's rate limit.
        """

        @retry(
            stop=stop_after_attempt(self.max_attempts),
            wait=wait_exponential(multiplier=0.6, min=0.6, max=8.0),
            retry=retry_if_exception_type(ProviderUnavailableError),
            reraise=True,
        )
        def _attempt() -> Dict[str, Any]:
            try:
                response = self.client.get(url, params=params or None)
            except httpx.TimeoutException as exc:
                raise ProviderUnavailableError(f"{self.name}: timeout fetching {url}") from exc
            except httpx.HTTPError as exc:
                raise ProviderUnavailableError(f"{self.name}: transport error: {exc}") from exc

            if response.status_code == 429:
                raise ProviderUnavailableError(f"{self.name}: rate limited (429) on {url}")
            if response.status_code >= 500:
                raise ProviderUnavailableError(
                    f"{self.name}: server error {response.status_code} on {url}"
                )
            self.check_client_error(response, url)

            try:
                payload = response.json()
            except ValueError as exc:
                raise ProviderUnavailableError(
                    f"{self.name}: response from {url} was not JSON"
                ) from exc
            if not isinstance(payload, dict):
                raise ProviderUnavailableError(f"{self.name}: unexpected JSON shape from {url}")
            return payload

        return _attempt()

    def check_client_error(self, response: httpx.Response, url: str) -> None:
        """Translate 4xx responses into the right exception. Overridden per provider."""
        from ..errors import ProviderAuthError, SymbolNotFoundError

        if response.status_code in (401, 403):
            raise ProviderAuthError(
                f"{self.name}: credentials rejected ({response.status_code}) for {url}"
            )
        if response.status_code == 404:
            raise SymbolNotFoundError(f"{self.name}: not found (404): {url}")
        if response.status_code >= 400:
            raise ProviderUnavailableError(f"{self.name}: HTTP {response.status_code} on {url}")

    # ------------------------------------------------------------------ helpers
    def fetch_spot(self, symbol: str) -> Optional[float]:  # pragma: no cover - default
        return None


def parse_occ_symbol(symbol: str) -> Optional[Dict[str, Any]]:
    """Parse an OCC-style option symbol into its components.

    Format: ``ROOT`` + ``YYMMDD`` + ``C``/``P`` + strike in 1/1000ths, zero-padded to 8.

    >>> parse_occ_symbol("SPXW260819P05800000") == {
    ...     "root": "SPXW", "expiry": dt.date(2026, 8, 19), "opt_type": "P", "strike": 5800.0}
    True

    Returns ``None`` for anything that does not match, so a single malformed row in a
    30,000-row feed is dropped rather than aborting the fetch.
    """
    s = symbol.strip().upper()
    if len(s) < 16:
        return None
    tail = s[-15:]
    root = s[:-15]
    if not root or not tail[:6].isdigit() or not tail[7:].isdigit():
        return None
    opt_type = tail[6]
    if opt_type not in ("C", "P"):
        return None
    try:
        expiry = dt.datetime.strptime(tail[:6], "%y%m%d").date()
    except ValueError:
        return None
    strike = int(tail[7:]) / 1000.0
    if strike <= 0:
        return None
    return {"root": root, "expiry": expiry, "opt_type": opt_type, "strike": strike}
