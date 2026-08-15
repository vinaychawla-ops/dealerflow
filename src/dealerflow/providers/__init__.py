"""Provider registry and ordered-fallback fetching.

Usage
-----
>>> from dealerflow.providers import get_provider, fetch_with_fallback
>>> snap = fetch_with_fallback("SPX", ["cboe", "yfinance"])   # doctest: +SKIP

Adding a provider
-----------------
1. Implement a class satisfying :class:`~dealerflow.providers.base.ChainProvider`
   (subclass :class:`~dealerflow.providers.base.HttpProviderBase` for the HTTP plumbing).
2. Register it in :data:`PROVIDER_FACTORIES` below.
3. Add a recorded-response fixture under ``tests/fixtures/`` and a parser test.

No analytics code changes. See ``AGENTS.md`` for the full recipe.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence

from ..errors import ProviderAuthError, ProviderError, ProviderUnavailableError
from ..logging_setup import get_logger
from ..models import ChainSnapshot
from .base import ChainProvider, HttpProviderBase, parse_occ_symbol
from .cboe import CboeProvider
from .fixture import FixtureProvider

__all__ = [
    "PROVIDER_FACTORIES",
    "CboeProvider",
    "ChainProvider",
    "FixtureProvider",
    "HttpProviderBase",
    "available_providers",
    "fetch_with_fallback",
    "get_provider",
    "parse_occ_symbol",
]

log = get_logger(__name__)


def _make_cboe(**kwargs: Any) -> ChainProvider:
    kwargs.pop("token", None)
    kwargs.pop("api_key", None)
    return CboeProvider(**kwargs)


def _make_yfinance(**kwargs: Any) -> ChainProvider:
    from .yfinance_provider import YFinanceProvider

    return YFinanceProvider(max_expiries=int(kwargs.get("max_expiries", 12)))


def _make_tradier(**kwargs: Any) -> ChainProvider:
    from .tradier import TradierProvider

    return TradierProvider(
        token=kwargs.get("token"),
        sandbox=bool(kwargs.get("sandbox", False)),
        max_expiries=int(kwargs.get("max_expiries", 10)),
    )


def _make_polygon(**kwargs: Any) -> ChainProvider:
    from .polygon import PolygonProvider

    return PolygonProvider(api_key=kwargs.get("api_key"))


def _make_fixture(**kwargs: Any) -> ChainProvider:
    return FixtureProvider(path=kwargs.get("path"))


#: Name -> factory. Factories are lazy so optional dependencies are only imported on use.
PROVIDER_FACTORIES: Dict[str, Callable[..., ChainProvider]] = {
    "cboe": _make_cboe,
    "yfinance": _make_yfinance,
    "tradier": _make_tradier,
    "polygon": _make_polygon,
    "fixture": _make_fixture,
}


def available_providers() -> List[str]:
    """Names of all registered providers."""
    return sorted(PROVIDER_FACTORIES)


def get_provider(name: str, **kwargs: Any) -> ChainProvider:
    """Instantiate a provider by name.

    Raises
    ------
    ProviderError
        If ``name`` is not registered.
    """
    key = name.strip().lower()
    factory = PROVIDER_FACTORIES.get(key)
    if factory is None:
        raise ProviderError(
            f"unknown provider {name!r}. Available: {', '.join(available_providers())}"
        )
    return factory(**kwargs)


def fetch_with_fallback(
    underlying: str,
    providers: Sequence[str],
    *,
    provider_kwargs: Optional[Dict[str, Dict[str, Any]]] = None,
) -> ChainSnapshot:
    """Try each provider in order and return the first successful snapshot.

    The returned snapshot is whole and single-sourced — chains from different providers are
    never combined (see :mod:`dealerflow.providers.base` for why).

    An authentication failure is **not** swallowed as a fallback candidate: if you
    configured a paid provider and its key is wrong, you want to hear about it rather than
    silently receive delayed free data that looks fine.

    Raises
    ------
    ProviderUnavailableError
        If every provider failed. The message lists each failure.
    """
    if not providers:
        raise ProviderError("no providers configured")

    provider_kwargs = provider_kwargs or {}
    failures: List[str] = []

    for name in providers:
        try:
            provider = get_provider(name, **provider_kwargs.get(name, {}))
        except ProviderAuthError as exc:
            log.error("provider %s is misconfigured: %s", name, exc)
            failures.append(f"{name}: {exc}")
            continue
        except ProviderError as exc:
            failures.append(f"{name}: {exc}")
            continue

        try:
            snapshot = provider.fetch_chain(underlying)
        except ProviderAuthError:
            raise
        except ProviderError as exc:
            log.warning("provider %s failed for %s: %s", name, underlying, exc)
            failures.append(f"{name}: {exc}")
            continue
        finally:
            close = getattr(provider, "close", None)
            if callable(close) and name != "fixture":
                close()

        log.info(
            "fetched %s from %s: %d contracts, spot %.2f",
            underlying,
            snapshot.source,
            len(snapshot.contracts),
            snapshot.spot,
        )
        return snapshot

    raise ProviderUnavailableError(
        f"all providers failed for {underlying}:\n  " + "\n  ".join(failures)
    )
