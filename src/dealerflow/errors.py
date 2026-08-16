"""Exception hierarchy for dealerflow.

Every error raised deliberately by this package inherits from :class:`DealerflowError`,
so callers can catch the whole family with one ``except`` clause. The CLI maps these to
clean one-line messages and non-zero exit codes instead of tracebacks.
"""

from __future__ import annotations


class DealerflowError(Exception):
    """Base class for all dealerflow errors."""


# --------------------------------------------------------------------------- data
class ProviderError(DealerflowError):
    """A market-data provider failed in a way we cannot recover from."""


class ProviderUnavailableError(ProviderError):
    """Provider is reachable-but-broken or offline (HTTP error, timeout, DNS).

    This is the error that triggers fallback to the next configured provider.
    """


class ProviderAuthError(ProviderError):
    """Provider rejected our credentials. Never retried, never fallen back from silently."""


class SymbolNotFoundError(ProviderError):
    """The provider has no chain for the requested underlying."""


class EmptyChainError(ProviderError):
    """A chain was returned but contained no usable contracts after validation."""


# --------------------------------------------------------------------------- model
class ValidationError(DealerflowError):
    """Input data violated an invariant this package depends on."""


class InsufficientDataError(DealerflowError):
    """Not enough data to compute the requested analytic (e.g. no ATM strikes)."""


# --------------------------------------------------------------------------- infra
class StoreError(DealerflowError):
    """The snapshot store could not be read or written."""


class ConfigError(DealerflowError):
    """Configuration file or environment is invalid."""


class NotifierError(DealerflowError):
    """An alert notifier failed to deliver."""
