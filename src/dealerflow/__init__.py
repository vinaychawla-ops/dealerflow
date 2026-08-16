"""dealerflow — dealer hedging-flow monitoring for equity index options.

Quick start
-----------
>>> from dealerflow import analyze                    # doctest: +SKIP
>>> result = analyze("SPX")                           # doctest: +SKIP
>>> print(result.headline())                          # doctest: +SKIP
>>> print(result.regime.narrative())                  # doctest: +SKIP

Computes dealer-signed GEX / VEX / CHEX / DEX from an option chain, locates the structural
levels those exposures imply, projects the mechanical hedging flow from time decay and vol
changes, and reads all of it against the VIX / SPX expiration cycle.

See ``README.md`` for concepts and the CLI, ``AGENTS.md`` for module contracts.
"""

from __future__ import annotations

__version__ = "1.0.0"

from .analysis import AnalysisResult, analyze, analyze_snapshot, cycle_today, fetch_snapshot
from .config import Settings, load_settings
from .errors import DealerflowError, InsufficientDataError, ProviderError, StoreError
from .expirations import cycle_context, expiration_calendar, next_spx_monthly, next_vix_expiry
from .exposure import ExposureConfig, ExposureReport, compute_exposures, hedge_flow
from .flows import project_charm_decay, vanna_scenarios
from .greeks import bs_charm, bs_delta, bs_gamma, bs_greeks, bs_vanna, bs_vega
from .levels import KeyLevels, compute_levels
from .models import (
    INVERTED_CONVENTION,
    STANDARD_CONVENTION,
    ChainSnapshot,
    DealerConvention,
)
from .regime import RegimeRead, classify_regime
from .store import SnapshotStore
from .strategy import (
    StrategyCandidate,
    StrategyConfig,
    payoff_curve,
    recommend_strategies,
)
from .termstructure import TermStructure, compute_term_structure

# Grouped by role rather than alphabetised: this is the package's front door and the
# grouping is the documentation. noqa keeps ruff from flattening it.
__all__ = [  # noqa: RUF022
    "__version__",
    # orchestration
    "analyze",
    "analyze_snapshot",
    "fetch_snapshot",
    "cycle_today",
    "AnalysisResult",
    # config
    "Settings",
    "load_settings",
    # core types
    "ChainSnapshot",
    "DealerConvention",
    "STANDARD_CONVENTION",
    "INVERTED_CONVENTION",
    # analytics
    "compute_exposures",
    "ExposureConfig",
    "ExposureReport",
    "hedge_flow",
    "compute_levels",
    "KeyLevels",
    "project_charm_decay",
    "vanna_scenarios",
    "compute_term_structure",
    "TermStructure",
    "classify_regime",
    "RegimeRead",
    # greeks
    "bs_delta",
    "bs_gamma",
    "bs_vega",
    "bs_vanna",
    "bs_charm",
    "bs_greeks",
    # calendar
    "cycle_context",
    "expiration_calendar",
    "next_vix_expiry",
    "next_spx_monthly",
    # strategy expressions
    "recommend_strategies",
    "StrategyCandidate",
    "StrategyConfig",
    "payoff_curve",
    # storage
    "SnapshotStore",
    # errors
    "DealerflowError",
    "ProviderError",
    "StoreError",
    "InsufficientDataError",
]
