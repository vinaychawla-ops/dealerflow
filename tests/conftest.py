"""Shared fixtures. No test in this suite touches the network.

The two data fixtures serve different purposes:

``spy_snapshot``
    A real, trimmed CBOE payload (324 contracts, 3 front expiries). Exercises the production
    parser against real-world quirks: ``iv = 0`` on deep ITM rows, mixed roots (SPY/SPYW),
    zero-OI contracts, and CBOE's US/Eastern timestamp format.

``sample_snapshot``
    A hand-built, fully deterministic 20-contract chain with round numbers. Used where a test
    needs exact expected values rather than "is this plausible".
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pytest

from dealerflow.config import Settings
from dealerflow.exposure import ExposureConfig, compute_exposures
from dealerflow.models import ChainSnapshot
from dealerflow.providers.fixture import load_fixture

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def fixtures_dir() -> Path:
    return FIXTURES


@pytest.fixture
def spy_snapshot() -> ChainSnapshot:
    """Real trimmed CBOE SPY chain, parsed through the production CBOE parser."""
    return load_fixture(FIXTURES / "cboe_spy.json", underlying="SPY")


@pytest.fixture
def sample_snapshot() -> ChainSnapshot:
    """Deterministic synthetic chain: spot 100, strikes 90-110, two expiries."""
    return load_fixture(FIXTURES / "sample_chain.csv", underlying="TEST")


@pytest.fixture
def exposure_config() -> ExposureConfig:
    """Wide-open config so fixtures are not filtered away by the production defaults."""
    return ExposureConfig(
        rate=0.04,
        div_yield=0.013,
        max_dte=None,
        strike_window=None,
        min_open_interest=0.0,
    )


@pytest.fixture
def spy_report(spy_snapshot: ChainSnapshot, exposure_config: ExposureConfig):
    return compute_exposures(spy_snapshot, config=exposure_config)


@pytest.fixture
def sample_report(sample_snapshot: ChainSnapshot, exposure_config: ExposureConfig):
    return compute_exposures(sample_snapshot, config=exposure_config)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Settings pointed entirely at a temp directory, with no alerting configured."""
    return Settings(
        watchlist=["SPY"],
        providers=["cboe"],
        store_path=tmp_path / "test.db",
        parquet_dir=None,
        alerts_file=None,
        notifiers=[],
    )


@pytest.fixture
def reference_date() -> dt.date:
    """A date inside the August 2026 expiration run-up (VIX exp Aug 19, OpEx Aug 21)."""
    return dt.date(2026, 8, 15)
