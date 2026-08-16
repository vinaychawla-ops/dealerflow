"""Providers, models, and validation. No network access — all against recorded fixtures.

The CBOE fixture is a real (trimmed) payload, so these tests exercise the production parser
against real-world messiness rather than an idealised mock.
"""

from __future__ import annotations

import datetime as dt
import json

import httpx
import pandas as pd
import pytest

from dealerflow.errors import (
    EmptyChainError,
    ProviderAuthError,
    ProviderError,
    ProviderUnavailableError,
    SymbolNotFoundError,
    ValidationError,
)
from dealerflow.models import CONTRACT_COLUMNS, ChainSnapshot, validate_contracts
from dealerflow.providers import available_providers, fetch_with_fallback, get_provider
from dealerflow.providers.base import parse_occ_symbol
from dealerflow.providers.cboe import CboeProvider
from dealerflow.providers.fixture import FixtureProvider, load_fixture


class TestOccSymbolParsing:
    @pytest.mark.parametrize(
        ("symbol", "expected"),
        [
            ("SPXW260819P05800000", ("SPXW", dt.date(2026, 8, 19), "P", 5800.0)),
            ("SPX260821C00200000", ("SPX", dt.date(2026, 8, 21), "C", 200.0)),
            ("SPY260814C00500000", ("SPY", dt.date(2026, 8, 14), "C", 500.0)),
            ("AAPL270115P00150000", ("AAPL", dt.date(2027, 1, 15), "P", 150.0)),
            ("A260918C00012500", ("A", dt.date(2026, 9, 18), "C", 12.5)),
        ],
    )
    def test_valid_symbols(self, symbol, expected) -> None:
        parsed = parse_occ_symbol(symbol)
        assert parsed is not None
        assert (parsed["root"], parsed["expiry"], parsed["opt_type"], parsed["strike"]) == expected

    @pytest.mark.parametrize(
        "symbol",
        [
            "",
            "SPY",
            "SPY260814X00500000",  # bad option type
            "SPY261332C00500000",  # impossible date
            "260814C00500000",  # no root
            "SPY26081C00500000",  # too short
            "SPYABCDEFC00500000",  # non-numeric date
        ],
    )
    def test_invalid_symbols_return_none(self, symbol) -> None:
        """One malformed row in a 30,000-row feed must be dropped, not fatal."""
        assert parse_occ_symbol(symbol) is None


class TestCboeParser:
    def test_fixture_parses_into_a_valid_snapshot(self, spy_snapshot) -> None:
        assert spy_snapshot.underlying == "SPY"
        assert spy_snapshot.spot > 0
        assert len(spy_snapshot.contracts) > 200
        assert spy_snapshot.as_of.tzinfo is not None
        assert set(spy_snapshot.contracts.columns) == set(CONTRACT_COLUMNS)

    def test_both_option_types_present(self, spy_snapshot) -> None:
        assert set(spy_snapshot.contracts["opt_type"].unique()) == {"C", "P"}

    def test_expiries_are_dates_not_timestamps(self, spy_snapshot) -> None:
        """Downstream date arithmetic depends on these being real ``datetime.date``."""
        assert all(type(e) is dt.date for e in spy_snapshot.contracts["expiry"])

    def test_zero_iv_rows_are_preserved_by_the_parser(self, spy_snapshot) -> None:
        """The parser must not filter — that decision belongs to the exposure engine."""
        assert int((spy_snapshot.contracts["iv"] <= 0).sum()) > 0

    def test_timestamp_is_interpreted_as_us_eastern(self) -> None:
        """CBOE publishes naive US/Eastern wall time; misreading it as UTC shifts DTE by 4h."""
        from dealerflow.providers.cboe import _parse_feed_timestamp

        parsed = _parse_feed_timestamp("2026-08-15 09:40:41")
        assert parsed.tzinfo is not None
        # 09:40 ET in August (EDT, UTC-4) == 13:40 UTC
        assert parsed.hour == 13
        assert parsed.minute == 40

    def test_malformed_timestamp_falls_back_without_raising(self) -> None:
        from dealerflow.providers.cboe import _parse_feed_timestamp

        assert _parse_feed_timestamp("not a date").tzinfo is not None
        assert _parse_feed_timestamp(None).tzinfo is not None

    def test_index_symbol_mapping(self) -> None:
        assert CboeProvider.resolve_symbol("SPX") == "_SPX"
        assert CboeProvider.resolve_symbol("spx") == "_SPX"
        assert CboeProvider.resolve_symbol("^VIX") == "_VIX"
        assert CboeProvider.resolve_symbol("_NDX") == "_NDX"
        assert CboeProvider.resolve_symbol("SPY") == "SPY"
        assert CboeProvider.resolve_symbol("QQQ") == "QQQ"

    def test_missing_data_block_raises_symbol_not_found(self, monkeypatch) -> None:
        provider = CboeProvider()
        monkeypatch.setattr(provider, "get_json", lambda url, **kw: {"timestamp": "x"})
        with pytest.raises(SymbolNotFoundError):
            provider.fetch_chain("NOPE")

    def test_empty_option_list_raises_empty_chain(self, monkeypatch) -> None:
        provider = CboeProvider()
        monkeypatch.setattr(
            provider,
            "get_json",
            lambda url, **kw: {
                "timestamp": "2026-08-15 09:40:41",
                "data": {"options": [], "current_price": 100.0},
            },
        )
        with pytest.raises(EmptyChainError):
            provider.fetch_chain("SPY")

    def test_unparseable_symbols_raise_rather_than_return_a_hollow_snapshot(
        self, monkeypatch
    ) -> None:
        provider = CboeProvider()
        monkeypatch.setattr(
            provider,
            "get_json",
            lambda url, **kw: {
                "timestamp": "2026-08-15 09:40:41",
                "data": {"current_price": 100.0, "options": [{"option": "GARBAGE"}]},
            },
        )
        with pytest.raises(EmptyChainError, match="none parsed"):
            provider.fetch_chain("SPY")


class TestHttpErrorTranslation:
    def _provider_returning(self, status: int) -> CboeProvider:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(status, json={"error": "nope"})

        client = httpx.Client(transport=httpx.MockTransport(handler))
        return CboeProvider(client=client, max_attempts=1)

    def test_404_is_symbol_not_found(self) -> None:
        with pytest.raises(SymbolNotFoundError):
            self._provider_returning(404).fetch_chain("NOPE")

    @pytest.mark.parametrize("status", [401, 403])
    def test_auth_errors(self, status) -> None:
        with pytest.raises(ProviderAuthError):
            self._provider_returning(status).fetch_chain("SPY")

    @pytest.mark.parametrize("status", [429, 500, 503])
    def test_transient_errors_are_provider_unavailable(self, status) -> None:
        with pytest.raises(ProviderUnavailableError):
            self._provider_returning(status).fetch_chain("SPY")

    def test_timeout_is_provider_unavailable(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.TimeoutException("too slow", request=request)

        client = httpx.Client(transport=httpx.MockTransport(handler))
        with pytest.raises(ProviderUnavailableError, match="timeout"):
            CboeProvider(client=client, max_attempts=1).fetch_chain("SPY")

    def test_non_json_response_is_provider_unavailable(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text="<html>maintenance</html>")

        client = httpx.Client(transport=httpx.MockTransport(handler))
        with pytest.raises(ProviderUnavailableError, match="not JSON"):
            CboeProvider(client=client, max_attempts=1).fetch_chain("SPY")

    def test_retries_then_succeeds(self) -> None:
        calls = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            if calls["n"] < 3:
                return httpx.Response(503)
            return httpx.Response(
                200,
                json={
                    "timestamp": "2026-08-15 09:40:41",
                    "data": {
                        "current_price": 100.0,
                        "options": [
                            {
                                "option": "SPY260918C00100000",
                                "open_interest": 10,
                                "iv": 0.2,
                                "volume": 1,
                                "bid": 1,
                                "ask": 2,
                                "delta": 0.5,
                                "gamma": 0.01,
                                "last_trade_price": 1.5,
                            }
                        ],
                    },
                },
            )

        client = httpx.Client(transport=httpx.MockTransport(handler))
        snapshot = CboeProvider(client=client, max_attempts=4).fetch_chain("SPY")
        assert calls["n"] == 3
        assert len(snapshot.contracts) == 1


class TestRegistryAndFallback:
    def test_available_providers(self) -> None:
        assert {"cboe", "yfinance", "tradier", "polygon", "fixture"} <= set(available_providers())

    def test_unknown_provider_raises(self) -> None:
        with pytest.raises(ProviderError, match="unknown provider"):
            get_provider("bloomberg")

    def test_tradier_without_token_raises_auth_error(self) -> None:
        with pytest.raises(ProviderAuthError, match="token"):
            get_provider("tradier", token=None)

    def test_polygon_without_key_raises_auth_error(self) -> None:
        with pytest.raises(ProviderAuthError, match="API key"):
            get_provider("polygon", api_key=None)

    def test_fallback_uses_the_second_provider_when_the_first_fails(self, fixtures_dir) -> None:
        snapshot = fetch_with_fallback(
            "SPY",
            ["polygon", "fixture"],
            provider_kwargs={
                "polygon": {"api_key": None},  # misconfigured -> skipped
                "fixture": {"path": fixtures_dir / "cboe_spy.json"},
            },
        )
        assert snapshot.source == "fixture"

    def test_fallback_raises_when_everything_fails(self) -> None:
        with pytest.raises(ProviderUnavailableError, match="all providers failed"):
            fetch_with_fallback("SPY", ["tradier"], provider_kwargs={"tradier": {"token": None}})

    def test_no_providers_configured(self) -> None:
        with pytest.raises(ProviderError, match="no providers configured"):
            fetch_with_fallback("SPY", [])


class TestFixtureProvider:
    def test_directory_lookup(self, fixtures_dir) -> None:
        provider = FixtureProvider(path=fixtures_dir)
        # cboe_spy.json is not named SPY.json, so a plain symbol lookup must fail cleanly
        with pytest.raises(ProviderError, match="no fixture"):
            provider.fetch_chain("SPY")

    def test_csv_with_meta_sidecar(self, sample_snapshot) -> None:
        assert sample_snapshot.underlying == "TEST"
        assert sample_snapshot.spot == 100.0
        assert len(sample_snapshot.contracts) == 20
        assert sample_snapshot.source == "fixture"

    def test_missing_file(self, tmp_path) -> None:
        with pytest.raises(ProviderError, match="not found"):
            load_fixture(tmp_path / "nope.json")

    def test_unsupported_extension(self, tmp_path) -> None:
        path = tmp_path / "chain.xlsx"
        path.write_text("x")
        with pytest.raises(ProviderError, match="unsupported fixture format"):
            load_fixture(path)

    def test_unrecognised_json(self, tmp_path) -> None:
        path = tmp_path / "weird.json"
        path.write_text(json.dumps({"hello": "world"}))
        with pytest.raises(ValidationError, match="unrecognised JSON"):
            load_fixture(path)

    def test_round_trip_of_the_export_format(self, tmp_path, sample_snapshot) -> None:
        frame = sample_snapshot.contracts.copy()
        frame["expiry"] = frame["expiry"].map(str)
        payload = {
            "underlying": "TEST",
            "spot": sample_snapshot.spot,
            "as_of": sample_snapshot.as_of.isoformat(),
            "source": "cboe",
            "contracts": frame.to_dict("records"),
        }
        path = tmp_path / "export.json"
        path.write_text(json.dumps(payload, default=str))
        restored = load_fixture(path)
        assert len(restored.contracts) == len(sample_snapshot.contracts)
        assert restored.spot == sample_snapshot.spot


class TestValidation:
    def test_missing_required_columns(self) -> None:
        with pytest.raises(ValidationError, match="missing required columns"):
            validate_contracts(pd.DataFrame({"strike": [100.0]}))

    def test_canonical_schema_is_produced(self) -> None:
        frame = validate_contracts(
            pd.DataFrame(
                {
                    "expiry": ["2026-09-18"],
                    "strike": [100.0],
                    "opt_type": ["call"],
                    "open_interest": [10],
                    "iv": [0.2],
                }
            )
        )
        assert set(frame.columns) == set(CONTRACT_COLUMNS)
        assert frame["opt_type"].iloc[0] == "C"
        assert frame["expiry"].iloc[0] == dt.date(2026, 9, 18)

    def test_strict_mode_raises_on_bad_rows(self) -> None:
        bad = pd.DataFrame(
            {
                "expiry": ["nonsense"],
                "strike": [100.0],
                "opt_type": ["C"],
                "open_interest": [1],
                "iv": [0.2],
            }
        )
        with pytest.raises(ValidationError, match="invalid expiry"):
            validate_contracts(bad, strict=True)

    def test_lenient_mode_drops_bad_rows(self) -> None:
        mixed = pd.DataFrame(
            {
                "expiry": ["2026-09-18", "nonsense", "2026-09-18"],
                "strike": [100.0, 100.0, -5.0],
                "opt_type": ["C", "C", "P"],
                "open_interest": [1, 1, 1],
                "iv": [0.2, 0.2, 0.2],
            }
        )
        frame = validate_contracts(mixed, strict=False)
        assert len(frame) == 1

    def test_missing_open_interest_becomes_zero(self) -> None:
        frame = validate_contracts(
            pd.DataFrame(
                {
                    "expiry": ["2026-09-18"],
                    "strike": [100.0],
                    "opt_type": ["C"],
                    "open_interest": [None],
                    "iv": [0.2],
                }
            )
        )
        assert frame["open_interest"].iloc[0] == 0.0

    def test_sorted_output(self) -> None:
        frame = validate_contracts(
            pd.DataFrame(
                {
                    "expiry": ["2026-10-16", "2026-09-18", "2026-09-18"],
                    "strike": [100.0, 110.0, 90.0],
                    "opt_type": ["C", "C", "C"],
                    "open_interest": [1, 1, 1],
                    "iv": [0.2, 0.2, 0.2],
                }
            )
        )
        assert list(frame["strike"]) == [90.0, 110.0, 100.0]


class TestChainSnapshot:
    def test_requires_timezone_aware_timestamp(self, sample_snapshot) -> None:
        with pytest.raises(ValidationError, match="timezone-aware"):
            ChainSnapshot(
                underlying="X",
                spot=100.0,
                as_of=dt.datetime(2026, 8, 15, 12, 0),
                source="test",
                contracts=sample_snapshot.contracts,
            )

    def test_requires_positive_spot(self, sample_snapshot) -> None:
        with pytest.raises(ValidationError, match="positive finite spot"):
            ChainSnapshot(
                underlying="X",
                spot=0.0,
                as_of=sample_snapshot.as_of,
                source="test",
                contracts=sample_snapshot.contracts,
            )

    def test_requires_source_provenance(self, sample_snapshot) -> None:
        with pytest.raises(ValidationError, match="source tag"):
            ChainSnapshot(
                underlying="X",
                spot=100.0,
                as_of=sample_snapshot.as_of,
                source="",
                contracts=sample_snapshot.contracts,
            )

    def test_rejects_empty_chain(self, sample_snapshot) -> None:
        with pytest.raises(EmptyChainError):
            ChainSnapshot(
                underlying="X",
                spot=100.0,
                as_of=sample_snapshot.as_of,
                source="test",
                contracts=sample_snapshot.contracts.iloc[0:0],
            )

    def test_dte_is_measured_from_the_snapshot_timestamp(self, sample_snapshot) -> None:
        expiry = sample_snapshot.expiries[0]
        dte = sample_snapshot.dte(expiry)
        expected_days = (expiry - sample_snapshot.trade_date()).days
        assert dte * 365.25 == pytest.approx(expected_days, abs=1.0)

    def test_dte_is_always_positive(self, sample_snapshot) -> None:
        """Floored rather than zero so Black-Scholes stays finite on expiration day."""
        assert sample_snapshot.dte(dt.date(1990, 1, 1)) > 0

    def test_filter_by_strike_window(self, spy_snapshot) -> None:
        narrowed = spy_snapshot.filter(strike_window=0.01)
        lo, hi = spy_snapshot.spot * 0.99, spy_snapshot.spot * 1.01
        assert narrowed.contracts["strike"].between(lo, hi).all()
        assert narrowed.source == spy_snapshot.source  # provenance survives filtering

    def test_filter_by_expiry(self, spy_snapshot) -> None:
        target = spy_snapshot.expiries[-1]
        narrowed = spy_snapshot.filter(expiries=[target])
        assert set(narrowed.contracts["expiry"].unique()) == {target}

    def test_describe_is_json_safe(self, spy_snapshot) -> None:
        json.dumps(spy_snapshot.describe())
