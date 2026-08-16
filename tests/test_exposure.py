"""Exposure engine: unit conventions, dealer signs, filtering, and aggregation.

The most valuable tests here are the ones that pin the **unit conventions**. A sign or
scaling error in this module does not crash anything — it silently produces plausible-looking
numbers that are wrong by a factor of 100 or point the wrong way, which is far worse.
"""

from __future__ import annotations

import numpy as np
import pytest

from dealerflow.errors import InsufficientDataError
from dealerflow.exposure import EXPOSURE_COLUMNS, ExposureConfig, compute_exposures, hedge_flow
from dealerflow.greeks import DAYS_PER_YEAR, bs_charm, bs_gamma, bs_vanna
from dealerflow.models import INVERTED_CONVENTION, STANDARD_CONVENTION, DealerConvention


class TestUnitConventions:
    """Recompute one contract's exposures by hand and demand an exact match."""

    def test_gex_formula_for_a_single_contract(self, sample_snapshot, exposure_config) -> None:
        report = compute_exposures(sample_snapshot, config=exposure_config)
        row = report.contracts.iloc[0]
        gamma = float(
            bs_gamma(
                sample_snapshot.spot,
                row["strike"],
                row["tte"],
                row["iv"],
                exposure_config.rate,
                exposure_config.div_yield,
            )
        )
        expected = (
            row["dealer_sign"]
            * gamma
            * row["open_interest"]
            * exposure_config.contract_multiplier
            * sample_snapshot.spot**2
            * 0.01
        )
        assert row["gex"] == pytest.approx(expected, rel=1e-12)

    def test_vex_formula_uses_one_vol_point(self, sample_snapshot, exposure_config) -> None:
        """VEX must be per 1 vol POINT, i.e. vanna (per 1.00 vol) scaled by 0.01."""
        report = compute_exposures(sample_snapshot, config=exposure_config)
        row = report.contracts.iloc[0]
        vanna = float(
            bs_vanna(
                sample_snapshot.spot,
                row["strike"],
                row["tte"],
                row["iv"],
                exposure_config.rate,
                exposure_config.div_yield,
            )
        )
        expected = (
            row["dealer_sign"]
            * vanna
            * row["open_interest"]
            * exposure_config.contract_multiplier
            * sample_snapshot.spot
            * 0.01
        )
        assert row["vex"] == pytest.approx(expected, rel=1e-12)

    def test_chex_formula_is_per_calendar_day(self, sample_snapshot, exposure_config) -> None:
        """CHEX must be per DAY, i.e. annual charm divided by 365.25."""
        report = compute_exposures(sample_snapshot, config=exposure_config)
        row = report.contracts.iloc[0]
        charm = float(
            bs_charm(
                sample_snapshot.spot,
                row["strike"],
                row["tte"],
                row["iv"],
                exposure_config.rate,
                exposure_config.div_yield,
                row["opt_type"],
            )
        )
        expected = (
            row["dealer_sign"]
            * charm
            * row["open_interest"]
            * exposure_config.contract_multiplier
            * sample_snapshot.spot
            / DAYS_PER_YEAR
        )
        assert row["chex"] == pytest.approx(expected, rel=1e-12)

    def test_dex_is_plain_dollar_delta(self, sample_snapshot, exposure_config) -> None:
        report = compute_exposures(sample_snapshot, config=exposure_config)
        row = report.contracts.iloc[0]
        expected = (
            row["dealer_sign"]
            * row["delta"]
            * row["open_interest"]
            * exposure_config.contract_multiplier
            * sample_snapshot.spot
        )
        assert row["dex"] == pytest.approx(expected, rel=1e-12)

    def test_gex_scale_is_a_one_percent_move_not_a_one_dollar_move(
        self, sample_snapshot, exposure_config
    ) -> None:
        """Guards the 0.01: without it GEX would be ~100x too large."""
        report = compute_exposures(sample_snapshot, config=exposure_config)
        row = report.contracts.iloc[0]
        gamma = float(
            bs_gamma(
                sample_snapshot.spot,
                row["strike"],
                row["tte"],
                row["iv"],
                exposure_config.rate,
                exposure_config.div_yield,
            )
        )
        per_dollar = gamma * row["open_interest"] * 100 * sample_snapshot.spot
        one_percent_of_spot = sample_snapshot.spot * 0.01
        assert abs(row["gex"]) == pytest.approx(per_dollar * one_percent_of_spot, rel=1e-12)


class TestDealerConvention:
    def test_standard_convention_signs(self) -> None:
        assert STANDARD_CONVENTION.sign_for("C") == 1.0
        assert STANDARD_CONVENTION.sign_for("P") == -1.0
        assert STANDARD_CONVENTION.sign_for("call") == 1.0
        assert STANDARD_CONVENTION.sign_for("put") == -1.0

    def test_inverting_the_convention_flips_every_exposure(
        self, sample_snapshot, exposure_config
    ) -> None:
        standard = compute_exposures(
            sample_snapshot, config=exposure_config, convention=STANDARD_CONVENTION
        )
        inverted = compute_exposures(
            sample_snapshot, config=exposure_config, convention=INVERTED_CONVENTION
        )
        for metric in EXPOSURE_COLUMNS:
            assert standard.totals[metric] == pytest.approx(-inverted.totals[metric], rel=1e-12)
            # Gross magnitude is unchanged: only the signs moved.
            assert standard.gross[metric] == pytest.approx(inverted.gross[metric], rel=1e-12)

    def test_custom_convention(self, sample_snapshot, exposure_config) -> None:
        flat = DealerConvention(call_sign=1.0, put_sign=1.0, label="both long")
        report = compute_exposures(sample_snapshot, config=exposure_config, convention=flat)
        assert (report.contracts["dealer_sign"] == 1.0).all()

    def test_convention_is_described_in_the_summary(self, sample_report) -> None:
        assert "convention" in sample_report.summary()
        assert "calls +1" in sample_report.summary()["convention"]


class TestSignSemantics:
    def test_long_gamma_book_has_positive_gex_above_and_below_spot(
        self, sample_snapshot, exposure_config
    ) -> None:
        """Under the standard convention, dealer call gamma is +, put gamma is −."""
        report = compute_exposures(sample_snapshot, config=exposure_config)
        calls = report.contracts.loc[report.contracts["opt_type"] == "C"]
        puts = report.contracts.loc[report.contracts["opt_type"] == "P"]
        assert (calls["gex"] >= 0).all()
        assert (puts["gex"] <= 0).all()

    def test_dealer_delta_is_positive_from_both_sides_under_standard_convention(
        self, spy_report
    ) -> None:
        """Long calls (Δ>0) and short puts (Δ<0 × −1) both give positive dealer delta.

        This is why net DEX equals gross DEX under the standard convention — surprising the
        first time you see it, and worth pinning so nobody 'fixes' it.
        """
        assert spy_report.totals["dex"] == pytest.approx(spy_report.gross["dex"], rel=1e-9)
        assert spy_report.totals["dex"] > 0

    def test_hedge_flow_sign_chain(self) -> None:
        """A positive-VEX book buys when IV falls, sells when IV rises."""
        assert hedge_flow(400e6, -2.0) == pytest.approx(800e6)
        assert hedge_flow(400e6, +2.0) == pytest.approx(-800e6)
        assert hedge_flow(-400e6, -2.0) == pytest.approx(-800e6)

    def test_hedge_flow_docstring_example(self) -> None:
        assert round(hedge_flow(400e6, -2.0) / 1e6, 1) == 800.0


class TestFiltering:
    def test_iv_is_never_imputed(self, spy_snapshot) -> None:
        """Rows without a usable IV must be dropped, never filled with a guess."""
        config = ExposureConfig(max_dte=None, strike_window=None)
        report = compute_exposures(spy_snapshot, config=config)
        assert (report.contracts["iv"] > 0).all()
        # The real fixture contains iv==0 rows, so the drop path is genuinely exercised.
        # (The count can be lower than the raw total because expired/zero-OI rows are removed
        # by earlier filters, so they never reach the IV check.)
        assert int((spy_snapshot.contracts["iv"] <= 0).sum()) > 0
        assert report.excluded["dropped_no_iv"] > 0

    def test_zero_open_interest_is_dropped(self, spy_snapshot) -> None:
        config = ExposureConfig(max_dte=None, strike_window=None, min_open_interest=0.0)
        report = compute_exposures(spy_snapshot, config=config)
        assert (report.contracts["open_interest"] > 0).all()

    def test_min_open_interest_threshold(self, spy_snapshot) -> None:
        loose = compute_exposures(
            spy_snapshot, config=ExposureConfig(max_dte=None, strike_window=None)
        )
        strict = compute_exposures(
            spy_snapshot,
            config=ExposureConfig(max_dte=None, strike_window=None, min_open_interest=500),
        )
        assert len(strict.contracts) < len(loose.contracts)
        assert (strict.contracts["open_interest"] > 500).all()

    def test_strike_window_filter(self, spy_snapshot) -> None:
        report = compute_exposures(
            spy_snapshot, config=ExposureConfig(max_dte=None, strike_window=0.01)
        )
        lo, hi = spy_snapshot.spot * 0.99, spy_snapshot.spot * 1.01
        assert report.contracts["strike"].between(lo, hi).all()

    def test_row_accounting_adds_up(self, spy_snapshot) -> None:
        """Every input row must be either used or accounted for in a drop bucket."""
        report = compute_exposures(
            spy_snapshot, config=ExposureConfig(max_dte=None, strike_window=None)
        )
        e = report.excluded
        assert (
            e["rows_used"]
            + e["dropped_expired"]
            + e["dropped_dte_or_strike_window"]
            + e["dropped_no_open_interest"]
            + e["dropped_no_iv"]
            == e["input_rows"]
        )

    def test_empty_result_raises_with_a_useful_message(self, spy_snapshot) -> None:
        with pytest.raises(InsufficientDataError) as exc:
            compute_exposures(spy_snapshot, config=ExposureConfig(strike_window=1e-9))
        assert "no contracts survived filtering" in str(exc.value)


class TestAggregation:
    def test_by_strike_sums_to_totals(self, spy_report) -> None:
        for metric in EXPOSURE_COLUMNS:
            assert spy_report.by_strike[metric].sum() == pytest.approx(
                spy_report.totals[metric], rel=1e-9
            )

    def test_by_expiry_sums_to_totals(self, spy_report) -> None:
        for metric in EXPOSURE_COLUMNS:
            assert spy_report.by_expiry[metric].sum() == pytest.approx(
                spy_report.totals[metric], rel=1e-9
            )

    def test_grid_sums_to_totals(self, spy_report) -> None:
        for metric in EXPOSURE_COLUMNS:
            assert float(np.nansum(spy_report.grid(metric).to_numpy())) == pytest.approx(
                spy_report.totals[metric], rel=1e-9
            )

    def test_grid_rejects_unknown_metric(self, spy_report) -> None:
        with pytest.raises(ValueError, match="metric must be one of"):
            spy_report.grid("vomma")

    def test_call_and_put_open_interest_split(self, spy_report) -> None:
        combined = spy_report.by_strike["call_oi"] + spy_report.by_strike["put_oi"]
        assert combined.sum() == pytest.approx(spy_report.by_strike["open_interest"].sum())

    def test_balance_metrics_are_bounded(self, spy_report) -> None:
        assert -1.0 <= spy_report.gamma_balance <= 1.0
        assert -1.0 <= spy_report.vanna_balance <= 1.0

    def test_gross_is_at_least_absolute_net(self, spy_report) -> None:
        for metric in EXPOSURE_COLUMNS:
            assert spy_report.gross[metric] >= abs(spy_report.totals[metric]) - 1e-6


class TestDeterminism:
    def test_same_inputs_give_identical_outputs(self, spy_snapshot, exposure_config) -> None:
        """Replayability depends on this: a stored snapshot must reproduce exactly."""
        first = compute_exposures(spy_snapshot, config=exposure_config)
        second = compute_exposures(spy_snapshot, config=exposure_config)
        for metric in EXPOSURE_COLUMNS:
            assert first.totals[metric] == second.totals[metric]

    def test_snapshot_is_not_mutated(self, spy_snapshot, exposure_config) -> None:
        before = spy_snapshot.contracts.copy(deep=True)
        compute_exposures(spy_snapshot, config=exposure_config)
        assert list(spy_snapshot.contracts.columns) == list(before.columns)
        assert len(spy_snapshot.contracts) == len(before)

    def test_summary_is_json_serialisable(self, spy_report) -> None:
        import json

        json.dumps(spy_report.summary())


class TestSanityAgainstVendorGreeks:
    """Cross-check our gamma against CBOE's published gamma.

    Not an equality test — the feed uses its own rate and dividend assumptions — but a
    correlation this high can only hold if the scaling and moneyness handling are right. This
    is the canary for an IV-units or day-count mistake.
    """

    def test_expired_contracts_are_excluded(self, spy_snapshot) -> None:
        """A settled expiry still present in the feed must never enter the aggregate.

        The SPY fixture contains an expiry one day before its own timestamp, with the feed
        still publishing that expiry's last-known greeks. Including it would contribute
        exposures computed at a floored ~0 time-to-expiry: numerically degenerate and
        economically meaningless, since the contracts no longer exist.
        """
        report = compute_exposures(
            spy_snapshot, config=ExposureConfig(max_dte=None, strike_window=None)
        )
        assert report.excluded["dropped_expired"] > 0
        today = spy_snapshot.trade_date()
        assert all((e - today).days >= 0 for e in report.contracts["expiry"])
        assert (report.contracts["tte"] > 1e-5).all()

    def test_our_gamma_tracks_vendor_gamma(self, spy_report) -> None:
        df = spy_report.contracts
        usable = df.loc[df["vendor_gamma"].notna() & (df["vendor_gamma"] > 0) & (df["gamma"] > 0)]
        assert len(usable) > 50, "fixture should contain plenty of comparable rows"
        correlation = float(np.corrcoef(usable["gamma"], usable["vendor_gamma"])[0, 1])
        assert correlation > 0.97, f"gamma correlation with vendor only {correlation:.3f}"

    def test_our_delta_tracks_vendor_delta(self, spy_report) -> None:
        df = spy_report.contracts
        usable = df.loc[df["vendor_delta"].notna() & (df["vendor_delta"].abs() > 0.01)]
        assert len(usable) > 50
        correlation = float(np.corrcoef(usable["delta"], usable["vendor_delta"])[0, 1])
        assert correlation > 0.99, f"delta correlation with vendor only {correlation:.3f}"
