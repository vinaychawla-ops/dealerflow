"""Charm decay projections, vanna scenarios, levels, and term structure."""

from __future__ import annotations

import numpy as np
import pytest

from dealerflow.exposure import compute_exposures
from dealerflow.flows import project_charm_decay, vanna_by_strike, vanna_scenarios
from dealerflow.levels import compute_levels, cumulative_zero_cross, zero_gamma_level
from dealerflow.models import INVERTED_CONVENTION
from dealerflow.termstructure import compute_term_structure, term_structure_frame


class TestCharmProjection:
    def test_frame_shape_and_columns(self, spy_snapshot, spy_report) -> None:
        projection = project_charm_decay(spy_snapshot, spy_report, horizon_days=7)
        assert len(projection.frame) == 7
        for column in (
            "date",
            "day",
            "is_trading_day",
            "dealer_delta",
            "daily_flow",
            "cumulative_flow",
            "settlement_delta_runoff",
            "contracts_live",
            "linear_estimate",
        ):
            assert column in projection.frame.columns

    def test_cumulative_is_the_running_sum(self, spy_snapshot, spy_report) -> None:
        projection = project_charm_decay(spy_snapshot, spy_report, horizon_days=8)
        expected = projection.frame["daily_flow"].cumsum()
        np.testing.assert_allclose(projection.frame["cumulative_flow"], expected, rtol=1e-12)
        assert projection.total_flow == pytest.approx(float(expected.iloc[-1]), rel=1e-12)

    def test_contracts_live_is_monotonically_non_increasing(self, spy_snapshot, spy_report) -> None:
        """Contracts only ever leave the book as time passes."""
        projection = project_charm_decay(spy_snapshot, spy_report, horizon_days=10)
        live = projection.frame["contracts_live"].to_numpy()
        assert (np.diff(live) <= 0).all()

    def test_settlement_runoff_is_excluded_from_charm_flow(self, spy_snapshot, spy_report) -> None:
        """The regression that matters most in this module.

        An expiring ITM contract's delta collapses from ±1 to 0. If that were counted as
        charm, expiration days would show flows orders of magnitude larger than every other
        day — which is exactly the bug this separation prevents. Assert that days with large
        settlement runoff do not have proportionally large charm flow.
        """
        projection = project_charm_decay(spy_snapshot, spy_report, horizon_days=10)
        frame = projection.frame

        # Only days with a live book are informative. Beyond the fixture's last expiry the
        # book is empty and every flow is legitimately zero, which would make a median
        # over all rows meaningless.
        live = frame.loc[frame["contracts_live"] > 0]
        expiring_days = live.loc[live["contracts_expiring"] > 0]
        assert len(expiring_days) > 0, "fixture should span at least one expiration"

        typical = float(live["daily_flow"].abs().median())
        assert typical > 0, "live-book days should carry non-zero charm flow"
        worst = float(expiring_days["daily_flow"].abs().max())
        # Charm flow on an expiration day stays the same order of magnitude as any other day.
        assert worst < typical * 25, f"expiration day flow {worst:,.0f} vs median {typical:,.0f}"

        # The settlement runoff is separately reported, and is far larger than the charm flow
        # it was previously being conflated with — which is exactly why they must stay apart.
        runoff = float(expiring_days["settlement_delta_runoff"].abs().max())
        assert runoff > worst

    def test_charm_direction_matches_instantaneous_chex(self, spy_snapshot, spy_report) -> None:
        """Projected flow direction must agree with −CHEX (the first-order estimate)."""
        projection = project_charm_decay(spy_snapshot, spy_report, horizon_days=3)
        linear_direction = np.sign(-spy_report.totals["chex"])
        assert np.sign(projection.frame["daily_flow"].iloc[0]) == linear_direction

    def test_repricing_beats_linear_over_a_long_horizon(self, spy_snapshot, spy_report) -> None:
        """The repriced path must diverge from the linear estimate — that is the whole point.

        If these agreed exactly, the non-linear projection would be pointless. Charm
        accelerates into expiry and contracts leave the book, so the linear extrapolation
        drifts away as the horizon extends.
        """
        projection = project_charm_decay(spy_snapshot, spy_report, horizon_days=10)
        last = projection.frame.iloc[-1]
        assert last["linear_estimate"] != pytest.approx(last["cumulative_flow"], rel=0.02)

    def test_trading_days_only_folds_weekend_flow_forward(self, spy_snapshot, spy_report) -> None:
        every_day = project_charm_decay(spy_snapshot, spy_report, horizon_days=10)
        sessions = project_charm_decay(
            spy_snapshot, spy_report, horizon_days=10, trading_days_only=True
        )
        assert len(sessions.frame) < len(every_day.frame)
        assert sessions.frame["is_trading_day"].all()
        # Folding moves flow around but must not create or destroy any.
        assert sessions.total_flow == pytest.approx(every_day.total_flow, rel=1e-9)

    def test_inverted_convention_flips_the_flow(self, spy_snapshot, exposure_config) -> None:
        standard = compute_exposures(spy_snapshot, config=exposure_config)
        inverted = compute_exposures(
            spy_snapshot, config=exposure_config, convention=INVERTED_CONVENTION
        )
        a = project_charm_decay(spy_snapshot, standard, horizon_days=5)
        b = project_charm_decay(spy_snapshot, inverted, horizon_days=5)
        assert a.total_flow == pytest.approx(-b.total_flow, rel=1e-9)

    def test_summary_is_json_safe(self, spy_snapshot, spy_report) -> None:
        import json

        json.dumps(project_charm_decay(spy_snapshot, spy_report, horizon_days=4).summary())

    def test_empty_report_raises(self, spy_snapshot, spy_report) -> None:
        import dataclasses

        empty = dataclasses.replace(spy_report, contracts=spy_report.contracts.iloc[0:0])
        with pytest.raises(ValueError, match="empty exposure report"):
            project_charm_decay(spy_snapshot, empty)


class TestVannaScenarios:
    def test_zero_shift_is_absent_and_ladder_is_sorted(self, spy_snapshot, spy_report) -> None:
        scenarios = vanna_scenarios(spy_snapshot, spy_report)
        shifts = scenarios.frame["iv_shift_points"].to_numpy()
        assert (np.diff(shifts) > 0).all()
        assert 0.0 not in shifts  # a zero shift carries no information

    def test_flow_sign_is_opposite_for_up_and_down_shifts(self, spy_snapshot, spy_report) -> None:
        scenarios = vanna_scenarios(spy_snapshot, spy_report)
        down = scenarios.flow_at(-2.0)
        up = scenarios.flow_at(2.0)
        assert down is not None and up is not None
        assert np.sign(down) == -np.sign(up)

    def test_positive_vex_book_buys_on_vol_compression(self, spy_snapshot, spy_report) -> None:
        """The central Vanna claim: positive net dealer vanna + falling IV = dealer buying."""
        scenarios = vanna_scenarios(spy_snapshot, spy_report)
        flow = scenarios.flow_at(-2.0)
        assert flow is not None
        if spy_report.totals["vex"] > 0:
            assert flow > 0
        else:
            assert flow < 0

    def test_flow_magnitude_grows_with_shift_size(self, spy_snapshot, spy_report) -> None:
        scenarios = vanna_scenarios(spy_snapshot, spy_report)
        assert abs(scenarios.flow_at(-5.0)) > abs(scenarios.flow_at(-1.0))

    def test_linear_estimate_approximates_repriced_for_small_shifts(
        self, spy_snapshot, spy_report
    ) -> None:
        """For a small shift the first-order term should be close — validates both paths."""
        scenarios = vanna_scenarios(spy_snapshot, spy_report, shifts=(-0.5, 0.5))
        row = scenarios.frame.iloc[0]
        assert row["hedge_flow"] == pytest.approx(row["linear_estimate"], rel=0.05)

    def test_adv_normalisation(self, spy_snapshot, spy_report) -> None:
        scenarios = vanna_scenarios(
            spy_snapshot, spy_report, shifts=(-1.0,), average_daily_volume_usd=50e9
        )
        row = scenarios.frame.iloc[0]
        assert row["flow_pct_of_adv"] == pytest.approx(row["hedge_flow"] / 50e9 * 100.0)

    def test_extreme_downshift_does_not_produce_nan(self, spy_snapshot, spy_report) -> None:
        """IV is floored, so a −50 point shock must not produce negative vol or NaN."""
        scenarios = vanna_scenarios(spy_snapshot, spy_report, shifts=(-50.0,))
        assert np.isfinite(scenarios.frame["hedge_flow"]).all()

    def test_interpolation_between_ladder_points(self, spy_snapshot, spy_report) -> None:
        scenarios = vanna_scenarios(spy_snapshot, spy_report, shifts=(-2.0, 2.0))
        mid = scenarios.flow_at(0.0)
        assert mid is not None
        assert min(scenarios.frame["hedge_flow"]) <= mid <= max(scenarios.frame["hedge_flow"])

    def test_vanna_by_strike_sums_to_the_linear_total(self, spy_report) -> None:
        per_strike = vanna_by_strike(spy_report, -1.0)
        assert float(per_strike.sum()) == pytest.approx(-spy_report.totals["vex"] * -1.0, rel=1e-9)


class TestLevels:
    def test_zero_gamma_is_a_genuine_sign_change(self, spy_report) -> None:
        """Verify by repricing at the returned level: net gamma there must be ~0."""
        level = zero_gamma_level(spy_report, search_window=0.10)
        if level is None:
            pytest.skip("no gamma flip in the search window for this fixture")

        from dealerflow.greeks import bs_gamma

        df = spy_report.contracts
        oi_signed = (
            df["open_interest"].to_numpy()
            * df["dealer_sign"].to_numpy()
            * spy_report.config.contract_multiplier
        )

        def net_gex_at(spot: float) -> float:
            gamma = bs_gamma(
                spot,
                df["strike"].to_numpy(),
                df["tte"].to_numpy(),
                df["iv"].to_numpy(),
                spy_report.config.rate,
                spy_report.config.div_yield,
            )
            return float(np.sum(gamma * oi_signed) * spot * spot * 0.01)

        at_level = net_gex_at(level)
        scale = max(abs(net_gex_at(level * 0.98)), abs(net_gex_at(level * 1.02)), 1.0)
        assert abs(at_level) < scale * 0.05, "returned level is not a zero crossing"

    def test_walls_are_the_extreme_gamma_strikes(self, spy_report) -> None:
        levels = compute_levels(spy_report)
        by_strike = spy_report.by_strike["gex"]
        if levels.call_wall is not None:
            assert levels.call_wall == pytest.approx(float(by_strike.idxmax()))
        if levels.put_wall is not None:
            assert levels.put_wall == pytest.approx(float(by_strike.idxmin()))

    def test_distances_are_consistent_with_spot(self, spy_report) -> None:
        levels = compute_levels(spy_report)
        for value in (levels.zero_gamma, levels.call_wall, levels.put_wall):
            if value is None:
                continue
            expected = (value - levels.spot) / levels.spot * 100.0
            assert levels.distance_pct(value) == pytest.approx(expected)

    def test_above_zero_gamma_flag(self, spy_report) -> None:
        levels = compute_levels(spy_report)
        if levels.zero_gamma is not None:
            assert levels.above_zero_gamma == (levels.spot > levels.zero_gamma)

    def test_max_pain_is_a_listed_strike(self, spy_report) -> None:
        levels = compute_levels(spy_report)
        if levels.max_pain is not None:
            assert levels.max_pain in set(spy_report.by_strike.index)

    def test_magnet_comes_from_the_front_expiry(self, spy_report) -> None:
        levels = compute_levels(spy_report)
        if levels.magnet is not None:
            assert levels.magnet_expiry == min(spy_report.contracts["expiry"])

    def test_no_crossing_returns_none_rather_than_a_guess(self, spy_report) -> None:
        """An unambiguously one-sided book has no flip, and saying so is the right answer."""
        import pandas as pd

        flat = pd.Series([1.0, 2.0, 3.0], index=[100.0, 101.0, 102.0])
        assert cumulative_zero_cross(flat, 101.0, window=0.5) is None

    def test_cumulative_zero_cross_finds_a_known_root(self) -> None:
        import pandas as pd

        # cumulative sums: -2, -1, +1  -> crosses between 102 and 103
        series = pd.Series([-2.0, 1.0, 2.0], index=[101.0, 102.0, 103.0])
        root = cumulative_zero_cross(series, 102.0, window=0.5)
        assert root is not None
        assert 102.0 < root < 103.0

    def test_summary_is_json_safe(self, spy_report) -> None:
        import json

        json.dumps(compute_levels(spy_report).summary())


class TestTermStructure:
    def test_points_are_sorted_by_dte_and_positive(self, spy_snapshot) -> None:
        term = compute_term_structure(spy_snapshot)
        assert len(term.points) >= 2
        dtes = [p.dte for p in term.points]
        assert dtes == sorted(dtes)
        assert all(p.atm_iv > 0 for p in term.points)
        assert all(p.dte >= 0 for p in term.points)

    def test_atm_iv_is_plausible_for_an_index_etf(self, spy_snapshot) -> None:
        term = compute_term_structure(spy_snapshot)
        for point in term.points:
            assert 0.01 < point.atm_iv < 2.0, f"{point.expiry}: implausible IV {point.atm_iv}"

    def test_equal_weighting_avoids_put_skew_bias(self, spy_snapshot) -> None:
        """ATM IV must not be dragged upward by heavy downside put open interest.

        Compare against an OI-weighted average over a wide band, which is the naive approach:
        the equal-weighted nearest-strike value should be lower (or equal), because put skew
        plus put-heavy OI biases the naive number up.
        """
        import numpy as np

        term = compute_term_structure(spy_snapshot, strikes_each_side=1)
        front = term.front
        assert front is not None

        df = spy_snapshot.contracts
        band = df.loc[
            (df["expiry"] == front.expiry)
            & (df["iv"] > 0)
            & (df["strike"].between(spy_snapshot.spot * 0.96, spy_snapshot.spot * 1.04))
        ]
        naive = float(
            np.average(band["iv"].to_numpy(), weights=band["open_interest"].to_numpy() + 1e-9)
        )
        assert front.atm_iv <= naive * 1.05

    def test_slope_and_shape_agree(self, spy_snapshot) -> None:
        term = compute_term_structure(spy_snapshot)
        slope = term.slope
        if slope is None:
            pytest.skip("fixture has only one usable expiry")
        if slope > 0.75:
            assert term.shape == "contango"
        elif slope < -0.75:
            assert term.shape == "backwardation"
        else:
            assert term.shape == "flat"

    def test_interpolation(self, spy_snapshot) -> None:
        term = compute_term_structure(spy_snapshot)
        value = term.iv_at(3)
        assert value is None or value > 0

    def test_vix_spot_is_carried_through(self, spy_snapshot) -> None:
        term = compute_term_structure(spy_snapshot, vix_spot=14.25)
        assert term.vix_spot == 14.25
        assert term.summary()["vix_spot"] == 14.25

    def test_frame_export(self, spy_snapshot) -> None:
        frame = term_structure_frame(compute_term_structure(spy_snapshot))
        assert set(frame.columns) >= {"expiry", "dte", "atm_iv", "atm_iv_pct"}
        assert len(frame) == len(compute_term_structure(spy_snapshot).points)

    def test_no_usable_quotes_yields_no_points(self, spy_snapshot) -> None:
        import dataclasses

        blanked = spy_snapshot.contracts.copy()
        blanked["iv"] = 0.0
        empty = dataclasses.replace(spy_snapshot, contracts=blanked)
        term = compute_term_structure(empty)
        assert term.points == []
        assert term.shape == "unknown"
        assert term.slope is None
