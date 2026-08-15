"""Strategy candidate generation: risk arithmetic, regime gating, and safety properties.

The highest-value tests here are the **gating** tests and the **unbounded-risk** tests. A wrong
number in a payoff diagram is bad; proposing a premium-selling structure in a short-gamma flow
vacuum, or reporting a finite max loss for a structure that has none, is dangerous.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import json

import numpy as np
import pytest

from dealerflow.analysis import analyze_snapshot
from dealerflow.regime import classify_regime
from dealerflow.strategy import (
    ARCHETYPES,
    DISCLAIMER,
    FlowState,
    Leg,
    StrategyCandidate,
    StrategyConfig,
    payoff_curve,
    recommend_strategies,
)


@pytest.fixture
def wide_settings(settings):
    """Settings with filters wide enough for the fixture chain to support structures."""
    settings.market.max_dte = None
    settings.market.strike_window = None
    return settings


@pytest.fixture
def result(spy_snapshot, wide_settings):
    return analyze_snapshot(spy_snapshot, wide_settings, charm_horizon_days=6, vix_spot=14.25)


@pytest.fixture
def loose_config() -> StrategyConfig:
    """Liquidity floors relaxed so the small trimmed fixture can build structures."""
    return StrategyConfig(
        target_dte=2,
        min_dte=1,
        wing_width_pct=0.01,
        min_open_interest=0.0,
        max_spread_pct=10.0,
        prefer_monthly=False,
    )


def _make_leg(action: str, opt_type: str, strike: float, price: float, **kw) -> Leg:
    """Hand-built leg for exact risk arithmetic, independent of any chain."""
    defaults: dict = {
        "expiry": dt.date(2026, 9, 18),
        "quantity": 1,
        "bid": price - 0.05,
        "ask": price + 0.05,
        "iv": 0.20,
        "tte": 0.0833,
        "delta": 0.30 if opt_type == "C" else -0.30,
        "gamma": 0.001,
        "vega": 10.0,
        "theta": -5.0,
        "vanna": 0.5,
        "charm": -0.4,
        "open_interest": 5000.0,
        "volume": 100.0,
    }
    defaults.update(kw)
    return Leg(action=action, opt_type=opt_type, strike=strike, price=price, **defaults)


def _candidate(legs, net_price: float, **kw) -> StrategyCandidate:
    base: dict = {
        "name": "test",
        "archetype": "test",
        "direction": "neutral",
        "legs": list(legs),
        "multiplier": 100.0,
        "net_price": net_price,
        "max_profit": None,
        "max_loss": None,
        "capital_at_risk": 0.0,
        "breakevens": [],
        "structure_greeks": {},
        "probability_otm": None,
        "alignment": 0.5,
        "thesis": "",
        "supports": [],
        "risks": [],
        "invalidation": [],
        "management": [],
        "spread_cost_pct": None,
    }
    base.update(kw)
    return StrategyCandidate(**base)


class TestPayoffMaths:
    """Exact textbook values, computed independently of the chain."""

    def test_put_credit_spread_payoff(self) -> None:
        """Sell 100P for 3, buy 95P for 1 → credit 2, max loss 3, breakeven 98."""
        legs = [
            _make_leg("sell", "P", 100.0, 3.0),
            _make_leg("buy", "P", 95.0, 1.0),
        ]
        net = sum(leg.sign * leg.quantity * leg.price for leg in legs)
        assert net == pytest.approx(-2.0)  # credit

        candidate = _candidate(legs, net)
        spots = np.array([90.0, 95.0, 98.0, 100.0, 110.0])
        pnl = payoff_curve(candidate, spots)
        # deep ITM: lose width(5) minus credit(2) = 3 -> -$300
        assert pnl[0] == pytest.approx(-300.0)
        assert pnl[1] == pytest.approx(-300.0)
        assert pnl[2] == pytest.approx(0.0, abs=1e-9)  # breakeven at 98
        assert pnl[3] == pytest.approx(200.0)  # keep the credit
        assert pnl[4] == pytest.approx(200.0)

    def test_call_debit_spread_payoff(self) -> None:
        """Buy 100C for 5, sell 110C for 2 → debit 3, max profit 7, breakeven 103."""
        legs = [
            _make_leg("buy", "C", 100.0, 5.0),
            _make_leg("sell", "C", 110.0, 2.0),
        ]
        net = sum(leg.sign * leg.quantity * leg.price for leg in legs)
        assert net == pytest.approx(3.0)

        candidate = _candidate(legs, net)
        pnl = payoff_curve(candidate, np.array([90.0, 100.0, 103.0, 110.0, 120.0]))
        assert pnl[0] == pytest.approx(-300.0)  # lose the debit
        assert pnl[1] == pytest.approx(-300.0)
        assert pnl[2] == pytest.approx(0.0, abs=1e-9)
        assert pnl[3] == pytest.approx(700.0)  # width 10 - debit 3
        assert pnl[4] == pytest.approx(700.0)  # capped

    def test_long_straddle_payoff_is_v_shaped(self) -> None:
        legs = [
            _make_leg("buy", "C", 100.0, 4.0),
            _make_leg("buy", "P", 100.0, 4.0),
        ]
        candidate = _candidate(legs, 8.0)
        pnl = payoff_curve(candidate, np.array([80.0, 92.0, 100.0, 108.0, 120.0]))
        assert pnl[0] == pytest.approx(1200.0)
        assert pnl[1] == pytest.approx(0.0, abs=1e-9)  # lower breakeven
        assert pnl[2] == pytest.approx(-800.0)  # max loss at the strike
        assert pnl[3] == pytest.approx(0.0, abs=1e-9)  # upper breakeven
        assert pnl[4] == pytest.approx(1200.0)

    def test_calendar_values_the_live_back_leg_rather_than_expiring_it(self) -> None:
        """At front expiry the back leg still has time value — the whole point of a calendar.

        A naive payoff-at-expiry treatment would value the back leg at intrinsic and report a
        calendar as a pure loss at the strike, which is exactly backwards.
        """
        legs = [
            _make_leg("sell", "C", 100.0, 3.0, expiry=dt.date(2026, 9, 18), tte=0.0833),
            _make_leg("buy", "C", 100.0, 5.0, expiry=dt.date(2026, 10, 16), tte=0.1667),
        ]
        candidate = _candidate(legs, 2.0)
        pnl = payoff_curve(candidate, np.array([100.0]))
        # At the strike the short leg expires worthless and the long leg retains extrinsic
        # value, so the structure is profitable — not a total loss of the debit.
        assert pnl[0] > 0.0

    def test_quantity_scales_payoff_linearly(self) -> None:
        one = _candidate([_make_leg("buy", "C", 100.0, 5.0, quantity=1)], 5.0)
        two = _candidate([_make_leg("buy", "C", 100.0, 5.0, quantity=2)], 10.0)
        spots = np.array([120.0])
        assert payoff_curve(two, spots)[0] == pytest.approx(2 * payoff_curve(one, spots)[0])


class TestRiskMetricsFromRealChain:
    def test_vertical_spread_arithmetic_is_internally_consistent(
        self, result, loose_config
    ) -> None:
        """max_loss + max_profit must equal the spread width for any vertical."""
        for candidate in recommend_strategies(result, config=loose_config, max_candidates=8):
            if candidate.archetype not in {"put_credit_spread", "long_put_vertical"}:
                continue
            strikes = sorted({leg.strike for leg in candidate.legs})
            if len(strikes) != 2:
                continue
            width = (strikes[1] - strikes[0]) * candidate.multiplier
            assert candidate.max_loss is not None
            assert candidate.max_profit is not None
            assert candidate.max_loss + candidate.max_profit == pytest.approx(width, rel=1e-6)

    def test_credit_structures_have_max_profit_equal_to_the_credit(
        self, result, loose_config
    ) -> None:
        for candidate in recommend_strategies(result, config=loose_config, max_candidates=8):
            if not candidate.is_credit or candidate.archetype == "long_calendar":
                continue
            assert candidate.max_profit == pytest.approx(candidate.credit_received, rel=1e-6)

    def test_capital_at_risk_is_never_just_the_credit(self, result, loose_config) -> None:
        """The classic beginner error. For a credit spread, risk is width minus credit."""
        for candidate in recommend_strategies(result, config=loose_config, max_candidates=8):
            if candidate.is_credit and candidate.max_loss:
                assert candidate.capital_at_risk > candidate.credit_received

    def test_breakevens_are_zero_crossings_of_the_payoff(self, result, loose_config) -> None:
        for candidate in recommend_strategies(result, config=loose_config, max_candidates=8):
            for breakeven in candidate.breakevens:
                pnl = payoff_curve(candidate, np.array([breakeven]))[0]
                scale = max(abs(candidate.capital_at_risk), 1.0)
                assert abs(pnl) < scale * 0.02, f"{candidate.name} BE {breakeven} -> {pnl}"

    def test_legs_use_strikes_that_exist_in_the_chain(self, result, loose_config) -> None:
        available = set(result.report.contracts["strike"].unique())
        for candidate in recommend_strategies(result, config=loose_config, max_candidates=8):
            for leg in candidate.legs:
                assert leg.strike in available

    def test_legs_are_priced_from_real_quotes(self, result, loose_config) -> None:
        for candidate in recommend_strategies(result, config=loose_config, max_candidates=8):
            for leg in candidate.legs:
                assert leg.bid > 0 and leg.ask >= leg.bid
                assert leg.price == pytest.approx((leg.bid + leg.ask) / 2.0)

    def test_greeks_are_reported_in_trader_units(self, result, loose_config) -> None:
        """Raw per-share greeks × 100 are unreadable; these must be rescaled and named."""
        for candidate in recommend_strategies(result, config=loose_config, max_candidates=8):
            keys = set(candidate.structure_greeks)
            assert keys == {
                "delta_shares",
                "delta_dollars",
                "gamma_shares_per_pct",
                "vega_per_vol_pt",
                "theta_per_day",
                "vanna_shares_per_vol_pt",
                "charm_shares_per_day",
            }
            # A single spread's vega per vol point is dollars, not tens of thousands.
            assert abs(candidate.structure_greeks["vega_per_vol_pt"]) < 100_000


class TestUnboundedRisk:
    """Reporting a finite max loss for an unbounded structure would be the worst bug here."""

    def test_naked_short_put_is_flagged_unbounded(self) -> None:
        from dealerflow.strategy import _risk_from_curve

        legs = [_make_leg("sell", "P", 100.0, 3.0)]
        max_profit, max_loss, _, unbounded = _risk_from_curve(
            legs, -3.0, 100.0, 100.0, rate=0.04, div_yield=0.0
        )
        assert unbounded is True
        assert max_loss is None, "a naked short put must not report a finite max loss"
        assert max_profit == pytest.approx(300.0)

    def test_long_straddle_has_unbounded_profit_but_capped_loss(self) -> None:
        from dealerflow.strategy import _risk_from_curve

        legs = [
            _make_leg("buy", "C", 100.0, 4.0),
            _make_leg("buy", "P", 100.0, 4.0),
        ]
        max_profit, max_loss, _, unbounded = _risk_from_curve(
            legs, 8.0, 100.0, 100.0, rate=0.04, div_yield=0.0
        )
        assert unbounded is False
        assert max_profit is None, "a long straddle's upside is unbounded"
        assert max_loss == pytest.approx(800.0, rel=1e-3)

    def test_defined_risk_spread_is_bounded_both_ways(self) -> None:
        from dealerflow.strategy import _risk_from_curve

        legs = [
            _make_leg("sell", "P", 100.0, 3.0),
            _make_leg("buy", "P", 95.0, 1.0),
        ]
        max_profit, max_loss, breakevens, unbounded = _risk_from_curve(
            legs, -2.0, 100.0, 100.0, rate=0.04, div_yield=0.0
        )
        assert unbounded is False
        assert max_profit == pytest.approx(200.0)
        assert max_loss == pytest.approx(300.0)
        assert len(breakevens) == 1
        assert breakevens[0] == pytest.approx(98.0, abs=0.05)

    def test_no_candidate_from_the_chain_hides_unbounded_loss(self, result, loose_config) -> None:
        """Every proposed structure must either be defined-risk or say it is not."""
        for candidate in recommend_strategies(result, config=loose_config, max_candidates=8):
            if candidate.unbounded_loss:
                assert candidate.max_loss is None
            else:
                assert candidate.max_loss is not None


class TestRegimeGating:
    """The safety-critical logic: which structures are allowed to appear at all."""

    def test_supportive_regime_yields_premium_selling(self, result, loose_config) -> None:
        assert result.regime.bias == "positive"
        archetypes = {
            c.archetype for c in recommend_strategies(result, config=loose_config, max_candidates=8)
        }
        assert "put_credit_spread" in archetypes
        assert "long_strangle" not in archetypes

    def test_short_gamma_book_forbids_premium_selling(
        self, spy_snapshot, wide_settings, loose_config
    ) -> None:
        """Inverting the convention makes the book short gamma; selling premium must vanish."""
        wide_settings.market.dealer_convention = "inverted"
        inverted = analyze_snapshot(spy_snapshot, wide_settings, charm_horizon_days=6)
        assert inverted.report.totals["gex"] < 0

        archetypes = {
            c.archetype
            for c in recommend_strategies(inverted, config=loose_config, max_candidates=8)
        }
        for forbidden in (
            "put_credit_spread",
            "call_credit_spread",
            "iron_condor",
            "long_calendar",
        ):
            assert forbidden not in archetypes, f"{forbidden} must not appear in a short-gamma book"
        assert archetypes, "a short-gamma book should still produce long-vol candidates"
        assert "long_strangle" in archetypes

    def test_flow_vacuum_forbids_premium_selling(self, result, loose_config) -> None:
        """Post-OpEx, the mechanical bid is gone — short-premium theses lose their support."""
        vacuum_regime = classify_regime(
            result.report,
            result.levels,
            result.term,
            result.charm,
            reference=dt.date(2026, 8, 24),
        )
        assert vacuum_regime.cycle.in_flow_vacuum
        vacuum = dataclasses.replace(result, regime=vacuum_regime)

        archetypes = {
            c.archetype for c in recommend_strategies(vacuum, config=loose_config, max_candidates=8)
        }
        for forbidden in (
            "put_credit_spread",
            "call_credit_spread",
            "iron_condor",
            "long_calendar",
        ):
            assert forbidden not in archetypes

    def test_counter_flow_structures_are_discounted(self, result, loose_config) -> None:
        """A bearish structure in a positive-bias regime must rank below an aligned one."""
        candidates = recommend_strategies(result, config=loose_config, max_candidates=8)
        by_archetype = {c.archetype: c for c in candidates}
        if "put_credit_spread" in by_archetype and "call_credit_spread" in by_archetype:
            assert (
                by_archetype["call_credit_spread"].alignment
                < by_archetype["put_credit_spread"].alignment
            )
            assert any("discounted" in n for n in by_archetype["call_credit_spread"].notes)

    def test_candidates_are_sorted_by_alignment(self, result, loose_config) -> None:
        candidates = recommend_strategies(result, config=loose_config, max_candidates=8)
        alignments = [c.alignment for c in candidates]
        assert alignments == sorted(alignments, reverse=True)

    def test_alignment_is_bounded(self, result, loose_config) -> None:
        for candidate in recommend_strategies(result, config=loose_config, max_candidates=8):
            assert 0.0 <= candidate.alignment <= 1.0

    def test_calendar_requires_contango(self, result, loose_config) -> None:
        flat = dataclasses.replace(result.term, points=[])
        no_term = dataclasses.replace(result, term=flat)
        archetypes = {
            c.archetype
            for c in recommend_strategies(no_term, config=loose_config, max_candidates=8)
        }
        assert "long_calendar" not in archetypes


class TestQualityGates:
    def test_illiquid_legs_are_excluded(self, result) -> None:
        """An impossible OI floor must produce nothing rather than an illiquid structure."""
        strict = StrategyConfig(
            target_dte=2, min_dte=1, min_open_interest=1e12, prefer_monthly=False
        )
        assert recommend_strategies(result, config=strict) == []

    def test_wide_markets_are_rejected(self, result) -> None:
        zero_tolerance = StrategyConfig(
            target_dte=2,
            min_dte=1,
            min_open_interest=0.0,
            max_spread_pct=1e-9,
            prefer_monthly=False,
        )
        assert recommend_strategies(result, config=zero_tolerance) == []

    def test_no_expiry_beyond_min_dte_returns_empty(self, result, loose_config) -> None:
        impossible = dataclasses.replace(loose_config, min_dte=10_000)
        assert recommend_strategies(result, config=impossible) == []

    def test_empty_result_is_legitimate_not_an_exception(self, result) -> None:
        """No candidate is a real answer; a forced suggestion would be worse."""
        strict = StrategyConfig(min_dte=9999)
        assert recommend_strategies(result, config=strict) == []

    def test_one_broken_archetype_does_not_sink_the_rest(
        self, result, loose_config, monkeypatch
    ) -> None:
        def explode(*_args, **_kwargs):
            raise RuntimeError("boom")

        monkeypatch.setitem(ARCHETYPES, "put_credit_spread", explode)
        candidates = recommend_strategies(result, config=loose_config, max_candidates=8)
        assert candidates, "other archetypes must still build"
        assert "put_credit_spread" not in {c.archetype for c in candidates}

    def test_max_candidates_is_respected(self, result, loose_config) -> None:
        assert len(recommend_strategies(result, config=loose_config, max_candidates=1)) <= 1


class TestDisclosure:
    """Every candidate must carry its own caveats. Silence here would be a defect."""

    def test_every_candidate_states_risks_and_invalidation(self, result, loose_config) -> None:
        candidates = recommend_strategies(result, config=loose_config, max_candidates=8)
        assert candidates
        for candidate in candidates:
            assert candidate.thesis
            assert candidate.risks, f"{candidate.name} has no stated risks"
            assert candidate.invalidation, f"{candidate.name} has no invalidation triggers"
            assert candidate.management

    def test_invalidation_always_mentions_the_regime_level(self, result, loose_config) -> None:
        for candidate in recommend_strategies(result, config=loose_config, max_candidates=8):
            joined = " ".join(candidate.invalidation).lower()
            assert "zero-gamma" in joined or "vanna" in joined

    def test_disclaimer_refuses_sizing_and_advice(self) -> None:
        lowered = DISCLAIMER.lower()
        assert "not investment advice" in lowered
        assert "sizing" in lowered

    def test_credit_structures_disclose_that_risk_exceeds_credit(
        self, result, loose_config
    ) -> None:
        for candidate in recommend_strategies(result, config=loose_config, max_candidates=8):
            if candidate.archetype == "put_credit_spread":
                assert any(
                    "larger than the credit" in r or "not the credit" in r for r in candidate.risks
                )

    def test_summary_is_json_serialisable(self, result, loose_config) -> None:
        for candidate in recommend_strategies(result, config=loose_config, max_candidates=8):
            json.dumps(candidate.summary(), default=str)


class TestDeterminism:
    def test_same_inputs_give_identical_candidates(self, result, loose_config) -> None:
        first = recommend_strategies(result, config=loose_config, max_candidates=8)
        second = recommend_strategies(result, config=loose_config, max_candidates=8)
        assert [c.name for c in first] == [c.name for c in second]
        assert [c.net_price for c in first] == [c.net_price for c in second]

    def test_flow_state_reflects_the_analysis(self, result) -> None:
        state = FlowState.from_result(result)
        assert state.long_gamma == (result.report.totals["gex"] > 0)
        assert state.positive_vanna == (result.report.totals["vex"] > 0)
        assert state.spot == result.spot
        assert state.zero_gamma == result.levels.zero_gamma
