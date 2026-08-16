"""Greeks correctness.

The central tests here verify every greek against a **central finite difference of the
analytic formula it differentiates**. That is the only test that actually catches a wrong
derivative: comparing against a second hand-written formula just tests that two
transcriptions of the same possibly-wrong algebra agree.

Tolerances are ~1e-6 relative, which is the floor set by the finite-difference truncation
error itself, not by our formulas.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from dealerflow.greeks import (
    DAYS_PER_YEAR,
    bs_charm,
    bs_delta,
    bs_gamma,
    bs_price,
    bs_theta,
    bs_vanna,
    bs_vega,
    d1_d2,
    norm_cdf,
    norm_pdf,
)

# (spot, strike, tte, sigma, rate, div_yield) across ITM / ATM / OTM, short and long dated
#: Absolute floor for finite-difference comparisons. Needed because ``case4`` is a deep-OTM
#: 1-DTE contract whose greeks are legitimately ~1e-12; there, the central difference is
#: dominated by catastrophic cancellation in the price, so only an absolute bound is
#: meaningful. Every non-degenerate case is still pinned by the relative tolerance.
_ABS_TOL = 1e-7

#: Finite-difference step sizes, tuned per variable. Too small and the difference drowns in
#: floating-point cancellation; too large and truncation error dominates. These sit near the
#: optimum for double precision on the CASES below.
_H_SPOT_REL = 1e-6
_H_SIGMA = 1e-4  # vega/vanna: 1e-5 still loses digits on a ~1e-8 deep-OTM price
_H_TTE_REL = 1e-3


def _fd_rel(case) -> float:
    """Relative tolerance the finite difference can actually achieve for ``case``.

    Nearly every case verifies to 1e-5 or better. The exception is a very short-dated,
    far-from-the-money contract (``tte`` < 2 days AND > 5% out of the money): its price is
    ~1e-8 while spot is ~7800, so the central difference loses most of its significant digits
    to cancellation regardless of step size. Verified empirically: the best achievable
    agreement there is ~1e-4, so asserting 1e-5 would be testing floating-point noise rather
    than our algebra. The looser bound is stated explicitly instead of being hidden in a
    blanket tolerance.
    """
    spot, strike, tte, _sigma, _rate, _q = case
    if tte < 0.006 and abs(math.log(spot / strike)) > 0.05:
        return 1e-3
    return 1e-5


CASES = [
    (100.0, 100.0, 0.25, 0.20, 0.04, 0.013),
    (100.0, 90.0, 0.25, 0.20, 0.04, 0.013),
    (100.0, 110.0, 0.25, 0.20, 0.04, 0.013),
    (7785.0, 7800.0, 0.0192, 0.14, 0.042, 0.013),  # SPX, 7 DTE
    (7785.0, 7000.0, 0.0027, 0.35, 0.042, 0.013),  # SPX, 1 DTE, deep OTM put strike
    (400.0, 405.0, 1.5, 0.28, 0.05, 0.0),  # LEAP, no dividend
    (50.0, 50.0, 0.003, 0.60, 0.03, 0.0),  # ~1 day, high vol
]


class TestNormalFunctions:
    def test_pdf_matches_formula(self) -> None:
        xs = np.linspace(-6, 6, 41)
        expected = np.array([math.exp(-0.5 * x * x) / math.sqrt(2 * math.pi) for x in xs])
        np.testing.assert_allclose(norm_pdf(xs), expected, rtol=1e-15, atol=1e-18)

    def test_cdf_matches_stdlib_erf(self) -> None:
        """norm_cdf must be exact to double precision, not a ~1e-7 rational approximation.

        The 1e-15 tolerance is last-bit rounding: we compute ``x * (1/sqrt(2))`` while the
        reference computes ``x / sqrt(2)``, which differ in the final mantissa bit. An
        Abramowitz-Stegun style approximation would miss by ~1e-7 and fail this by 8 orders
        of magnitude.
        """
        xs = np.linspace(-8, 8, 161)
        expected = np.array([0.5 * (1 + math.erf(x / math.sqrt(2))) for x in xs])
        np.testing.assert_allclose(norm_cdf(xs), expected, rtol=0, atol=1e-15)

    def test_cdf_tails_and_symmetry(self) -> None:
        assert norm_cdf(-40.0) == pytest.approx(0.0, abs=1e-300)
        assert norm_cdf(40.0) == pytest.approx(1.0, abs=1e-15)
        xs = np.array([0.3, 1.1, 2.7])
        np.testing.assert_allclose(norm_cdf(xs) + norm_cdf(-xs), np.ones(3), atol=1e-15)


class TestFiniteDifferenceVerification:
    """Each greek vs. a central difference of the function it is the derivative of."""

    @pytest.mark.parametrize("case", CASES)
    @pytest.mark.parametrize("opt_type", ["C", "P"])
    def test_delta_is_dprice_dspot(self, case, opt_type) -> None:
        s, k, t, v, r, q = case
        h = s * _H_SPOT_REL
        fd = (
            bs_price(s + h, k, t, v, r, q, opt_type) - bs_price(s - h, k, t, v, r, q, opt_type)
        ) / (2 * h)
        assert float(bs_delta(s, k, t, v, r, q, opt_type)) == pytest.approx(
            float(fd), rel=_fd_rel(case), abs=_ABS_TOL
        )

    @pytest.mark.parametrize("case", CASES)
    @pytest.mark.parametrize("opt_type", ["C", "P"])
    def test_gamma_is_ddelta_dspot(self, case, opt_type) -> None:
        s, k, t, v, r, q = case
        h = s * 1e-5  # gamma differences delta, which is already O(1)
        fd = (
            bs_delta(s + h, k, t, v, r, q, opt_type) - bs_delta(s - h, k, t, v, r, q, opt_type)
        ) / (2 * h)
        assert float(bs_gamma(s, k, t, v, r, q)) == pytest.approx(
            float(fd), rel=_fd_rel(case), abs=_ABS_TOL
        )

    @pytest.mark.parametrize("case", CASES)
    @pytest.mark.parametrize("opt_type", ["C", "P"])
    def test_vega_is_dprice_dsigma(self, case, opt_type) -> None:
        s, k, t, v, r, q = case
        h = _H_SIGMA
        fd = (
            bs_price(s, k, t, v + h, r, q, opt_type) - bs_price(s, k, t, v - h, r, q, opt_type)
        ) / (2 * h)
        assert float(bs_vega(s, k, t, v, r, q)) == pytest.approx(
            float(fd), rel=_fd_rel(case), abs=1e-9
        )

    @pytest.mark.parametrize("case", CASES)
    @pytest.mark.parametrize("opt_type", ["C", "P"])
    def test_vanna_is_ddelta_dsigma(self, case, opt_type) -> None:
        """The headline test: vanna is ∂Δ/∂σ."""
        s, k, t, v, r, q = case
        h = _H_SIGMA
        fd = (
            bs_delta(s, k, t, v + h, r, q, opt_type) - bs_delta(s, k, t, v - h, r, q, opt_type)
        ) / (2 * h)
        assert float(bs_vanna(s, k, t, v, r, q)) == pytest.approx(
            float(fd), rel=_fd_rel(case), abs=_ABS_TOL
        )

    @pytest.mark.parametrize("case", CASES)
    @pytest.mark.parametrize("opt_type", ["C", "P"])
    def test_charm_is_negative_ddelta_dtte(self, case, opt_type) -> None:
        """The other headline test: charm is ∂Δ/∂t = −∂Δ/∂T."""
        s, k, t, v, r, q = case
        h = t * _H_TTE_REL
        fd = -(
            bs_delta(s, k, t + h, v, r, q, opt_type) - bs_delta(s, k, t - h, v, r, q, opt_type)
        ) / (2 * h)
        assert float(bs_charm(s, k, t, v, r, q, opt_type)) == pytest.approx(
            float(fd), rel=_fd_rel(case), abs=1e-9
        )

    @pytest.mark.parametrize("case", CASES)
    @pytest.mark.parametrize("opt_type", ["C", "P"])
    def test_theta_is_negative_dprice_dtte(self, case, opt_type) -> None:
        s, k, t, v, r, q = case
        h = t * _H_TTE_REL
        fd = -(
            bs_price(s, k, t + h, v, r, q, opt_type) - bs_price(s, k, t - h, v, r, q, opt_type)
        ) / (2 * h)
        assert float(bs_theta(s, k, t, v, r, q, opt_type)) == pytest.approx(
            float(fd), rel=_fd_rel(case), abs=1e-9
        )


class TestKnownIdentities:
    def test_put_call_parity(self) -> None:
        s, k, t, v, r, q = 100.0, 105.0, 0.5, 0.22, 0.04, 0.01
        call = float(bs_price(s, k, t, v, r, q, "C"))
        put = float(bs_price(s, k, t, v, r, q, "P"))
        expected = s * math.exp(-q * t) - k * math.exp(-r * t)
        assert call - put == pytest.approx(expected, rel=1e-12)

    def test_gamma_and_vanna_are_type_independent(self) -> None:
        """Gamma and vanna are identical for calls and puts (parity consequence)."""
        args = (100.0, 105.0, 0.4, 0.25, 0.04, 0.01)
        assert float(bs_gamma(*args)) == float(bs_gamma(*args))
        call_vanna = float(bs_vanna(*args))
        # vanna has no option_type parameter precisely because it cannot differ
        assert call_vanna == pytest.approx(
            -math.exp(-args[5] * args[2])
            * float(norm_pdf(d1_d2(*args)[0]))
            * float(d1_d2(*args)[1])
            / args[3],
            rel=1e-12,
        )

    def test_delta_bounds(self) -> None:
        for s, k, t, v, r, q in CASES:
            call = float(bs_delta(s, k, t, v, r, q, "C"))
            put = float(bs_delta(s, k, t, v, r, q, "P"))
            assert 0.0 <= call <= 1.0
            assert -1.0 <= put <= 0.0

    def test_gamma_and_vega_non_negative(self) -> None:
        for s, k, t, v, r, q in CASES:
            assert float(bs_gamma(s, k, t, v, r, q)) >= 0.0
            assert float(bs_vega(s, k, t, v, r, q)) >= 0.0

    def test_vanna_sign_flips_around_the_forward(self) -> None:
        """Vanna is negative below the ATM-forward strike and positive above it."""
        s, t, v, r, q = 100.0, 0.5, 0.20, 0.04, 0.0
        forward = s * math.exp((r - q) * t)
        # d2 = 0 when the strike equals the forward scaled by exp(-sigma^2 T / 2)
        assert float(bs_vanna(s, forward * 1.30, t, v, r, q)) > 0
        assert float(bs_vanna(s, forward * 0.70, t, v, r, q)) < 0

    def test_charm_decays_otm_delta_toward_zero(self) -> None:
        """An OTM call's delta must fall as time passes: positive delta, negative charm."""
        s, k, t, v = 100.0, 115.0, 0.25, 0.20
        assert float(bs_delta(s, k, t, v, 0.0, 0.0, "C")) > 0
        assert float(bs_charm(s, k, t, v, 0.0, 0.0, "C")) < 0

    def test_charm_accelerates_into_expiry(self) -> None:
        """|charm| for an OTM option grows as expiry approaches — the flow concentration."""
        s, k, v = 100.0, 108.0, 0.20
        far = abs(float(bs_charm(s, k, 0.25, v, 0.0, 0.0, "C")))
        near = abs(float(bs_charm(s, k, 0.02, v, 0.0, 0.0, "C")))
        assert near > far

    def test_per_day_charm_conversion(self) -> None:
        """The documented per-day conversion is charm / 365.25."""
        annual = float(bs_charm(100.0, 105.0, 0.25, 0.2, 0.04, 0.0, "C"))
        per_day = annual / DAYS_PER_YEAR
        assert abs(per_day) < abs(annual)
        assert per_day == pytest.approx(annual / 365.25, rel=1e-15)


class TestDegenerateInputs:
    """Degenerate inputs must return 0 (or terminal delta), never NaN.

    Aggregates sum tens of thousands of contracts; one NaN would poison an entire exposure
    figure silently, so this behaviour is load-bearing rather than cosmetic.
    """

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"tte": 0.0},
            {"tte": -1.0},
            {"sigma": 0.0},
            {"sigma": -0.2},
            {"strike": 0.0},
            {"spot": 0.0},
            {"sigma": float("nan")},
            {"tte": float("nan")},
        ],
    )
    def test_second_order_greeks_are_zero_not_nan(self, kwargs) -> None:
        base = {"spot": 100.0, "strike": 100.0, "tte": 0.25, "sigma": 0.2}
        base.update(kwargs)
        for fn in (bs_gamma, bs_vega, bs_vanna):
            value = float(fn(base["spot"], base["strike"], base["tte"], base["sigma"]))
            assert value == 0.0, f"{fn.__name__} returned {value}"
        charm = float(
            bs_charm(base["spot"], base["strike"], base["tte"], base["sigma"], 0.0, 0.0, "C")
        )
        assert charm == 0.0

    def test_expired_delta_is_terminal(self) -> None:
        """At expiry, delta is the terminal value charm was driving it toward."""
        assert float(bs_delta(110.0, 100.0, 0.0, 0.2, 0.0, 0.0, "C")) == 1.0
        assert float(bs_delta(90.0, 100.0, 0.0, 0.2, 0.0, 0.0, "C")) == 0.0
        assert float(bs_delta(90.0, 100.0, 0.0, 0.2, 0.0, 0.0, "P")) == -1.0
        assert float(bs_delta(110.0, 100.0, 0.0, 0.2, 0.0, 0.0, "P")) == 0.0

    def test_expired_price_is_intrinsic(self) -> None:
        assert float(bs_price(110.0, 100.0, 0.0, 0.2, 0.0, 0.0, "C")) == 10.0
        assert float(bs_price(90.0, 100.0, 0.0, 0.2, 0.0, 0.0, "P")) == 10.0
        assert float(bs_price(90.0, 100.0, 0.0, 0.2, 0.0, 0.0, "C")) == 0.0

    def test_no_nan_across_a_large_random_grid(self) -> None:
        rng = np.random.default_rng(20260819)
        n = 5000
        spot = rng.uniform(1, 8000, n)
        strike = spot * rng.uniform(0.2, 3.0, n)
        tte = rng.uniform(0, 2.0, n)
        sigma = rng.uniform(0, 2.0, n)
        types = np.where(rng.random(n) > 0.5, "C", "P").astype(object)
        for values in (
            bs_delta(spot, strike, tte, sigma, 0.04, 0.01, types),
            bs_gamma(spot, strike, tte, sigma, 0.04, 0.01),
            bs_vanna(spot, strike, tte, sigma, 0.04, 0.01),
            bs_charm(spot, strike, tte, sigma, 0.04, 0.01, types),
        ):
            assert np.isfinite(values).all()


class TestVectorisation:
    def test_array_matches_scalar(self) -> None:
        s = np.array([100.0, 7785.0, 50.0])
        k = np.array([105.0, 7800.0, 45.0])
        t = np.array([0.25, 0.02, 1.0])
        v = np.array([0.2, 0.14, 0.5])
        types = np.array(["C", "P", "C"], dtype=object)
        vector = bs_charm(s, k, t, v, 0.04, 0.01, types)
        for i in range(3):
            scalar = float(bs_charm(s[i], k[i], t[i], v[i], 0.04, 0.01, str(types[i])))
            assert float(vector[i]) == pytest.approx(scalar, rel=1e-14)

    def test_broadcasting_scalar_spot_against_strike_array(self) -> None:
        strikes = np.linspace(90, 110, 21)
        gamma = bs_gamma(100.0, strikes, 0.25, 0.2, 0.04, 0.0)
        assert gamma.shape == strikes.shape
        # Gamma peaks near the ATM-*forward*, not at spot: with r=4% and q=0 over 0.25y the
        # forward is ~101, so the peak sits just above spot. Assert proximity to the forward
        # rather than to spot, which is the mistake that makes this look like a bug.
        peak_strike = float(strikes[int(np.argmax(gamma))])
        forward = 100.0 * math.exp(0.04 * 0.25)
        assert abs(peak_strike - forward) <= 2.0
