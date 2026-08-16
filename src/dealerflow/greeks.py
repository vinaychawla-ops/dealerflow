r"""Analytic Black-Scholes greeks, vectorised over numpy arrays.

Why compute our own greeks when the CBOE feed publishes delta and gamma?
------------------------------------------------------------------------
1. **No feed publishes vanna or charm.** They are the whole point of this project.
2. **Consistency.** Mixing vendor gamma with our own vanna means two different implied
   volatility and rate assumptions inside the same aggregate. Exposure sums would be
   internally inconsistent in a way that is invisible in the output.
3. **Auditability.** Every number traces to a formula in this file, verified against
   finite differences in ``tests/test_greeks.py`` to ~1e-7.

Vendor greeks are still stored on the snapshot (``vendor_delta``, ``vendor_gamma``) and
``dealerflow analyze --check-vendor`` cross-checks ours against them — a cheap, effective
canary for IV-scaling or day-count mistakes.

Conventions (these matter more than the formulas)
-------------------------------------------------
* ``S`` spot, ``K`` strike, ``T`` **year-fraction to expiry** (calendar, 365.25 basis),
  ``sigma`` implied vol as a decimal (0.14, never 14), ``r`` continuous risk-free rate,
  ``q`` continuous dividend yield.
* ``delta``  : :math:`\partial V/\partial S`, per share. Call in (0,1), put in (-1,0).
* ``gamma``  : :math:`\partial^2 V/\partial S^2`, per share, per $1 of spot.
* ``vega``   : :math:`\partial V/\partial\sigma` per **1.00** of vol (divide by 100 for
  the per-vol-point convention traders quote).
* ``vanna``  : :math:`\partial\Delta/\partial\sigma` per **1.00** of vol. Identical for
  calls and puts. Positive above the ATM-forward, negative below.
* ``charm``  : :math:`\partial\Delta/\partial t` — delta drift per **year of calendar time
  passing**, i.e. :math:`-\partial\Delta/\partial T`. Divide by 365.25 for per-day drift.
  Note the sign convention: with time *passing*, an OTM option's delta decays toward zero,
  so a long OTM call (positive delta) has negative charm. Some vendors quote
  :math:`+\partial\Delta/\partial T` and some quote per-day; check before comparing.

Numerical robustness
--------------------
All functions accept scalars or arrays, broadcast, and return ``0.0`` (not ``nan``) wherever
the inputs are degenerate (``T <= 0``, ``sigma <= 0``, ``S <= 0``, ``K <= 0``). Returning
zero is the correct aggregate behaviour: an expired or IV-less contract contributes no
hedging requirement. Callers never have to ``nan``-guard sums.
"""

from __future__ import annotations

import math as _math
from typing import Dict, Tuple, Union

import numpy as np
import numpy.typing as npt

__all__ = [
    "DAYS_PER_YEAR",
    "bs_charm",
    "bs_delta",
    "bs_gamma",
    "bs_greeks",
    "bs_price",
    "bs_theta",
    "bs_vanna",
    "bs_vega",
    "d1_d2",
    "norm_cdf",
    "norm_pdf",
]

#: Calendar-day basis. 365.25 (not 365) so leap years do not bias multi-year comparisons.
DAYS_PER_YEAR = 365.25

_INV_SQRT_2PI = 0.3989422804014327  # 1/sqrt(2*pi)
_INV_SQRT_2 = 0.7071067811865476  # 1/sqrt(2)

ArrayLike = Union[float, int, npt.NDArray[np.float64]]
Array = npt.NDArray[np.float64]


def norm_pdf(x: ArrayLike) -> Array:
    """Standard normal PDF."""
    xa = np.asarray(x, dtype=np.float64)
    return np.asarray(_INV_SQRT_2PI * np.exp(-0.5 * xa * xa), dtype=np.float64)


#: Vectorised, double-precision ``erf``.
#:
#: numpy has no built-in ``erf`` and we refuse a SciPy dependency for one function, so wrap
#: the stdlib's C ``math.erf`` with ``np.frompyfunc``. This is *exact* (same libm call
#: CPython uses) rather than a ~1e-7 rational approximation, which matters because the test
#: suite finite-difference-verifies every greek to ~1e-7 — an approximate ``erf`` would put
#: the approximation error and the verification tolerance in the same order of magnitude.
#: Cost is ~15 ms for a 30k-row SPX chain: irrelevant next to the HTTP fetch.
_erf_ufunc = np.frompyfunc(_math.erf, 1, 1)


def _erf(x: Array) -> Array:
    """Elementwise error function, double precision."""
    return np.asarray(_erf_ufunc(x), dtype=np.float64)


def norm_cdf(x: ArrayLike) -> Array:
    r"""Standard normal CDF, via :math:`\Phi(x) = \tfrac12\,(1 + \mathrm{erf}(x/\sqrt2))`."""
    xa = np.asarray(x, dtype=np.float64)
    return np.asarray(0.5 * (1.0 + _erf(xa * _INV_SQRT_2)), dtype=np.float64)


def _prepare(
    spot: ArrayLike,
    strike: ArrayLike,
    tte: ArrayLike,
    sigma: ArrayLike,
    rate: ArrayLike,
    div_yield: ArrayLike,
) -> Tuple[Array, Array, Array, Array, Array, Array, Array]:
    """Broadcast inputs and return them plus a validity mask."""
    s, k, t, v, r, q = np.broadcast_arrays(
        np.asarray(spot, dtype=np.float64),
        np.asarray(strike, dtype=np.float64),
        np.asarray(tte, dtype=np.float64),
        np.asarray(sigma, dtype=np.float64),
        np.asarray(rate, dtype=np.float64),
        np.asarray(div_yield, dtype=np.float64),
    )
    valid = (s > 0) & (k > 0) & (t > 0) & (v > 0)
    valid &= np.isfinite(s) & np.isfinite(k) & np.isfinite(t) & np.isfinite(v)
    return (
        np.array(s, dtype=np.float64),
        np.array(k, dtype=np.float64),
        np.array(t, dtype=np.float64),
        np.array(v, dtype=np.float64),
        np.array(r, dtype=np.float64),
        np.array(q, dtype=np.float64),
        np.asarray(valid),
    )


def d1_d2(
    spot: ArrayLike,
    strike: ArrayLike,
    tte: ArrayLike,
    sigma: ArrayLike,
    rate: ArrayLike = 0.0,
    div_yield: ArrayLike = 0.0,
) -> Tuple[Array, Array]:
    """Return the Black-Scholes ``(d1, d2)``; zeros where inputs are degenerate."""
    s, k, t, v, r, q, valid = _prepare(spot, strike, tte, sigma, rate, div_yield)
    d1 = np.zeros_like(s)
    d2 = np.zeros_like(s)
    if np.any(valid):
        sv = v[valid] * np.sqrt(t[valid])
        d1v = (
            np.log(s[valid] / k[valid]) + (r[valid] - q[valid] + 0.5 * v[valid] ** 2) * t[valid]
        ) / sv
        d1[valid] = d1v
        d2[valid] = d1v - sv
    return d1, d2


def _is_call(option_type: Union[str, npt.NDArray[np.str_]]) -> Array:
    arr = np.asarray(option_type, dtype=object)
    flat = np.array(
        [str(v).strip().upper().startswith("C") if v is not None else False for v in arr.ravel()],
        dtype=bool,
    )
    return np.asarray(flat.reshape(arr.shape), dtype=bool)


def bs_price(
    spot: ArrayLike,
    strike: ArrayLike,
    tte: ArrayLike,
    sigma: ArrayLike,
    rate: ArrayLike = 0.0,
    div_yield: ArrayLike = 0.0,
    option_type: Union[str, npt.NDArray[np.str_]] = "C",
) -> Array:
    """Black-Scholes-Merton price per share. Degenerate inputs return intrinsic value."""
    s, k, t, v, r, q, valid = _prepare(spot, strike, tte, sigma, rate, div_yield)
    call = np.broadcast_to(_is_call(option_type), s.shape)
    d1, d2 = d1_d2(s, k, t, v, r, q)
    disc_r = np.exp(-r * t)
    disc_q = np.exp(-q * t)
    call_px = s * disc_q * norm_cdf(d1) - k * disc_r * norm_cdf(d2)
    put_px = k * disc_r * norm_cdf(-d2) - s * disc_q * norm_cdf(-d1)
    px = np.where(call, call_px, put_px)
    intrinsic = np.where(call, np.maximum(s - k, 0.0), np.maximum(k - s, 0.0))
    return np.asarray(np.where(valid, px, intrinsic), dtype=np.float64)


def bs_delta(
    spot: ArrayLike,
    strike: ArrayLike,
    tte: ArrayLike,
    sigma: ArrayLike,
    rate: ArrayLike = 0.0,
    div_yield: ArrayLike = 0.0,
    option_type: Union[str, npt.NDArray[np.str_]] = "C",
) -> Array:
    r""":math:`\partial V/\partial S` per share.

    At expiry (or with no IV) returns the terminal delta: 1/0 for calls, -1/0 for puts,
    which is exactly the value charm is driving delta *toward*.
    """
    s, k, t, v, r, q, valid = _prepare(spot, strike, tte, sigma, rate, div_yield)
    call = np.broadcast_to(_is_call(option_type), s.shape)
    d1, _ = d1_d2(s, k, t, v, r, q)
    disc_q = np.exp(-q * t)
    live = np.where(call, disc_q * norm_cdf(d1), -disc_q * norm_cdf(-d1))
    itm = np.where(call, (s > k).astype(np.float64), -(s < k).astype(np.float64))
    return np.asarray(np.where(valid, live, itm), dtype=np.float64)


def bs_gamma(
    spot: ArrayLike,
    strike: ArrayLike,
    tte: ArrayLike,
    sigma: ArrayLike,
    rate: ArrayLike = 0.0,
    div_yield: ArrayLike = 0.0,
) -> Array:
    r""":math:`\partial^2 V/\partial S^2` per share. Identical for calls and puts."""
    s, k, t, v, r, q, valid = _prepare(spot, strike, tte, sigma, rate, div_yield)
    d1, _ = d1_d2(s, k, t, v, r, q)
    out = np.zeros_like(s)
    if np.any(valid):
        idx = valid
        out[idx] = (
            np.exp(-q[idx] * t[idx]) * norm_pdf(d1[idx]) / (s[idx] * v[idx] * np.sqrt(t[idx]))
        )
    return out


def bs_vega(
    spot: ArrayLike,
    strike: ArrayLike,
    tte: ArrayLike,
    sigma: ArrayLike,
    rate: ArrayLike = 0.0,
    div_yield: ArrayLike = 0.0,
) -> Array:
    r""":math:`\partial V/\partial\sigma` per share, per **1.00** of vol (not per point)."""
    s, k, t, v, r, q, valid = _prepare(spot, strike, tte, sigma, rate, div_yield)
    d1, _ = d1_d2(s, k, t, v, r, q)
    out = np.zeros_like(s)
    if np.any(valid):
        idx = valid
        out[idx] = s[idx] * np.exp(-q[idx] * t[idx]) * norm_pdf(d1[idx]) * np.sqrt(t[idx])
    return out


def bs_theta(
    spot: ArrayLike,
    strike: ArrayLike,
    tte: ArrayLike,
    sigma: ArrayLike,
    rate: ArrayLike = 0.0,
    div_yield: ArrayLike = 0.0,
    option_type: Union[str, npt.NDArray[np.str_]] = "C",
) -> Array:
    r""":math:`\partial V/\partial t` per share, per year of calendar time passing."""
    s, k, t, v, r, q, valid = _prepare(spot, strike, tte, sigma, rate, div_yield)
    call = np.broadcast_to(_is_call(option_type), s.shape)
    d1, d2 = d1_d2(s, k, t, v, r, q)
    out = np.zeros_like(s)
    if np.any(valid):
        idx = valid
        sqrt_t = np.sqrt(t[idx])
        disc_q = np.exp(-q[idx] * t[idx])
        disc_r = np.exp(-r[idx] * t[idx])
        common = -s[idx] * disc_q * norm_pdf(d1[idx]) * v[idx] / (2.0 * sqrt_t)
        call_theta = (
            common
            + q[idx] * s[idx] * disc_q * norm_cdf(d1[idx])
            - r[idx] * k[idx] * disc_r * norm_cdf(d2[idx])
        )
        put_theta = (
            common
            - q[idx] * s[idx] * disc_q * norm_cdf(-d1[idx])
            + r[idx] * k[idx] * disc_r * norm_cdf(-d2[idx])
        )
        out[idx] = np.where(call[idx], call_theta, put_theta)
    return out


def bs_vanna(
    spot: ArrayLike,
    strike: ArrayLike,
    tte: ArrayLike,
    sigma: ArrayLike,
    rate: ArrayLike = 0.0,
    div_yield: ArrayLike = 0.0,
) -> Array:
    r""":math:`\partial\Delta/\partial\sigma = -e^{-qT}\varphi(d_1)\,d_2/\sigma`.

    Per share, per **1.00** of vol. Identical for calls and puts (a consequence of
    put-call parity: the two deltas differ by a term with no vol dependence).

    Reading the sign: vanna is negative below the ATM-forward and positive above it. For a
    dealer who is *short* downside puts, falling IV shrinks those put deltas toward zero,
    which unwinds the short-underlying hedge — mechanical buying. That is the Vanna half of
    the "market grinds higher on a declining VIX" pattern.
    """
    s, k, t, v, r, q, valid = _prepare(spot, strike, tte, sigma, rate, div_yield)
    d1, d2 = d1_d2(s, k, t, v, r, q)
    out = np.zeros_like(s)
    if np.any(valid):
        idx = valid
        out[idx] = -np.exp(-q[idx] * t[idx]) * norm_pdf(d1[idx]) * d2[idx] / v[idx]
    return out


def bs_charm(
    spot: ArrayLike,
    strike: ArrayLike,
    tte: ArrayLike,
    sigma: ArrayLike,
    rate: ArrayLike = 0.0,
    div_yield: ArrayLike = 0.0,
    option_type: Union[str, npt.NDArray[np.str_]] = "C",
) -> Array:
    r""":math:`\partial\Delta/\partial t = -\partial\Delta/\partial T`.

    Per share, per **year** of calendar time passing. Divide by
    :data:`DAYS_PER_YEAR` for the per-calendar-day delta drift that drives daily
    re-hedging.

    Derivation (call): :math:`\Delta = e^{-qT}\Phi(d_1)`, so

    .. math::
        \frac{\partial\Delta}{\partial T} = -q e^{-qT}\Phi(d_1)
          + e^{-qT}\varphi(d_1)\frac{\partial d_1}{\partial T},\quad
        \frac{\partial d_1}{\partial T} = \frac{b}{\sigma\sqrt{T}}
          - \frac{\ln(S/K) + bT}{2\sigma T^{3/2}}

    with :math:`b = r - q + \sigma^2/2`, and charm is the negative of that. The put case
    substitutes :math:`\Delta = e^{-qT}(\Phi(d_1)-1)`.

    Reading the sign: charm is the *rate at which delta drifts toward its terminal value*.
    An OTM option's delta decays toward zero as expiry approaches, and the effect
    accelerates into the final sessions — which is why the flow is concentrated in
    expiration week rather than spread evenly across the cycle.
    """
    s, k, t, v, r, q, valid = _prepare(spot, strike, tte, sigma, rate, div_yield)
    call = np.broadcast_to(_is_call(option_type), s.shape)
    d1, _ = d1_d2(s, k, t, v, r, q)
    out = np.zeros_like(s)
    if np.any(valid):
        idx = valid
        s_i, k_i, t_i, v_i, r_i, q_i = s[idx], k[idx], t[idx], v[idx], r[idx], q[idx]
        sqrt_t = np.sqrt(t_i)
        b = r_i - q_i + 0.5 * v_i**2
        dd1_dt = b / (v_i * sqrt_t) - (np.log(s_i / k_i) + b * t_i) / (2.0 * v_i * t_i * sqrt_t)
        disc_q = np.exp(-q_i * t_i)
        pdf_d1 = norm_pdf(d1[idx])
        # d(delta)/dT for call and put (T = time to expiry)
        ddelta_dtte_call = -q_i * disc_q * norm_cdf(d1[idx]) + disc_q * pdf_d1 * dd1_dt
        ddelta_dtte_put = -q_i * disc_q * (norm_cdf(d1[idx]) - 1.0) + disc_q * pdf_d1 * dd1_dt
        out[idx] = -np.where(call[idx], ddelta_dtte_call, ddelta_dtte_put)
    return out


def bs_greeks(
    spot: ArrayLike,
    strike: ArrayLike,
    tte: ArrayLike,
    sigma: ArrayLike,
    rate: ArrayLike = 0.0,
    div_yield: ArrayLike = 0.0,
    option_type: Union[str, npt.NDArray[np.str_]] = "C",
) -> Dict[str, Array]:
    """Compute every greek dealerflow needs in one pass.

    Returns a dict with keys ``delta, gamma, vega, theta, vanna, charm`` — all per share,
    with the unit conventions documented at module level.
    """
    return {
        "delta": bs_delta(spot, strike, tte, sigma, rate, div_yield, option_type),
        "gamma": bs_gamma(spot, strike, tte, sigma, rate, div_yield),
        "vega": bs_vega(spot, strike, tte, sigma, rate, div_yield),
        "theta": bs_theta(spot, strike, tte, sigma, rate, div_yield, option_type),
        "vanna": bs_vanna(spot, strike, tte, sigma, rate, div_yield),
        "charm": bs_charm(spot, strike, tte, sigma, rate, div_yield, option_type),
    }
