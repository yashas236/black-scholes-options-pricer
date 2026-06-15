"""Implied volatility: invert the Black-Scholes price for sigma.

Given an observed option price, recover the volatility that the BSM model would
need for its theoretical price to match the market. We use Newton-Raphson
(fast, quadratic convergence using vega as the derivative) and fall back to
Brent's method on a bracketed interval when Newton wanders out of bounds or
vega is near zero (deep ITM/OTM options).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from .black_scholes import call_price, put_price, vega, _normalize_type

__all__ = ["implied_vol"]


def _price_fn(option_type):
    return call_price if _normalize_type(option_type) == "call" else put_price


def _intrinsic_bounds(S, K, r, T, q, option_type):
    """No-arbitrage price bounds; an observed price outside them has no IV."""
    disc_r, disc_q = np.exp(-r * T), np.exp(-q * T)
    if _normalize_type(option_type) == "call":
        lower = max(S * disc_q - K * disc_r, 0.0)
        upper = S * disc_q
    else:
        lower = max(K * disc_r - S * disc_q, 0.0)
        upper = K * disc_r
    return lower, upper


def implied_vol(
    market_price,
    S,
    K,
    r,
    T,
    q=0.0,
    option_type="call",
    tol=1e-8,
    max_iter=100,
    lo=1e-6,
    hi=5.0,
):
    """Return the Black-Scholes implied volatility for a single option.

    Returns ``np.nan`` when the price violates no-arbitrage bounds (so no real
    volatility reproduces it) or the solver cannot converge.
    """
    market_price = float(market_price)
    S, K, r, T, q = map(float, (S, K, r, T, q))
    pf = _price_fn(option_type)

    lower, upper = _intrinsic_bounds(S, K, r, T, q, option_type)
    # Allow a tiny tolerance for rounding in quoted prices.
    if market_price < lower - 1e-6 or market_price > upper + 1e-6:
        return np.nan

    # --- Newton-Raphson ---------------------------------------------------- #
    sigma = 0.20  # sensible starting guess
    for _ in range(max_iter):
        diff = pf(S, K, r, sigma, T, q) - market_price
        if abs(diff) < tol:
            return float(sigma)
        v = vega(S, K, r, sigma, T, q)
        if v < 1e-10:  # vega too flat for a reliable Newton step
            break
        sigma -= diff / v
        if sigma <= lo or sigma >= hi or not np.isfinite(sigma):
            break  # left the sensible region -> hand off to Brent

    # --- Brent fallback on a bracket --------------------------------------- #
    f = lambda s: pf(S, K, r, s, T, q) - market_price
    try:
        if f(lo) * f(hi) > 0:
            return np.nan  # no sign change -> no root in [lo, hi]
        return float(brentq(f, lo, hi, xtol=tol, maxiter=max_iter))
    except (ValueError, RuntimeError):
        return np.nan
