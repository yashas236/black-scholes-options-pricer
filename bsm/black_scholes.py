"""Generalized Black-Scholes-Merton model for European options.

The Black-Scholes-Merton (BSM) model prices a European option on an underlying
that pays a continuous dividend yield ``q``. Setting ``q = 0`` recovers the
classic Black-Scholes formula for a non-dividend-paying stock.

Notation
--------
S     : spot price of the underlying
K     : strike price
r     : continuously-compounded risk-free rate (annualized, e.g. 0.05)
sigma : volatility of returns (annualized, e.g. 0.20)
T     : time to expiry in years (e.g. 0.5 for six months)
q     : continuous dividend yield (annualized, default 0.0)

All functions are vectorized: every argument accepts a float or a NumPy
array and the usual broadcasting rules apply.

Greeks are returned in their *raw* mathematical units (sensitivity per unit
change in the underlying parameter). For trading-desk conventions:
    - vega / rho are usually quoted per 1% move  -> divide by 100
    - theta is usually quoted per calendar day   -> divide by 365
The :func:`greeks` helper exposes a ``scaled`` flag for this.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

__all__ = [
    "d1",
    "d2",
    "call_price",
    "put_price",
    "price",
    "delta",
    "gamma",
    "vega",
    "theta",
    "rho",
    "greeks",
]

_EPS = 1e-12  # guards divisions when sigma or T collapse to zero


def _validate(sigma, T):
    sigma = np.asarray(sigma, dtype=float)
    T = np.asarray(T, dtype=float)
    if np.any(sigma < 0):
        raise ValueError("volatility sigma must be non-negative")
    if np.any(T < 0):
        raise ValueError("time to expiry T must be non-negative")
    return sigma, T


def d1(S, K, r, sigma, T, q=0.0):
    """First Black-Scholes auxiliary term ``d1``."""
    S, K, r, q = map(lambda x: np.asarray(x, dtype=float), (S, K, r, q))
    sigma, T = _validate(sigma, T)
    denom = sigma * np.sqrt(T) + _EPS
    return (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / denom


def d2(S, K, r, sigma, T, q=0.0):
    """Second Black-Scholes auxiliary term ``d2 = d1 - sigma*sqrt(T)``."""
    sigma, T = _validate(sigma, T)
    return d1(S, K, r, sigma, T, q) - sigma * np.sqrt(T)


def call_price(S, K, r, sigma, T, q=0.0):
    """Price of a European call option."""
    S, K, r, q = map(lambda x: np.asarray(x, dtype=float), (S, K, r, q))
    sigma, T = _validate(sigma, T)
    D1 = d1(S, K, r, sigma, T, q)
    D2 = D1 - sigma * np.sqrt(T)
    val = S * np.exp(-q * T) * norm.cdf(D1) - K * np.exp(-r * T) * norm.cdf(D2)
    # At expiry (or zero vol) collapse to intrinsic value.
    intrinsic = np.maximum(S - K, 0.0)
    val = np.where((T <= _EPS) | (sigma <= _EPS), intrinsic, val)
    return val if val.ndim else float(val)


def put_price(S, K, r, sigma, T, q=0.0):
    """Price of a European put option."""
    S, K, r, q = map(lambda x: np.asarray(x, dtype=float), (S, K, r, q))
    sigma, T = _validate(sigma, T)
    D1 = d1(S, K, r, sigma, T, q)
    D2 = D1 - sigma * np.sqrt(T)
    val = K * np.exp(-r * T) * norm.cdf(-D2) - S * np.exp(-q * T) * norm.cdf(-D1)
    intrinsic = np.maximum(K - S, 0.0)
    val = np.where((T <= _EPS) | (sigma <= _EPS), intrinsic, val)
    return val if val.ndim else float(val)


def price(S, K, r, sigma, T, q=0.0, option_type="call"):
    """Price a European ``call`` or ``put`` (dispatch helper)."""
    ot = _normalize_type(option_type)
    return call_price(S, K, r, sigma, T, q) if ot == "call" else put_price(S, K, r, sigma, T, q)


# --------------------------------------------------------------------------- #
# Greeks
# --------------------------------------------------------------------------- #
def delta(S, K, r, sigma, T, q=0.0, option_type="call"):
    """dPrice/dSpot."""
    ot = _normalize_type(option_type)
    D1 = d1(S, K, r, sigma, T, q)
    disc = np.exp(-np.asarray(q, dtype=float) * np.asarray(T, dtype=float))
    out = disc * norm.cdf(D1) if ot == "call" else -disc * norm.cdf(-D1)
    return _scalarize(out)


def gamma(S, K, r, sigma, T, q=0.0):
    """d2Price/dSpot2 (identical for calls and puts)."""
    S = np.asarray(S, dtype=float)
    sigma, T = _validate(sigma, T)
    D1 = d1(S, K, r, sigma, T, q)
    disc = np.exp(-np.asarray(q, dtype=float) * T)
    out = disc * norm.pdf(D1) / (S * sigma * np.sqrt(T) + _EPS)
    return _scalarize(out)


def vega(S, K, r, sigma, T, q=0.0):
    """dPrice/dVol, per unit (1.00) change in volatility. Same for call/put."""
    S = np.asarray(S, dtype=float)
    sigma, T = _validate(sigma, T)
    D1 = d1(S, K, r, sigma, T, q)
    disc = np.exp(-np.asarray(q, dtype=float) * T)
    out = S * disc * norm.pdf(D1) * np.sqrt(T)
    return _scalarize(out)


def theta(S, K, r, sigma, T, q=0.0, option_type="call"):
    """dPrice/dTime, per year (negative = time decay)."""
    ot = _normalize_type(option_type)
    S, K, r, q = map(lambda x: np.asarray(x, dtype=float), (S, K, r, q))
    sigma, T = _validate(sigma, T)
    D1 = d1(S, K, r, sigma, T, q)
    D2 = D1 - sigma * np.sqrt(T)
    disc_q = np.exp(-q * T)
    disc_r = np.exp(-r * T)
    term1 = -(S * disc_q * norm.pdf(D1) * sigma) / (2 * np.sqrt(T) + _EPS)
    if ot == "call":
        out = term1 - r * K * disc_r * norm.cdf(D2) + q * S * disc_q * norm.cdf(D1)
    else:
        out = term1 + r * K * disc_r * norm.cdf(-D2) - q * S * disc_q * norm.cdf(-D1)
    return _scalarize(out)


def rho(S, K, r, sigma, T, q=0.0, option_type="call"):
    """dPrice/dRate, per unit (1.00) change in the risk-free rate."""
    ot = _normalize_type(option_type)
    K, r = np.asarray(K, dtype=float), np.asarray(r, dtype=float)
    sigma, T = _validate(sigma, T)
    D2 = d2(S, K, r, sigma, T, q)
    disc_r = np.exp(-r * T)
    out = K * T * disc_r * norm.cdf(D2) if ot == "call" else -K * T * disc_r * norm.cdf(-D2)
    return _scalarize(out)


def greeks(S, K, r, sigma, T, q=0.0, option_type="call", scaled=False):
    """Return all Greeks as a dict.

    Parameters
    ----------
    scaled : bool
        If True, return desk-convention units: vega and rho per 1% move,
        theta per calendar day. If False (default), return raw per-unit values.
    """
    ot = _normalize_type(option_type)
    g = {
        "price": price(S, K, r, sigma, T, q, ot),
        "delta": delta(S, K, r, sigma, T, q, ot),
        "gamma": gamma(S, K, r, sigma, T, q),
        "vega": vega(S, K, r, sigma, T, q),
        "theta": theta(S, K, r, sigma, T, q, ot),
        "rho": rho(S, K, r, sigma, T, q, ot),
    }
    if scaled:
        g["vega"] = g["vega"] / 100.0
        g["rho"] = g["rho"] / 100.0
        g["theta"] = g["theta"] / 365.0
    return g


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _normalize_type(option_type):
    ot = str(option_type).strip().lower()
    if ot in ("c", "call"):
        return "call"
    if ot in ("p", "put"):
        return "put"
    raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")


def _scalarize(arr):
    arr = np.asarray(arr)
    return float(arr) if arr.ndim == 0 else arr
