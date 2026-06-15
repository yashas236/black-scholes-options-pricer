"""Black-Scholes-Merton option pricing toolkit.

Public API:
    from bsm import price, greeks, implied_vol, EuropeanOption
"""
from .black_scholes import (
    price,
    call_price,
    put_price,
    greeks,
    delta,
    gamma,
    vega,
    theta,
    rho,
    d1 as _d1,
    d2 as _d2,
)
from .implied_vol import implied_vol
from .option import EuropeanOption

__all__ = [
    "price",
    "call_price",
    "put_price",
    "greeks",
    "delta",
    "gamma",
    "vega",
    "theta",
    "rho",
    "implied_vol",
    "EuropeanOption",
]

__version__ = "1.0.0"
