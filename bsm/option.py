"""Ergonomic object wrapper around the functional pricing core."""
from __future__ import annotations

from dataclasses import dataclass

from .black_scholes import price, greeks
from .implied_vol import implied_vol

__all__ = ["EuropeanOption"]


@dataclass
class EuropeanOption:
    """A European option described by its contract and market parameters.

    Example
    -------
    >>> opt = EuropeanOption(S=100, K=100, r=0.05, sigma=0.20, T=1.0, option_type="call")
    >>> round(opt.price(), 4)
    10.4506
    """

    S: float
    K: float
    r: float
    sigma: float
    T: float
    q: float = 0.0
    option_type: str = "call"

    def price(self) -> float:
        return price(self.S, self.K, self.r, self.sigma, self.T, self.q, self.option_type)

    def greeks(self, scaled: bool = False) -> dict:
        return greeks(
            self.S, self.K, self.r, self.sigma, self.T, self.q, self.option_type, scaled=scaled
        )

    def implied_vol(self, market_price: float) -> float:
        """Implied volatility consistent with an observed ``market_price``."""
        return implied_vol(
            market_price, self.S, self.K, self.r, self.T, self.q, self.option_type
        )

    def __repr__(self) -> str:  # concise, informative
        return (
            f"EuropeanOption({self.option_type}, S={self.S}, K={self.K}, "
            f"r={self.r}, sigma={self.sigma}, T={self.T}, q={self.q})"
        )
