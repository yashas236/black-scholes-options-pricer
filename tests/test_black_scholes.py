"""Correctness tests for the BSM core.

Run from the repository root:
    python -m pytest -q
"""
import numpy as np
import pytest

from bsm import (
    call_price,
    put_price,
    greeks,
    delta,
    gamma,
    vega,
    theta,
    rho,
    implied_vol,
    EuropeanOption,
)

# Hull, "Options, Futures and Other Derivatives" reference case:
# S=K=100, r=5%, sigma=20%, T=1, q=0  ->  call=10.4506, put=5.5735
HULL = dict(S=100.0, K=100.0, r=0.05, sigma=0.20, T=1.0, q=0.0)


def test_textbook_values():
    assert call_price(**HULL) == pytest.approx(10.4506, abs=1e-4)
    assert put_price(**HULL) == pytest.approx(5.5735, abs=1e-4)


def test_put_call_parity():
    # C - P = S e^{-qT} - K e^{-rT}
    for q in (0.0, 0.03):
        p = dict(HULL, q=q)
        lhs = call_price(**p) - put_price(**p)
        rhs = p["S"] * np.exp(-q * p["T"]) - p["K"] * np.exp(-p["r"] * p["T"])
        assert lhs == pytest.approx(rhs, abs=1e-10)


def test_intrinsic_at_expiry():
    assert call_price(120, 100, 0.05, 0.2, 0.0) == pytest.approx(20.0)
    assert put_price(80, 100, 0.05, 0.2, 0.0) == pytest.approx(20.0)
    assert call_price(80, 100, 0.05, 0.2, 0.0) == pytest.approx(0.0)


def test_delta_bounds():
    assert 0.0 <= delta(**HULL, option_type="call") <= 1.0
    assert -1.0 <= delta(**HULL, option_type="put") <= 0.0


def test_gamma_and_vega_positive():
    assert gamma(**HULL) > 0
    assert vega(**HULL) > 0


@pytest.mark.parametrize("ot", ["call", "put"])
def test_greeks_match_finite_difference(ot):
    """Analytic Greeks must match central finite differences of the price."""
    from bsm.black_scholes import price

    base = dict(HULL, option_type=ot)
    h = 1e-4

    # delta
    fd_delta = (price(**{**base, "S": base["S"] + h}) - price(**{**base, "S": base["S"] - h})) / (2 * h)
    assert delta(**base) == pytest.approx(fd_delta, abs=1e-5)

    # gamma (2nd derivative wrt S)
    fd_gamma = (
        price(**{**base, "S": base["S"] + h})
        - 2 * price(**base)
        + price(**{**base, "S": base["S"] - h})
    ) / h ** 2
    assert gamma(HULL["S"], HULL["K"], HULL["r"], HULL["sigma"], HULL["T"]) == pytest.approx(
        fd_gamma, abs=1e-3
    )

    # vega (wrt sigma)
    fd_vega = (price(**{**base, "sigma": base["sigma"] + h}) - price(**{**base, "sigma": base["sigma"] - h})) / (2 * h)
    assert vega(HULL["S"], HULL["K"], HULL["r"], HULL["sigma"], HULL["T"]) == pytest.approx(
        fd_vega, abs=1e-3
    )

    # rho (wrt r)
    fd_rho = (price(**{**base, "r": base["r"] + h}) - price(**{**base, "r": base["r"] - h})) / (2 * h)
    assert rho(**base) == pytest.approx(fd_rho, abs=1e-3)

    # theta (wrt -T): price decays as T shrinks, so dPrice/dT then negate is handled in formula
    fd_theta = -(price(**{**base, "T": base["T"] + h}) - price(**{**base, "T": base["T"] - h})) / (2 * h)
    assert theta(**base) == pytest.approx(fd_theta, abs=1e-3)


def test_implied_vol_roundtrip():
    """Pricing then inverting must recover the original volatility."""
    for ot in ("call", "put"):
        true_sigma = 0.275
        mkt = EuropeanOption(100, 110, 0.04, true_sigma, 0.5, option_type=ot).price()
        iv = implied_vol(mkt, 100, 110, 0.04, 0.5, option_type=ot)
        assert iv == pytest.approx(true_sigma, abs=1e-6)


def test_implied_vol_rejects_arbitrage():
    # A call cannot be worth more than the (discounted) spot.
    assert np.isnan(implied_vol(1000.0, 100, 100, 0.05, 1.0, option_type="call"))


def test_vectorized_pricing():
    strikes = np.array([80.0, 100.0, 120.0])
    prices = call_price(100.0, strikes, 0.05, 0.2, 1.0)
    assert prices.shape == (3,)
    assert np.all(np.diff(prices) < 0)  # calls cheaper as strike rises


def test_option_class_matches_functions():
    opt = EuropeanOption(**HULL, option_type="call")
    assert opt.price() == pytest.approx(call_price(**HULL))
    assert opt.greeks()["delta"] == pytest.approx(delta(**HULL, option_type="call"))
