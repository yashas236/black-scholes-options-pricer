"""Worked pricing example: prices, full Greeks, and a put-call parity check.

    python -m examples.price_demo
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from bsm import EuropeanOption, call_price, put_price


def banner(title):
    print("\n" + title)
    print("-" * len(title))


def main():
    # ---- Textbook reference case (Hull) -------------------------------------
    params = dict(S=100.0, K=100.0, r=0.05, sigma=0.20, T=1.0, q=0.0)
    banner("European options on S=100, K=100, r=5%, sigma=20%, T=1y, q=0")

    for ot in ("call", "put"):
        opt = EuropeanOption(**params, option_type=ot)
        g = opt.greeks(scaled=True)  # desk units: vega/rho per 1%, theta per day
        print(f"\n{ot.upper()}  price = {g['price']:.4f}")
        print(f"  delta = {g['delta']:+.4f}   gamma = {g['gamma']:+.4f}")
        print(f"  vega  = {g['vega']:+.4f} /1% vol")
        print(f"  theta = {g['theta']:+.4f} /day")
        print(f"  rho   = {g['rho']:+.4f} /1% rate")

    # ---- Put-call parity:  C - P = S e^{-qT} - K e^{-rT} --------------------
    banner("Put-call parity check")
    c = call_price(**params)
    p = put_price(**params)
    lhs = c - p
    rhs = params["S"] * np.exp(-params["q"] * params["T"]) - params["K"] * np.exp(
        -params["r"] * params["T"]
    )
    print(f"C - P            = {lhs:.6f}")
    print(f"S e^-qT - K e^-rT = {rhs:.6f}")
    print(f"abs difference    = {abs(lhs - rhs):.2e}  (should be ~0)")

    # ---- Implied-vol round trip --------------------------------------------
    banner("Implied volatility round-trip")
    true_sigma = 0.31
    mkt = EuropeanOption(S=420, K=440, r=0.043, sigma=true_sigma, T=0.5, option_type="call")
    quote = mkt.price()
    recovered = mkt.implied_vol(quote)
    print(f"true sigma      = {true_sigma:.4f}")
    print(f"model price     = {quote:.4f}")
    print(f"recovered sigma = {recovered:.4f}")


if __name__ == "__main__":
    main()
