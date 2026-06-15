"""Generate the chart set saved under outputs/.

    python -m examples.greeks_plots

Produces:
    outputs/option_value_vs_spot.png   value & payoff for a call and a put
    outputs/greeks_vs_spot.png         the five Greeks across spot
    outputs/price_vs_volatility.png    price sensitivity to volatility
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bsm import call_price, put_price, delta, gamma, vega, theta, rho

OUT = os.path.join(_ROOT, "outputs")
os.makedirs(OUT, exist_ok=True)
K, r, sigma, T, q = 100.0, 0.05, 0.20, 1.0, 0.0
S = np.linspace(40, 160, 240)


def _save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("wrote", os.path.relpath(path, os.path.dirname(OUT)))


def plot_value_vs_spot():
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for a, ot, payoff in zip(ax, ("call", "put"), (np.maximum(S - K, 0), np.maximum(K - S, 0))):
        val = call_price(S, K, r, sigma, T, q) if ot == "call" else put_price(S, K, r, sigma, T, q)
        a.plot(S, val, label=f"BSM value (T={T}y)", lw=2)
        a.plot(S, payoff, "--", color="grey", label="payoff at expiry")
        a.axvline(K, color="k", lw=0.6, alpha=0.4)
        a.set_title(f"European {ot}")
        a.set_xlabel("spot S")
        a.set_ylabel("option value")
        a.legend()
        a.grid(alpha=0.25)
    fig.suptitle("Option value vs spot  (K=100, r=5%, sigma=20%)")
    _save(fig, "option_value_vs_spot.png")


def plot_greeks_vs_spot():
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    series = [
        ("Delta", lambda: (delta(S, K, r, sigma, T, q, "call"), delta(S, K, r, sigma, T, q, "put"))),
        ("Gamma", lambda: (gamma(S, K, r, sigma, T, q), None)),
        ("Vega (/1%)", lambda: (vega(S, K, r, sigma, T, q) / 100, None)),
        ("Theta (/day)", lambda: (theta(S, K, r, sigma, T, q, "call") / 365, theta(S, K, r, sigma, T, q, "put") / 365)),
        ("Rho (/1%)", lambda: (rho(S, K, r, sigma, T, q, "call") / 100, rho(S, K, r, sigma, T, q, "put") / 100)),
    ]
    for ax, (name, fn) in zip(axes.ravel(), series):
        c, p = fn()
        ax.plot(S, c, label="call" if p is not None else None, lw=2)
        if p is not None:
            ax.plot(S, p, label="put", lw=2)
            ax.legend()
        ax.axvline(K, color="k", lw=0.6, alpha=0.4)
        ax.set_title(name)
        ax.set_xlabel("spot S")
        ax.grid(alpha=0.25)
    axes.ravel()[-1].axis("off")
    fig.suptitle("Greeks vs spot  (K=100, r=5%, sigma=20%, T=1y)")
    fig.tight_layout()
    _save(fig, "greeks_vs_spot.png")


def plot_price_vs_vol():
    vols = np.linspace(0.05, 0.80, 200)
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for k, style in zip((90, 100, 110), ("-", "--", ":")):
        ax.plot(vols * 100, call_price(100, k, r, vols, T, q), style, lw=2, label=f"K={k}")
    ax.set_title("Call price vs volatility  (S=100, r=5%, T=1y)")
    ax.set_xlabel("volatility (%)")
    ax.set_ylabel("call price")
    ax.legend()
    ax.grid(alpha=0.25)
    _save(fig, "price_vs_volatility.png")


if __name__ == "__main__":
    plot_value_vs_spot()
    plot_greeks_vs_spot()
    plot_price_vs_vol()
    print("done")
