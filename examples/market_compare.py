"""Compare BSM model prices to LIVE option quotes from Yahoo Finance.

    python -m examples.market_compare            # defaults to SPY calls
    python -m examples.market_compare AAPL put

Saves a per-contract CSV and a two-panel chart (model-vs-market, IV smile)
to outputs/, and prints the headline pricing-error statistics.
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from bsm.market import fetch_chain, analyze, summary

OUT = os.path.join(_ROOT, "outputs")
os.makedirs(OUT, exist_ok=True)


def run(ticker="SPY", option_type="call"):
    print(f"Fetching live {option_type} chain for {ticker} ...")
    df, meta = fetch_chain(ticker, option_type=option_type)
    res = analyze(df, meta)
    s = summary(res, meta)

    print("\n=== Live model-vs-market summary ===")
    for k, v in s.items():
        print(f"  {k:38s}: {v}")

    csv_path = os.path.join(OUT, f"market_compare_{ticker}_{option_type}.csv")
    res.round(4).to_csv(csv_path, index=False)
    print("\nwrote", os.path.relpath(csv_path, os.path.dirname(OUT)))

    _plot(res, meta, s)
    return s


def _plot(res, meta, s):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    ax[0].scatter(res["strike"], res["mid"], s=28, label="market mid", zorder=3)
    ax[0].plot(res["strike"], res["model_atm"], color="crimson", lw=2,
               label=f"BSM @ ATM vol={s['atm_vol']:.1%}")
    ax[0].axvline(meta["spot"], color="k", lw=0.7, alpha=0.5, label=f"spot {meta['spot']:.2f}")
    ax[0].set_title(f"{meta['ticker']} {meta['option_type']}s  exp {meta['expiry']}")
    ax[0].set_xlabel("strike")
    ax[0].set_ylabel("price")
    ax[0].legend()
    ax[0].grid(alpha=0.25)

    ax[1].scatter(res["moneyness"], res["impl_vol"] * 100, s=28, color="darkgreen")
    ax[1].axvline(1.0, color="k", lw=0.7, alpha=0.5)
    ax[1].set_title("Implied-volatility smile")
    ax[1].set_xlabel("moneyness  (K / S)")
    ax[1].set_ylabel("implied vol (%)")
    ax[1].grid(alpha=0.25)

    fig.suptitle(
        f"BSM vs live market — single-vol median error (near-ATM): "
        f"{s['single_vol_median_err_pct_near_atm']}%"
    )
    fig.tight_layout()
    path = os.path.join(OUT, f"market_compare_{meta['ticker']}_{meta['option_type']}.png")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("wrote", os.path.relpath(path, os.path.dirname(OUT)))


if __name__ == "__main__":
    ticker = sys.argv[1] if len(sys.argv) > 1 else "SPY"
    otype = sys.argv[2] if len(sys.argv) > 2 else "call"
    try:
        run(ticker, otype)
    except Exception as e:
        print(f"\n[!] Live comparison failed ({type(e).__name__}: {e}).")
        print("    Yahoo Finance may be rate-limiting or the market may be closed.")
        print("    The pricing core and other examples do not require network access.")
        sys.exit(1)
