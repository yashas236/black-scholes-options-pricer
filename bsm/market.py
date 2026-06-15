"""Compare BSM model prices against live option-market quotes.

This module pulls a real option chain from Yahoo Finance (via ``yfinance``),
cleans it to liquid contracts, backs out each option's implied volatility from
its mid price, and measures how closely the model reprices the market. All
network access is confined to :func:`fetch_chain` / :func:`get_risk_free_rate`
so the pricing core stays offline-testable.
"""
from __future__ import annotations

import datetime as _dt
import warnings

import numpy as np
import pandas as pd

from .black_scholes import price as bs_price
from .implied_vol import implied_vol

warnings.filterwarnings("ignore")

DEFAULT_RISK_FREE = 0.043  # fallback if the T-bill quote is unavailable


def get_risk_free_rate() -> float:
    """Best-effort risk-free rate from the 13-week T-bill (^IRX), as a decimal."""
    try:
        import yfinance as yf

        irx = yf.Ticker("^IRX").history(period="5d")["Close"].dropna()
        if len(irx):
            return float(irx.iloc[-1]) / 100.0
    except Exception:
        pass
    return DEFAULT_RISK_FREE


def fetch_chain(
    ticker: str,
    expiry: str | None = None,
    option_type: str = "call",
    min_volume: int = 5,
    max_rel_spread: float = 0.5,
):
    """Fetch and clean a liquid option chain.

    Returns
    -------
    (df, meta) : (pandas.DataFrame, dict)
        ``df`` has columns strike, bid, ask, lastPrice, volume, openInterest, mid.
        ``meta`` carries spot, expiry, T (years), r and the option_type.
    """
    import yfinance as yf

    tk = yf.Ticker(ticker)
    spot = float(tk.history(period="1d")["Close"].iloc[-1])

    expiries = tk.options
    if not expiries:
        raise RuntimeError(f"no listed options for {ticker!r}")
    if expiry is None:
        # pick the first expiry at least ~25 days out (avoids 0-DTE pin effects)
        today = _dt.date.today()
        far = [e for e in expiries if (_dt.date.fromisoformat(e) - today).days >= 25]
        expiry = far[0] if far else expiries[-1]

    chain = tk.option_chain(expiry)
    df = (chain.calls if option_type.lower().startswith("c") else chain.puts).copy()

    days = max((_dt.date.fromisoformat(expiry) - _dt.date.today()).days, 1)
    T = days / 365.0
    r = get_risk_free_rate()

    df = df[(df["bid"] > 0) & (df["ask"] > 0)].copy()
    df["mid"] = (df["bid"] + df["ask"]) / 2.0
    df["rel_spread"] = (df["ask"] - df["bid"]) / df["mid"]
    df = df[(df["rel_spread"] <= max_rel_spread) & (df["volume"].fillna(0) >= min_volume)]
    df = df[["strike", "bid", "ask", "lastPrice", "volume", "openInterest", "mid"]].reset_index(drop=True)

    meta = dict(ticker=ticker, spot=spot, expiry=expiry, T=T, r=r, option_type=option_type, days=days)
    return df, meta


def analyze(df: pd.DataFrame, meta: dict) -> pd.DataFrame:
    """Add implied vol, model price and pricing error columns.

    Two model prices are reported:
      * ``model_iv``   - reprice each option with its own implied vol
                         (round-trip; validates the IV inversion).
      * ``model_atm``  - reprice every option with a *single* ATM implied vol
                         (the real test: does one BSM vol fit the smile?).
    """
    S, r, T, ot = meta["spot"], meta["r"], meta["T"], meta["option_type"]
    out = df.copy()

    out["impl_vol"] = [
        implied_vol(m, S, k, r, T, option_type=ot)
        for m, k in zip(out["mid"], out["strike"])
    ]

    out["model_iv"] = [
        bs_price(S, k, r, sig, T, option_type=ot) if np.isfinite(sig) else np.nan
        for k, sig in zip(out["strike"], out["impl_vol"])
    ]

    atm_vol = _atm_vol(out, S)
    out["model_atm"] = [bs_price(S, k, r, atm_vol, T, option_type=ot) for k in out["strike"]]

    out["err_iv_pct"] = (out["model_iv"] - out["mid"]).abs() / out["mid"] * 100
    out["err_atm_pct"] = (out["model_atm"] - out["mid"]).abs() / out["mid"] * 100
    out["moneyness"] = out["strike"] / S
    out.attrs["atm_vol"] = atm_vol
    return out


def _atm_vol(df: pd.DataFrame, spot: float) -> float:
    """Implied vol of the option whose strike is closest to spot."""
    valid = df.dropna(subset=["impl_vol"])
    if valid.empty:
        return 0.20
    i = (valid["strike"] - spot).abs().idxmin()
    return float(valid.loc[i, "impl_vol"])


def summary(df: pd.DataFrame, meta: dict, near_atm: float = 0.05) -> dict:
    """Headline error statistics, focused on liquid near-the-money contracts."""
    band = df[(df["moneyness"] - 1).abs() <= near_atm]
    return {
        "ticker": meta["ticker"],
        "spot": round(meta["spot"], 2),
        "expiry": meta["expiry"],
        "days_to_expiry": meta["days"],
        "risk_free": round(meta["r"], 4),
        "atm_vol": round(df.attrs.get("atm_vol", float("nan")), 4),
        "n_contracts": int(len(df)),
        "n_near_atm": int(len(band)),
        "roundtrip_median_err_pct": round(float(df["err_iv_pct"].median()), 3),
        "single_vol_median_err_pct_near_atm": round(float(band["err_atm_pct"].median()), 3),
        "single_vol_mean_err_pct_near_atm": round(float(band["err_atm_pct"].mean()), 3),
    }
