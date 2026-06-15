# Black-Scholes Derivatives Pricing Model

A clean, tested Python implementation of the **Black-Scholes-Merton (BSM)** model
for European options: prices, the full set of Greeks, an implied-volatility
solver, and a script that validates the model against **live option quotes**.

The pricing core depends only on NumPy and SciPy, is fully vectorized, and is
covered by a unit-test suite that checks it against textbook values, put-call
parity, and finite-difference Greeks.

---

## Features

- **Pricing** of European calls and puts under the generalized BSM model
  (continuous dividend yield `q`; set `q=0` for the classic Black-Scholes case).
- **All five Greeks** — Delta, Gamma, Vega, Theta, Rho — analytically, for both
  calls and puts, with optional trading-desk scaling (vega/rho per 1%, theta per day).
- **Implied volatility** via Newton-Raphson with a robust Brent's-method fallback
  and no-arbitrage bound checks.
- **Live-market validation** — pulls a real option chain from Yahoo Finance,
  backs out the implied-vol smile, and measures the model's pricing error.
- **Vectorized**: every function accepts NumPy arrays (price a whole strike ladder
  in one call).
- **Tested**: 11 unit tests, including analytic-vs-finite-difference Greek checks.

---

## The model

For an underlying with spot `S`, strike `K`, risk-free rate `r`, volatility `sigma`,
time to expiry `T`, and dividend yield `q`:

```
d1 = [ ln(S/K) + (r - q + sigma^2 / 2) * T ] / (sigma * sqrt(T))
d2 = d1 - sigma * sqrt(T)

Call = S e^(-qT) N(d1) - K e^(-rT) N(d2)
Put  = K e^(-rT) N(-d2) - S e^(-qT) N(-d1)
```

where `N(.)` is the standard-normal CDF. The Greeks are the analytic partial
derivatives of these prices (see [`bsm/black_scholes.py`](bsm/black_scholes.py)).

---

## Project structure

```
black-scholes-options-pricer/
├── bsm/
│   ├── black_scholes.py    # pricing + Greeks (the core)
│   ├── implied_vol.py      # Newton-Raphson + Brent IV solver
│   ├── market.py           # live-quote fetch & error analysis
│   └── option.py           # EuropeanOption convenience class
├── examples/
│   ├── price_demo.py       # prices, Greeks, parity, IV round-trip
│   ├── greeks_plots.py     # generates the charts in outputs/
│   └── market_compare.py   # model vs live market quotes
├── tests/
│   └── test_black_scholes.py
├── outputs/                # sample charts & CSV (committed as reference)
├── requirements.txt
└── README.md
```

---

## Quickstart

```bash
git clone <this-repo-url>
cd black-scholes-options-pricer

python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m pytest -q                  # run the tests (11 passing)
python -m examples.price_demo        # worked pricing example
python -m examples.greeks_plots      # regenerate the charts
python -m examples.market_compare SPY call   # validate against live quotes
```

### Library usage

```python
from bsm import EuropeanOption, call_price, greeks, implied_vol

# Functional API
call_price(S=100, K=100, r=0.05, sigma=0.20, T=1.0)        # -> 10.4506

# Object API + Greeks (desk units)
opt = EuropeanOption(S=100, K=100, r=0.05, sigma=0.20, T=1.0, option_type="call")
opt.price()                 # 10.4506
opt.greeks(scaled=True)     # {'delta': 0.6368, 'vega': 0.3752/1%, 'theta': -0.0176/day, ...}

# Back out implied volatility from a quoted price
implied_vol(market_price=12.5, S=100, K=100, r=0.05, T=1.0, option_type="call")
```

---

## Example output

```
European options on S=100, K=100, r=5%, sigma=20%, T=1y, q=0
CALL  price = 10.4506
  delta = +0.6368   gamma = +0.0188
  vega  = +0.3752 /1% vol
  theta = -0.0176 /day
  rho   = +0.5323 /1% rate

Put-call parity check
C - P             = 4.877058
S e^-qT - K e^-rT = 4.877058
abs difference    = 0.00e+00  (should be ~0)
```

### Charts (`outputs/`)

| | |
|---|---|
| `option_value_vs_spot.png` | BSM value vs payoff at expiry, call & put |
| `greeks_vs_spot.png` | Delta, Gamma, Vega, Theta, Rho across spot |
| `price_vs_volatility.png` | Price sensitivity to volatility, by strike |
| `market_compare_SPY_call.png` | Model vs live quotes + implied-vol smile |

---

## Validation against live quotes

`examples/market_compare.py` pulls a live chain, backs out each contract's
implied volatility, and measures pricing error. Two views:

- **Per-contract (round-trip):** repricing each option with *its own* implied
  volatility recovers the market mid essentially exactly — **median error 0.0%**.
  This validates the implied-vol inversion.
- **Single-volatility:** pricing every contract with one at-the-money volatility
  reprices near-the-money options to a **median ~2.8%** of mid in a representative
  run (SPY, 25 days to expiry). Error widens in the wings — this is the
  **volatility smile**, the well-known limitation of constant-volatility
  Black-Scholes, not a bug in the implementation.

> Exact figures vary from run to run because they depend on live market data and
> the time of day. The script prints the numbers for your run and saves the
> per-contract detail to `outputs/market_compare_*.csv`.

---

## Testing

```bash
python -m pytest -q
```

The suite verifies: Hull textbook prices, put-call parity (with and without
dividends), intrinsic value at expiry, Delta/Gamma/Vega/Theta/Rho against central
finite differences, implied-vol round-trip recovery, arbitrage-bound rejection,
and vectorized pricing.

---

## Assumptions & scope

- European exercise (no early exercise / American options).
- Constant volatility and interest rate over the option's life.
- Continuous dividend yield (no discrete dividend schedule).
- The risk-free rate defaults to the 13-week T-bill (`^IRX`); it falls back to a
  constant if that quote is unavailable.

## License

MIT — see `LICENSE`.
