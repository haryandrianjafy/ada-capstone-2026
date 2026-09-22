# Advanced Data Analytics — Semester Project

Does regression-based estimation of expected stock returns produce mean-variance
portfolios with better out-of-sample risk-adjusted performance than the classical
sample-mean estimator?

## Install

Run: pip install -r requirements.txt

## Run, in order

1. code/01_get_data.ipynb   (downloads S&P 500 constituent prices, ~2-5 min)
2. code/02_clean.ipynb      (cleans and filters the dataset, ~1 min)

Both notebooks must be run top to bottom from a fresh kernel. Each stage loads what
the previous stage saved and writes its own output to data/.

## Data

- Ticker list: Wikipedia, "List of S&P 500 companies" (current constituents).
- Prices: Yahoo Finance, via the yfinance Python package. Daily adjusted
  closing prices, requested for 2010-01-01 to 2025-01-01.
- See code/02_clean.ipynb for the full cleaning process and documented decisions
  (excluded tickers, coverage filtering, stale-price detection, survivorship bias).
- Final cleaned dataset: 432 tickers, 3402 trading days (2011-06-24 to 2024-12-31),
  saved at data/prices_clean.pkl (included in this repository).
- data/raw_prices.pkl is not included (large, fully regenerable by running
  01_get_data.ipynb).