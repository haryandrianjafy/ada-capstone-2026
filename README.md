# Advanced Data Analytics — Semester Project

Do regularized and non-linear return predictors beat the classical sample mean in
mean-variance portfolios out-of-sample, and does this depend on stock volatility
or on the period?

## Install

Run: pip install -r requirements.txt

## Run, in order

1. code/01_get_data.ipynb   (downloads S&P 500 constituent prices)
2. code/02_clean.ipynb      (cleans and filters the dataset)

Both notebooks must be run top to bottom from a fresh kernel. Each stage loads what
the previous stage saved and writes its own output to data/.

Note: stage 1 downloads live data, so re-running it can give a slightly different
universe (Wikipedia's index list and Yahoo Finance change over time). The committed
file data/prices_clean.pkl is the dataset behind all reported results, and later
stages load it directly, so stages 1 and 2 do not need to be re-run to reproduce them.

## Data

- Ticker list: Wikipedia, "List of S&P 500 companies" (current constituents).
- Prices: Yahoo Finance, via the yfinance Python package. Daily adjusted
  closing prices, requested for 2010-01-01 to 2025-01-01.
- See code/02_clean.ipynb for the full cleaning process and documented decisions
  (excluded tickers, coverage filtering, stale-price detection, survivorship bias).
- Final cleaned dataset: 431 tickers, 3402 trading days (2011-06-24 to 2024-12-31),
  saved at data/prices_clean.pkl (included in this repository).
- data/raw_prices.pkl is not included (large, fully regenerable by running
  01_get_data.ipynb).