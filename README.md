# Advanced Data Analytics — Semester Project

When building a mean-variance portfolio, what improves out-of-sample performance more:
a better return forecast or a better risk estimate? Does the answer depend on stock
volatility or on the period?

## Install

Run: pip install -r requirements.txt

Python 3.12. The Nuvolos workspace is enough (no GPU needed).

## Run, in order

1. code/01_get_data.ipynb       (downloads S&P 500 constituent prices, 2-5 min)
2. code/01b_get_riskfree.ipynb  (downloads the Treasury bill rate, < 1 min)
3. code/02_clean.ipynb          (cleans and filters the dataset, 1 min)
4. code/03_features.ipynb       (builds the monthly signals and the target, < 1 min)
5. code/04_forecasts.ipynb      (forecasts returns: sample mean, ridge, boosted trees, 1 min)
6. code/05_portfolios.ipynb     (builds the portfolios month by month, 3 min)
7. code/06_results.ipynb        (tests, and all figures and tables of the paper, < 1 min)

Each notebook must be run top to bottom from a fresh kernel. It loads what the previous
stage saved in data/. Shared settings and functions are in code/helpers.py. Figures are
saved in figures/ and tables in tables/.

Note: 01, 01b and 02 use live data, so re-running them can give a slightly different
universe (Wikipedia's index list and Yahoo Finance change over time). The committed files
data/prices_clean.pkl and data/riskfree.csv are behind all reported results.
**To reproduce the paper, start at 03_features.ipynb.**

## Data

- Ticker list: Wikipedia, "List of S&P 500 companies" (current constituents).
- Prices: Yahoo Finance, via the yfinance Python package. Daily adjusted
  closing prices, requested for 2010-01-01 to 2025-01-01.
- Risk-free rate: 13-week US Treasury bill yield (^IRX), Yahoo Finance.
- See code/02_clean.ipynb for the full cleaning process and documented decisions
  (excluded tickers, coverage filtering, stale-price detection, survivorship bias).
- Final cleaned dataset: 431 tickers, 3402 trading days (2011-06-24 to 2024-12-31),
  saved at data/prices_clean.pkl (included in this repository).
- data/raw_prices.pkl is not included (large, fully regenerable by running
  01_get_data.ipynb).

AI tools used are declared in the appendix of the paper.