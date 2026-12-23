# Advanced Data Analytics — Semester Project

When building a mean-variance portfolio, what improves out-of-sample performance more:
a better return forecast or a better risk estimate? Does the answer depend on stock
volatility or on the period?

## Install

Run: pip install -r requirements.txt

Python 3.12. The Nuvolos workspace is enough (no GPU needed).

## Run, in order

1. code/01_get_data.ipynb       (downloads the stock prices, 2-5 min)
2. code/01b_get_riskfree.ipynb  (downloads the Treasury bill rate, < 1 min)
3. code/02_clean.ipynb          (cleans and filters the dataset, < 1 min)
4. code/03_features.ipynb       (builds the monthly signals and the target, < 1 min)
5. code/04_forecasts.ipynb      (forecasts returns: sample mean, ridge, boosted trees, 1 min)
6. code/05_portfolios.ipynb     (builds the portfolios month by month, 3 min)
7. code/06_results.ipynb        (statistical tests, main figures and tables, < 1 min)
8. code/07_diagnostics.ipynb    (explains the results and tests survivorship, 2 min)

Each notebook must be run top to bottom from a fresh kernel. It loads what the previous
stage saved in data/. Shared settings and functions are in code/helpers.py. Figures are
saved in figures/ and tables in tables/.

## What to expect

- The stock prices are not in this repository, because Yahoo Finance does not allow them
  to be redistributed. Stage 1 downloads them again for the same list of stocks
  (data/sp500_list.csv).
- Yahoo Finance recalculates old prices after each dividend, so a new download gives
  results very close to the paper, but not identical to the last digit. A company that is
  taken over can also disappear from Yahoo Finance.
- The signals, forecasts and portfolio returns behind the paper are saved in data/. Running
  06_results.ipynb on them, without any download, gives the exact numbers of the paper.

## Data

- Stock list: Wikipedia, "List of S&P 500 companies", saved in autumn 2026 (CC BY-SA 4.0).
- Prices: Yahoo Finance, via the yfinance Python package. Daily adjusted closing prices,
  2010-01-01 to 2024-12-31. Subject to Yahoo's terms of use: no redistribution.
- Risk-free rate: 3-month US Treasury bill rate, Board of Governors of the Federal Reserve
  System, series DTB3, retrieved from FRED (https://fred.stlouisfed.org/series/DTB3).
- Final cleaned dataset: 429 stocks, 3402 trading days (2011-06-24 to 2024-12-31). See
  code/02_clean.ipynb for each cleaning step and its reason.

AI tools used are declared in the appendix of the paper.
