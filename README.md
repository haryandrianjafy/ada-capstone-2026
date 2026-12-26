# Advanced Data Analysis 2026-2027 — Semester Project

Hary Andrianjafy, MSc in Finance, HEC Lausanne

When building a mean-variance portfolio, what improves out-of-sample performance more:
a better return forecast or a better risk estimate? Does the answer depend on stock
volatility or on the period? Three return forecasts and three risk estimates are combined
in the same optimizer and tested on 429 stocks of the S&P 500, from July 2015 to December
2024.

## Install

Run: pip install -r requirements.txt

Python 3.12. The Nuvolos workspace is enough.

## Run, in order

1. code/01_get_data.ipynb       (downloads the stock prices)
2. code/01b_get_riskfree.ipynb  (downloads the Treasury bill rate)
3. code/02_clean.ipynb          (cleans and filters the dataset)
4. code/03_features.ipynb       (builds the monthly signals and the target)
5. code/04_forecasts.ipynb      (forecasts returns: sample mean, ridge, boosted trees)
6. code/05_portfolios.ipynb     (builds the portfolios month by month)
7. code/06_results.ipynb        (statistical tests, main figures and tables)
8. code/07_diagnostics.ipynb    (explains the results and tests survivorship)

The whole pipeline takes less than 10 minutes in the Nuvolos workspace.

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
  06_results.ipynb on them, without any download, gives exactly Tables 1 to 3 and Figures 2
  to 5 of the paper. Figures 1 and 6 and Tables 4 and 5 come from 07_diagnostics.ipynb,
  which needs the stock prices (stages 1 and 2).

## Data

- Stock list: Wikipedia, "List of S&P 500 companies", saved in autumn 2026 (CC BY-SA 4.0).
- Prices: Yahoo Finance, via the yfinance Python package. Daily adjusted closing prices,
  2010-01-01 to 2024-12-31. Yahoo does not allow redistribution.
- Risk-free rate: 3-month US Treasury bill rate, Board of Governors of the Federal Reserve
  System, series DTB3, retrieved from FRED (https://fred.stlouisfed.org/series/DTB3).
- Final cleaned dataset: 429 stocks, 3402 trading days (2011-06-24 to 2024-12-31). See
  code/02_clean.ipynb for each cleaning step and its reason.

## Recording

Presentation of the project: recording.mp4

AI tools used are declared in the appendix of the paper and at the top of each code file.
