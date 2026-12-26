"""Shared settings and functions for notebooks 03 to 07.

AI declaration: the code in this module was drafted with the assistance of Claude
(Anthropic), which helped to implement the functions described in this module.
"""
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import quadprog
from sklearn.covariance import ledoit_wolf

# ----------------------------------------------------------------- settings
SEED = 42
FIRST_REBALANCE = "2015-06-30"  # leaves 36 months of (features, next return) pairs
COV_DAYS = 756                  # 3 years of daily returns for every risk estimate
N_FACTORS = 5                   # factors kept in the PCA risk model
RISK_AVERSION = 5               # gamma in the mean-variance objective
WEIGHT_CAP = 0.05               # no stock above 5% of the portfolio
COST = 0.0010                   # 10 basis points per unit traded

FEATURES = ["mom_12_1", "mom_6_1", "reversal", "volatility"]
RETURN_MODELS = ["mean", "ridge", "trees"]
RISK_MODELS = ["sample", "shrinkage", "pca"]
RET_LABEL = {"mean": "Sample mean", "ridge": "Ridge", "trees": "Boosted trees"}
RISK_LABEL = {"sample": "Sample", "shrinkage": "Shrinkage", "pca": "PCA factors"}


# ------------------------------------------------------------ data preparation
def load_prices():
    return pd.read_pickle("data/prices_clean.pkl").sort_index(axis=1)


def month_end_prices(prices):
    """Last available price of each calendar month, labelled by calendar month end."""
    return prices.resample("ME").last()


def rank_scale(row):
    """Turn one month of a feature into ranks between -0.5 and 0.5."""
    return (row.rank() - 1) / (row.count() - 1) - 0.5


# ------------------------------------------------------------- risk estimates
def risk_estimate(daily, model, n_factors=N_FACTORS):
    """Monthly covariance matrix from a (days x stocks) array of daily returns."""
    if model == "sample":
        cov = np.cov(daily, rowvar=False)
    elif model == "shrinkage":
        cov = ledoit_wolf(daily)[0]                         # weight of the blend set by the data
    elif model == "pca":
        # keep the main common movements, treat the rest as stock-specific noise
        sample = np.cov(daily, rowvar=False)
        values, vectors = np.linalg.eigh(sample)            # ascending order
        top = vectors[:, -n_factors:] * np.sqrt(values[-n_factors:])
        cov = top @ top.T
        np.fill_diagonal(cov, np.diag(sample))              # keep each stock's variance
    else:
        raise ValueError(model)
    return cov * 21                                         # daily -> monthly


# ----------------------------------------------------------------- optimizer
def optimize(mu, cov, gamma=RISK_AVERSION, cap=WEIGHT_CAP):
    """Maximise w'mu - gamma/2 w'cov w  with weights >= 0, <= cap and summing to 1.

    Most stocks get a zero weight, so the exact solver is run on a short list of
    stocks. Any stock left out that would still improve the portfolio is added and
    the problem is solved again, until no stock is missing. The result is the same
    as solving with all stocks at once, only faster.
    """
    n = len(mu)
    # first short list: the 40 highest forecasts and the 40 least risky stocks
    active = np.zeros(n, dtype=bool)
    active[np.argsort(mu)[-40:]] = True
    active[np.argsort(np.diag(cov))[:40]] = True
    while True:
        idx = np.flatnonzero(active)
        k = len(idx)
        # rules, in this order: sum = 1, every weight >= 0, every weight <= cap
        limits = np.column_stack([np.ones(k), np.eye(k), -np.eye(k)])
        bounds = np.concatenate([[1.0], np.zeros(k), -cap * np.ones(k)])
        sol = quadprog.solve_qp(gamma * cov[np.ix_(idx, idx)], mu[idx], limits, bounds, 1)
        w = np.zeros(n)
        w[idx] = sol[0]
        # gradient = benefit of adding a little of each stock to the portfolio
        gradient = mu - gamma * cov @ w
        # stocks strictly between 0 and the cap show the benefit a new stock must beat
        free = (w > 1e-9) & (w < cap - 1e-9)
        hurdle = gradient[free].mean() if free.any() else gradient[w > 1e-9].min()
        missing = ~active & (gradient > hurdle + 1e-10)
        if not missing.any():
            w = np.clip(w, 0, None)
            return w / w.sum()
        active |= missing


# --------------------------------------------------------------- performance
def sharpe(returns, axis=0):
    """Annualised Sharpe ratio of monthly excess returns."""
    returns = np.asarray(returns)
    return returns.mean(axis=axis) / returns.std(axis=axis, ddof=1) * np.sqrt(12)


def block_bootstrap_index(n_obs, n_draws=5000, block=6, seed=SEED):
    """Row numbers of resampled histories, drawn in blocks of consecutive months."""
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n_obs / block))
    # random first month of each block; after the last month, a block continues with the first
    starts = rng.integers(0, n_obs, size=(n_draws, n_blocks))
    index = (starts[:, :, None] + np.arange(block)) % n_obs
    return index.reshape(n_draws, -1)[:, :n_obs]


# ----------------------------------------------------------- figures and tables
COLOR = {"mean": "#257de0", "ridge": "#f47230", "trees": "#00b894",
         "equal": "#333333", "min_var": "#999999"}
NAME = {**RET_LABEL, "equal": "Equal weight", "min_var": "Minimum variance"}


def set_style():
    """Same look for every figure, and make sure the output folders exist."""
    Path("figures").mkdir(exist_ok=True)
    Path("tables").mkdir(exist_ok=True)
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.bbox": "tight", "font.size": 9, "axes.titlesize": 10,
        "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#b0b0b0", "axes.grid": True, "grid.color": "#ebebeb",
        "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 1.8})


def save_figure(name):
    plt.savefig(f"figures/{name}.pdf")
    plt.show()


def save_table(table, name, decimals=2):
    """Write a table for the paper (LaTeX) and return it rounded for reading."""
    def cell(x):
        if isinstance(x, str):
            return re.sub(r"-(?=\d)", "$-$", x.replace("%", r"\%"))
        return "--" if pd.isna(x) else f"{x:.{decimals}f}".replace("-", "$-$")
    flat = table.reset_index()
    lines = [r"\begin{tabular}{" + "l" * table.index.nlevels + "r" * table.shape[1] + "}", r"\hline"]
    lines.append(" & ".join(cell(str(c)) for c in flat.columns) + r" \\ \hline")
    lines += [" & ".join(cell(x) for x in row) + r" \\" for row in flat.values]
    lines += [r"\hline", r"\end{tabular}"]
    Path(f"tables/{name}.tex").write_text("\n".join(lines) + "\n")
    return table.round(decimals)
