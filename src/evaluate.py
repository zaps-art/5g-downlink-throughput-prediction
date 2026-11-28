"""Evaluation utilities: metrics, trace-level bootstrap CIs, segment analysis, plots.

All confidence intervals resample *traces* (groups), never individual rows, because
rows inside a drive are strongly correlated.  Resampling rows would produce intervals
that are far too narrow.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# --------------------------------------------------------------------------- #
# Validation splits
# --------------------------------------------------------------------------- #
def stratified_group_split(
    trace_meta: pd.DataFrame,
    test_size: float = 0.2,
    seed: int = 42,
    stratum_col: str = "stratum",
) -> tuple[list[str], list[str]]:
    """Split *whole traces* into train/test, keeping app x mobility in both.

    ``trace_meta`` must have one row per trace with ``trace_id`` and ``stratum``.
    Sampling is done inside each stratum, so every experimental condition is
    represented on both sides even with only 83 traces.
    """
    rng = np.random.default_rng(seed)
    test: list[str] = []

    for _, part in trace_meta.groupby(stratum_col):
        ids = part["trace_id"].to_numpy().copy()
        rng.shuffle(ids)
        if len(ids) <= 1:
            continue  # keep the only trace of a stratum in train
        n_test = int(round(len(ids) * test_size))
        n_test = min(max(1, n_test), len(ids) - 1)
        test.extend(ids[:n_test])

    test_set = set(test)
    train = [t for t in trace_meta["trace_id"] if t not in test_set]
    return train, sorted(test_set)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """RMSE, MAE and R2 for one vector of predictions."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def grouped_bootstrap_ci(
    y_true,
    y_pred,
    groups,
    n_boot: int = 1000,
    alpha: float = 0.05,
    random_state: int = 42,
) -> dict[str, tuple[float, float]]:
    """Percentile bootstrap CI for RMSE/MAE/R2, resampling whole traces."""
    rng = np.random.default_rng(random_state)
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    groups = np.asarray(groups)

    unique = np.unique(groups)
    idx_by_group = {g: np.flatnonzero(groups == g) for g in unique}

    stats = []
    for _ in range(n_boot):
        pick = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([idx_by_group[g] for g in pick])
        stats.append(regression_metrics(y_true[idx], y_pred[idx]))

    boot = pd.DataFrame(stats)
    return {
        col: (
            float(boot[col].quantile(alpha / 2)),
            float(boot[col].quantile(1 - alpha / 2)),
        )
        for col in boot.columns
    }


def segment_metrics(
    y_true,
    y_pred,
    segments: pd.DataFrame,
    by,
) -> pd.DataFrame:
    """RMSE/MAE/R2/count per segment (by can be a column name or list of names)."""
    frame = pd.DataFrame(
        {"y_true": np.asarray(y_true), "y_pred": np.asarray(y_pred)}
    ).reset_index(drop=True)
    seg = segments.reset_index(drop=True)

    if isinstance(by, str):
        by = [by]
    for col in by:
        frame[col] = seg[col].values

    rows = []
    for key, part in frame.groupby(by, dropna=False, observed=True):
        if not isinstance(key, tuple):
            key = (key,)
        row = dict(zip(by, key))
        row.update(regression_metrics(part["y_true"], part["y_pred"]))
        row["n"] = len(part)
        rows.append(row)

    return pd.DataFrame(rows).sort_values(by).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def plot_pred_vs_actual(y_true, y_pred, ax=None, title="Predicted vs actual"):
    ax = ax or plt.gca()
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    ax.scatter(y_true, y_pred, s=6, alpha=0.25, edgecolors="none", rasterized=True)
    hi = float(max(np.nanmax(y_true), np.nanmax(y_pred)))
    ax.plot([0, hi], [0, hi], "k--", lw=1, label="ideal (45°)")
    ax.set_xlabel("Actual DL throughput (Mbit/s)")
    ax.set_ylabel("Predicted DL throughput (Mbit/s)")
    ax.set_title(title)
    ax.legend(loc="upper left", frameon=False)
    return ax


def plot_residuals(y_true, y_pred, ax=None, title="Residuals vs prediction"):
    ax = ax or plt.gca()
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    resid = y_true - y_pred
    ax.scatter(y_pred, resid, s=6, alpha=0.25, edgecolors="none", rasterized=True)
    ax.axhline(0, color="k", ls="--", lw=1)
    ax.set_xlabel("Predicted DL throughput (Mbit/s)")
    ax.set_ylabel("Residual: actual − predicted (Mbit/s)")
    ax.set_title(title)
    return ax


def plot_residual_hist(y_true, y_pred, bins=80, ax=None, title="Residual distribution"):
    ax = ax or plt.gca()
    resid = np.asarray(y_true) - np.asarray(y_pred)
    ax.hist(resid, bins=bins, color="steelblue", alpha=0.85)
    ax.axvline(0, color="k", ls="--", lw=1)
    ax.set_xlabel("Residual (Mbit/s)")
    ax.set_ylabel("Count")
    ax.set_title(title)
    return ax


def plot_segment_errors(table: pd.DataFrame, label_col: str, metric="RMSE", ax=None, title=None):
    """Horizontal bar chart of one metric per segment."""
    ax = ax or plt.gca()
    t = table.sort_values(metric, ascending=True)
    labels = t[label_col].astype(str) if label_col in t else t.index.astype(str)
    ax.barh(labels, t[metric], color="indianred")
    ax.set_xlabel(f"{metric} (Mbit/s)")
    ax.set_title(title or f"{metric} by {label_col}")
    return ax
