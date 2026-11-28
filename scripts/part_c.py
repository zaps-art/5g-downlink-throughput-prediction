"""20 repeated stratified grouped 80/20 splits with frozen parameters (no search).

Seeds 1000-1019.  The five models are the Table 5 comparison set; their hyper-
parameters are taken from reports/tables/run_info.json or from the fixed defaults
already used by notebooks 03/04.  Each model's result is appended to
reports/tables/repeated_splits_results.csv as soon as that fit finishes, so an
interrupted run keeps every completed fit.  A single fit exceeding five minutes
stops the run immediately.

    python -m scripts.part_c
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression

from src.evaluate import regression_metrics, stratified_group_split
from src.features import FAMILIES, PRIMARY_FAMILY
from src.load import TARGET
from src.pipeline import build_pipeline, default_histgb

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "reports" / "tables"
INTERIM = ROOT / "data" / "interim"
RESULTS = TAB / "repeated_splits_results.csv"
SEEDS = list(range(1000, 1020))
MAX_FIT_S = 300.0

DATA = pd.read_parquet(INTERIM / "model_ready.parquet")
RUN = (TAB / "run_info.json").read_text(encoding="utf-8")
import json  # noqa: E402  (kept local so the JSON source is explicit)

RUN = json.loads(RUN)
FULL = FAMILIES[PRIMARY_FAMILY]
CONTEXT = FAMILIES["context"]

TRACE_META = (DATA.groupby("trace_id", as_index=False)
              .agg(app=("app", "first"), mobility=("mobility", "first")))
TRACE_META["stratum"] = TRACE_META["app"] + " x " + TRACE_META["mobility"]


class ConditionMeanRegressor:
    """Training mean of the (app, mobility) cell; no radio features."""

    def fit(self, X, y):
        frame = pd.DataFrame({"app": X["app"].astype(str).to_numpy(),
                              "mobility": X["mobility"].astype(str).to_numpy(),
                              "y": np.asarray(y, dtype=float)})
        self.means_ = frame.groupby(["app", "mobility"])["y"].mean()
        self.global_ = float(frame["y"].mean())
        return self

    def predict(self, X):
        idx = pd.MultiIndex.from_arrays([X["app"].astype(str).to_numpy(),
                                         X["mobility"].astype(str).to_numpy()])
        return self.means_.reindex(idx).fillna(self.global_).to_numpy()


def tweedie_params() -> dict:
    """Frozen tuned LightGBM parameters from the stored run info."""
    int_keys = {"min_child_samples", "n_estimators", "num_leaves"}
    out = {}
    for key, value in RUN["tweedie_best_params"].items():
        name = key.replace("model__", "")
        out[name] = int(float(value)) if name in int_keys else float(value)
    out.update(objective="tweedie", random_state=0, n_jobs=-1, verbose=-1)
    return out


def specs() -> list[tuple[str, object, list[str]]]:
    return [
        ("Dummy (mean)", DummyRegressor(strategy="mean"), FULL),
        ("Condition mean (app x mobility)", ConditionMeanRegressor(), ["app", "mobility"]),
        ("Linear (full features)", LinearRegression(), FULL),
        ("LightGBM Tweedie (tuned)", LGBMRegressor(**tweedie_params()), FULL),
        ("HistGB (context only)", default_histgb(early_stopping=False), CONTEXT),
    ]


def numerical_cols(cols: list[str]) -> tuple[list[str], list[str]]:
    cat = {"app", "mobility", "speed_bucket", "network_gen", "cell_id"}
    return [c for c in cols if c not in cat], [c for c in cols if c in cat]


def fit_predict(name, model, cols, train, test):
    if isinstance(model, ConditionMeanRegressor):
        model.fit(train[["app", "mobility"]], train[TARGET])
        return model.predict(test[["app", "mobility"]])
    num, cat = numerical_cols(cols)
    pipe = build_pipeline(model, num, cat)
    pipe.fit(train[num + cat], train[TARGET])
    return pipe.predict(test[num + cat])


def append_result(row: dict) -> None:
    header = not RESULTS.exists()
    pd.DataFrame([row]).to_csv(RESULTS, mode="a", header=header, index=False)


def summarise() -> None:
    d = pd.read_csv(RESULTS)
    metric_cols = ["RMSE", "MAE", "R2"]
    rows = []
    for name, g in d.groupby("model", sort=False):
        row = {"model": name, "seed_min": int(g["seed"].min()),
               "seed_max": int(g["seed"].max()), "n_splits": len(g)}
        for col in metric_cols:
            row[f"{col}_mean"] = float(g[col].mean())
            row[f"{col}_std"] = float(g[col].std(ddof=1))
        row["mean_fit_s"] = float(g["fit_s"].mean())
        rows.append(row)
    pd.DataFrame(rows).to_csv(TAB / "repeated_splits_summary.csv", index=False)
    long = d.melt(id_vars=["seed", "model"], value_vars=metric_cols,
                  var_name="metric", value_name="value")
    piv = long.pivot_table(index=["metric", "seed"], columns="model", values="value")
    ref = RUN["selected_model"]
    pairs = []
    for metric in metric_cols:
        for comparator in piv.columns:
            if comparator == ref:
                continue
            diff = (piv.loc[metric, ref] - piv.loc[metric, comparator]).dropna()
            pairs.append({"reference": ref, "comparator": comparator, "metric": metric,
                          "diff_mean": float(diff.mean()),
                          "diff_std": float(diff.std(ddof=1))})
    pd.DataFrame(pairs).to_csv(TAB / "repeated_splits_pairs.csv", index=False)


start_all = time.perf_counter()
for seed in SEEDS:
    train_ids, test_ids = stratified_group_split(TRACE_META, test_size=0.2, seed=seed,
                                                  stratum_col="stratum")
    train = DATA[DATA["trace_id"].isin(train_ids)]
    test = DATA[DATA["trace_id"].isin(test_ids)]
    for name, model, cols in specs():
        t0 = time.perf_counter()
        pred = fit_predict(name, model, cols, train, test)
        fit_s = time.perf_counter() - t0
        if fit_s > MAX_FIT_S:
            print(f"STOP: {name} at seed {seed} took {fit_s:.1f}s (> {MAX_FIT_S:.0f}s)")
            summarise()
            raise SystemExit(2)
        m = regression_metrics(test[TARGET], pred)
        append_result({"seed": seed, "model": name, "n_train_rows": len(train),
                       "n_test_rows": len(test), "n_train_traces": len(train_ids),
                       "n_test_traces": len(test_ids), "RMSE": m["RMSE"],
                       "MAE": m["MAE"], "R2": m["R2"], "fit_s": fit_s})
        print(f"seed {seed} {name:32s} RMSE {m['RMSE']:6.2f} fit {fit_s:5.1f}s")
summarise()
print(f"done in {time.perf_counter() - start_all:.1f}s")
