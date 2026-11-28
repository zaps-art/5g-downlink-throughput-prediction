"""Trace-grouped re-evaluation over all 83 traces and focused subsets.

Everything here uses fixed parameters already stored in reports/tables/run_info.json
(or the library defaults used by the selected model).  No search, no re-tuning.

Per-model results are written to reports/tables/ as soon as that model finishes.
A fit that exceeds MAX_FIT_S aborts the run with a clear message.

    python -m scripts.reevaluate_all_traces
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, StratifiedGroupKFold

from src.features import CATEGORICAL_FEATURES, FAMILIES, PRIMARY_FAMILY
from src.load import TARGET
from src.pipeline import build_pipeline, default_histgb, default_tweedie

warnings.filterwarnings("ignore", category=ConvergenceWarning)

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "reports" / "tables"
INTERIM = ROOT / "data" / "interim"
MAX_FIT_S = 300.0
N_BOOT = 2000
BOOT_SEED = 20261128

RUN = json.loads((TAB / "run_info.json").read_text(encoding="utf-8"))
DF = pd.read_parquet(INTERIM / "model_ready.parquet").sort_values(
    ["trace_id", "Timestamp"]
).reset_index(drop=True)

# Computational only: n_jobs does not change the stored model parameters.
LGB_JOBS = 2

METRICS = ["RMSE", "MAE", "R2"]
FULL = FAMILIES[PRIMARY_FAMILY]
CONTEXT = FAMILIES["context"]
RADIO_CONTEXT = FAMILIES["radio+context"]
CAT = set(CATEGORICAL_FEATURES)  # lag1_dl_mbps is continuous, not a category


# --------------------------------------------------------------------------- #
# Fixed model factories
# --------------------------------------------------------------------------- #
def _stored_tweedie_params() -> dict:
    ints = {"min_child_samples", "n_estimators", "num_leaves"}
    params = {}
    for key, value in RUN["tweedie_best_params"].items():
        name = key.replace("model__", "")
        params[name] = int(float(value)) if name in ints else float(value)
    params["n_jobs"] = LGB_JOBS
    return params


def dummy_model():
    return DummyRegressor(strategy="mean")


def linear_model():
    return LinearRegression()


def histgb_model():
    """The selected model's fixed defaults; the stored tuned HistGB is not used here."""
    return default_histgb(early_stopping=False)


def tweedie_tuned():
    return default_tweedie(**_stored_tweedie_params())


def tweedie_default():
    return default_tweedie(power=1.5, n_jobs=LGB_JOBS)


def split_cols(cols: list[str]) -> tuple[list[str], list[str]]:
    return ([c for c in cols if c not in CAT], [c for c in cols if c in CAT])


def fit_predict(cols: list[str], factory, train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    num, cat = split_cols(cols)
    pipe = build_pipeline(factory(), num, cat)
    started = time.perf_counter()
    pipe.fit(train[num + cat], train[TARGET].to_numpy(dtype=float))
    elapsed = time.perf_counter() - started
    if elapsed > MAX_FIT_S:
        raise RuntimeError(
            f"single fit took {elapsed:.1f}s, above the {MAX_FIT_S:.0f}s stop limit"
        )
    return np.asarray(pipe.predict(test[num + cat]), dtype=float)


def condition_mean(train: pd.DataFrame, test: pd.DataFrame, keys: list[str]) -> np.ndarray:
    tmp = train[keys + [TARGET]].copy()
    means = tmp.groupby(keys)[TARGET].mean()
    fallback = float(tmp[TARGET].mean())
    key = pd.MultiIndex.from_arrays([test[k].to_numpy() for k in keys]) if len(keys) > 1 \
        else pd.Index(test[keys[0]].to_numpy())
    return means.reindex(key).fillna(fallback).to_numpy(dtype=float)


def dummy_mean(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    return np.full(len(test), float(train[TARGET].mean()), dtype=float)


# --------------------------------------------------------------------------- #
# Folds and metric accumulation
# --------------------------------------------------------------------------- #
def trace_strata(frame: pd.DataFrame) -> np.ndarray:
    meta = frame.groupby("trace_id")[["app", "mobility"]].first()
    label = meta["app"].astype(str) + "_" + meta["mobility"].astype(str)
    return frame["trace_id"].map(label).to_numpy()


def grouped_folds(frame: pd.DataFrame, n_splits: int, seeds: list[int]) -> list[tuple]:
    """Stratified grouped folds by app x mobility, with a GroupKFold fallback."""
    y = trace_strata(frame)
    groups = frame["trace_id"].to_numpy()
    folds = []
    used = "StratifiedGroupKFold"
    for seed in seeds:
        try:
            splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            gen = splitter.split(frame, y, groups=groups)
        except ValueError:
            used = "GroupKFold (stratification infeasible)"
            splitter = GroupKFold(n_splits=n_splits)
            gen = splitter.split(frame, y, groups=groups)
        for i, (tr, va) in enumerate(gen, 1):
            folds.append((seed, i, tr, va))
    return folds, used


def loo_folds(frame: pd.DataFrame) -> list[tuple]:
    groups = frame["trace_id"].to_numpy()
    return [(None, i, tr, va)
            for i, (tr, va) in enumerate(LeaveOneGroupOut().split(frame, groups=groups), 1)]


def blank_acc() -> dict:
    return {"n": 0.0, "sse": 0.0, "sae": 0.0, "sum_y": 0.0, "sum_y2": 0.0}


def accumulate(acc: dict, y: np.ndarray, pred: np.ndarray) -> None:
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    acc["n"] += len(y)
    acc["sse"] += float(np.sum((y - pred) ** 2))
    acc["sae"] += float(np.sum(np.abs(y - pred)))
    acc["sum_y"] += float(np.sum(y))
    acc["sum_y2"] += float(np.sum(y ** 2))


def metrics_from_acc(acc: dict) -> dict:
    n = acc["n"]
    if not n:
        return {m: float("nan") for m in METRICS}
    mean_y = acc["sum_y"] / n
    tss = acc["sum_y2"] - n * mean_y ** 2
    return {
        "RMSE": float(np.sqrt(acc["sse"] / n)),
        "MAE": float(acc["sae"] / n),
        "R2": float(1.0 - acc["sse"] / tss) if tss > 0 else float("nan"),
    }


def trace_rows(trace_ids: np.ndarray, y: np.ndarray, pred: np.ndarray,
               seed, fold: int) -> pd.DataFrame:
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    out = pd.DataFrame({
        "trace_id": trace_ids, "y": y, "pred": pred,
        "sqerr": (y - pred) ** 2, "abserr": np.abs(y - pred), "y2": y ** 2,
    })
    g = out.groupby("trace_id", sort=True).agg(
        n=("y", "size"), sse=("sqerr", "sum"), sae=("abserr", "sum"),
        sum_y=("y", "sum"), sum_y2=("y2", "sum"),
        mean_actual=("y", "mean"), mean_pred=("pred", "mean"),
    ).reset_index()
    mean_y = g["sum_y"] / g["n"]
    tss = g["sum_y2"] - g["n"] * mean_y ** 2
    g["TSS"] = tss
    g["RMSE"] = np.sqrt(g["sse"] / g["n"])
    g["MAE"] = g["sae"] / g["n"]
    g["R2"] = np.where(tss > 0, 1.0 - g["sse"] / tss, np.nan)
    g["seed"] = seed
    g["fold"] = fold
    return g[["trace_id", "seed", "fold", "n", "mean_actual", "mean_pred",
              "RMSE", "MAE", "R2", "sse", "sae", "TSS"]]


def trace_mean(per_trace: pd.DataFrame) -> pd.DataFrame:
    return per_trace.groupby("trace_id", sort=True).mean(numeric_only=True).reset_index()


def pooled_from_trace(per_trace: pd.DataFrame, exclude: str | None = None) -> dict:
    t = trace_mean(per_trace)
    if exclude is not None:
        t = t[t["trace_id"] != exclude]
    acc = {
        "n": float(t["n"].sum()), "sse": float(t["sse"].sum()),
        "sae": float(t["sae"].sum()),
        "sum_y": float((t["mean_actual"] * t["n"]).sum()),
        "sum_y2": float((t["TSS"] + t["n"] * t["mean_actual"] ** 2).sum()),
    }
    return metrics_from_acc(acc)


def distribution(per_trace: pd.DataFrame, prefix: str) -> pd.DataFrame:
    t = trace_mean(per_trace)
    rows = []
    for metric in ["RMSE", "MAE", "R2"]:
        s = t[metric].dropna()
        rows.append({
            "dataset": prefix, "metric": metric, "traces": len(s),
            "mean": s.mean(), "SD": s.std(ddof=1), "min": s.min(),
            "p10": s.quantile(0.10), "p25": s.quantile(0.25),
            "median": s.median(), "p75": s.quantile(0.75),
            "p90": s.quantile(0.90), "max": s.max(),
        })
    return pd.DataFrame(rows)


def save_model(prefix: str, slug: str, model: str, per_trace: pd.DataFrame,
               fold_rows: list[dict], acc: dict, extra: dict | None = None) -> dict:
    per_trace.to_csv(TAB / f"{prefix}_model_{slug}_per_trace.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(TAB / f"{prefix}_model_{slug}_folds.csv", index=False)
    row = {"dataset": prefix, "model": model, "n_predictions": int(acc["n"]),
           "n_traces": int(per_trace["trace_id"].nunique()),
           "n_folds": len(fold_rows), **metrics_from_acc(acc)}
    if extra:
        row.update(extra)
    pd.DataFrame([row]).to_csv(TAB / f"{prefix}_model_{slug}_summary.csv", index=False)
    print(f"  saved {prefix}/{slug}: RMSE={row['RMSE']:.3f} "
          f"MAE={row['MAE']:.3f} R2={row['R2']:.3f}", flush=True)
    return row


def cached_model(prefix: str, slug: str):
    """Reuse an already-written model result so a later stage can resume safely."""
    paths = [TAB / f"{prefix}_model_{slug}_per_trace.csv",
             TAB / f"{prefix}_model_{slug}_folds.csv",
             TAB / f"{prefix}_model_{slug}_summary.csv"]
    if not all(p.exists() for p in paths):
        return None
    per_trace = pd.read_csv(paths[0])
    folds = pd.read_csv(paths[1])
    row = pd.read_csv(paths[2]).iloc[0].to_dict()
    return per_trace, folds, row


def evaluate(prefix: str, frame: pd.DataFrame, specs: list[dict], folds: list[tuple],
             fold_type: str, key_cols: dict[str, list[str]] | None = None) -> tuple:
    summaries, all_trace, all_folds = [], [], []
    key_cols = key_cols or {}
    for spec in specs:
        name, slug, cols, factory, kind = (
            spec["name"], spec["slug"], spec["cols"], spec["factory"], spec["kind"]
        )
        cached = cached_model(prefix, slug)
        if cached is not None:
            per_trace, fold_frame, row = cached
            fold_rows = fold_frame.to_dict("records")
            print(f"  reused {prefix}/{slug}: RMSE={row['RMSE']:.3f} "
                  f"MAE={row['MAE']:.3f} R2={row['R2']:.3f}", flush=True)
        else:
            acc, fold_rows, pt_rows = blank_acc(), [], []
            for seed, fold, tr_idx, va_idx in folds:
                train, test = frame.iloc[tr_idx], frame.iloc[va_idx]
                if kind == "fit":
                    pred = fit_predict(cols, factory, train, test)
                elif kind == "condition":
                    pred = condition_mean(train, test, key_cols[slug])
                elif kind == "dummy":
                    pred = dummy_mean(train, test)
                elif kind == "lag1":
                    pred = test["lag1_dl_mbps"].to_numpy(dtype=float)
                else:
                    raise ValueError(kind)
                y = test[TARGET].to_numpy(dtype=float)
                accumulate(acc, y, pred)
                fold_rows.append({"seed": seed, "fold": fold, **metrics_from_acc(
                    {"n": float(len(y)), "sse": float(np.sum((y - pred) ** 2)),
                     "sae": float(np.sum(np.abs(y - pred))), "sum_y": float(np.sum(y)),
                     "sum_y2": float(np.sum(y ** 2))}
                )})
                pt_rows.append(trace_rows(test["trace_id"].to_numpy(), y, pred, seed, fold))
            per_trace = pd.concat(pt_rows, ignore_index=True)
            row = save_model(prefix, slug, name, per_trace, fold_rows, acc,
                             {"folding": fold_type})
        summaries.append(row)
        all_trace.append(per_trace.assign(model=name))
        all_folds.append(pd.DataFrame(fold_rows).assign(model=name))
    summary = pd.DataFrame(summaries)
    trace = pd.concat(all_trace, ignore_index=True)
    summary.to_csv(TAB / f"{prefix}_cv_summary.csv", index=False)
    trace.to_csv(TAB / f"{prefix}_per_trace.csv", index=False)
    distribution(trace, prefix).to_csv(TAB / f"{prefix}_per_trace_distribution.csv", index=False)
    pd.concat(all_folds, ignore_index=True).to_csv(TAB / f"{prefix}_fold_metrics.csv", index=False)
    print(f"completed {prefix}", flush=True)
    return summary, trace


# --------------------------------------------------------------------------- #
# Pairing and bootstrap helpers
# --------------------------------------------------------------------------- #
TOL = 0.5     # Mbit/s threshold for RMSE/MAE paired wins
TOL_R2 = 0.02  # R2 is unitless; its tolerance is on the R2 scale


def paired(trace: pd.DataFrame, a_name: str, b_name: str,
           exclude: str | None = None,
           keep_traces: set[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """b minus a; negative RMSE/MAE and positive R2 favour b.

    Win fractions are reported strictly (any sign) and with a tolerance: only
    |delta| > TOL counts as a win; anything smaller is a tie.
    """
    t = trace[trace["model"].isin([a_name, b_name])].copy()
    if exclude is not None:
        t = t[t["trace_id"] != exclude]
    if keep_traces is not None:
        t = t[t["trace_id"].isin(keep_traces)]
    a = t[t["model"] == a_name].groupby("trace_id").mean(numeric_only=True)
    b = t[t["model"] == b_name].groupby("trace_id").mean(numeric_only=True)
    common = a.index.intersection(b.index)
    a, b = a.loc[common], b.loc[common]
    diffs = pd.DataFrame({m: b[m] - a[m] for m in METRICS})

    def tol_direction(m: str, value: pd.Series) -> pd.Series:
        """+1 favours a, -1 favours b, 0 is a tie within the tolerance."""
        if m == "R2":
            return pd.Series(np.where(value > TOL_R2, -1,
                                      np.where(value < -TOL_R2, 1, 0)))
        return pd.Series(np.where(value < -TOL, -1, np.where(value > TOL, 1, 0)))

    tol_dir = {m: tol_direction(m, diffs[m]) for m in METRICS}
    wins = pd.DataFrame({
        "metric": METRICS,
        "b_win_fraction": [
            float((diffs[m] < 0).mean()) if m != "R2" else float((diffs[m] > 0).mean())
            for m in METRICS
        ],
        "a_win_fraction": [
            float((diffs[m] > 0).mean()) if m != "R2" else float((diffs[m] < 0).mean())
            for m in METRICS
        ],
        "b_win_tol_fraction": [float((tol_dir[m] == -1).mean()) for m in METRICS],
        "a_win_tol_fraction": [float((tol_dir[m] == 1).mean()) for m in METRICS],
        "tie_tol_fraction": [float((tol_dir[m] == 0).mean()) for m in METRICS],
    })
    def boot_acc(part: pd.DataFrame) -> dict:
        # The per-trace files store mean_actual and TSS, not raw sums. Rebuild the
        # sums needed for pooled R2 without re-reading or refitting the model.
        n = float(part["n"].sum())
        sum_y = float((part["mean_actual"] * part["n"]).sum())
        sum_y2 = float((part["TSS"] + part["n"] * part["mean_actual"] ** 2).sum())
        return {
            "n": n, "sse": float(part["sse"].sum()),
            "sae": float(part["sae"].sum()), "sum_y": sum_y, "sum_y2": sum_y2,
        }

    rng = np.random.default_rng(BOOT_SEED)
    idx = np.arange(len(common))
    boot_rows = []
    for _ in range(N_BOOT):
        draw = rng.choice(idx, size=len(idx), replace=True)
        aa, bb = a.iloc[draw], b.iloc[draw]
        pooled_a = metrics_from_acc(boot_acc(aa))
        pooled_b = metrics_from_acc(boot_acc(bb))
        d = {m: float((bb[m] - aa[m]).median()) for m in METRICS}
        w = {
            "RMSE": float((bb["RMSE"] < aa["RMSE"]).mean()),
            "MAE": float((bb["MAE"] < aa["MAE"]).mean()),
            "R2": float((bb["R2"] > aa["R2"]).mean()),
        }
        w_tol = {}
        for m in METRICS:
            delta = bb[m] - aa[m]
            if m == "R2":
                w_tol[m] = float((delta > TOL_R2).mean())
            else:
                w_tol[m] = float((delta < -TOL).mean())
        for m in METRICS:
            boot_rows.append({
                "quantity": f"pooled_{m}", "value": pooled_b[m] - pooled_a[m]
            })
            boot_rows.append({"quantity": f"median_{m}", "value": d[m]})
            boot_rows.append({"quantity": f"b_win_{m}", "value": w[m]})
            boot_rows.append({"quantity": f"b_win_tol_{m}", "value": w_tol[m]})
    boot = pd.DataFrame(boot_rows)
    ci = boot.groupby("quantity")["value"].agg(
        ["mean", lambda s: s.quantile(0.025), lambda s: s.quantile(0.975)]
    ).reset_index()
    ci.columns = ["quantity", "bootstrap_mean", "CI_low", "CI_high"]
    return diffs, wins, ci


def paired_report(prefix: str, trace: pd.DataFrame, a_name: str, b_name: str,
                  exclude: str | None = None) -> None:
    diffs, wins, ci = paired(trace, a_name, b_name, exclude)
    suffix = "_excl_worst" if exclude else ""
    summary_rows = []
    for m in METRICS:
        summary_rows.append({
            "dataset": prefix + suffix, "metric": m,
            "b_minus_a_median_per_trace": float(diffs[m].median()),
            "a_win_fraction": float(wins.loc[wins["metric"] == m, "a_win_fraction"].iloc[0]),
            "b_win_fraction": float(wins.loc[wins["metric"] == m, "b_win_fraction"].iloc[0]),
            "b_win_tol_fraction": float(wins.loc[wins["metric"] == m, "b_win_tol_fraction"].iloc[0]),
            "a_win_tol_fraction": float(wins.loc[wins["metric"] == m, "a_win_tol_fraction"].iloc[0]),
            "tie_tol_fraction": float(wins.loc[wins["metric"] == m, "tie_tol_fraction"].iloc[0]),
            "b_win_CI_low": float(ci.loc[ci["quantity"] == f"b_win_{m}", "CI_low"].iloc[0]),
            "b_win_CI_high": float(ci.loc[ci["quantity"] == f"b_win_{m}", "CI_high"].iloc[0]),
            "b_win_tol_CI_low": float(ci.loc[ci["quantity"] == f"b_win_tol_{m}", "CI_low"].iloc[0]),
            "b_win_tol_CI_high": float(ci.loc[ci["quantity"] == f"b_win_tol_{m}", "CI_high"].iloc[0]),
            "median_CI_low": float(ci.loc[ci["quantity"] == f"median_{m}", "CI_low"].iloc[0]),
            "median_CI_high": float(ci.loc[ci["quantity"] == f"median_{m}", "CI_high"].iloc[0]),
            "pooled_CI_low": float(ci.loc[ci["quantity"] == f"pooled_{m}", "CI_low"].iloc[0]),
            "pooled_CI_high": float(ci.loc[ci["quantity"] == f"pooled_{m}", "CI_high"].iloc[0]),
        })
    pd.DataFrame(summary_rows).to_csv(TAB / f"{prefix}_paired_summary{suffix}.csv", index=False)
    diffs.assign(trace_id=diffs.index).to_csv(
        TAB / f"{prefix}_paired_per_trace{suffix}.csv", index=False
    )
    ci.assign(dataset=prefix + suffix).to_csv(
        TAB / f"{prefix}_paired_bootstrap{suffix}.csv", index=False
    )
    print(f"  saved paired summary for {prefix}{suffix}", flush=True)


def paired_decomposition(prefix: str, trace: pd.DataFrame, worst: str) -> None:
    """Write one long table covering all comparisons, scopes and metrics.

    Comparisons hold either the objective or the feature set fixed, so the
    feature effect and the objective effect can be read separately.
    """
    app = DF.groupby("trace_id")["app"].first()
    scopes = [
        ("all 83 traces", None, None),
        (f"excl worst {worst}", worst, None),
        ("streaming traces", None, set(app[app == "streaming"].index)),
        ("download traces", None, set(app[app == "download"].index)),
    ]
    comparisons = [
        ("finalist", A_NAME, B_NAME),
        ("hist_features", A_NAME, HIST_33_NAME),
        ("tweedie_features", TWEEDIE_CTX_NAME, TWEEDIE_PRIMARY_NAME),
        ("objective_context", A_NAME, TWEEDIE_CTX_NAME),
        ("objective_primary", HIST_33_NAME, TWEEDIE_PRIMARY_NAME),
    ]
    rows = []
    for tag, a_name, b_name in comparisons:
        for scope, exclude, keep in scopes:
            diffs, wins, ci = paired(trace, a_name, b_name, exclude, keep)
            for m in METRICS:
                w = wins[wins["metric"] == m].iloc[0]
                rows.append({
                    "comparison": tag, "scope": scope, "metric": m,
                    "median_delta": float(diffs[m].median()),
                    "a_win_tol": float(w["a_win_tol_fraction"]),
                    "tie_tol": float(w["tie_tol_fraction"]),
                    "b_win_tol": float(w["b_win_tol_fraction"]),
                    "b_win_tol_CI_low": float(ci.loc[ci["quantity"] == f"b_win_tol_{m}", "CI_low"].iloc[0]),
                    "b_win_tol_CI_high": float(ci.loc[ci["quantity"] == f"b_win_tol_{m}", "CI_high"].iloc[0]),
                    "median_CI_low": float(ci.loc[ci["quantity"] == f"median_{m}", "CI_low"].iloc[0]),
                    "median_CI_high": float(ci.loc[ci["quantity"] == f"median_{m}", "CI_high"].iloc[0]),
                    "pooled_CI_low": float(ci.loc[ci["quantity"] == f"pooled_{m}", "CI_low"].iloc[0]),
                    "pooled_CI_high": float(ci.loc[ci["quantity"] == f"pooled_{m}", "CI_high"].iloc[0]),
                })
    out = pd.DataFrame(rows)
    out.to_csv(TAB / f"{prefix}_paired_decomposition.csv", index=False)
    print("  saved paired decomposition (tolerance + application split)", flush=True)


# --------------------------------------------------------------------------- #
# Blocks
# --------------------------------------------------------------------------- #
A_NAME = "HistGB (context only)"
B_NAME = "LightGBM Tweedie (tuned)"
TWEEDIE_CTX_NAME = "LightGBM Tweedie (context only, default)"
TWEEDIE_PRIMARY_NAME = "LightGBM Tweedie (primary, default)"
HIST_33_NAME = "HistGB (33 features)"

if __name__ == "__main__":
    print("=== 1. Main all-83-trace evaluation (10 folds x 3 repeats) ===", flush=True)
    main_folds, main_fold_type = grouped_folds(DF, 10, [1000, 1001, 1002])
    main_specs = [
        {"name": "Dummy (mean)", "slug": "dummy", "cols": [], "factory": dummy_model, "kind": "dummy"},
        {"name": "Condition mean (app x mobility)", "slug": "condmean", "cols": [],
         "factory": None, "kind": "condition"},
        {"name": "Linear (full features)", "slug": "linear", "cols": FULL,
         "factory": linear_model, "kind": "fit"},
        {"name": A_NAME, "slug": "context", "cols": CONTEXT,
         "factory": histgb_model, "kind": "fit"},
        {"name": B_NAME, "slug": "tweedie_tuned", "cols": FULL,
         "factory": tweedie_tuned, "kind": "fit"},
        {"name": TWEEDIE_CTX_NAME, "slug": "tweedie_context", "cols": CONTEXT,
         "factory": tweedie_default, "kind": "fit"},
        {"name": TWEEDIE_PRIMARY_NAME, "slug": "tweedie_primary_default", "cols": FULL,
         "factory": tweedie_default, "kind": "fit"},
        {"name": HIST_33_NAME, "slug": "histgb_33", "cols": FULL,
         "factory": histgb_model, "kind": "fit"},
    ]
    main_summary, main_trace = evaluate(
        "alltraces", DF, main_specs, main_folds, main_fold_type,
        {"condmean": ["app", "mobility"]},
    )
    worst = trace_mean(main_trace[main_trace["model"] == A_NAME]) \
        .sort_values("sse", ascending=False)["trace_id"].iloc[0]
    pd.DataFrame([{"dataset": "alltraces", "worst_trace_id": worst,
                   "definition": "largest mean SSE under HistGB (context only)"}]) \
        .to_csv(TAB / "alltraces_worst_trace.csv", index=False)
    paired_report("alltraces", main_trace, A_NAME, B_NAME)
    paired_report("alltraces", main_trace, A_NAME, B_NAME, exclude=worst)
    paired_decomposition("alltraces", main_trace, worst)
    excl_rows = []
    for model in main_summary["model"]:
        model_trace = main_trace[main_trace["model"] == model]
        excl_rows.append({"dataset": "alltraces", "model": model,
                          "excluded_trace": worst, **pooled_from_trace(model_trace, worst)})
    pd.DataFrame(excl_rows).assign(folding=main_fold_type) \
        .to_csv(TAB / "alltraces_excl_worst_summary.csv", index=False)
    print(f"worst trace removed: {worst}", flush=True)

    print("=== 2. Download-only analysis (21 traces, leave-one-trace-out) ===", flush=True)
    download = DF[DF["app"] == "download"].reset_index(drop=True)
    download_folds = loo_folds(download)
    download_specs = [
        {"name": "Condition mean (mobility)", "slug": "condmean", "cols": [],
         "factory": None, "kind": "condition"},
        {"name": "HistGB (context only)", "slug": "context", "cols": CONTEXT,
         "factory": histgb_model, "kind": "fit"},
        {"name": "HistGB (radio + context)", "slug": "radio_context", "cols": RADIO_CONTEXT,
         "factory": histgb_model, "kind": "fit"},
        {"name": "LightGBM Tweedie (primary, default)", "slug": "tweedie_primary",
         "cols": FULL, "factory": tweedie_default, "kind": "fit"},
    ]
    evaluate("download", download, download_specs, download_folds, "LeaveOneTraceOut",
             {"condmean": ["mobility"]})

    print("=== 3a. NR-only analysis (nr_measured = 1, 5 grouped folds) ===", flush=True)
    nr = DF[DF["nr_measured"] == 1].reset_index(drop=True)
    nr_folds, nr_fold_type = grouped_folds(nr, 5, [1000])
    subset_specs = [
        {"name": "HistGB (context only)", "slug": "context", "cols": CONTEXT,
         "factory": histgb_model, "kind": "fit"},
        {"name": "HistGB (radio + context)", "slug": "radio_context", "cols": RADIO_CONTEXT,
         "factory": histgb_model, "kind": "fit"},
        {"name": "LightGBM Tweedie (primary, default)", "slug": "tweedie_primary",
         "cols": FULL, "factory": tweedie_default, "kind": "fit"},
    ]
    evaluate("nr_only", nr, subset_specs, nr_folds, nr_fold_type)

    print("=== 3b. 4G-only rows (network_gen = 4G, 5 grouped folds) ===", flush=True)
    fourg = DF[DF["network_gen"] == "4G"].reset_index(drop=True)
    fourg_folds, fourg_fold_type = grouped_folds(fourg, 5, [1000])
    evaluate("nr_4g", fourg, subset_specs, fourg_folds, fourg_fold_type)

    print("=== 4. Oracle lag1 baseline (not available in the main task) ===", flush=True)
    oracle = DF.copy()
    oracle["lag1_dl_mbps"] = oracle.groupby("trace_id")[TARGET].shift(1)
    oracle = oracle[oracle["lag1_dl_mbps"].notna()].reset_index(drop=True)
    oracle_folds, oracle_fold_type = grouped_folds(oracle, 5, [1000, 1001])
    oracle_specs = [
        {"name": "Lag1 throughput (oracle)", "slug": "lag1", "cols": ["lag1_dl_mbps"],
         "factory": None, "kind": "lag1"},
        {"name": "HistGB (context only, same rows)", "slug": "context", "cols": CONTEXT,
         "factory": histgb_model, "kind": "fit"},
        {"name": "HistGB (context + lag1, oracle)", "slug": "context_lag1",
         "cols": CONTEXT + ["lag1_dl_mbps"], "factory": histgb_model, "kind": "fit"},
    ]
    evaluate("oracle", oracle, oracle_specs, oracle_folds, oracle_fold_type)

    print("ALL BLOCKS COMPLETE — no search, fixed parameters only", flush=True)
