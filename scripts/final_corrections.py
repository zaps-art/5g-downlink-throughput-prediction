"""Fixed-parameter computations for the final report corrections.

No hyperparameter search is performed.  Held-out predictions that were not cached are
regenerated from the parameters already stored in reports/tables/run_info.json, and all
CV fits reuse the original GroupKFold(5) ordering on the frozen training traces.

    python -m scripts.final_corrections
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from src.evaluate import regression_metrics
from src.features import CATEGORICAL_FEATURES, FAMILIES, PRIMARY_FAMILY
from src.load import TARGET
from src.pipeline import build_pipeline, default_histgb, default_tweedie

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "reports" / "tables"
FIG = ROOT / "reports" / "figures"
INTERIM = ROOT / "data" / "interim"
MAX_FIT_S = 300.0

RUN = json.loads((TAB / "run_info.json").read_text(encoding="utf-8"))
SPLIT = json.loads((INTERIM / "split.json").read_text(encoding="utf-8"))
DF = pd.read_parquet(INTERIM / "model_ready.parquet")
TRAIN = DF[DF["trace_id"].isin(set(SPLIT["train_traces"]))].reset_index(drop=True)
TEST = DF[DF["trace_id"].isin(set(SPLIT["test_traces"]))].reset_index(drop=True)

FULL = FAMILIES[PRIMARY_FAMILY]
CONTEXT = FAMILIES["context"]
THREE = ["app", "mobility", "Speed"]
METRICS = ["RMSE", "MAE", "R2"]

# Saved for the report's narrative audit (no fitting involved).
medians = DF.groupby(["app", "mobility"])[TARGET].median().reset_index()
medians.to_csv(TAB / "condition_medians.csv", index=False)


def split_cols(cols: list[str]) -> tuple[list[str], list[str]]:
    cat = [c for c in cols if c in CATEGORICAL_FEATURES]
    num = [c for c in cols if c not in CATEGORICAL_FEATURES]
    return num, cat


def histgb_stored() -> object:
    """HistGB with the stored tuned parameters, converted to native Python types."""
    raw = RUN["histgb_best_params"]
    ints = {"max_iter", "max_leaf_nodes", "min_samples_leaf"}
    params = {}
    for key, value in raw.items():
        name = key.replace("model__", "")
        params[name] = int(float(value)) if name in ints else float(value)
    params.update(early_stopping=False, random_state=0)
    from sklearn.ensemble import HistGradientBoostingRegressor

    return HistGradientBoostingRegressor(**params)


def tweedie_stored() -> object:
    raw = RUN["tweedie_best_params"]
    ints = {"min_child_samples", "n_estimators", "num_leaves"}
    params = {}
    for key, value in raw.items():
        name = key.replace("model__", "")
        params[name] = int(float(value)) if name in ints else float(value)
    return default_tweedie(**params)


def context_stored() -> object:
    """The selected model's fixed default parameters (no tuning repeated)."""
    return default_histgb(early_stopping=False)


def fit_predict(cols: list[str], model, train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    started = time.perf_counter()
    num, cat = split_cols(cols)
    pipe = build_pipeline(model, num, cat)
    pipe.fit(train[num + cat], train[TARGET])
    elapsed = time.perf_counter() - started
    if elapsed > MAX_FIT_S:
        raise RuntimeError(f"fit took {elapsed:.1f}s, above the {MAX_FIT_S:.0f}s stop limit")
    return np.asarray(pipe.predict(test[num + cat]), dtype=float)


def within_r2(frame: pd.DataFrame, pred: np.ndarray) -> float:
    y = frame[TARGET].to_numpy(dtype=float)
    tmp = frame[["app", "mobility"]].copy()
    tmp["_y"] = y
    cell_mean = tmp.groupby(["app", "mobility"])["_y"].transform("mean").to_numpy()
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - cell_mean) ** 2))
    return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")


def condition_mean_predict(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    tmp = train[["app", "mobility", TARGET]].copy()
    means = tmp.groupby(["app", "mobility"])[TARGET].mean()
    global_mean = float(tmp[TARGET].mean())
    keys = pd.MultiIndex.from_arrays(
        [test["app"].to_numpy(), test["mobility"].to_numpy()]
    )
    return means.reindex(keys).fillna(global_mean).to_numpy(dtype=float)


# --------------------------------------------------------------------------- #
# 1. Model-level within-condition R2 on the held-out traces
# --------------------------------------------------------------------------- #
cached = pd.read_parquet(INTERIM / "test_predictions.parquet")
cached_pred = cached["y_pred"].to_numpy(dtype=float)
model_rows = [{
    "model": "HistGB (context only) [cached]",
    "features": len(CONTEXT),
    "source": "cached held-out predictions",
    "RMSE": regression_metrics(TEST[TARGET], cached_pred)["RMSE"],
    "MAE": regression_metrics(TEST[TARGET], cached_pred)["MAE"],
    "R2": regression_metrics(TEST[TARGET], cached_pred)["R2"],
    "within_R2": within_r2(TEST, cached_pred),
}]

extra_rows = []
for label, cols, factory in [
    ("LightGBM Tweedie (tuned)", FULL, tweedie_stored),
    ("HistGB (33 features, stored params)", FULL, histgb_stored),
]:
    pred = fit_predict(cols, factory(), TRAIN, TEST)
    m = regression_metrics(TEST[TARGET], pred)
    model_rows.append({
        "model": label, "features": len(cols),
        "source": "held-out predictions from stored parameters; no search",
        "RMSE": m["RMSE"], "MAE": m["MAE"], "R2": m["R2"],
        "within_R2": within_r2(TEST, pred),
    })
    part = TEST[["trace_id", "app", "mobility"]].copy()
    part["model"] = label
    part[TARGET] = TEST[TARGET].to_numpy()
    part["y_pred"] = pred
    extra_rows.append(part)

pd.DataFrame(model_rows).to_csv(TAB / "within_condition_models.csv", index=False)
if extra_rows:
    pd.concat(extra_rows, ignore_index=True).to_parquet(
        INTERIM / "extra_test_predictions.parquet", index=False
    )

# Redraw Figure 4 with model-level and per-cell panels.
within_models = pd.read_csv(TAB / "within_condition_models.csv")
within_cells = pd.read_csv(TAB / "within_condition_skill.csv")
skill = pd.read_csv(TAB / "skill_decomposition.csv")
skill_d = dict(zip(skill["quantity"], skill["value"]))
fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))
axes[0].bar(["Overall", "Within selected"], [
    skill_d["Overall R² (vs global mean)"],
    skill_d["Within-condition R² (vs condition mean)"],
], color=["steelblue", "indianred"])
axes[0].set_title("Selected model: overall vs within")
axes[0].axhline(0, color="black", lw=0.6)
axes[1].bar(within_models["model"].str.replace("HistGB (context only) [cached]",
                                               "Selected HistGB", regex=False),
            within_models["within_R2"],
            color=["steelblue", "darkorange", "seagreen"])
axes[1].set_title("Within-condition R² by model")
axes[1].tick_params(axis="x", rotation=20)
axes[1].axhline(0, color="black", lw=0.6)
cell_labels = (within_cells["app"].str[:3] + "/" + within_cells["mobility"].str[:3])
axes[2].bar(cell_labels, within_cells["R2_within"], color="steelblue")
axes[2].set_title("Within-condition R² by cell")
axes[2].tick_params(axis="x", rotation=20)
axes[2].axhline(0, color="black", lw=0.6)
for ax in axes:
    ax.set_ylabel("R²")
    ax.grid(alpha=0.25, axis="y")
fig.suptitle("Held-out R² decomposition and within-condition skill", y=1.03)
fig.tight_layout()
fig.savefig(FIG / "fig_skill_decomposition.png", dpi=220, bbox_inches="tight")
plt.close(fig)


# --------------------------------------------------------------------------- #
# 2. Paired five-fold CV differences and the network-generation test
# --------------------------------------------------------------------------- #
folds = list(GroupKFold(n_splits=5).split(TRAIN, TRAIN[TARGET], groups=TRAIN["trace_id"]))
fold_rows = []
network_rows = []
for i, (tr_idx, va_idx) in enumerate(folds, 1):
    tr_fold = TRAIN.iloc[tr_idx].reset_index(drop=True)
    va_fold = TRAIN.iloc[va_idx].reset_index(drop=True)
    preds = {
        "LightGBM Tweedie (tuned)": fit_predict(FULL, tweedie_stored(), tr_fold, va_fold),
        "HistGB (context only)": fit_predict(CONTEXT, context_stored(), tr_fold, va_fold),
        "HistGB (app + mobility + Speed)": fit_predict(THREE, histgb_stored(), tr_fold, va_fold),
        "Condition mean (app x mobility)": condition_mean_predict(tr_fold, va_fold),
    }
    ms = {name: regression_metrics(va_fold[TARGET], pred) for name, pred in preds.items()}
    for metric in METRICS:
        fold_rows.append({
            "fold": i,
            "metric": metric,
            "tweedie": ms["LightGBM Tweedie (tuned)"][metric],
            "histgb_context": ms["HistGB (context only)"][metric],
            "diff_tweedie_minus_selected": (
                ms["LightGBM Tweedie (tuned)"][metric]
                - ms["HistGB (context only)"][metric]
            ),
        })
    network_rows.append({
        "fold": i,
        "model": "Condition mean (app x mobility)",
        "RMSE": ms["Condition mean (app x mobility)"]["RMSE"],
    })
    network_rows.append({
        "fold": i,
        "model": "HistGB (context only)",
        "RMSE": ms["HistGB (context only)"]["RMSE"],
    })
    network_rows.append({
        "fold": i,
        "model": "HistGB (app + mobility + Speed)",
        "RMSE": ms["HistGB (app + mobility + Speed)"]["RMSE"],
    })

fold_df = pd.DataFrame(fold_rows)
fold_df.to_csv(TAB / "cv_paired_folds.csv", index=False)
pair_summary = (fold_df.groupby("metric")["diff_tweedie_minus_selected"]
                .agg(["mean", "std"]).reset_index()
                .rename(columns={"mean": "diff_mean", "std": "diff_std"}))
pair_summary.to_csv(TAB / "cv_paired_summary.csv", index=False)

# Held-out RMSE for the three-feature fixed fit (recomputed from stored parameters).
three_pred = fit_predict(THREE, histgb_stored(), TRAIN, TEST)
three_heldout = regression_metrics(TEST[TARGET], three_pred)["RMSE"]
final = pd.read_csv(TAB / "final_test_metrics.csv")
candidates = pd.read_csv(TAB / "candidate_selection.csv")
selected_cv = float(candidates.loc[candidates["model"] == "HistGB (context only)",
                                   "RMSE_mean"].iloc[0])
selected_heldout = float(final.loc[final["model"] == "HistGB (context only)",
                                   "RMSE"].iloc[0])
cond_heldout = float(final.loc[final["model"].str.startswith("Condition mean"),
                               "RMSE"].iloc[0])
net_df = pd.DataFrame(network_rows)
net_summary = net_df.groupby("model")["RMSE"].mean().reset_index()
net_summary["CV_RMSE"] = net_summary["RMSE"]
net_summary["Heldout_RMSE"] = net_summary["model"].map({
    "Condition mean (app x mobility)": cond_heldout,
    "HistGB (context only)": selected_heldout,
    "HistGB (app + mobility + Speed)": three_heldout,
})
net_summary.loc[net_summary["model"] == "HistGB (context only)", "CV_RMSE"] = selected_cv
net_summary = net_summary[["model", "CV_RMSE", "Heldout_RMSE"]]
net_summary.to_csv(TAB / "network_gen_test.csv", index=False)

print("model-level within-condition R2:")
print(within_models[["model", "within_R2"]].to_string(index=False))
print("\npaired CV differences (tuned Tweedie minus selected):")
print(pair_summary.to_string(index=False))
print("\nnetwork-generation test:")
print(net_summary.to_string(index=False))
print("done: no search, all fits used stored/fixed parameters")
