"""Recompute the small cached summaries used by build_report.py.

No hyperparameter search is performed here.  All data come from saved parquet/CSV
artefacts; the two booster fits use the hyperparameters already stored in
reports/tables/run_info.json.

    python -m scripts.compute_report_tables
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
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.features import CATEGORICAL_FEATURES, CONTEXT_FEATURES
from src.pipeline import HistGradientBoostingRegressor, build_pipeline

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "reports" / "tables"
FIG = ROOT / "reports" / "figures"
INTERIM = ROOT / "data" / "interim"
TARGET = "DL_bitrate_mbps"

ALL = pd.read_parquet(INTERIM / "all_traces.parquet")
ACTIVE = pd.read_parquet(INTERIM / "model_ready.parquet").sort_values(
    ["trace_id", "Timestamp"]
)
PRED = pd.read_parquet(INTERIM / "test_predictions.parquet")
RUN = json.loads((TAB / "run_info.json").read_text(encoding="utf-8"))
SPLIT = json.loads((INTERIM / "split.json").read_text(encoding="utf-8"))
FINAL = pd.read_csv(TAB / "final_test_metrics.csv")


def metrics(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def within_r2(frame: pd.DataFrame, pred: np.ndarray) -> float:
    """R² of the prediction against the per-cell mean, pooled over rows."""
    y = frame[TARGET].to_numpy(dtype=float)
    tmp = frame[["app", "mobility"]].copy()
    tmp["_y"] = y
    cell_mean = tmp.groupby(["app", "mobility"])["_y"].transform("mean").to_numpy()
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - cell_mean) ** 2))
    return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")


def neighbour_leak_share(frame: pd.DataFrame, test_mask: np.ndarray, tol_s: float = 1.5) -> float:
    """Fraction of test seconds with a training second from the same trace within tol."""
    d = frame[["trace_id", "Timestamp"]].copy()
    d["is_test"] = test_mask
    hits = []
    for _, g in d.groupby("trace_id", sort=False):
        if not g["is_test"].any() or g["is_test"].all():
            continue
        t = g["Timestamp"].to_numpy()
        is_test = g["is_test"].to_numpy()
        train_t = t[~is_test]
        q = t[is_test]
        pos = np.searchsorted(train_t, q)
        left = np.clip(pos - 1, 0, len(train_t) - 1)
        right = np.clip(pos, 0, len(train_t) - 1)
        dist = np.minimum(np.abs(q - train_t[left]), np.abs(q - train_t[right]))
        hits.append((dist / np.timedelta64(1, "s")) <= tol_s)
    return float(np.concatenate(hits).mean()) if hits else 0.0


def stored_histgb_params() -> dict:
    """Fixed HistGB parameters already stored by the modelling run (no search)."""
    raw = RUN.get("histgb_best_params", {})
    int_keys = {"max_iter", "max_leaf_nodes", "min_samples_leaf"}
    out: dict[str, object] = {}
    for key, value in raw.items():
        name = key.replace("model__", "")
        out[name] = int(float(value)) if name in int_keys else float(value)
    out.update(early_stopping=False, random_state=0)
    return out


def fit_fixed(cols: list[str], label: str) -> dict:
    """Fit one HistGB with frozen parameters on the saved train traces."""
    started = time.perf_counter()
    train = ACTIVE[ACTIVE["trace_id"].isin(SPLIT["train_traces"])]
    test = ACTIVE[ACTIVE["trace_id"].isin(SPLIT["test_traces"])]
    num = [c for c in cols if c not in CATEGORICAL_FEATURES]
    cat = [c for c in cols if c in CATEGORICAL_FEATURES]
    pipe = build_pipeline(HistGradientBoostingRegressor(**stored_histgb_params()), num, cat)
    pipe.fit(train[num + cat], train[TARGET])
    pred = pipe.predict(test[num + cat])
    m = metrics(test[TARGET], pred)
    return {
        "model": label,
        "features": " + ".join(cols),
        "n_features": len(cols),
        "n_train_rows": len(train),
        "n_test_rows": len(test),
        "RMSE": m["RMSE"],
        "MAE": m["MAE"],
        "R2": m["R2"],
        "within_R2": within_r2(test, pred),
        "fit_s": time.perf_counter() - started,
    }


# --------------------------------------------------------------------------- #
# B1: zero accounting, trickle bands and the leakage diagnostic
# --------------------------------------------------------------------------- #
zero_mask = ALL[TARGET] == 0
nonactive_mask = ~ALL["State"].isin(["D", "VD"])
zero_iv_mask = zero_mask & ALL["State"].isin(["I", "V"])
rate = ACTIVE[TARGET]
low = (rate >= 0.001) & (rate <= 0.003)
mid = (rate >= 0.26) & (rate <= 0.28)
rng = np.random.default_rng(0)
random_mask = np.zeros(len(ACTIVE), dtype=bool)
random_mask[rng.permutation(len(ACTIVE))[: int(0.2 * len(ACTIVE))]] = True
group_mask = ACTIVE["trace_id"].isin(SPLIT["test_traces"]).to_numpy()

zero_rows = [
    ("all_rows", len(ALL), 1.0),
    ("zero_rows", int(zero_mask.sum()), float(zero_mask.mean())),
    ("nonactive_rows", int(nonactive_mask.sum()), float(nonactive_mask.mean())),
    ("zeros_in_I_or_V", int(zero_iv_mask.sum()), float(zero_iv_mask.sum() / zero_mask.sum())),
    ("active_rows", len(ACTIVE), len(ACTIVE) / len(ALL)),
    ("active_zero_rows", int((rate == 0).sum()), float((rate == 0).mean())),
    ("trickle_low_0.001_0.003", int(low.sum()), float(low.mean())),
    ("trickle_mid_0.26_0.28", int(mid.sum()), float(mid.mean())),
    ("trickle_combined", int((low | mid).sum()), float((low | mid).mean())),
    ("neighbour_leak_random",
     neighbour_leak_share(ACTIVE, random_mask),
     neighbour_leak_share(ACTIVE, random_mask)),
    ("neighbour_leak_grouped",
     neighbour_leak_share(ACTIVE, group_mask),
     neighbour_leak_share(ACTIVE, group_mask)),
]
pd.DataFrame(zero_rows, columns=["metric", "value", "share"]).to_csv(
    TAB / "zero_summary.csv", index=False
)

# --------------------------------------------------------------------------- #
# B2: Spearman correlations, pooled and within condition, plus EDA figures
# --------------------------------------------------------------------------- #
RADIO_NUM = ["RSRP", "RSRQ", "SNR", "CQI", "RSSI", "NRxRSRP", "NRxRSRQ", "Speed"]
within_rows = []
for (app, mob), g in ACTIVE.groupby(["app", "mobility"]):
    for col in RADIO_NUM:
        pair = g[[col, TARGET]].dropna()
        rho = float(spearmanr(pair[col], pair[TARGET]).statistic) if len(pair) > 2 else np.nan
        within_rows.append({"app": app, "mobility": mob, "feature": col,
                            "spearman": rho, "n": len(pair)})
within_df = pd.DataFrame(within_rows)
within_df.to_csv(TAB / "within_condition_corr.csv", index=False)
pooled_rows = []
for scope, g in [("all active", ACTIVE)] + [
    (f"{a} x {m}", part) for (a, m), part in ACTIVE.groupby(["app", "mobility"])
]:
    for col in RADIO_NUM:
        pair = g[[col, TARGET]].dropna()
        rho = float(spearmanr(pair[col], pair[TARGET]).statistic) if len(pair) > 2 else np.nan
        pooled_rows.append({"scope": scope, "feature": col, "spearman": rho, "n": len(pair)})
pooled_df = pd.DataFrame(pooled_rows)
pooled_df.to_csv(TAB / "pooled_correlation.csv", index=False)

fig, ax = plt.subplots(figsize=(7.2, 4.2))
ax.hist(rate / 1000.0, bins=np.logspace(-3, np.log10(max(rate.max() / 1000.0, 1)), 90),
        color="steelblue")
for lo_v, hi_v, color in [(0.001, 0.003, "indianred"), (0.26, 0.28, "darkorange")]:
    ax.axvspan(lo_v, hi_v, alpha=0.45, color=color)
ax.set_xscale("log")
ax.set_xlabel("Active downlink throughput (Mbit/s, log scale)")
ax.set_title("Trickle bands in the active target")
fig.tight_layout()
fig.savefig(FIG / "fig_zero_trickle.png", dpi=220, bbox_inches="tight")
plt.close(fig)

heat = within_df.pivot_table(index="feature", columns=["app", "mobility"], values="spearman")
fig, ax = plt.subplots(figsize=(7.4, 4.0))
im = ax.imshow(heat.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
ax.set_yticks(range(len(heat.index)), heat.index)
ax.set_xticks(range(heat.shape[1]), [f"{a[:3]}/{m[:3]}" for a, m in heat.columns], rotation=30, ha="right")
ax.set_title("Spearman ρ inside each app × mobility cell")
fig.colorbar(im, ax=ax, shrink=0.8)
fig.tight_layout()
fig.savefig(FIG / "fig_within_corr.png", dpi=220, bbox_inches="tight")
plt.close(fig)

cmp = pooled_df[pooled_df["scope"] == "all active"].set_index("feature")["spearman"]
within_max = within_df.groupby("feature")["spearman"].apply(lambda s: s.abs().max())
fig, ax = plt.subplots(figsize=(7.4, 4.0))
x = np.arange(len(cmp.index))
ax.bar(x - 0.19, cmp.abs().to_numpy(), 0.38, label="pooled |ρ|", color="steelblue")
ax.bar(x + 0.19, within_max.reindex(cmp.index).to_numpy(), 0.38,
       label="max within-cell |ρ|", color="indianred")
ax.set_xticks(x, cmp.index, rotation=30, ha="right")
ax.set_ylabel("|Spearman ρ|")
ax.set_title("Pooled vs within-condition correlation")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(FIG / "fig_pooled_vs_within.png", dpi=220, bbox_inches="tight")
plt.close(fig)

# --------------------------------------------------------------------------- #
# B3: fixed-parameter booster fits, no search
# --------------------------------------------------------------------------- #
within_fit = pd.DataFrame([
    fit_fixed(["app", "mobility", "Speed"], "HistGB (app + mobility + Speed, fixed params)")
])
within_fit.to_csv(TAB / "within_condition_fit.csv", index=False)
no_netgen = pd.DataFrame([
    fit_fixed(["app", "mobility", "Speed", "speed_bucket"],
              "HistGB (context minus network_gen, fixed params)")
])
no_netgen.to_csv(TAB / "no_network_gen.csv", index=False)

# --------------------------------------------------------------------------- #
# B4: category means from the saved selected-model predictions
# --------------------------------------------------------------------------- #
cat_rows = []
for group_cols, group_name in [(["app", "mobility"], "app x mobility"), (["network_gen"], "network_gen")]:
    for key, g in PRED.groupby(group_cols, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        cat_rows.append({
            "group": group_name,
            "category": " / ".join(str(k) for k in key),
            "n": len(g),
            "mean_actual": float(g[TARGET].mean()),
            "mean_pred": float(g["y_pred"].mean()),
            "bias": float((g["y_pred"] - g[TARGET]).mean()),
        })
cat_df = pd.DataFrame(cat_rows)
cat_df.to_csv(TAB / "category_means.csv", index=False)

cells = cat_df[cat_df["group"] == "app x mobility"]
fig, ax = plt.subplots(figsize=(7.4, 4.2))
x = np.arange(len(cells))
ax.bar(x - 0.19, cells["mean_actual"], 0.38, label="actual mean", color="steelblue")
ax.bar(x + 0.19, cells["mean_pred"], 0.38, label="predicted mean", color="darkorange")
ax.set_xticks(x, cells["category"], rotation=20, ha="right")
ax.set_ylabel("Mbit/s")
ax.set_title("Cell means from saved predictions")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(FIG / "fig_category_means.png", dpi=220, bbox_inches="tight")
plt.close(fig)

# --------------------------------------------------------------------------- #
# B5: verify the single cached prediction file against the saved metrics
# --------------------------------------------------------------------------- #
sel_name = RUN.get("selected_model", "")
report_row = FINAL[FINAL["model"] == sel_name]
report_m = metrics(PRED[TARGET], PRED["y_pred"])
check_rows = []
pred_files = sorted(INTERIM.glob("*pred*.parquet"))
for p in pred_files:
    d = pd.read_parquet(p)
    m = metrics(d[TARGET], d["y_pred"])
    match = (not report_row.empty
             and np.isclose(m["RMSE"], float(report_row["RMSE"].iloc[0]), atol=1e-6))
    check_rows.append({
        "file": p.name,
        "model_in_report": sel_name,
        "n_rows": len(d),
        "RMSE": f"{m['RMSE']:.3f}",
        "MAE": f"{m['MAE']:.3f}",
        "R2": f"{m['R2']:.3f}",
        "report_RMSE": f"{float(report_row['RMSE'].iloc[0]):.3f}" if not report_row.empty else "—",
        "matches_report": bool(match),
        "note": "cached predictions for the selected model only",
    })
if not pred_files:
    check_rows.append({"file": "(none)", "model_in_report": sel_name, "n_rows": 0,
                       "RMSE": "—", "MAE": "—", "R2": "—", "report_RMSE": "—",
                       "matches_report": False, "note": "no cached predictions found"})
pd.DataFrame(check_rows).to_csv(TAB / "prediction_check.csv", index=False)

# --------------------------------------------------------------------------- #
# Saved-prediction speed bins (used for the numeric text; not a causal PDP)
# --------------------------------------------------------------------------- #
speed_bins = [-0.01, 1, 15, 30, np.inf]
speed_labels = ["static", "1-15", "15-30", ">30 km/h"]
binned = PRED.copy()
binned["speed_bin"] = pd.cut(binned["Speed"], bins=speed_bins, labels=speed_labels)
pdp_rows = []
for bin_label in speed_labels:
    g = binned[binned["speed_bin"] == bin_label]
    if not len(g):
        continue
    pdp_rows.append({"feature": "Speed", "bin": bin_label, "n": len(g),
                     "mean_actual": float(g[TARGET].mean()),
                     "mean_pred": float(g["y_pred"].mean())})
for gen, g in PRED.groupby("network_gen", dropna=False):
    pdp_rows.append({"feature": "network_gen", "bin": str(gen), "n": len(g),
                     "mean_actual": float(g[TARGET].mean()),
                     "mean_pred": float(g["y_pred"].mean())})
pdp_df = pd.DataFrame(pdp_rows)
pdp_df.to_csv(TAB / "pdp_range.csv", index=False)

spd = pdp_df[pdp_df["feature"] == "Speed"]
fig, ax = plt.subplots(figsize=(7.0, 4.0))
ax.bar(spd["bin"], spd["mean_pred"], color="steelblue")
ax.set_ylabel("Mean predicted throughput (Mbit/s)")
ax.set_title("Saved predictions by speed bin (association, not causal PDP)")
fig.tight_layout()
fig.savefig(FIG / "fig_pdp_bins.png", dpi=220, bbox_inches="tight")
plt.close(fig)

print("wrote cached report tables and verification figures")
print(f"selected fit: RMSE {report_m['RMSE']:.3f}, MAE {report_m['MAE']:.3f}, R2 {report_m['R2']:.3f}")
