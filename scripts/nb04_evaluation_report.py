# %% [markdown]
# # 04 · Final evaluation, error analysis and interpretation
#
# The model is frozen. This notebook asks four questions:
#
# 1. **How good is it on unseen traces?** RMSE / MAE / R² with trace-level bootstrap CIs,
#    against the dummy and linear baselines.
# 2. **Where does the aggregate skill come from?** We decompose R² into the part that
#    separates application/mobility conditions and the part that predicts *within* a
#    condition. This is the most important interpretation in the project.
# 3. **Where does it fail?** Error by application, mobility, network generation, SNR
#    and speed.
# 4. **What did it learn?** Permutation importance, partial dependence and SHAP, linked
#    back to wireless knowledge (CQI→MCS, Shannon, handovers).
#
# It also runs two extensions from the handbook: a two-stage zero/positive model and a
# car→static transfer test.

# %%
import json
import os
import warnings
from pathlib import Path

ROOT = Path.cwd()
if not (ROOT / "src").exists():
    ROOT = ROOT.parent
os.chdir(ROOT)

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

FIG = ROOT / "reports" / "figures"
TAB = ROOT / "reports" / "tables"
INTERIM = ROOT / "data" / "interim"

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "font.size": 10,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
sns.set_palette("colorblind")
pd.set_option("display.width", 180)
pd.set_option("display.max_rows", 100)

from src.evaluate import (
    grouped_bootstrap_ci,
    plot_pred_vs_actual,
    plot_residual_hist,
    plot_residuals,
    regression_metrics,
    segment_metrics,
)
from src.load import TARGET
from src.pipeline import build_pipeline

bundle = joblib.load(ROOT / "models" / "final_model.joblib")
model = bundle["model"]
family = bundle["family"]
selected_model = bundle["selected_model"]
num_cols = bundle["num_features"]
cat_cols = bundle["cat_features"]

df = pd.read_parquet(INTERIM / "model_ready.parquet")
split = json.loads((INTERIM / "split.json").read_text(encoding="utf-8"))
train = df[df["trace_id"].isin(split["train_traces"])].reset_index(drop=True)
test = df[df["trace_id"].isin(split["test_traces"])].reset_index(drop=True)
X_tr, y_tr = train[num_cols + cat_cols], train[TARGET].astype(float)
X_te, y_te = test[num_cols + cat_cols], test[TARGET].astype(float)

pred = pd.read_parquet(INTERIM / "test_predictions.parquet")
print(f"selected model: {selected_model}")
print(f"family:         {family}")
print(f"test: {len(test):,} rows / {test.trace_id.nunique()} traces")
print(f"test zero share: {(y_te == 0).mean():.1%}")

# %% [markdown]
# ## 1. Headline numbers
#
# The intervals are 95 % percentile bootstrap intervals **resampling traces**, because
# rows inside a drive are not independent. A row-level bootstrap would give intervals
# that are several times too narrow.

# %%
final_metrics = pd.read_csv(TAB / "final_test_metrics.csv")

# The selection was made on grouped CV only; show it next to the test numbers so the
# reader can see that the test traces played no part in choosing the model.
selection = pd.read_csv(TAB / "candidate_selection.csv")
display(selection.round(3))
print("selected by the pre-registered rule (RMSE within 1 fold-SD, then fewest "
      "features, then lowest MAE):", selected_model)

display(final_metrics.round(3))

dummy = final_metrics[final_metrics["model"] == "Dummy (mean)"].iloc[0]
best = final_metrics[final_metrics["model"] == selected_model].iloc[0]
linear = final_metrics[final_metrics["model"] == "Linear (full features)"].iloc[0]
baseline = final_metrics[final_metrics["model"].str.startswith("Condition mean")]
baseline = baseline.iloc[0] if not baseline.empty else None

print(f"RMSE: {best['RMSE']:.2f} Mbit/s  "
      f"[{best['RMSE_lo']:.2f}, {best['RMSE_hi']:.2f}]  "
      f"({1 - best['RMSE']/dummy['RMSE']:.1%} better than the mean predictor)")
print(f"MAE:  {best['MAE']:.2f} Mbit/s   R²: {best['R2']:.3f} "
      f"[{best['R2_lo']:.3f}, {best['R2_hi']:.3f}]")
print(f"vs linear baseline: ΔRMSE = {linear['RMSE'] - best['RMSE']:+.2f} Mbit/s, "
      f"ΔR² = {best['R2'] - linear['R2']:+.3f}")

# %% [markdown]
# ### Supplementary metrics
#
# RMSE is dominated by the heavy tail. Median absolute error and the error on the log
# scale describe the *typical* relative mistake, which is what an ABR controller cares
# about. Spearman correlation measures whether the ranking of samples is right even
# when the absolute level is off.

# %%
resid = y_te.to_numpy() - pred["y_pred"].to_numpy()
supp = pd.DataFrame(
    {
        "metric": ["RMSE (Mbit/s)", "MAE (Mbit/s)", "Median AE (Mbit/s)",
                   "R²", "RMSE on log1p", "Spearman(pred, actual)",
                   "Mean residual (bias)", "P90 absolute error"],
        "value": [
            best["RMSE"], best["MAE"], float(np.median(np.abs(resid))), best["R2"],
            float(np.sqrt(np.mean((np.log1p(y_te) - np.log1p(pred["y_pred"])) ** 2))),
            float(pd.Series(y_te.to_numpy()).corr(pd.Series(pred["y_pred"].to_numpy()), method="spearman")),
            float(resid.mean()), float(np.quantile(np.abs(resid), 0.9)),
        ],
    }
)
supp.to_csv(TAB / "supplementary_metrics.csv", index=False)
display(supp.round(3))

# %% [markdown]
# ## 2. The test set is 17 sessions, not 27 180 independent rows
#
# Pooled RMSE and R² weight every row equally, so a single high-throughput session can
# dominate the headline. We therefore report each held-out trace's own error and its
# share of the total squared error, and we recompute the pooled R² leaving each trace
# out in turn. If the headline moves a lot, it is a statement about a few sessions, not
# a stable estimate of generalisation.

# %%
per_trace = pd.read_csv(TAB / "per_trace_test.csv")
display(per_trace.round(2))

print(f"top trace share of total SSE:   {per_trace['sse_share'].iloc[0]:.1%}")
print(f"top 3 traces share of total SSE: {per_trace['sse_share'].head(3).sum():.1%}")

# %%
loo_rows = []
y_arr = y_te.to_numpy()
p_arr = pred["y_pred"].to_numpy()
for tid in per_trace["trace_id"]:
    keep = (test["trace_id"] != tid).to_numpy()
    m = regression_metrics(y_arr[keep], p_arr[keep])
    loo_rows.append({"left_out": tid.split("/")[-1], "RMSE": m["RMSE"], "R2": m["R2"]})
loo = pd.DataFrame(loo_rows).sort_values("R2")
loo.to_csv(TAB / "leave_one_trace_out.csv", index=False)
print(f"pooled R² with all traces:      {regression_metrics(y_arr, p_arr)['R2']:.3f}")
print(f"range when one trace is removed: R² {loo['R2'].min():.3f} … {loo['R2'].max():.3f}")

# %%
all_r2 = regression_metrics(y_arr, p_arr)["R2"]
fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), gridspec_kw={"width_ratios": [1.45, 1]})

order = per_trace.sort_values("sse_share")
axes[0].barh(order["trace_id"].str.replace("/B_", "\n"), order["sse_share"] * 100,
             color="indianred")
axes[0].set_xlabel("share of total squared error (%)")
axes[0].set_title("One static-download session dominates the pooled error")
axes[0].tick_params(axis="y", labelsize=6.5)

loo_sorted = loo.sort_values("R2")
axes[1].axhline(all_r2, color="k", ls="--", lw=1,
                label=f"all 17 traces: R² = {all_r2:.2f}")
axes[1].vlines(range(len(loo_sorted)), 0, loo_sorted["R2"], color="lightgrey", lw=1)
axes[1].plot(range(len(loo_sorted)), loo_sorted["R2"], "o", color="teal", ms=5)
axes[1].axhline(0, color="k", lw=0.8)
axes[1].set_xticks(range(len(loo_sorted)))
axes[1].set_xticklabels(
    [s.split("/")[-1] for s in loo_sorted["left_out"]], rotation=90, fontsize=6
)
axes[1].set_ylabel("pooled R² after removing that trace")
axes[1].set_title("Leave-one-trace-out sensitivity")
axes[1].legend(frameon=False, fontsize=8, loc="lower right")

fig.tight_layout()
fig.savefig(FIG / "fig_test_dominance.png", dpi=300, bbox_inches="tight")
plt.show()

# %% [markdown]
# ### Reading it
#
# A single static-download trace (`Download/Static/B_2020.02.27_18.39.27`, mean
# 76.9 Mbit/s, max 323.7 Mbit/s) contributes most of the pooled squared error. That is
# not a bug: it is the only held-out session in that regime, so the pooled metric is
# really asking "how well does the model do on *that* session?". Reporting per-trace
# error alongside the pooled number is the only honest way to present a 17-trace test
# set, and it explains why the trace-bootstrap intervals are so wide.

# %% [markdown]
# ## 3. Diagnostic plots
#
# * **Predicted vs actual:** compression toward the mean at high throughput is expected
#   — squared-error regression cannot extrapolate the 300–500 Mbit/s tail. Tweedie
#   compresses less than L2 but still does.
# * **Residuals vs prediction:** heteroscedasticity — errors grow with throughput.
# * **Residual histogram:** the bulk is near zero, with a long positive tail from
#   under-predicted bursts.

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
plot_pred_vs_actual(y_te, pred["y_pred"], ax=axes[0],
                    title=f"{selected_model}: predicted vs actual (test traces)")
plot_residuals(y_te, pred["y_pred"], ax=axes[1],
               title="Residuals vs prediction")
fig.tight_layout()
fig.savefig(FIG / "fig_pred_vs_actual.png", dpi=300, bbox_inches="tight")
plt.show()

fig, ax = plt.subplots(figsize=(6.4, 3.8))
plot_residual_hist(y_te, pred["y_pred"], bins=100, ax=ax)
fig.tight_layout()
fig.savefig(FIG / "fig_residual_hist.png", dpi=300, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 4. Error analysis by segment
#
# A model that is good on average but bad in motion or at low SNR is not deployable.
# We slice the test set by application, mobility, network generation, SNR and speed.

# %%
seg = test.copy()
seg["y_pred"] = pred["y_pred"].to_numpy()
seg["snr_bin"] = pd.cut(
    seg["SNR"], bins=[-np.inf, -5, 0, 5, 10, 15, 20, np.inf],
    labels=["<−5", "−5–0", "0–5", "5–10", "10–15", "15–20", ">20"],
)
seg["speed_bin"] = pd.cut(
    seg["Speed"], bins=[-0.01, 1, 15, 30, 60, np.inf],
    labels=["static", "1–15", "15–30", "30–60", ">60 km/h"],
)

segment_tables = {}
for col in ["app", "mobility", "network_gen", "snr_bin", "speed_bin"]:
    table = segment_metrics(seg[TARGET], seg["y_pred"], seg, by=col)
    table.to_csv(TAB / f"segment_{col}.csv", index=False)
    segment_tables[col] = table
    print(f"\n--- by {col} ---")
    display(table.round(2))

# %%
app_mob = segment_metrics(seg[TARGET], seg["y_pred"], seg, by=["app", "mobility"])
app_mob["traces"] = (
    seg.groupby(["app", "mobility"])["trace_id"].nunique().values
)
app_mob.to_csv(TAB / "segment_app_mobility.csv", index=False)

pivot = app_mob.pivot(index="app", columns="mobility", values="RMSE")

fig, ax = plt.subplots(figsize=(6.2, 3.6))
sns.heatmap(pivot, annot=True, fmt=".1f", cmap="rocket_r", ax=ax,
            cbar_kws={"label": "RMSE (Mbit/s)"})
ax.set_title("RMSE by application × mobility (held-out traces)")
ax.set_xlabel("")
ax.set_ylabel("")
fig.tight_layout()
fig.savefig(FIG / "fig_error_by_segment.png", dpi=300, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 5. Where does the aggregate skill come from?
#
# This is the central interpretation. The headline R² is computed over the pooled test
# set, so it mixes two very different abilities:
#
# * **Between-condition skill:** knowing that a static download session typically runs
#   at tens of Mbit/s and a mobile streaming session at a few hundred kbit/s.
# * **Within-condition skill:** given that it is, say, a static download, predicting
#   *this* second's rate from *this* second's radio state.
#
# We compute the pooled R² twice: once against the global mean (the headline) and once
# against each condition's own mean (the within-condition R²). The difference is the
# between-condition component.

# %%
sse = float(((seg[TARGET] - seg["y_pred"]) ** 2).sum())
sst_total = float(((seg[TARGET] - seg[TARGET].mean()) ** 2).sum())
seg_mean = seg.groupby(["app", "mobility"])[TARGET].transform("mean")
sst_within = float(((seg[TARGET] - seg_mean) ** 2).sum())
sst_between = sst_total - sst_within

r2_total = 1 - sse / sst_total
r2_within = 1 - sse / sst_within
r2_between = 1 - sst_within / sst_total  # how much of the total variance is between conditions

decomposition = pd.DataFrame(
    [
        {"component": "total variance (SST)", "value": sst_total, "share": 1.0},
        {"component": "between-condition variance", "value": sst_between, "share": sst_between / sst_total},
        {"component": "within-condition variance", "value": sst_within, "share": sst_within / sst_total},
    ]
)
decomposition.to_csv(TAB / "variance_decomposition.csv", index=False)
display(decomposition.round(3))

skill = pd.DataFrame(
    [
        {"quantity": "Overall R² (vs global mean)", "value": r2_total},
        {"quantity": "Within-condition R² (vs condition mean)", "value": r2_within},
        {"quantity": "Share of variance that is between conditions", "value": r2_between},
    ]
)
skill.to_csv(TAB / "skill_decomposition.csv", index=False)
display(skill.round(3))

within = []
for (app, mob), part in seg.groupby(["app", "mobility"]):
    m = regression_metrics(part[TARGET], part["y_pred"])
    within.append(
        {
            "app": app,
            "mobility": mob,
            "n": len(part),
            "traces": part["trace_id"].nunique(),
            "mean_actual": part[TARGET].mean(),
            "R2_within": m["R2"],
            "RMSE": m["RMSE"],
            "MAE": m["MAE"],
        }
    )
within = pd.DataFrame(within)
within.to_csv(TAB / "within_condition_skill.csv", index=False)
display(within.round(3))

# %%
fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.2), gridspec_kw={"width_ratios": [1, 1.6]})

bars = axes[0].bar(
    ["overall\nR²", "within-\ncondition R²"],
    [r2_total, r2_within],
    color=["steelblue", "indianred"],
)
axes[0].bar_label(bars, fmt="%.3f")
axes[0].axhline(0, color="k", lw=0.8)
axes[0].set_ylabel("R² on held-out traces")
axes[0].set_title("Most of the skill is between conditions")

labels = within["app"] + " / " + within["mobility"]
colors = ["seagreen" if v > 0 else "indianred" for v in within["R2_within"]]
bars = axes[1].bar(labels, within["R2_within"], color=colors)
axes[1].bar_label(bars, fmt="%.2f")
axes[1].axhline(0, color="k", lw=0.8)
axes[1].set_ylabel("within-condition R²")
axes[1].set_title("Skill inside each condition is small")
axes[1].tick_params(axis="x", rotation=12)

fig.tight_layout()
fig.savefig(FIG / "fig_skill_decomposition.png", dpi=300, bbox_inches="tight")
plt.show()

# %% [markdown]
# ### Reading the decomposition
#
# The overall R² is positive, but the within-condition R² is close to zero (and negative
# for some streaming segments). In plain words: **the model mostly learns which kind of
# session it is looking at, not how the channel is behaving second by second.** That is
# the honest conclusion of the project, and it is consistent with the EDA — inside a
# single condition, the correlation between any radio KPI and throughput is weak
# (|ρ| ≲ 0.25), because cell load, scheduling and application pacing are unobserved.

# %% [markdown]
# ## 6. What drives the prediction?
#
# Permutation importance is computed on the held-out traces: each feature is shuffled
# and the increase in RMSE is measured. It is more trustworthy than impurity
# importance, especially with correlated radio KPIs.

# %%
perm = permutation_importance(
    model, X_te, y_te, scoring="neg_root_mean_squared_error",
    n_repeats=5, random_state=0, n_jobs=-1,
)
perm_df = pd.DataFrame(
    {"feature": X_te.columns, "importance": perm.importances_mean,
     "std": perm.importances_std}
).sort_values("importance", ascending=False)
perm_df.to_csv(TAB / "permutation_importance.csv", index=False)
display(perm_df.head(15).round(3))

fig, ax = plt.subplots(figsize=(7.4, 5.2))
top = perm_df.head(15).sort_values("importance")
ax.barh(top["feature"], top["importance"], xerr=top["std"], color="teal",
        error_kw={"ecolor": "black", "capsize": 2, "lw": 0.7})
ax.set_xlabel("increase in RMSE when shuffled (Mbit/s)")
ax.set_title("Permutation importance on held-out traces")
fig.tight_layout()
fig.savefig(FIG / "fig_permutation_importance.png", dpi=300, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 7. Partial dependence
#
# Partial dependence shows the average learned relation after marginalising the other
# features. When the selected model uses radio KPIs we expect throughput to rise with
# SNR and CQI and then saturate, and to fall with speed as the channel becomes more
# variable. For the context-only model the curves describe the available context
# features instead.

# %%
sample = X_te.sample(min(3000, len(X_te)), random_state=0).copy()
pdp_features = [c for c in num_cols if c in sample.columns][:3]
# sklearn's brute-force PDP writes float grid values back into the sampled frame;
# integer columns (e.g. Speed) must be widened first.
for c in pdp_features:
    sample[c] = sample[c].astype(float)
if pdp_features:
    fig, axes = plt.subplots(1, len(pdp_features), figsize=(4.4 * len(pdp_features), 3.8),
                             squeeze=False)
    PartialDependenceDisplay.from_estimator(
        model, sample, pdp_features, kind="average",
        grid_resolution=40, ax=axes.ravel(), n_jobs=1,
    )
    fig.suptitle("Partial dependence: learned throughput response", y=1.03)
    fig.tight_layout()
    fig.savefig(FIG / "fig_partial_dependence.png", dpi=300, bbox_inches="tight")
    plt.show()
else:
    print("No numeric features in the selected model; PDP skipped.")

# %% [markdown]
# ## 8. SHAP summary (optional)
#
# SHAP decomposes each prediction into feature contributions. The beeswarm shows the
# direction of each effect. Computed on a 2 000-row sample for speed; the available
# features are those of the selected model.

# %%
try:
    import shap

    pre = model.named_steps["pre"]
    estimator = model.named_steps["model"]
    X_sample = X_te.sample(min(2000, len(X_te)), random_state=0)
    X_trans = pre.transform(X_sample)
    names = pre.get_feature_names_out()

    explainer = shap.TreeExplainer(estimator)
    shap_values = explainer.shap_values(X_trans)
    shap.summary_plot(
        shap_values, X_trans, feature_names=names, show=False, max_display=15,
    )
    fig = plt.gcf()
    fig.set_size_inches(9, 5.4)
    fig.tight_layout()
    fig.savefig(FIG / "fig_shap_summary.png", dpi=300, bbox_inches="tight")
    plt.show()
    print("SHAP summary written")
except Exception as exc:  # pragma: no cover - optional dependency/back-end
    print("SHAP skipped:", type(exc).__name__, exc)

# %% [markdown]
# ## 9. Extension: two-stage zero/positive model
#
# 17.6 % of active samples are zero (stalls). A classifier can learn *when* the link
# stalls, and a regressor can model the positive rate. We compare the two-stage
# combination with the single regressor on the same held-out traces.

# %%
zero_clf = build_pipeline(
    HistGradientBoostingClassifier(
        max_iter=250, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=40,
        l2_regularization=1.0, early_stopping=False, random_state=0,
    ),
    num_cols, cat_cols,
)
zero_clf.fit(X_tr, (y_tr == 0).astype(int))
proba = zero_clf.predict_proba(X_te)[:, 1]
auc = roc_auc_score((y_te == 0).astype(int), proba)

pos = y_tr > 0
pos_reg = build_pipeline(
    HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=40,
        l2_regularization=1.0, early_stopping=False, random_state=0,
    ),
    num_cols, cat_cols,
)
pos_reg.fit(X_tr[pos], y_tr[pos])
pos_pred = pos_reg.predict(X_te)

two_stage = pd.DataFrame(
    [
        {"model": "single regressor", **regression_metrics(y_te, pred["y_pred"])},
        {"model": "two-stage, soft (p × rate)", **regression_metrics(y_te, proba * pos_pred)},
        {"model": "two-stage, hard (p ≥ 0.5)", **regression_metrics(y_te, np.where(proba >= 0.5, pos_pred, 0.0))},
    ]
)
two_stage.to_csv(TAB / "two_stage.csv", index=False)
print(f"zero-stall classifier AUC: {auc:.3f}")
display(two_stage.round(3))

# %% [markdown]
# ## 10. Extension: prediction intervals with quantile regression
#
# A point estimate is not enough for adaptive streaming: the controller needs to know
# how uncertain the estimate is. We fit LightGBM quantile regressors at several
# quantiles and check the calibration of the resulting intervals on the held-out
# traces. A well-calibrated 80 % interval should contain the actual value about 80 % of
# the time.

# %%
from lightgbm import LGBMRegressor

quantile_alphas = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
q_preds = {}
for a in quantile_alphas:
    qm = build_pipeline(
        LGBMRegressor(
            objective="quantile", alpha=a, n_estimators=500, learning_rate=0.05,
            num_leaves=63, min_child_samples=40, subsample=0.8,
            colsample_bytree=0.8, reg_lambda=1.0, n_jobs=-1, random_state=0, verbose=-1,
        ),
        num_cols, cat_cols,
    )
    qm.fit(X_tr, y_tr)
    q_preds[a] = qm.predict(X_te)
    print(f"alpha={a:.2f} fitted")

cal_rows = []
for a in [0.05, 0.1, 0.2, 0.3, 0.4]:
    lo, hi = q_preds[a], q_preds[1 - a]
    cal_rows.append(
        {
            "nominal_coverage": 1 - 2 * a,
            "empirical_coverage": float(((y_te >= lo) & (y_te <= hi)).mean()),
            "mean_width_Mbps": float((hi - lo).mean()),
            "median_width_Mbps": float(np.median(hi - lo)),
        }
    )
calibration = pd.DataFrame(cal_rows)
calibration.to_csv(TAB / "quantile_calibration.csv", index=False)
display(calibration.round(3))

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

axes[0].plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
axes[0].plot(calibration["nominal_coverage"], calibration["empirical_coverage"],
             "o-", color="teal", label="LightGBM quantiles")
axes[0].set_xlabel("nominal interval coverage")
axes[0].set_ylabel("empirical coverage (held-out traces)")
axes[0].set_title("Quantile intervals are close to calibrated")
axes[0].legend(frameon=False)

# one held-out trace, to show what the band looks like
candidates = test.groupby("trace_id").size().sort_values()
trace_pick = candidates.index[len(candidates) // 2]
mask = (test["trace_id"] == trace_pick).to_numpy()
idx = np.flatnonzero(mask)[:600]
t = np.arange(len(idx))
axes[1].fill_between(t, q_preds[0.1][idx], q_preds[0.9][idx],
                     color="steelblue", alpha=0.25, label="80% interval")
axes[1].plot(t, q_preds[0.5][idx], color="steelblue", lw=1.2, label="median prediction")
axes[1].plot(t, y_te.to_numpy()[idx], color="black", lw=0.8, alpha=0.8, label="actual")
axes[1].set_xlabel("seconds into the trace")
axes[1].set_ylabel("DL throughput (Mbit/s)")
axes[1].set_title(f"Prediction band on a held-out trace ({trace_pick.split('/')[-1]})")
axes[1].legend(frameon=False, fontsize=8)

fig.tight_layout()
fig.savefig(FIG / "fig_quantile_intervals.png", dpi=300, bbox_inches="tight")
plt.show()

# %% [markdown]
# The intervals are reasonably calibrated but wide. That is the honest consequence of
# the weak within-condition signal: when the channel state does not pin down the rate,
# a correct model must say so. For ABR this is more useful than a confident wrong point
# estimate.

# %% [markdown]
# ## 11. Extension: car → static transfer
#
# The grouped split still shares routes between train and test. A harder test is to
# train only on **car** traces and evaluate on **static** traces from the held-out
# sessions. The drop measures how much the model relies on mobility-specific cues.

# %%
car_train = df[(df["mobility"] == "car") & (df["trace_id"].isin(split["train_traces"]))]
static_test = df[(df["mobility"] == "static") & (df["trace_id"].isin(split["test_traces"]))]

transfer_model = clone(model)
transfer_model.fit(car_train[num_cols + cat_cols], car_train[TARGET].astype(float))
pred_transfer = transfer_model.predict(static_test[num_cols + cat_cols])
in_dist = regression_metrics(
    static_test[TARGET], model.predict(static_test[num_cols + cat_cols])
)
transfer = pd.DataFrame(
    [
        {"setting": "in-distribution (all train → static test)", **in_dist},
        {"setting": "car → static transfer", **regression_metrics(static_test[TARGET], pred_transfer)},
    ]
)
transfer.to_csv(TAB / "transfer_car_static.csv", index=False)
display(transfer.round(3))

# %% [markdown]
# ## 12. Limitations
#
# * **Single operator, single country, one device class.** The model is a case study,
#   not a universal 5G throughput model.
# * **Client-side measurements only.** No cell load, scheduling, MIMO rank, bandwidth
#   part or backhaul information — the variables that explain most of the residual
#   variance are simply not observed.
# * **Application-limited streaming.** The measured rate is capped by the video
#   bitrate, so the target is not always channel capacity.
# * **No target lags.** The model predicts from current radio/context, not from the
#   previous second's throughput. A short-horizon forecasting variant would score
#   higher but answers a different question.
# * **Spatial generalisation.** Cell identity and GPS were kept out of the primary
#   model; performance on completely new routes is not measured.
# * **Correlation is not causation.** Partial dependence describes the model, not the
#   network's causal response.
#
# ## 13. Takeaways
#
# * **Methodology is the main result.** Under a random row split the same model reports
#   R² ≈ 0.68; under a trace-grouped split it reports ≈ 0.25. Any throughput model
#   validated on neighbouring seconds is measuring memorisation, not prediction.
# * **The headline is not stable at 17 traces.** Pooled RMSE/R² are dominated by one
#   held-out static-download session, and the per-trace and leave-one-trace-out views
#   move substantially. Per-trace errors are the honest unit of reporting here.
# * **Most aggregate skill is between conditions.** Knowing the application and mobility
#   explains far more than the instantaneous radio state; within a condition the R² is
#   close to zero. The residual is dominated by unobserved cell load, scheduling and
#   application pacing.
# * **The loss matters for the metric you care about.** Squared-error boosters win CV
#   RMSE by a hair, Tweedie cuts MAE and median error by 20–25 %, and a context-only
#   model is inside the same one-SE band. The parsimony rule therefore selects the
#   context-only booster, whose held-out RMSE is within a fraction of a Mbit/s of a
#   two-line application × mobility mean — no radio-based model beats that baseline.
# * **Error grows with throughput (heteroscedasticity) and in mobility/low-SNR
#   segments**, so a single pooled number hides the deployment-relevant failure modes.
# * **The learned relations describe the context, not the channel.** Application and
#   mobility set the throughput regime; speed refines it. When radio KPIs are included,
#   CQI/SNR push throughput up and saturate and speed pushes it down, but those gains
#   do not generalise to new traces.
