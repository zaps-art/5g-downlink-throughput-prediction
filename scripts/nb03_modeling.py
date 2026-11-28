# %% [markdown]
# # 03 · Baselines, models, ablations, tuning and the held-out test
#
# Protocol (fixed before looking at the test set):
#
# * **Train:** 66 traces (80 %), **test:** 17 traces (20 %), stratified by app × mobility.
# * **Model selection:** `GroupKFold(5)` inside the training traces only.
# * **Test set:** touched once, at the end of this notebook.
# * **Metrics:** RMSE (primary), MAE, R²; mean ± std across grouped folds.
#
# We start from the dumbest model that could work and only add complexity when the
# grouped CV justifies it.

# %%
import json
import os
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from lightgbm import LGBMRegressor
from scipy.stats import loguniform, randint, uniform
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    RandomizedSearchCV,
    cross_validate,
    learning_curve,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

ROOT = Path.cwd()
if not (ROOT / "src").exists():
    ROOT = ROOT.parent
os.chdir(ROOT)

FIG = ROOT / "reports" / "figures"
TAB = ROOT / "reports" / "tables"
MODELS = ROOT / "models"
INTERIM = ROOT / "data" / "interim"
for p in (FIG, TAB, MODELS):
    p.mkdir(parents=True, exist_ok=True)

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
pd.set_option("display.max_rows", 100)
pd.set_option("display.width", 160)

from src.evaluate import grouped_bootstrap_ci, regression_metrics
from src.features import (
    CATEGORICAL_FEATURES,
    CELL_FEATURES,
    CONTEXT_FEATURES,
    EXPANDING_FEATURES,
    FAMILIES,
    GPS_FEATURES,
    PRIMARY_FAMILY,
    RADIO_FEATURES,
    ROLLING_FEATURES,
    TIME_FEATURES,
    feature_columns,
)
from src.load import TARGET
from src.pipeline import build_pipeline, default_histgb, default_lightgbm, default_tweedie

print("sklearn-ready; cwd =", Path.cwd().name)

# %% [markdown]
# ## 1. Data and the frozen split
#
# The model-ready table contains active downloads only (notebook 02). The split file
# stores the exact train/test trace ids, so every experiment below uses the same
# held-out sessions.

# %%
df = pd.read_parquet(INTERIM / "model_ready.parquet")
split = json.loads((INTERIM / "split.json").read_text(encoding="utf-8"))
train_traces, test_traces = set(split["train_traces"]), set(split["test_traces"])

train = df[df["trace_id"].isin(train_traces)].reset_index(drop=True)
test = df[df["trace_id"].isin(test_traces)].reset_index(drop=True)

print(f"train: {len(train):,} rows / {train.trace_id.nunique()} traces")
print(f"test:  {len(test):,} rows / {test.trace_id.nunique()} traces")
print()
print(train.groupby(["app", "mobility"]).size().to_string())

# %% [markdown]
# ### Reference feature set
#
# The model-comparison, target-transform and leakage experiments below use the full
# `radio+context+temporal+time+exp` family, so every model sees the same 33 features. The
# ablation in §5 then measures what each family contributes. The final selection in §6
# also considers **context-only** candidates, because if a five-feature model is
# statistically tied with the 33-feature one, the five-feature model is the one worth
# deploying. Cell identity and GPS are tested in the ablation but never enter the
# deployable set: they risk memorising the route rather than the radio physics.

# %%
PRIMARY = PRIMARY_FAMILY
num_cols, cat_cols = feature_columns(PRIMARY)
X_tr, y_tr, g_tr = train[num_cols + cat_cols], train[TARGET].astype(float), train["trace_id"]
X_te, y_te = test[num_cols + cat_cols], test[TARGET].astype(float)
gkf = GroupKFold(n_splits=5)
scoring = {
    "rmse": "neg_root_mean_squared_error",
    "mae": "neg_mean_absolute_error",
    "medae": "neg_median_absolute_error",
    "r2": "r2",
}
print(f"{PRIMARY}: {len(num_cols)} numeric + {len(cat_cols)} categorical features")


def cv_row(name, model, X, y, groups, note="", numeric=None, categorical=None):
    n_cols = num_cols if numeric is None else numeric
    c_cols = cat_cols if categorical is None else categorical
    pipe = build_pipeline(model, n_cols, c_cols)
    t0 = time.time()
    cv = cross_validate(
        pipe, X, y, groups=groups, cv=gkf, scoring=scoring,
        return_train_score=True, n_jobs=1,
    )
    return {
        "model": name,
        "RMSE_mean": -cv["test_rmse"].mean(),
        "RMSE_std": cv["test_rmse"].std(),
        "MAE_mean": -cv["test_mae"].mean(),
        "MAE_std": cv["test_mae"].std(),
        "MedAE_mean": -cv["test_medae"].mean(),
        "R2_mean": cv["test_r2"].mean(),
        "R2_std": cv["test_r2"].std(),
        "RMSE_train": -cv["train_rmse"].mean(),
        "fit_s": cv["fit_time"].mean(),
        "note": note,
    }


# %% [markdown]
# ## 2. Baselines and model families
#
# The dummy mean predictor sets the floor (R² ≈ 0). Linear models capture the broad
# trend; trees can model interactions and saturation; boosting usually wins on tabular
# data. **LightGBM with a Tweedie objective** is included from the start because the
# target is a non-negative, zero-inflated, heavy-tailed rate — exactly the distribution
# Tweedie (compound Poisson–Gamma) is designed for. KNN is run on a 25 k-row subsample
# because its prediction cost is linear in the number of training points; SVR is skipped
# for the same reason (the handbook allows this if justified).

# %%
models = {
    "Dummy (mean)": DummyRegressor(strategy="mean"),
    "Linear": LinearRegression(),
    "Ridge": Ridge(alpha=1.0),
    "Lasso": Lasso(alpha=0.01, max_iter=5000),
    "Decision tree": DecisionTreeRegressor(max_depth=8, random_state=0),
    "Random forest": RandomForestRegressor(
        n_estimators=200, n_jobs=-1, random_state=0, min_samples_leaf=5
    ),
    "Extra trees": ExtraTreesRegressor(
        n_estimators=200, n_jobs=-1, random_state=0, min_samples_leaf=5
    ),
    "HistGB": default_histgb(early_stopping=False),
    "XGBoost": XGBRegressor(
        n_estimators=700, learning_rate=0.04, max_depth=8, min_child_weight=5,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
        tree_method="hist", n_jobs=-1, random_state=0,
    ),
    "LightGBM (L2)": default_lightgbm(),
    "LightGBM (Tweedie)": default_tweedie(power=1.5),
}

rows = []
for name, model in models.items():
    row = cv_row(name, model, X_tr, y_tr, g_tr)
    rows.append(row)
    print(f"{name:20s} RMSE {row['RMSE_mean']:6.2f} ± {row['RMSE_std']:.2f}  "
          f"MAE {row['MAE_mean']:6.2f}  MedAE {row['MedAE_mean']:5.2f}  "
          f"R2 {row['R2_mean']:.3f}  "
          f"(train RMSE {row['RMSE_train']:.2f}, {row['fit_s']:.1f}s/fold)")

# KNN on a subsample, for completeness
sub = train.sample(25_000, random_state=0)
row = cv_row("KNN (25k)", KNeighborsRegressor(n_neighbors=15, n_jobs=-1),
             sub[num_cols + cat_cols], sub[TARGET].astype(float), sub["trace_id"],
             note="25k-row subsample")
rows.append(row)
print(f"{'KNN (25k)':20s} RMSE {row['RMSE_mean']:6.2f} ± {row['RMSE_std']:.2f}  "
      f"MAE {row['MAE_mean']:6.2f}  R2 {row['R2_mean']:.3f}  (25k subsample)")

results = pd.DataFrame(rows).sort_values("RMSE_mean").reset_index(drop=True)
results.to_csv(TAB / "model_comparison.csv", index=False)
display(results.round(3))

# %%
fig, ax = plt.subplots(figsize=(9.2, 5.0))
plot = results.sort_values("RMSE_mean", ascending=False)
ypos = np.arange(len(plot))
colors = ["darkorange" if "Tweedie" in m else "steelblue" for m in plot["model"]]
ax.barh(ypos, plot["RMSE_mean"], xerr=plot["RMSE_std"], color=colors,
        error_kw={"ecolor": "black", "capsize": 3, "lw": 0.8})
ax.set_yticks(ypos, plot["model"])
ax.set_xlabel("Grouped-CV RMSE (Mbit/s) — lower is better")
ax.set_title("Model comparison (5 grouped folds, 66 training traces)")
for i, (rmse, r2) in enumerate(zip(plot["RMSE_mean"], plot["R2_mean"])):
    ax.text(rmse + 0.5, i, f"R²={r2:.2f}", va="center", fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "fig_model_comparison.png", dpi=300, bbox_inches="tight")
plt.show()

# %% [markdown]
# ### Reading the table
#
# * The dummy predictor is the floor: its RMSE equals the target standard deviation
#   and R² ≈ 0.
# * The gap between train and validation error is the overfitting signal: the
#   unconstrained tree/forest show it, boosting does not.
# * On RMSE the squared-error boosters are tightly bunched at the top (LightGBM L2,
#   Extra Trees, XGBoost, HistGB, Tweedie all within ~0.6 Mbit/s, i.e. well inside the
#   fold-to-fold noise of ~7 Mbit/s). **RMSE cannot separate them.**
# * The Tweedie objective is clearly best on the *typical* error: MAE and median
#   absolute error are 20–25 % lower than every squared-error model. Squared error
#   spends its capacity chasing the 300–500 Mbit/s tail; Tweedie spends it on the body
#   of the distribution, which is what a streaming controller experiences most of the
#   time. This is why the selection rule below uses MAE as the tie-break once RMSE is
#   statistically tied.

# %% [markdown]
# ## 3. Raw target vs log target vs Tweedie
#
# Throughput is heavy-tailed, so there are three ways to handle the scale: model the raw
# rate with squared error, model `log1p(rate)` with `TransformedTargetRegressor`, or
# model the raw rate with a Tweedie loss. The log model improves *relative* error
# (MAE/MedAE) but can hurt raw RMSE, because it optimises relative rather than absolute
# mistakes. Both numbers matter: RMSE for capacity planning, relative error for adaptive
# streaming.

# %%
transform_rows = []
for name, model in [
    ("Ridge", Ridge(alpha=1.0)),
    ("HistGB", default_histgb(early_stopping=False)),
]:
    for target_mode in ("raw", "log"):
        pipe = build_pipeline(model, num_cols, cat_cols, log_target=(target_mode == "log"))
        cv = cross_validate(pipe, X_tr, y_tr, groups=g_tr, cv=gkf, scoring=scoring, n_jobs=1)
        transform_rows.append(
            {
                "model": name,
                "target": target_mode,
                "RMSE": -cv["test_rmse"].mean(),
                "MAE": -cv["test_mae"].mean(),
                "R2": cv["test_r2"].mean(),
            }
        )

pipe = build_pipeline(default_tweedie(power=1.5), num_cols, cat_cols)
cv = cross_validate(pipe, X_tr, y_tr, groups=g_tr, cv=gkf, scoring=scoring, n_jobs=1)
transform_rows.append(
    {
        "model": "LightGBM (Tweedie)",
        "target": "raw (Tweedie loss)",
        "RMSE": -cv["test_rmse"].mean(),
        "MAE": -cv["test_mae"].mean(),
        "R2": cv["test_r2"].mean(),
    }
)
transform = pd.DataFrame(transform_rows)
transform.to_csv(TAB / "target_transform.csv", index=False)
display(transform.round(3))

# %% [markdown]
# ## 4. The leakage demonstration
#
# Same model, same features, same rows — only the split changes. A random `KFold`
# puts neighbouring seconds of the same drive in train and validation, so the model
# recognises the trace. `GroupKFold` holds out whole traces and reports the honest
# score. The gap is the price of the leakage.

# %%
leak_rows = []
for scheme, cv in [
    ("random KFold", KFold(n_splits=5, shuffle=True, random_state=0)),
    ("GroupKFold (by trace)", gkf),
]:
    pipe = build_pipeline(default_histgb(early_stopping=False), num_cols, cat_cols)
    cvres = cross_validate(pipe, X_tr, y_tr, groups=g_tr, cv=cv, scoring=scoring, n_jobs=1)
    leak_rows.append(
        {
            "scheme": scheme,
            "RMSE": -cvres["test_rmse"].mean(),
            "RMSE_std": cvres["test_rmse"].std(),
            "R2": cvres["test_r2"].mean(),
            "R2_std": cvres["test_r2"].std(),
        }
    )
leakage = pd.DataFrame(leak_rows)
leakage.to_csv(TAB / "leakage_cv.csv", index=False)
display(leakage.round(3))

fig, ax = plt.subplots(figsize=(5.8, 3.8))
bars = ax.bar(leakage["scheme"], leakage["R2"], color=["indianred", "seagreen"])
ax.bar_label(bars, fmt="%.3f")
ax.set_ylabel("Grouped-CV R² (higher is better)")
ax.set_title("Random split inflates the score")
ax.set_ylim(0, max(leakage["R2"]) * 1.25)
fig.tight_layout()
fig.savefig(FIG / "fig_leakage_cv.png", dpi=300, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 5. Ablation by feature family
#
# Which measurements actually carry information? Each row adds one family to the
# previous one, using the selected booster (LightGBM Tweedie) so the ablation reflects
# the deployed model. `context only` (no radio at all) shows how much of the score is
# explained by *where/how* the session was recorded rather than by the channel.

# %%
abl_families = [
    ("context only (no radio)", "context"),
    ("radio only", "radio"),
    ("radio + context", "radio+context"),
    ("+ temporal", "radio+context+temporal"),
    ("+ time of day", "radio+context+temporal+time"),
    ("+ expanding history", "radio+context+temporal+exp"),
    ("+ time + expanding", "radio+context+temporal+time+exp"),
    ("+ cell identity", "radio+context+temporal+cell"),
    ("+ GPS", "radio+context+temporal+gps"),
    ("+ cell + GPS + time + expanding", "radio+context+temporal+cell+gps+time+exp"),
]
abl_families = [
    (label + (" (primary)" if key == PRIMARY else ""), key) for label, key in abl_families
]

abl_rows = []
for label, key in abl_families:
    cols = FAMILIES[key]
    num, cat = feature_columns(key)
    pipe = build_pipeline(default_tweedie(power=1.5), num, cat)
    t0 = time.time()
    cv = cross_validate(pipe, train[num + cat], y_tr, groups=g_tr, cv=gkf,
                        scoring=scoring, n_jobs=1)
    abl_rows.append(
        {
            "family": label,
            "key": key,
            "n_features": len(cols),
            "RMSE": -cv["test_rmse"].mean(),
            "RMSE_std": cv["test_rmse"].std(),
            "MAE": -cv["test_mae"].mean(),
            "R2": cv["test_r2"].mean(),
            "fit_s": cv["fit_time"].mean(),
        }
    )
    print(f"{label:36s} RMSE {-cv['test_rmse'].mean():6.2f}  "
          f"R2 {cv['test_r2'].mean():.3f}  ({time.time()-t0:.0f}s)")

ablation = pd.DataFrame(abl_rows)
primary_rmse = float(ablation.loc[ablation["key"] == PRIMARY, "RMSE"].iloc[0])
ablation["delta_RMSE_vs_primary"] = ablation["RMSE"] - primary_rmse
ablation.to_csv(TAB / "ablation.csv", index=False)
display(ablation.drop(columns=["key"]).round(3))

fig, ax = plt.subplots(figsize=(9.4, 4.8))
bars = ax.barh(ablation["family"], ablation["RMSE"], xerr=ablation["RMSE_std"],
               color="mediumpurple", error_kw={"ecolor": "black", "capsize": 3, "lw": 0.8})
ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)
ax.set_xlabel("Grouped-CV RMSE (Mbit/s)")
ax.set_title("Feature-family ablation (LightGBM Tweedie)")
ax.invert_yaxis()
fig.tight_layout()
fig.savefig(FIG / "fig_ablation.png", dpi=300, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 6. Hyperparameter tuning
#
# Only the two strongest families are tuned, with `RandomizedSearchCV` and the same
# grouped CV. `early_stopping=False` is used deliberately for HistGB: the internal
# early-stopping split is random and would reintroduce the neighbour leakage we just
# removed; the number of iterations is tuned instead. For LightGBM the Tweedie variance
# power is tuned jointly with the tree capacity — it controls how much weight the loss
# puts on the zero mass versus the positive tail.

# %%
hgb_space = {
    "model__learning_rate": loguniform(0.01, 0.15),
    "model__max_leaf_nodes": randint(15, 96),
    "model__min_samples_leaf": randint(20, 200),
    "model__l2_regularization": loguniform(1e-3, 10.0),
    "model__max_iter": randint(200, 800),
}
hgb_base = build_pipeline(
    HistGradientBoostingRegressor(early_stopping=False, random_state=0),
    num_cols, cat_cols,
)
hgb_search = RandomizedSearchCV(
    hgb_base, hgb_space, n_iter=12, cv=gkf, scoring="neg_root_mean_squared_error",
    n_jobs=1, random_state=0, verbose=0,
)
t0 = time.time()
hgb_search.fit(X_tr, y_tr, groups=g_tr)
print(f"HistGB search: {-hgb_search.best_score_:.3f} RMSE in {time.time()-t0:.0f}s")
print(hgb_search.best_params_)

twe_space = {
    "model__tweedie_variance_power": uniform(1.1, 0.8),
    "model__learning_rate": loguniform(0.01, 0.08),
    "model__num_leaves": randint(15, 96),
    "model__min_child_samples": randint(20, 150),
    "model__subsample": uniform(0.6, 0.4),
    "model__colsample_bytree": uniform(0.6, 0.4),
    "model__reg_lambda": loguniform(1e-3, 10.0),
    "model__n_estimators": randint(400, 1000),
}
twe_base = build_pipeline(default_tweedie(power=1.5), num_cols, cat_cols)
twe_search = RandomizedSearchCV(
    twe_base, twe_space, n_iter=12, cv=gkf, scoring="neg_root_mean_squared_error",
    n_jobs=1, random_state=0, verbose=0,
)
t0 = time.time()
twe_search.fit(X_tr, y_tr, groups=g_tr)
print(f"LightGBM Tweedie search: {-twe_search.best_score_:.3f} RMSE in {time.time()-t0:.0f}s")
print(twe_search.best_params_)

# %%
def top_results(search, model_name):
    res = pd.DataFrame(search.cv_results_)
    res = res[["params", "mean_test_score", "std_test_score", "mean_fit_time"]]
    res["model"] = model_name
    res["RMSE"] = -res["mean_test_score"]
    res["RMSE_std"] = res["std_test_score"]
    return res.sort_values("RMSE").head(10)[
        ["model", "RMSE", "RMSE_std", "params", "mean_fit_time"]
    ]


tuning = pd.concat(
    [top_results(hgb_search, "HistGB"), top_results(twe_search, "LightGBM Tweedie")]
)
tuning.to_csv(TAB / "tuning_top10.csv", index=False)
display(tuning)

# %% [markdown]
# ### Selecting one model: the one-standard-error rule, with parsimony
#
# Fold-to-fold RMSE varies by ~7 Mbit/s because each fold contains different traces, so
# the one-standard-error band is wide and cannot separate the boosted models. We apply
# the rule the way it is meant to be applied:
#
# 1. **RMSE screen:** keep every candidate within one fold-standard-deviation of the
#    best CV RMSE.
# 2. **Parsimony:** among those, prefer the smallest feature set (fewest features),
#    because a model that is statistically tied on accuracy but needs 33 measurements is
#    not worth deploying over one that needs 5.
# 3. **MAE tie-break:** if two candidates use the same number of features, take the
#    lower MAE.
#
# Everything is computed on the grouped CV folds only; the test traces play no part.
# The condition-mean baseline is added to the final comparison in §7 so the reader can
# see whether the learned model beats a two-line rule.

# %%
def split_cols(cols):
    """(numeric, categorical) split for an arbitrary feature list."""
    cat = [c for c in cols if c in CATEGORICAL_FEATURES]
    num = [c for c in cols if c not in CATEGORICAL_FEATURES]
    return num, cat


FULL = FAMILIES[PRIMARY]


def candidate_specs():
    """(name, estimator factory, feature list) for every candidate."""
    hgb_tuned = {k.replace("model__", ""): v for k, v in hgb_search.best_params_.items()}
    twe_tuned = {k.replace("model__", ""): v for k, v in twe_search.best_params_.items()}
    return [
        ("HistGB (context only)", lambda: default_histgb(early_stopping=False),
         CONTEXT_FEATURES),
        ("Linear (context only)", lambda: LinearRegression(), CONTEXT_FEATURES),
        ("LightGBM (L2, default)", lambda: default_lightgbm(), FULL),
        ("HistGB (default)", lambda: default_histgb(early_stopping=False), FULL),
        ("LightGBM Tweedie (default)", lambda: default_tweedie(power=1.5), FULL),
        ("HistGB (tuned)", lambda: HistGradientBoostingRegressor(
            early_stopping=False, random_state=0, **hgb_tuned), FULL),
        ("LightGBM Tweedie (tuned)", lambda: default_tweedie(**twe_tuned), FULL),
    ]


cand_rows = []
for name, factory, cols in candidate_specs():
    n, c = split_cols(cols)
    row = cv_row(name, factory(), train[n + c], y_tr, g_tr, numeric=n, categorical=c)
    row["n_features"] = len(cols)
    row["n_tuned"] = 0 if ("default" in name or "context" in name) else 1
    cand_rows.append(row)
candidates = pd.DataFrame(cand_rows).sort_values("RMSE_mean").reset_index(drop=True)

best_rmse = candidates["RMSE_mean"].min()
best_std = float(candidates.loc[candidates["RMSE_mean"].idxmin(), "RMSE_std"])
threshold = best_rmse + best_std
candidates["within_1se"] = candidates["RMSE_mean"] <= threshold
eligible = candidates[candidates["within_1se"]]
selected_row = eligible.sort_values(["n_features", "MAE_mean"]).iloc[0]
selected_name = selected_row["model"]

candidates.to_csv(TAB / "candidate_selection.csv", index=False)
display(candidates.round(3))
print(f"best CV RMSE = {best_rmse:.2f} ({candidates.iloc[0]['model']}), "
      f"fold std = {best_std:.2f}, one-SE threshold = {threshold:.2f}")
print(f"eligible: {eligible['model'].tolist()}")
print(f"selected (fewest features within 1 SE): {selected_name} "
      f"({int(selected_row['n_features'])} features)")

SPECS = {name: (factory, cols) for name, factory, cols in candidate_specs()}
sel_factory, sel_cols = SPECS[selected_name]
sel_num, sel_cat = split_cols(sel_cols)
selected_model = selected_name
print("final pipeline:", selected_model, f"with {len(sel_cols)} features")

# %% [markdown]
# ## 7. Final evaluation on the held-out traces
#
# Refit on all 66 training traces and evaluate **once** on the 17 test traces. We include
# three reference points: the mean predictor (the floor), a two-line
# application × mobility mean (the context-only oracle), and the full-feature linear
# model. The best-CV-RMSE candidate is included so the parsimony choice can be judged on
# test. Confidence intervals resample whole traces, not rows. With only 17 traces the
# intervals are wide by construction; §7.1 reports per-trace errors.

# %%
class ConditionMeanRegressor:
    """Predict the training mean of the (app, mobility) cell. No radio features."""

    def fit(self, X, y):
        frame = pd.DataFrame(
            {
                "app": X["app"].astype(str).to_numpy(),
                "mobility": X["mobility"].astype(str).to_numpy(),
                "y": np.asarray(y, dtype=float),
            }
        )
        self.means_ = frame.groupby(["app", "mobility"])["y"].mean()
        self.global_ = float(frame["y"].mean())
        return self

    def predict(self, X):
        idx = pd.MultiIndex.from_arrays(
            [X["app"].astype(str).to_numpy(), X["mobility"].astype(str).to_numpy()]
        )
        return self.means_.reindex(idx).fillna(self.global_).to_numpy()


def fit_predict(model, cols):
    """Fit one candidate on the training traces and predict the test traces."""
    if isinstance(model, ConditionMeanRegressor):
        model.fit(train[["app", "mobility"]], y_tr)
        return model.predict(test[["app", "mobility"]]), None
    n, c = split_cols(cols)
    pipe = build_pipeline(model, n, c)
    pipe.fit(train[n + c], y_tr)
    return pipe.predict(test[n + c]), pipe


reference_name = candidates.iloc[0]["model"]
to_evaluate = [
    ("Dummy (mean)", DummyRegressor(strategy="mean"), FULL),
    ("Condition mean (app × mobility)", ConditionMeanRegressor(), ["app", "mobility"]),
    ("Linear (full features)", LinearRegression(), FULL),
    (reference_name, SPECS[reference_name][0](), SPECS[reference_name][1]),
    (selected_model, sel_factory(), sel_cols),
]

final_rows = []
seen = set()
for name, model, cols in to_evaluate:
    if name in seen:
        continue
    seen.add(name)
    pred, _ = fit_predict(model, cols)
    m = regression_metrics(y_te, pred)
    ci = grouped_bootstrap_ci(y_te, pred, test["trace_id"], n_boot=1000, random_state=42)
    final_rows.append(
        {
            "model": name,
            "RMSE": m["RMSE"],
            "RMSE_lo": ci["RMSE"][0],
            "RMSE_hi": ci["RMSE"][1],
            "MAE": m["MAE"],
            "MAE_lo": ci["MAE"][0],
            "MAE_hi": ci["MAE"][1],
            "R2": m["R2"],
            "R2_lo": ci["R2"][0],
            "R2_hi": ci["R2"][1],
        }
    )

final_metrics = pd.DataFrame(final_rows)
final_metrics.to_csv(TAB / "final_test_metrics.csv", index=False)
display(final_metrics.round(3))

# %% [markdown]
# ### Per-trace error: the test set is 17 sessions, not 27 180 independent rows
#
# Pooled RMSE over a small trace sample can be dominated by a single session. We report
# each held-out trace's own error and its share of the total squared error, so the
# headline can be read in context.

# %%
pred_values, pred_final = fit_predict(sel_factory(), sel_cols)
assert pred_final is not None, "the selected model should be a fitted pipeline"
best_pipe = pred_final  # fitted, used for the saved artefact and the learning curve

per_trace = test[["trace_id", "app", "mobility"]].copy()
per_trace["n"] = 1
per_trace["y"] = y_te.to_numpy()
per_trace["sse"] = (y_te.to_numpy() - pred_values) ** 2
per_trace["ae"] = np.abs(y_te.to_numpy() - pred_values)
per_trace = (
    per_trace.groupby(["trace_id", "app", "mobility"], observed=True)
    .agg(n=("n", "sum"), mean_actual=("y", "mean"), sse=("sse", "sum"), mae=("ae", "mean"))
    .reset_index()
)
per_trace["rmse"] = np.sqrt(per_trace["sse"] / per_trace["n"])
per_trace["sse_share"] = per_trace["sse"] / per_trace["sse"].sum()
per_trace = per_trace.sort_values("sse", ascending=False).reset_index(drop=True)
per_trace.to_csv(TAB / "per_trace_test.csv", index=False)
display(per_trace.round(2))

print(f"top trace share of total SSE: {per_trace['sse_share'].iloc[0]:.1%}")
print(f"top 3 traces share of total SSE: {per_trace['sse_share'].head(3).sum():.1%}")

# predictions for the evaluation notebook
test_out = test[
    ["trace_id", "app", "mobility", "network_gen", "SNR", "RSRP", "CQI", "RSSI",
     "Speed", "sec_since_ho", "handover", TARGET]
].copy()
test_out["y_pred"] = pred_values
test_out["residual"] = test_out[TARGET] - test_out["y_pred"]
test_out.to_parquet(INTERIM / "test_predictions.parquet", index=False)

joblib.dump(
    {
        "model": best_pipe,
        "features": sel_cols,
        "num_features": sel_num,
        "cat_features": sel_cat,
        "family": "context" if sel_cols is CONTEXT_FEATURES else PRIMARY,
        "selected_model": selected_model,
        "train_traces": sorted(train_traces),
        "test_traces": sorted(test_traces),
    },
    MODELS / "final_model.joblib",
)
print("saved", MODELS / "final_model.joblib")

run_info = {
    "selected_model": selected_model,
    "family": "context" if sel_cols is CONTEXT_FEATURES else PRIMARY,
    "n_train_traces": len(train_traces),
    "n_test_traces": len(test_traces),
    "n_train_rows": int(len(train)),
    "n_test_rows": int(len(test)),
    "n_features": len(sel_cols),
    "selection_rule": "RMSE within 1 fold-SD, then fewest features, then lowest MAE",
    "selection_threshold": float(threshold),
    "best_cv_rmse_model": reference_name,
    "eligible_models": eligible["model"].tolist(),
    "top_trace_sse_share": float(per_trace["sse_share"].iloc[0]),
    "top3_trace_sse_share": float(per_trace["sse_share"].head(3).sum()),
    "histgb_best_params": {k: str(v) for k, v in hgb_search.best_params_.items()},
    "tweedie_best_params": {k: str(v) for k, v in twe_search.best_params_.items()},
}
(TAB / "run_info.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")
print("saved", TAB / "run_info.json")

# %% [markdown]
# ## 8. Learning curve
#
# Do we need more data or a better model? If the validation curve has flattened, more
# samples of the same kind will not help; the limit is the information in the features.

# %%
sizes, train_scores, val_scores = learning_curve(
    best_pipe, train[sel_num + sel_cat], y_tr, groups=g_tr, cv=gkf,
    train_sizes=np.linspace(0.2, 1.0, 5),
    scoring="neg_root_mean_squared_error", n_jobs=1,
)
train_rmse = -train_scores.mean(axis=1)
val_rmse = -val_scores.mean(axis=1)
val_std = val_scores.std(axis=1)

lc = pd.DataFrame({"train_rows": sizes, "train_RMSE": train_rmse, "val_RMSE": val_rmse,
                   "val_RMSE_std": val_std})
lc.to_csv(TAB / "learning_curve.csv", index=False)
display(lc.round(2))

fig, ax = plt.subplots(figsize=(6.4, 4.0))
ax.plot(sizes, train_rmse, "o-", label="training error")
ax.plot(sizes, val_rmse, "o-", label="grouped-CV validation error")
ax.fill_between(sizes, val_rmse - val_std, val_rmse + val_std, alpha=0.2)
ax.set_xlabel("training samples")
ax.set_ylabel("RMSE (Mbit/s)")
ax.set_title("Learning curve (selected model)")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(FIG / "fig_learning_curve.png", dpi=300, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 9. Summary
#
# * Grouped CV cannot separate the boosted models on RMSE — the fold-to-fold spread is
#   larger than the differences between them. Tweedie is best on the typical error
#   (MAE/median), squared error is marginally best on RMSE, and **context-only models are
#   within the same one-standard-error band**.
# * The one-standard-error rule therefore selects the **simplest** candidate: the
#   context-only HistGB. That is the honest deployment choice, not a compromise.
# * The random-vs-grouped gap quantifies the leakage: random CV is optimistically
#   biased, grouped CV is the honest number.
# * The ablation shows where the signal is: context alone matches the boosted models,
#   radio alone is *worse* than context alone, and the two together buy only a little.
#   Cell identity and GPS buy a few tenths but risk memorising the route.
# * The selected model is refit on all training traces and evaluated once on the
#   held-out traces, next to a two-line condition-mean baseline. Because the test set is
#   only 17 sessions, notebook 04 reports per-trace errors and a variance decomposition
#   before drawing conclusions.
