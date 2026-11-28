# %% [markdown]
# # 02 · Cleaning, feature engineering, pipeline and the grouped split
#
# This notebook turns the raw traces into a model-ready table and fixes the validation
# protocol. The three rules that matter:
#
# 1. **Clean visibly** — every rule is counted, nothing is silently dropped.
# 2. **No leakage** — no feature may be measured after the target, and no statistic
#    may be fitted on the full dataset.
# 3. **Split by trace** — consecutive seconds are near-duplicates; a random split
#    would put the neighbours of a test second into training.

# %%
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

ROOT = Path.cwd()
if not (ROOT / "src").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

FIG = ROOT / "reports" / "figures"
INTERIM = ROOT / "data" / "interim"
FIG.mkdir(parents=True, exist_ok=True)
INTERIM.mkdir(parents=True, exist_ok=True)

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

from src.load import TARGET, clean, load_raw, select_active
from src.features import (
    PRIMARY_FAMILY,
    build_features,
    feature_columns,
    FAMILIES,
)
from src.pipeline import build_preprocessor
from src.evaluate import stratified_group_split

# %% [markdown]
# ## 1. Cleaning, with a log
#
# `clean()` implements the rules justified in notebook 01: numeric casting, timestamp
# parsing, target conversion to Mbit/s, impossible KPI values → `NaN`, dropping
# >60 %-missing columns (the PING family), exact-duplicate removal and sorting.

# %%
raw = load_raw()
df, log = clean(raw)

log_df = pd.DataFrame(
    {"value": [str(v) for v in log.values()]}, index=list(log.keys())
)
display(log_df)

print(f"raw:    {len(raw):,} rows / {raw.trace_id.nunique()} traces")
print(f"clean:  {len(df):,} rows / {df.trace_id.nunique()} traces")

# save the cleaned table (read-only raw, all transformations in code)
df.to_parquet(INTERIM / "all_traces.parquet", index=False)

# %% [markdown]
# ### Missing-value strategy, column by column
#
# | Column group | Share missing | Strategy | Why |
# |---|---|---|---|
# | `PING*` | 98.3 % | drop column | not measured in most sessions |
# | `RSSI` | 28.4 % → 29 % after range filter | median + missing indicator | random-ish, keeps information |
# | `NRxRSRQ`, `NRxRSRP` | 19.7 %, 18.3 % | median + indicator + `nr_measured` | structural: no NR leg |
# | `CQI`, `SNR` | 9.1 % | median + indicator | not reported in older modes |
# | `RSRQ` | 1.9 % + impossible values | median + indicator | small share |
# | `RSRP` | 0 % (+73 sentinels) | median + indicator | 73 impossible values |
# | target | 0 % | drop row | cannot learn without it |
#
# Imputation lives **inside** the scikit-learn pipeline, so the median is learned on
# each training fold only. `add_indicator=True` preserves "was missing" as a feature.

# %%
strategy = pd.DataFrame(
    {
        "missing_share": df.isna().mean(),
        "dtype": df.dtypes.astype(str),
    }
).sort_values("missing_share", ascending=False)
strategy["decision"] = np.where(
    strategy["missing_share"] == 0,
    "complete",
    np.where(
        strategy["missing_share"] > 0.60,
        "drop column",
        "impute in pipeline (+ indicator for numeric)",
    ),
)
display(strategy.head(16))

# %% [markdown]
# ## 2. The zero-throughput / idle decision
#
# 44 % of the raw rows have `DL_bitrate == 0`, and the audit showed they are almost
# entirely `State == I` (idle) or `V` — the application was not requesting data.
# Predicting those zeros is a classification of app behaviour, not a radio problem.
#
# We therefore model **active downloads** (`State ∈ {D, VD}`). We keep the 17.6 %
# zeros that remain: those are real stalls during an active transfer.

# %%
state_zero = (
    df.assign(zero=df[TARGET] == 0)
    .groupby("State")
    .agg(samples=(TARGET, "size"), zero_share=("zero", "mean"))
)
display(state_zero.round(3))

active = select_active(df)
print(f"active rows: {len(active):,} / {len(df):,} ({len(active)/len(df):.1%})")
print(f"zero share inside active rows: {(active[TARGET] == 0).mean():.1%}")
print(f"traces with active samples: {active.trace_id.nunique()} / {df.trace_id.nunique()}")

# %% [markdown]
# ## 3. Leakage screening
#
# Only quantities known **at prediction time** are legal. In particular the uplink
# throughput of the same second is a function of the link state and is measured
# alongside the target; it is excluded. `State` is used only to *select* the modelling
# rows, never as a feature (it would be constant after filtering).
#
# | Candidate | Keep? | Reason |
# |---|---|---|
# | `UL_bitrate` | **drop** | same-second uplink throughput; measured after/with the target |
# | `State` | **drop** (used as filter) | application state, constant after active filtering |
# | `PING*` | **drop** | 98 % missing; concurrent latency |
# | `DL_bitrate`, `DL_bitrate_mbps` | **drop** | the target |
# | `RSRP`, `RSRQ`, `SNR`, `CQI`, `RSSI` | keep | current radio KPIs, known at prediction time |
# | `NRxRSRP`, `NRxRSRQ`, `nr_measured` | keep | NR measurements when available |
# | `Speed`, `app`, `mobility`, `network_gen` | keep | session context, known |
# | rolling means/stds (shifted 1) | keep | only past samples |
# | `handover`, `sec_since_ho` | keep | derived from past/current serving cell |
# | `CellID` | ablation only | cell identity can memorise a route |
# | `Latitude`, `Longitude` | ablation only | spatial memorisation risk |
# | `Timestamp` | not a feature | used only to order rolling windows |

# %%
leakage = pd.DataFrame(
    [
        ("UL_bitrate", "drop", "same-second uplink throughput; measured with the target"),
        ("State", "drop", "app state; used to filter rows, constant afterwards"),
        ("PING*", "drop", "98% missing and concurrent with the measurement"),
        ("DL_bitrate / DL_bitrate_mbps", "drop", "the target itself"),
        ("RSRP / RSRQ / SNR / CQI / RSSI", "keep", "current radio KPIs"),
        ("NRxRSRP / NRxRSRQ / nr_measured", "keep", "NR measurements, when present"),
        ("Speed / app / mobility / network_gen", "keep", "session context"),
        ("rolling mean/std (shifted 1)", "keep", "only past samples"),
        ("CellID", "ablation", "identity may memorise the route"),
        ("Latitude / Longitude", "ablation", "spatial memorisation risk"),
        ("Timestamp", "not a feature", "ordering only"),
    ],
    columns=["candidate", "keep_drop", "reason"],
)
display(leakage)

# %% [markdown]
# ## 4. Feature engineering
#
# * **Context:** `network_gen` (2G/3G/4G/5G) and `speed_bucket` (static / walking /
#   driving).
# * **Temporal, per trace:** rolling mean/std of RSRP, SNR and CQI over the previous
#   3/5/10 s, always computed on `shift(1)` so the current second never describes
#   itself. A causal expanding mean over the session so far summarises the average
#   channel regime seen up to now.
# * **Mobility:** handover indicator (`CellID` changed vs previous sample) and
#   seconds since the last handover.
# * **Time:** cyclical hour-of-day (`hour_sin`, `hour_cos`) and `is_weekend`. These are
#   known at prediction time and proxy the diurnal network-load pattern.
#
# All functions operate per `trace_id`, so no statistic crosses a session boundary.

# %%
feat = build_features(df)
feat.to_parquet(INTERIM / "features.parquet", index=False)

engineered = [
    "network_gen", "speed_bucket", "cell_id",
    "rsrp_mean_3s", "rsrp_mean_5s", "rsrp_std_5s", "rsrp_mean_10s",
    "snr_mean_5s", "snr_std_5s", "cqi_mean_5s", "cqi_std_5s",
    "handover", "sec_since_ho", "hour_sin", "hour_cos", "is_weekend",
    "rsrp_exp_mean", "snr_exp_mean", "cqi_exp_mean",
]
display(feat[["trace_id", "Timestamp", "RSRP", "SNR", "CQI"] + engineered[3:]].head(8))
print("engineered missing share (first rows are NaN by construction):")
print(feat[engineered].isna().mean().round(4).to_string())

# %% [markdown]
# **Sanity check that the rolling window is causal.** In the first ten samples of one
# trace, `rsrp_mean_3s` on row *t* must be computed from rows *t−3 … t−1*: the first
# value is `NaN`, and the value at row 2 is the mean of row 0 only.

# %%
one = feat[feat.trace_id == feat.trace_id.iloc[0]].head(8)
display(one[["Timestamp", "RSRP", "rsrp_mean_3s", "rsrp_mean_5s", "SNR", "snr_mean_5s"]])

manual = one["RSRP"].shift(1).rolling(3, min_periods=2).mean()
assert np.allclose(manual.dropna(), one["rsrp_mean_3s"].dropna()), "rolling window is not causal"
print("OK: rsrp_mean_3s uses only previous samples")

# %%
print("handover statistics (active samples):")
act_feat = feat[feat["State"].isin(["D", "VD"])].copy()
print(f"  samples after a cell change: {act_feat['handover'].mean():.2%}")
print(f"  median seconds since handover: {act_feat['sec_since_ho'].median():.0f}")
print(f"  traces with at least one handover: "
      f"{act_feat.groupby('trace_id')['handover'].max().sum()} / {act_feat.trace_id.nunique()}")

# %% [markdown]
# ## 5. The preprocessing pipeline
#
# One `ColumnTransformer` shared by every model: median imputation + missing
# indicators + standardisation for numeric columns; mode imputation + one-hot for
# categoricals. Because it is a scikit-learn `Pipeline`, it is refitted on every
# training fold — the scaler never sees validation data.

# %%
num_cols, cat_cols = feature_columns(PRIMARY_FAMILY)
print(f"primary family: {PRIMARY_FAMILY}")
print(f"{len(num_cols)} numeric features, {len(cat_cols)} categorical features")
print("numeric:    ", num_cols)
print("categorical:", cat_cols)

# fit on a small slice just to show the output space
demo = act_feat.head(2000)
pre = build_preprocessor(num_cols, cat_cols)
Xt = pre.fit_transform(demo[num_cols + cat_cols])
names = pre.get_feature_names_out()
print(f"\ntransformed matrix: {Xt.shape[0]:,} rows x {Xt.shape[1]} columns")
print("first columns:", list(names[:8]))

# %% [markdown]
# ## 6. Splitting by trace — the most important step
#
# ### The trap
#
# G-NetTrack logs once per second. RSRP, SNR and throughput change slowly, so the
# sample at *t* and *t+1* are almost the same point. A random `train_test_split`
# places most test samples next to a training sample from the **same drive**, and the
# model can recognise the trace instead of generalising. The score is then inflated
# and does not reflect deployment on a new session.
#
# ### The fix
#
# Split **whole traces**: 80 % of traces for training, 20 % held out, stratified by
# application × mobility so every condition appears on both sides. Model selection
# uses `GroupKFold(5)` inside the training traces; the test traces are touched once,
# at the end.

# %%
meta = (
    act_feat.groupby("trace_id")
    .agg(
        app=("app", "first"),
        mobility=("mobility", "first"),
        rows=(TARGET, "size"),
    )
    .reset_index()
)
meta["stratum"] = meta["app"] + " / " + meta["mobility"]

train_traces, test_traces = stratified_group_split(meta, test_size=0.2, seed=42)

split_table = (
    meta.assign(split=np.where(meta.trace_id.isin(test_traces), "test", "train"))
    .groupby(["stratum", "split"])
    .agg(traces=("trace_id", "size"), rows=("rows", "sum"))
    .unstack(fill_value=0)
)
display(split_table)

print(f"train: {len(train_traces)} traces, {meta[meta.trace_id.isin(train_traces)].rows.sum():,} rows")
print(f"test:  {len(test_traces)} traces, {meta[meta.trace_id.isin(test_traces)].rows.sum():,} rows")

# %% [markdown]
# ### Quantifying the leakage
#
# For each test sample, find the nearest training sample **in the same trace**. Under a
# random row split almost every test sample has a training neighbour within 1.5 s;
# under the grouped split the answer is exactly zero, because entire traces are held
# out. This is the number that makes the methodological point in the report.

# %%
def neighbour_leak_share(frame: pd.DataFrame, test_mask: np.ndarray, tol_s: float = 1.5) -> float:
    d = frame[["trace_id", "Timestamp"]].copy()
    d["is_test"] = test_mask
    hits = []
    for _, g in d.groupby("trace_id"):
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
    if not hits:
        return 0.0
    return float(np.concatenate(hits).mean())


rng = np.random.default_rng(0)
random_mask = np.zeros(len(act_feat), dtype=bool)
random_mask[rng.permutation(len(act_feat))[: int(0.2 * len(act_feat))]] = True
group_mask = act_feat["trace_id"].isin(test_traces).to_numpy()

random_leak = neighbour_leak_share(act_feat, random_mask)
group_leak = neighbour_leak_share(act_feat, group_mask)
print(f"test samples with a training neighbour within 1.5 s, random split : {random_leak:.1%}")
print(f"test samples with a training neighbour within 1.5 s, grouped split: {group_leak:.1%}")

# %%
fig, ax = plt.subplots(figsize=(5.6, 3.6))
bars = ax.bar(["random\nrow split", "grouped\nsplit by trace"], [random_leak * 100, group_leak * 100],
              color=["indianred", "seagreen"])
ax.bar_label(bars, fmt="%.1f %%")
ax.set_ylabel("test samples with a training\nneighbour within 1.5 s (%)")
ax.set_ylim(0, 105)
ax.set_title("Why a random split leaks")
fig.tight_layout()
fig.savefig(FIG / "fig_leakage_neighbours.png", dpi=300, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 7. Persist the split and the model-ready table
#
# Notebooks 03 and 04 load these artefacts, so the test traces are fixed **once** and
# cannot drift between experiments.

# %%
act_feat.to_parquet(INTERIM / "model_ready.parquet", index=False)

split = {
    "seed": 42,
    "test_size": 0.2,
    "stratified_by": "app x mobility",
    "train_traces": sorted(train_traces),
    "test_traces": sorted(test_traces),
}
(INTERIM / "split.json").write_text(json.dumps(split, indent=2), encoding="utf-8")

(INTERIM / "cleaning_log.json").write_text(
    json.dumps({k: str(v) for k, v in log.items()}, indent=2), encoding="utf-8"
)

print("wrote", INTERIM / "model_ready.parquet")
print("wrote", INTERIM / "split.json")
print("wrote", INTERIM / "cleaning_log.json")

# %% [markdown]
# ## Summary
#
# * 127 177 active download samples from all 83 traces, 17.6 % real stalls.
# * 29 numeric + 4 categorical features in the primary family (rolling, expanding and
#   time features are causal by construction).
# * The split is by trace and stratified by app × mobility: 66 train traces,
#   17 test traces.
# * The leakage metric is stark: **~100 % of test rows have a same-trace training
#   neighbour within 1.5 s under a random split, 0 % under the grouped split.**
