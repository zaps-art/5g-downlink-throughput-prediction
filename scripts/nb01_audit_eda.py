# %% [markdown]
# # 01 · Audit and exploratory data analysis
#
# **Project:** predicting 5G downlink throughput from radio and context measurements.
#
# **Dataset:** Irish 5G production-network dataset (Raca, Leahy, Sreenan & Quinlan,
# ACM MMSys 2020) — 83 G-NetTrack Pro traces from one Irish operator, covering
# static/car mobility × video-streaming/file-download applications.
#
# This notebook answers the audit questions of the handbook **before** any modelling:
# size, types, missingness, units/ranges, duplicates/gaps and the target distribution.
# Every plot is tied to a decision.

# %%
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
FIG.mkdir(parents=True, exist_ok=True)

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
pd.set_option("display.max_rows", 80)

from src.load import TARGET, clean, load_raw

print("pandas", pd.__version__, "| numpy", np.__version__)

# %% [markdown]
# ## 1. Load the raw traces
#
# Raw files are read-only. `load_raw()` tags every CSV with its `trace_id`
# (the relative path, which is unique), its application (`streaming` for
# Amazon Prime / Netflix, `download` for the bulk-transfer traces) and its mobility
# (`car` for the `Driving` folders, `static` otherwise).

# %%
raw = load_raw()
print(f"raw rows: {len(raw):,}")
print(f"traces:   {raw['trace_id'].nunique()}")
print(f"columns:  {raw.shape[1]}")
print()
print(raw.groupby(["app", "mobility"]).agg(traces=("trace_id", "nunique"), rows=("trace_id", "size")).to_string())

# %% [markdown]
# **Audit Q1 — rows, traces, columns and rows per trace.**

# %%
rows_per_trace = raw.groupby("trace_id").size()
audit = pd.DataFrame(
    {
        "rows": [len(raw), raw["trace_id"].nunique(), raw.shape[1]],
    },
    index=["samples", "traces", "raw columns"],
)
display(audit)
display(rows_per_trace.describe().to_frame("rows per trace").round(1))
print("shortest trace:", rows_per_trace.idxmin(), rows_per_trace.min(), "samples")
print("longest trace: ", rows_per_trace.idxmax(), rows_per_trace.max(), "samples")

# %% [markdown]
# **Audit Q2 — data types.** All KPI columns are numeric; the only strings are the
# timestamp, operator/cell identifiers and the categorical state/mode fields. Missing
# values arrive as `-`, which is why the loader passes `na_values=["-", "", "NaN"]`.

# %%
dtypes = raw.dtypes.astype(str).to_frame("dtype")
dtypes["non_null"] = raw.notna().sum().values
dtypes["n_unique"] = raw.nunique().values
display(dtypes)

# %% [markdown]
# **Audit Q3 — missing values and why they are missing.**
#
# The pattern is *structural*, not random:
# * `PING*` are logged only in a handful of sessions (>98 % missing) → drop.
# * `NRxRSRP`/`NRxRSRQ` are 5G/NR measurements: when the phone has no NR leg they
#   are empty. That absence is information, so we keep an explicit `nr_measured`
#   indicator rather than deleting rows.
# * `RSSI` (~28 %) and `CQI`/`SNR` (~9 %) are missing in weaker/older modes.

# %%
missing = pd.DataFrame(
    {
        "missing_share": raw.isna().mean(),
        "n_missing": raw.isna().sum(),
    }
).sort_values("missing_share", ascending=False)

why = {
    "PINGMIN": "ping logged in a few sessions only → drop column",
    "PINGMAX": "ping logged in a few sessions only → drop column",
    "PINGSTDEV": "ping logged in a few sessions only → drop column",
    "PINGAVG": "ping logged in a few sessions only → drop column",
    "PINGLOSS": "ping logged in a few sessions only → drop column",
    "RSSI": "not reported in some modes → median-impute + indicator",
    "NRxRSRQ": "no NR leg (LTE/3G) → structural; keep + nr_measured",
    "NRxRSRP": "no NR leg (LTE/3G) → structural; keep + nr_measured",
    "CQI": "not reported in some modes → median-impute + indicator",
    "SNR": "not reported in some modes → median-impute + indicator",
    "RSRQ": "occasionally absent → median-impute + indicator",
    "NODEHEX": "cell identifier rarely absent → not used as a feature",
}
missing["why"] = [why.get(c, "") for c in missing.index]
display(missing.head(14))

# %% [markdown]
# **Audit Q4 — units and ranges.** The raw target `DL_bitrate` is in **kbit/s**
# (max ≈ 533 000 kbit/s = 533 Mbit/s, a plausible 5G peak). We convert it to Mbit/s.
# Physically impossible KPI values are set to `NaN` (never deleted):
# * `RSRP` = −200 dBm is a logging sentinel (73 rows; valid range −140…−44).
# * `RSRQ` outside −20…−3 dB (996 below, 13 236 above — the above-range values are
#   a known G-NetTrack artefact).
# * `SNR` outside −20…+40 dB (3 rows), `CQI` outside 0…15 (none).

# %%
def range_table(frame: pd.DataFrame) -> pd.DataFrame:
    cols = ["RSRP", "RSRQ", "SNR", "CQI", "RSSI", "Speed", "DL_bitrate"]
    out = frame[cols].describe(percentiles=[0.01, 0.5, 0.99]).T
    out["expected"] = [
        "−140…−44 dBm",
        "−20…−3 dB",
        "−20…+40 dB",
        "0…15",
        "−120…−20 dBm",
        "0…~130 km/h",
        "kbit/s",
    ]
    return out.round(2)


display(range_table(raw))

# %% [markdown]
# **Audit Q5 — duplicates and time gaps.** There are no exact duplicate rows in the
# raw export, but ~8 k samples share a timestamp with another sample inside the same
# trace (G-NetTrack occasionally logs twice per second). They are distinct
# measurements, so we keep them and flag them. After sorting, the largest gap inside
# any trace is 5 s, so rolling features never bridge a long outage.

# %%
ts = pd.to_datetime(raw["Timestamp"], format="%Y.%m.%d_%H.%M.%S", errors="coerce")
gaps = ts.groupby(raw["trace_id"]).diff().dt.total_seconds()

print("exact duplicate rows:", raw.duplicated().sum())
print("same trace+timestamp:", raw.duplicated(["trace_id", "Timestamp"]).sum())
print()
display(gaps.describe(percentiles=[0.5, 0.9, 0.99, 0.999]).to_frame("gap between samples (s)").round(3))

# %% [markdown]
# **Audit Q6 — the target distribution.** `DL_bitrate` is extremely right-skewed:
# median ≈ 2 kbit/s over all samples, mean ≈ 10.8 Mbit/s, max 533 Mbit/s.
#
# Crucially, **44 % of all samples are exactly zero** — and they are not random:
# every `State == I` (idle) and `State == V` sample has zero throughput by
# construction. Those seconds are periods when the application was *not downloading*;
# they are not measurements of achievable throughput.

# %%
state_table = (
    raw.assign(zero=raw["DL_bitrate"] == 0)
    .groupby("State")
    .agg(
        samples=("DL_bitrate", "size"),
        zero_share=("zero", "mean"),
        mean_kbps=("DL_bitrate", "mean"),
        median_kbps=("DL_bitrate", "median"),
        p90_kbps=("DL_bitrate", lambda s: s.quantile(0.9)),
        max_kbps=("DL_bitrate", "max"),
    )
    .round(1)
)
display(state_table)

print("share of zero target, all samples: ", round((raw["DL_bitrate"] == 0).mean(), 4))
print("share of zero target, active (D/VD):", round((raw.loc[raw.State.isin(["D", "VD"]), "DL_bitrate"] == 0).mean(), 4))

# %% [markdown]
# ### Decision from the target audit
#
# We will **model active downloads only** (`State ∈ {D, VD}`). Predicting zero during
# idle periods is not a radio problem, and keeping those rows would let the model
# score well by recognising "the app was idle" rather than by learning the channel.
# The 17.6 % zero samples that remain *inside* active downloads are real stalls and
# are kept. A two-stage zero/positive model is noted as an extension.

# %%
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
axes[0].hist(raw["DL_bitrate"] / 1000.0, bins=100, color="steelblue")
axes[0].set_yscale("log")
axes[0].set_xlabel("DL throughput (Mbit/s)")
axes[0].set_ylabel("samples (log scale)")
axes[0].set_title("All samples: 44 % are exactly zero")

active_raw = raw[raw["State"].isin(["D", "VD"])]
positive = active_raw.loc[active_raw["DL_bitrate"] > 0, "DL_bitrate"] / 1000.0
bins = np.logspace(np.log10(positive.min()), np.log10(positive.max()), 80)
axes[1].hist(positive, bins=bins, color="darkorange")
axes[1].set_xscale("log")
axes[1].set_xlabel("DL throughput (Mbit/s, log scale)")
axes[1].set_ylabel("samples")
axes[1].set_title("Active downloads, positive values only")

fig.suptitle("Target distribution: heavy tail + a separate idle mass at zero", y=1.02)
fig.tight_layout()
fig.savefig(FIG / "fig_target_distribution.png", dpi=300, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 2. Exploratory analysis that drives modelling decisions
#
# ### 2.1 Throughput by application × mobility
#
# The distributions differ by more than an order of magnitude. Bulk **download**
# sessions reach tens of Mbit/s (median 8.6 Mbit/s in the car, 32.8 Mbit/s static),
# while **streaming** sessions sit near the video encoding bitrate (median 0.27
# Mbit/s). Streaming throughput is therefore *application-limited*: the player stops
# pulling once its buffer is full, so the measured rate is not the channel capacity.
#
# **Decision:** keep `app` and `mobility` as features, model both conditions jointly
# (the model can learn the app-level offset), and report error separately per app.
# A download-only robustness check is added in the evaluation notebook.

# %%
clean_df, cleaning_log = clean(raw)
active = clean_df[clean_df["State"].isin(["D", "VD"])].copy()
active["condition"] = active["app"] + " / " + active["mobility"]

cond = (
    active.groupby(["app", "mobility"])
    .agg(
        samples=(TARGET, "size"),
        traces=("trace_id", "nunique"),
        mean_mbps=(TARGET, "mean"),
        median_mbps=(TARGET, "median"),
        p90_mbps=(TARGET, lambda s: s.quantile(0.9)),
        zero_share=(TARGET, lambda s: (s == 0).mean()),
    )
    .round(2)
)
display(cond)

fig, ax = plt.subplots(figsize=(8.5, 4.2))
order = ["download / car", "download / static", "streaming / car", "streaming / static"]
sns.boxplot(
    data=active.assign(log_dl=np.log1p(active[TARGET])),
    x="condition",
    y="log_dl",
    order=order,
    showfliers=False,
    ax=ax,
)
ax.set_xlabel("")
ax.set_ylabel("log1p(DL throughput, Mbit/s)")
ax.set_title("Throughput by application and mobility (active downloads)")
fig.tight_layout()
fig.savefig(FIG / "fig_target_by_condition.png", dpi=300, bbox_inches="tight")
plt.show()

# %% [markdown]
# ### 2.2 Throughput vs radio measurements
#
# Throughput rises with SNR and CQI and then **saturates** at high SNR, exactly as
# Shannon capacity and the CQI→MCS mapping predict. The relationship is clearly
# non-linear, so linear models will underfit while trees/boosting should capture it.
# RSRP alone is a weak predictor: it says whether coverage exists, not how much
# bandwidth is available.

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
for ax, col in zip(axes, ["SNR", "RSRP", "CQI"]):
    hb = ax.hexbin(
        active[col],
        np.log1p(active[TARGET]),
        gridsize=45,
        bins="log",
        cmap="viridis",
        mincnt=1,
    )
    ax.set_xlabel(col + (" (dB)" if col in ("SNR", "RSRP") else ""))
    ax.set_ylabel("log1p(DL Mbit/s)")
    ax.set_title(f"Throughput vs {col}")
    fig.colorbar(hb, ax=ax, label="log10(count)")
fig.suptitle("Radio KPIs vs throughput (active downloads, 127 k samples)", y=1.02)
fig.tight_layout()
fig.savefig(FIG / "fig_target_vs_radio.png", dpi=300, bbox_inches="tight")
plt.show()

# %% [markdown]
# ### 2.3 Correlation structure (Spearman)
#
# SNR, CQI, RSRQ and NRxRSRP are correlated with each other (they describe the same
# channel from different angles). That redundancy argues for regularisation in linear
# models; tree ensembles tolerate it. `UL_bitrate` is deliberately excluded from the
# correlation view of candidate features: it is measured in the same second as the
# target and would be leakage.

# %%
corr_cols = [
    TARGET, "RSRP", "RSRQ", "SNR", "CQI", "RSSI", "NRxRSRP", "NRxRSRQ",
    "Speed", "nr_measured",
]
corr = active[corr_cols].corr(method="spearman")

fig, ax = plt.subplots(figsize=(8.6, 7.2))
sns.heatmap(
    corr, annot=True, fmt=".2f", cmap="vlag", center=0, square=True,
    cbar_kws={"shrink": 0.75}, ax=ax,
)
ax.set_title("Spearman correlation, active downloads")
fig.tight_layout()
fig.savefig(FIG / "fig_correlation_heatmap.png", dpi=300, bbox_inches="tight")
plt.show()

# %% [markdown]
# ### 2.4 Throughput over time inside a trace
#
# Throughput is bursty and drops after handovers; consecutive seconds are highly
# correlated. This is the visual argument for **grouping by trace** in validation:
# neighbouring samples are near-duplicates, so a random split would leak.

# %%
meta = (
    clean_df.groupby("trace_id")
    .agg(app=("app", "first"), mobility=("mobility", "first"), n=("Timestamp", "size"))
    .reset_index()
)
picks = (
    meta.sort_values("n", ascending=False)
    .groupby(["app", "mobility"], as_index=False)
    .head(1)
    .sort_values(["app", "mobility"])
)

fig, axes = plt.subplots(2, 2, figsize=(13, 6.4), sharey=True)
for ax, (_, row) in zip(axes.ravel(), picks.iterrows()):
    part = clean_df[clean_df.trace_id == row.trace_id].head(1800)
    elapsed = (part["Timestamp"] - part["Timestamp"].iloc[0]).dt.total_seconds()
    ax.plot(elapsed, part[TARGET].clip(lower=1e-3), lw=0.8, color="steelblue")
    ax.set_yscale("log")
    ax.set_title(f"{row.app} / {row.mobility}  ({row.trace_id.split('/')[-1]})", fontsize=9)
    ax.set_xlabel("seconds since trace start")
    ax.set_ylabel("DL Mbit/s (log)")
fig.suptitle("Throughput over time: bursty, autocorrelated, zero during idle", y=1.0)
fig.tight_layout()
fig.savefig(FIG / "fig_trace_timeseries.png", dpi=300, bbox_inches="tight")
plt.show()

# %% [markdown]
# ### 2.5 Spatial view
#
# GPS shows strong spatial structure (coverage holes, high-capacity cells). That can
# help on routes already seen, but it can also memorise the route instead of learning
# radio physics. **Decision:** keep latitude/longitude out of the primary model and
# measure their effect in the ablation study.

# %%
samp = active.sample(min(25000, len(active)), random_state=0)
fig, ax = plt.subplots(figsize=(7.2, 6.2))
sc = ax.scatter(
    samp["Longitude"], samp["Latitude"],
    c=np.log1p(samp[TARGET]), s=4, cmap="plasma", alpha=0.55, edgecolors="none",
)
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
ax.set_title("GPS samples coloured by log1p throughput (active downloads)")
cb = fig.colorbar(sc, ax=ax, shrink=0.8)
cb.set_label("log1p(DL Mbit/s)")
fig.tight_layout()
fig.savefig(FIG / "fig_gps_map.png", dpi=300, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 3. Cleaning log
#
# Every rule is applied in code and counted. Nothing is deleted silently.

# %%
log_df = pd.DataFrame(
    {"value": [str(v) for v in cleaning_log.values()]}, index=cleaning_log.keys()
)
display(log_df)

print(f"rows kept: {len(clean_df):,} / {len(raw):,}")
print(f"traces kept: {clean_df.trace_id.nunique()} / {raw.trace_id.nunique()}")
print(f"active download samples: {len(active):,} ({len(active)/len(clean_df):.1%} of cleaned rows)")

# %% [markdown]
# ## 4. Takeaways carried into the next notebooks
#
# | Finding | Decision |
# |---|---|
# | 44 % of samples are idle zeros (`State I/V`) | model active downloads only (`D/VD`) |
# | 17.6 % zeros remain inside active downloads | keep them (real stalls), use log1p target option |
# | Streaming is application-limited (median 0.27 Mbit/s) | keep `app` as feature + per-app error analysis |
# | Throughput saturates vs SNR/CQI | expect trees/boosting to beat linear models |
# | RSRP/RSRQ/SNR/CQI correlated | regularise linear models; trees are fine |
# | GPS shows route structure | exclude from primary model, test in ablation |
# | Consecutive seconds are near-duplicates | split by trace, never random |
# | Max intra-trace gap 5 s | rolling features are safe (still shifted by 1) |
# | PING columns >98 % missing | dropped |
# | Impossible KPI values (RSRP −200, RSRQ > −3) | set to NaN, imputed with indicator |
