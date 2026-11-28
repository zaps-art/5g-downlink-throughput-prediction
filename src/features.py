"""Feature engineering, all computed *within* a trace so nothing crosses sessions.

Design rules
------------
* Every rolling / expanding statistic is shifted by one sample first: the current
  second is never used to describe itself (that would leak the target's own moment
  into a feature).
* No statistic is computed on the full dataset (that would leak across the train/test
  split).  These functions are deterministic and row-local / trace-local.
* GPS and cell identity are available but deliberately kept in separate feature
  families so their (possible) route memorisation can be measured in an ablation.
* Time-of-day and day-of-week are known at prediction time and are legitimate: network
  load genuinely varies through the day.  They are kept in their own family so their
  contribution is measurable.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.load import TARGET

# --------------------------------------------------------------------------- #
# Feature families (used by the ablation study)
# --------------------------------------------------------------------------- #
RADIO_FEATURES = [
    "RSRP", "RSRQ", "SNR", "CQI", "RSSI", "NRxRSRP", "NRxRSRQ", "nr_measured",
]
CONTEXT_FEATURES = ["Speed", "speed_bucket", "app", "mobility", "network_gen"]
ROLLING_FEATURES = [
    "rsrp_mean_3s", "rsrp_mean_5s", "rsrp_mean_10s",
    "rsrp_std_5s", "rsrp_std_10s",
    "snr_mean_3s", "snr_mean_5s", "snr_mean_10s",
    "snr_std_5s", "snr_std_10s",
    "cqi_mean_5s", "cqi_std_5s",
    "handover", "sec_since_ho",
]
TIME_FEATURES = ["hour_sin", "hour_cos", "is_weekend"]
EXPANDING_FEATURES = ["rsrp_exp_mean", "snr_exp_mean", "cqi_exp_mean"]
CELL_FEATURES = ["cell_id"]
GPS_FEATURES = ["Latitude", "Longitude"]

# The reference feature set for model comparison, target-transform and leakage
# experiments. Cell identity and GPS are excluded: they memorise a route rather than
# the radio physics. The *final* model is chosen by the one-standard-error rule in
# notebook 03 and turns out to need only CONTEXT_FEATURES, but keeping all 33 features
# here makes the ablations comparable across models.
#
# Empirical basis (Tweedie 1.5, GroupKFold(5) on the 66 training traces):
#   temporal              RMSE 36.36  MAE 13.26  MedAE 1.744
#   temporal + time       RMSE 36.94  MAE 12.99  MedAE 1.743   (time alone hurts RMSE)
#   temporal + exp        RMSE 36.50  MAE 12.79  MedAE 1.595   (exp helps relative error)
#   temporal + time + exp RMSE 36.30  MAE 12.37  MedAE 1.546   (best on all three)
# So time-of-day only helps once the session history is available to condition it:
# together they are the strongest, most parsimonious family.
PRIMARY_FAMILY = "radio+context+temporal+time+exp"

FAMILIES = {
    "context": CONTEXT_FEATURES,
    "radio": RADIO_FEATURES,
    "radio+context": RADIO_FEATURES + CONTEXT_FEATURES,
    "radio+context+temporal": RADIO_FEATURES + CONTEXT_FEATURES + ROLLING_FEATURES,
    "radio+context+temporal+time": (
        RADIO_FEATURES + CONTEXT_FEATURES + ROLLING_FEATURES + TIME_FEATURES
    ),
    "radio+context+temporal+exp": (
        RADIO_FEATURES + CONTEXT_FEATURES + ROLLING_FEATURES + EXPANDING_FEATURES
    ),
    "radio+context+temporal+time+exp": (
        RADIO_FEATURES + CONTEXT_FEATURES + ROLLING_FEATURES
        + TIME_FEATURES + EXPANDING_FEATURES
    ),
    "radio+context+temporal+cell": (
        RADIO_FEATURES + CONTEXT_FEATURES + ROLLING_FEATURES + CELL_FEATURES
    ),
    "radio+context+temporal+gps": (
        RADIO_FEATURES + CONTEXT_FEATURES + ROLLING_FEATURES + GPS_FEATURES
    ),
    "radio+context+temporal+cell+gps+time+exp": (
        RADIO_FEATURES + CONTEXT_FEATURES + ROLLING_FEATURES
        + CELL_FEATURES + GPS_FEATURES + TIME_FEATURES + EXPANDING_FEATURES
    ),
}

CATEGORICAL_FEATURES = {"app", "mobility", "speed_bucket", "network_gen", "cell_id"}

NETWORK_GEN = {
    "5G": "5G",
    "LTE": "4G",
    "HSPA+": "3G",
    "HSUPA": "3G",
    "HSDPA": "3G",
    "UMTS": "3G",
    "GPRS": "2G",
    "EDGE": "2G",
}


def add_context_features(df: pd.DataFrame) -> pd.DataFrame:
    """Cheap, telecom-meaningful transformations of the raw context columns."""
    df = df.copy()
    df["network_gen"] = df["NetworkMode"].map(NETWORK_GEN).fillna("other")
    df["speed_bucket"] = pd.cut(
        df["Speed"].astype(float),
        bins=[-0.01, 1.0, 15.0, np.inf],
        labels=["static", "walking", "driving"],
    ).astype(str)
    df["cell_id"] = df["CellID"].astype("Int64").astype(str)

    # Time-of-day: cyclical encoding so 23:59 and 00:01 are neighbours.  This is
    # known at prediction time and proxies the diurnal load pattern.
    hour = df["Timestamp"].dt.hour + df["Timestamp"].dt.minute / 60.0
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    df["is_weekend"] = (df["Timestamp"].dt.dayofweek >= 5).astype("int8")
    return df


def _add_trace_features(g: pd.DataFrame) -> pd.DataFrame:
    """Rolling, expanding and handover features for one trace (time-sorted)."""
    g = g.copy()

    for col in ["RSRP", "SNR", "CQI"]:
        past = g[col].shift(1)  # never use the current sample to describe itself
        for window in (3, 5, 10):
            if col == "CQI" and window != 5:
                continue
            min_periods = max(2, window // 2)
            g[f"{col.lower()}_mean_{window}s"] = (
                past.rolling(window, min_periods=min_periods).mean()
            )
            if window >= 5:
                g[f"{col.lower()}_std_{window}s"] = (
                    past.rolling(window, min_periods=min_periods).std()
                )
        # Session history so far: a causal proxy for the average channel regime.
        g[f"{col.lower()}_exp_mean"] = past.expanding(min_periods=30).mean()

    # Handover: serving cell changed relative to the previous sample in this trace.
    changed = g["CellID"].ne(g["CellID"].shift(1))
    changed.iloc[0] = False  # no previous cell at trace start
    g["handover"] = changed.astype("int8")

    # Seconds since the last handover (0 at the start of a trace).
    ts = g["Timestamp"].to_numpy()
    since = np.zeros(len(g), dtype=float)
    last = ts[0]
    for i in range(1, len(g)):
        if changed.iloc[i]:
            last = ts[i]
        since[i] = (ts[i] - last) / np.timedelta64(1, "s")
    g["sec_since_ho"] = since
    return g


def add_trace_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply :func:`_add_trace_features` independently to every trace."""
    df = df.sort_values(["trace_id", "Timestamp"]).reset_index(drop=True)
    parts = [_add_trace_features(g) for _, g in df.groupby("trace_id", sort=False)]
    return pd.concat(parts, ignore_index=True)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Full feature build: context + time + per-trace temporal features."""
    return add_trace_features(add_context_features(df))


def feature_columns(family: str) -> tuple[list[str], list[str]]:
    """Return (numeric_cols, categorical_cols) for a named feature family."""
    cols = FAMILIES[family]
    cat = [c for c in cols if c in CATEGORICAL_FEATURES]
    num = [c for c in cols if c not in cat]
    return num, cat


def model_frame(df: pd.DataFrame, family: str) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """X, y, groups for a feature family (rows with a valid target only)."""
    num, cat = feature_columns(family)
    data = df.dropna(subset=[TARGET])
    X = data[num + cat].copy()
    y = data[TARGET].astype(float)
    groups = data["trace_id"]
    return X, y, groups


if __name__ == "__main__":
    from src.load import INTERIM_DIR

    df = pd.read_parquet(INTERIM_DIR / "all_traces.parquet")
    out = build_features(df)
    out.to_parquet(INTERIM_DIR / "features.parquet", index=False)
    print(f"wrote {len(out):,} rows with {out.shape[1]} columns")
