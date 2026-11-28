"""Load the Irish 5G production-network dataset into one tidy frame.

Raw data is read-only: this module never writes inside ``data/raw``.

Source
------
D. Raca, D. Leahy, C. J. Sreenan, J. J. Quinlan,
"Beyond Throughput, the Next Generation: A 5G Dataset with Channel and Context
Metrics", ACM MMSys 2020, doi:10.1145/3339825.3394938.

Folder layout (as shipped in 5G-production-dataset.zip)::

    Amazon_Prime/{Driving,Static}/<show>/B_*.csv
    Netflix/{Driving,Static}/<show>/B_*.csv
    Download/{Driving,Static}/B_*.csv

Each CSV is one measurement session (a "trace").
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "5G-production-dataset"
INTERIM_DIR = ROOT / "data" / "interim"

RAW_TARGET_KBPS = "DL_bitrate"
TARGET = "DL_bitrate_mbps"

NA_VALUES = ["-", "", "NaN", "N/A"]

# 3GPP-plausible client-side ranges.  Values outside are set to NaN, never deleted.
PHYSICAL_RANGES = {
    "RSRP": (-140.0, -44.0),
    "RSRQ": (-20.0, -3.0),
    "SNR": (-20.0, 40.0),
    "CQI": (0.0, 15.0),
    "RSSI": (-120.0, -20.0),
}

# Columns that are >98 % missing in this export (ping only exists in some sessions).
MOSTLY_MISSING_THRESHOLD = 0.60

# States in which the application is actually pulling data.  State == "I" (idle) and
# "V" have DL_bitrate == 0 by construction; they are not throughput samples.
ACTIVE_STATES = ("D", "VD")


def _classify(path: Path) -> tuple[str, str]:
    parts = [p.lower() for p in path.parts]
    if "netflix" in parts or "amazon_prime" in parts:
        app = "streaming"
    elif "download" in parts:
        app = "download"
    else:
        app = "unknown"
    mobility = "car" if "driving" in parts else "static" if "static" in parts else "unknown"
    return app, mobility


def load_raw(raw_dir: Path | str = RAW_DIR) -> pd.DataFrame:
    """Read every trace CSV below ``raw_dir`` and tag it with trace/app/mobility."""
    raw_dir = Path(raw_dir)
    frames: list[pd.DataFrame] = []
    for f in sorted(raw_dir.rglob("*.csv")):
        if "__MACOSX" in f.parts:  # macOS resource-fork junk from the zip
            continue
        df = pd.read_csv(f, na_values=NA_VALUES)
        app, mobility = _classify(f)
        rel = f.relative_to(raw_dir)
        trace_id = rel.with_suffix("").as_posix()
        df.insert(0, "trace_id", trace_id)
        df.insert(1, "app", app)
        df.insert(2, "mobility", mobility)
        frames.append(df)

    if not frames:
        raise FileNotFoundError(f"No CSV traces found under {raw_dir}")

    return pd.concat(frames, ignore_index=True)


def clean(data: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int | float]]:
    """Apply documented cleaning rules and return (frame, cleaning_log).

    Rules
    -----
    1. Cast numeric-looking columns with ``to_numeric(..., errors="coerce")``.
    2. Parse the G-NetTrack timestamp.
    3. Target -> Mbit/s; rows without a valid target are dropped.
    4. Physically impossible KPI values -> NaN (kept as missing, flagged later by the
       imputer's ``add_indicator``).
    5. Drop columns that are mostly missing (>60 %), keeping PING only if usable.
    6. Drop exact duplicate rows.
    7. Sort by trace and time; flag same-second duplicates (kept: distinct samples).
    """
    log: dict[str, int | float] = {}
    df = data.copy()
    log["rows_in"] = len(df)
    log["traces_in"] = int(df["trace_id"].nunique())

    numeric_cols = [
        "Longitude", "Latitude", "Speed", "CellID", "RSRP", "RSRQ", "SNR", "CQI",
        "RSSI", "DL_bitrate", "UL_bitrate", "PINGAVG", "PINGMIN", "PINGMAX",
        "PINGSTDEV", "PINGLOSS", "RAWCELLID", "NRxRSRP", "NRxRSRQ",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["Timestamp"] = pd.to_datetime(
        df["Timestamp"], format="%Y.%m.%d_%H.%M.%S", errors="coerce"
    )
    log["bad_timestamps"] = int(df["Timestamp"].isna().sum())
    df = df.dropna(subset=["Timestamp"])

    # Target: the raw export is in kbit/s; convert to Mbit/s for readability.
    df["DL_bitrate_mbps"] = df["DL_bitrate"] / 1000.0
    log["missing_target"] = int(df["DL_bitrate_mbps"].isna().sum())
    log["negative_target"] = int((df["DL_bitrate_mbps"] < 0).sum())
    df = df.dropna(subset=["DL_bitrate_mbps"])
    df = df[df["DL_bitrate_mbps"] >= 0]

    for col, (lo, hi) in PHYSICAL_RANGES.items():
        bad = df[col].notna() & ((df[col] < lo) | (df[col] > hi))
        log[f"impossible_{col}"] = int(bad.sum())
        df.loc[bad, col] = np.nan

    # "NR measured" is structurally missing information: a phone on LTE without an NR
    # leg has no NRxRSRP.  Keep it as an explicit indicator instead of losing the row.
    df["nr_measured"] = df["NRxRSRP"].notna().astype("int8")

    missing_share = df.isna().mean()
    dropped_cols = [
        c for c in df.columns
        if missing_share.get(c, 0) > MOSTLY_MISSING_THRESHOLD and c != TARGET
    ]
    log["dropped_mostly_missing_cols"] = len(dropped_cols)
    log["dropped_cols"] = ",".join(dropped_cols)
    df = df.drop(columns=dropped_cols)

    before = len(df)
    df = df.drop_duplicates()
    log["exact_duplicates_dropped"] = int(before - len(df))

    df = df.sort_values(["trace_id", "Timestamp"]).reset_index(drop=True)
    dup_ts = df.duplicated(["trace_id", "Timestamp"], keep=False)
    log["same_second_samples"] = int(dup_ts.sum())
    df["same_second_sample"] = dup_ts.astype("int8")

    log["rows_out"] = len(df)
    log["traces_out"] = int(df["trace_id"].nunique())
    return df, log


def select_active(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only samples where the application is actively downloading."""
    return df[df["State"].isin(ACTIVE_STATES)].copy()


def trace_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per trace with its app/mobility/operator metadata."""
    meta = (
        df.groupby("trace_id")
        .agg(
            app=("app", "first"),
            mobility=("mobility", "first"),
            operator=("Operatorname", "first"),
            n_rows=("Timestamp", "size"),
            start=("Timestamp", "min"),
            end=("Timestamp", "max"),
            mean_dl_mbps=(TARGET, "mean"),
        )
        .reset_index()
    )
    return meta


def build_interim(
    raw_dir: Path | str = RAW_DIR,
    out_path: Path | str = INTERIM_DIR / "all_traces.parquet",
) -> pd.DataFrame:
    """Load + clean + persist the concatenated traces (read-only raw data)."""
    raw = load_raw(raw_dir)
    df, log = clean(raw)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    return df


if __name__ == "__main__":
    frame = build_interim()
    print(f"wrote {len(frame):,} rows / {frame['trace_id'].nunique()} traces")
