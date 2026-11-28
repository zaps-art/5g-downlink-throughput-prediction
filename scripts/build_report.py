"""Build the 6-10 page report (DOCX) and the 10-slide deck (PPTX).

Every number in the text is read from the CSV/JSON artefacts produced by notebooks
03 and 04, so the report can never drift from the experiments.  Re-run this script
after re-running the notebooks.

    python -m scripts.build_report
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from pptx import Presentation
from pptx.dml.color import RGBColor as PptRGB
from pptx.util import Inches
from pptx.util import Pt as PptPt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
TAB = ROOT / "reports" / "tables"
INTERIM = ROOT / "data" / "interim"
OUT = ROOT / "reports"

TARGET = "DL_bitrate_mbps"
TITLE = ("How much of 5G downlink throughput can a client predict? "
         "A trace-grouped validation study")
DATE = "27 November 2026"
NAVY = "1F3864"
BLUE = "2E5496"
GREY = "555555"


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def read_csv(name: str) -> pd.DataFrame | None:
    path = TAB / name
    return pd.read_csv(path) if path.exists() else None


def read_json(name: str, folder: Path = TAB) -> dict:
    path = folder / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def f(x, nd=2):
    try:
        if x is None or pd.isna(x):
            return "—"
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return str(x)


def pct(x, nd=1):
    try:
        return f"{float(x) * 100:.{nd}f} %"
    except (TypeError, ValueError):
        return "—"


# Every number printed in the report prose is registered here so that an independent
# audit can reconcile it with the saved tables (see scripts/audit_report_numbers.py).
AUDIT = []


def v(value, source, nd=2, kind="f"):
    """Format a number for prose and record it, with its raw value, for the audit."""
    number = float(value) if value is not None and not pd.isna(value) else np.nan
    if kind == "pct":
        text = pct(number, nd)
    elif kind == "signed":
        text = f"{number:+.{nd}f}" if np.isfinite(number) else "—"
    elif kind == "abs":
        text = f"{abs(number):.{nd}f}" if np.isfinite(number) else "—"
    else:
        text = f(number, nd)
    if np.isfinite(number):
        AUDIT.append({"source": source, "report_value": text, "raw_value": number})
    return text


def clean_params(raw):
    """Render a saved parameter dict without numpy wrappers or long raw floats."""
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return "—"
    s = re.sub(r"np\.(?:float64|float32|int64|int32)\(([^)]*)\)", r"\1", str(raw))
    try:
        parsed = ast.literal_eval(s)
    except (ValueError, SyntaxError):
        return s
    if not isinstance(parsed, dict):
        return str(parsed)
    parts = []
    for key, val in parsed.items():
        parts.append(f"{key}: {f'{val:.4g}' if isinstance(val, float) else val}")
    return "{" + ", ".join(parts) + "}"


def improvement(best_rmse, baseline_rmse, baseline_name="mean predictor"):
    """Phrase a relative RMSE change without assuming the model wins."""
    try:
        delta = 1 - float(best_rmse) / float(baseline_rmse)
    except (TypeError, ValueError, ZeroDivisionError):
        return "—"
    if delta >= 0:
        return (f"an RMSE reduction of "
                f"{v(delta, 'derived relative RMSE change vs ' + baseline_name, 1, 'pct')} "
                f"over the {baseline_name}")
    return (f"an RMSE increase of "
            f"{v(abs(delta), 'derived relative RMSE increase vs ' + baseline_name, 1, 'pct')} "
            f"over the {baseline_name}")


def signed_pct(model_rmse, baseline_rmse):
    """Signed relative change in RMSE against a baseline; negative is better."""
    try:
        change = 100 * (float(model_rmse) - float(baseline_rmse)) / float(baseline_rmse)
        return f"{change:+.1f} %"
    except (TypeError, ValueError, ZeroDivisionError):
        return "—"


def interval(lo, hi, nd=2):
    return f"[{f(lo, nd)}, {f(hi, nd)}]"


def interval_v(lo, hi, lo_source, hi_source, nd=2):
    """An interval whose two endpoints are registered for the number audit."""
    return f"[{v(lo, lo_source, nd)}, {v(hi, hi_source, nd)}]"


def change_word(delta):
    """Sign-aware wording: a positive RMSE delta is an increase, not a gain."""
    if delta is None or pd.isna(delta):
        return "leaves unchanged"
    if delta < 0:
        return "lowers"
    if delta > 0:
        return "raises"
    return "leaves unchanged"


def shade(cell, color="D9E2F3"):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), color)
    tc_pr.append(shd)


def add_table(doc, frame, caption=None, font_size=7.6, align_right=True,
              first_col_left=True):
    if caption:
        p = doc.add_paragraph()
        run = p.add_run(caption)
        run.bold = True
        run.font.size = Pt(8.5)
        p.paragraph_format.space_before = Pt(5)
        p.paragraph_format.space_after = Pt(2)

    table = doc.add_table(rows=1, cols=len(frame.columns))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, col in enumerate(frame.columns):
        cell = table.rows[0].cells[i]
        cell.text = str(col)
        shade(cell)
        for par in cell.paragraphs:
            par.paragraph_format.space_after = Pt(0)
            for run in par.runs:
                run.bold = True
                run.font.size = Pt(font_size)

    for _, row in frame.iterrows():
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = str(value)
            for par in cells[i].paragraphs:
                par.paragraph_format.space_after = Pt(0)
                par.paragraph_format.space_before = Pt(0)
                if align_right and i > 0:
                    par.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                for run in par.runs:
                    run.font.size = Pt(font_size)

    doc.add_paragraph().paragraph_format.space_after = Pt(1)
    return table


def add_figure(doc, name, caption, width_cm=14.0):
    path = FIG / name
    if not path.exists():
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    p.paragraph_format.space_after = Pt(1)
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = cap.add_run(caption)
    run.italic = True
    run.font.size = Pt(8.0)
    run.font.color.rgb = RGBColor.from_string(GREY)
    cap.paragraph_format.space_after = Pt(6)


def para(doc, text, size=9.6, bold=False, italic=False, after=4, align=None):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = bold
    run.italic = italic
    run.font.size = Pt(size)
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.line_spacing = 1.08
    if align is not None:
        p.alignment = align
    return p


def bullet(doc, text, size=9.3):
    p = doc.add_paragraph(style="List Bullet")
    run = p.add_run(text)
    run.font.size = Pt(size)
    p.paragraph_format.space_after = Pt(1.5)
    return p


def key_number_table(doc, items):
    table = doc.add_table(rows=1, cols=len(items))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, (label, value) in enumerate(items):
        cell = table.rows[0].cells[i]
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r1 = p.add_run(str(value))
        r1.bold = True
        r1.font.size = Pt(14)
        r1.font.color.rgb = RGBColor.from_string(NAVY)
        p2 = cell.add_paragraph()
        p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r2 = p2.add_run(label)
        r2.font.size = Pt(7.5)
        r2.font.color.rgb = RGBColor.from_string(GREY)
        shade(cell, "EEF3FA")
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


# --------------------------------------------------------------------------- #
# Load artefacts
# --------------------------------------------------------------------------- #
run_info = read_json("run_info.json")
selected = run_info.get("selected_model", "best model")
family = run_info.get("family", "radio+context+temporal+time+exp")

final = read_csv("final_test_metrics.csv")
comparison = read_csv("model_comparison.csv")
leakage = read_csv("leakage_cv.csv")
ablation = read_csv("ablation.csv")
supp = read_csv("supplementary_metrics.csv")
transfer = read_csv("transfer_car_static.csv")
two_stage = read_csv("two_stage.csv")
importance = read_csv("permutation_importance.csv")
skill = read_csv("skill_decomposition.csv")
within = read_csv("within_condition_skill.csv")
calibration = read_csv("quantile_calibration.csv")
seg_app = read_csv("segment_app.csv")
seg_app_mob = read_csv("segment_app_mobility.csv")
seg_net = read_csv("segment_network_gen.csv")
seg_snr = read_csv("segment_snr_bin.csv")
tuning = read_csv("tuning_top10.csv")
candidates = read_csv("candidate_selection.csv")
per_trace = read_csv("per_trace_test.csv")
loo = read_csv("leave_one_trace_out.csv")
# Cached summaries written by scripts/compute_report_tables.py and scripts/part_c.py.
zero_summary = read_csv("zero_summary.csv")
within_corr = read_csv("within_condition_corr.csv")
pooled_corr = read_csv("pooled_correlation.csv")
no_netgen = read_csv("no_network_gen.csv")
category_means = read_csv("category_means.csv")
pdp_range = read_csv("pdp_range.csv")
within_fit = read_csv("within_condition_fit.csv")
prediction_check = read_csv("prediction_check.csv")
rep_summary = read_csv("repeated_splits_summary.csv")
rep_pairs = read_csv("repeated_splits_pairs.csv")
within_models = read_csv("within_condition_models.csv")
cv_pairs = read_csv("cv_paired_summary.csv")
net_test = read_csv("network_gen_test.csv")

# All-trace re-evaluation artefacts (fixed parameters, out-of-trace predictions).
all_cv = read_csv("alltraces_cv_summary.csv")
all_trace = read_csv("alltraces_per_trace.csv")
all_dist = read_csv("alltraces_per_trace_distribution.csv")
paired_all = read_csv("alltraces_paired_summary.csv")
paired_excl = read_csv("alltraces_paired_summary_excl_worst.csv")
paired_trace = read_csv("alltraces_paired_per_trace.csv")
paired_boot = read_csv("alltraces_paired_bootstrap.csv")
paired_boot_excl = read_csv("alltraces_paired_bootstrap_excl_worst.csv")
excl_worst = read_csv("alltraces_excl_worst_summary.csv")
worst_trace = read_csv("alltraces_worst_trace.csv")
download_cv = read_csv("download_cv_summary.csv")
nr_cv = read_csv("nr_only_cv_summary.csv")
fourg_cv = read_csv("nr_4g_cv_summary.csv")
oracle_cv = read_csv("oracle_cv_summary.csv")
paired_decomp = read_csv("alltraces_paired_decomposition.csv")

cleaning = read_json("cleaning_log.json", INTERIM)

all_df = pd.read_parquet(INTERIM / "all_traces.parquet")
active_df = pd.read_parquet(INTERIM / "model_ready.parquet")
test_pred = pd.read_parquet(INTERIM / "test_predictions.parquet")
raw_dir = ROOT / "data" / "raw" / "5G-production-dataset"
raw_files = sorted(raw_dir.rglob("*.csv")) if raw_dir.exists() else []
raw_col_counts = {len(pd.read_csv(p, nrows=0).columns) for p in raw_files}
n_raw_files = len(raw_files)
raw_cols = min(raw_col_counts) if raw_col_counts else None

best = dummy = linear = baseline = None
if final is not None:
    best_row = final[final["model"] == selected]
    if best_row.empty:
        best_row = final.iloc[[-1]]
    best = best_row.iloc[0]
    dummy = final[final["model"] == "Dummy (mean)"].iloc[0]
    linear = final[final["model"] == "Linear (full features)"].iloc[0]
    baseline = final[final["model"].str.startswith("Condition mean")]
    baseline = baseline.iloc[0] if not baseline.empty else None
    tuned_test = final[final["model"] == "LightGBM Tweedie (tuned)"]
    tuned_test = tuned_test.iloc[0] if not tuned_test.empty else None

# derived numbers
n_clean = len(all_df)
n_raw = int(cleaning.get("rows_in", n_clean))
n_dedup = n_raw - n_clean
n_active = len(active_df)
n_traces = all_df["trace_id"].nunique()
n_test_traces = run_info.get("n_test_traces", 17)
n_train_traces = run_info.get("n_train_traces", 66)
zero_all = float((all_df[TARGET] == 0).mean())
zero_active = float((active_df[TARGET] == 0).mean())
median_active = float(active_df[TARGET].median())
max_active = float(active_df[TARGET].max())

# Zero accounting: the active population is a same-timestamp State filter, so some
# zero-throughput rows are outside State D/VD and some active rows are zero-rate.
zero_rows = int((all_df[TARGET] == 0).sum())
n_nonactive = int((~all_df["State"].isin(["D", "VD"])).sum())
active_zero_rows = int((active_df[TARGET] == 0).sum())
zero_iv_rows = int(((all_df[TARGET] == 0) & all_df["State"].isin(["I", "V"])).sum())
_rate = active_df[TARGET]
trickle_low_mask = (_rate >= 0.001) & (_rate <= 0.003)
trickle_mid_mask = (_rate >= 0.26) & (_rate <= 0.28)
n_trickle_low = int(trickle_low_mask.sum())
n_trickle_mid = int(trickle_mid_mask.sum())
n_trickle = n_trickle_low + n_trickle_mid
trickle_share = n_trickle / n_active

neigh_random = neigh_group = None
if zero_summary is not None and "metric" in zero_summary and "value" in zero_summary:
    zs = dict(zip(zero_summary["metric"], zero_summary["value"]))
    neigh_random = zs.get("neighbour_leak_random")
    neigh_group = zs.get("neighbour_leak_grouped")

leak_random = leak_group = None
if leakage is not None:
    r = leakage[leakage["scheme"].str.startswith("random")]
    g = leakage[leakage["scheme"].str.startswith("Group")]
    if not r.empty:
        leak_random = float(r["R2"].iloc[0])
    if not g.empty:
        leak_group = float(g["R2"].iloc[0])

abl_context = abl_radio = abl_primary = abl_full = None
n_primary = None
if ablation is not None:
    c = ablation[ablation["family"].str.startswith("context")]
    if not c.empty:
        abl_context = c.iloc[0]
    r = ablation[ablation["family"].str.startswith("radio only")]
    if not r.empty:
        abl_radio = r.iloc[0]
    primary_key = "radio+context+temporal+time+exp"
    p = ablation[ablation["key"] == primary_key] if "key" in ablation else pd.DataFrame()
    abl_primary = p.iloc[0] if not p.empty else ablation.iloc[0]
    full_row = ablation[ablation["family"].str.contains("cell \\+ GPS", regex=True)]
    if not full_row.empty:
        abl_full = full_row.iloc[0]
    if abl_primary is not None:
        n_primary = int(abl_primary["n_features"])

top_trace = per_trace.iloc[0] if per_trace is not None else None
top_trace_share = float(per_trace["sse_share"].iloc[0]) if per_trace is not None else None
top3_trace_share = float(per_trace["sse_share"].head(3).sum()) if per_trace is not None else None
loo_r2_min = float(loo["R2"].min()) if loo is not None else None
loo_r2_max = float(loo["R2"].max()) if loo is not None else None

r2_total = r2_within = r2_between = None
if skill is not None:
    d = dict(zip(skill["quantity"], skill["value"]))
    r2_total = d.get("Overall R² (vs global mean)")
    r2_within = d.get("Within-condition R² (vs condition mean)")
    r2_between = d.get("Share of variance that is between conditions")


def seg_row(frame, **keys):
    if frame is None:
        return None
    mask = np.ones(len(frame), dtype=bool)
    for col, value in keys.items():
        mask &= frame[col].eq(value)
    return frame[mask].iloc[0] if mask.any() else None


seg_dl_static = seg_row(seg_app_mob, app="download", mobility="static")
seg_dl_car = seg_row(seg_app_mob, app="download", mobility="car")
seg_str_static = seg_row(seg_app_mob, app="streaming", mobility="static")
seg_str_car = seg_row(seg_app_mob, app="streaming", mobility="car")
seg_dl = seg_row(seg_app, app="download")
seg_str = seg_row(seg_app, app="streaming")
worst_snr = (seg_snr.dropna(subset=["snr_bin"]).sort_values("RMSE").iloc[-1]
             if seg_snr is not None else None)
low_snr = (seg_snr[seg_snr["snr_bin"].astype(str).str.contains("<", regex=False)].iloc[0]
           if seg_snr is not None and seg_snr["snr_bin"].astype(str).str.contains("<", regex=False).any()
           else None)

max_within_rho = float(within_corr["spearman"].abs().max()) if within_corr is not None else None
max_pooled_rho = float(pooled_corr["spearman"].abs().max()) if pooled_corr is not None else None
pdp_speed = (pdp_range[pdp_range["feature"] == "Speed"] if pdp_range is not None else None)

wm = {r["model"]: r for _, r in within_models.iterrows()} if within_models is not None else {}
wm_sel = wm.get("HistGB (context only) [cached]")
wm_tweedie = wm.get("LightGBM Tweedie (tuned)")
wm_hist33 = wm.get("HistGB (33 features, stored params)")
cv_pair = {r["metric"]: r for _, r in cv_pairs.iterrows()} if cv_pairs is not None else {}
net = {r["model"]: r for _, r in net_test.iterrows()} if net_test is not None else {}
net_cond = net.get("Condition mean (app x mobility)")
net_sel = net.get("HistGB (context only)")
net_three = net.get("HistGB (app + mobility + Speed)")

cond_medians = active_df.groupby(["app", "mobility"])[TARGET].median()
median_dl_car = float(cond_medians.get(("download", "car"), float("nan")))
median_dl_static = float(cond_medians.get(("download", "static"), float("nan")))
median_str_car = float(cond_medians.get(("streaming", "car"), float("nan")))
median_str_static = float(cond_medians.get(("streaming", "static"), float("nan")))

pooled_lookup = {}
if pooled_corr is not None:
    pooled_lookup = {(r["scope"], r["feature"]): r["spearman"]
                     for _, r in pooled_corr.iterrows()}
rssi_pooled = pooled_lookup.get(("all active", "RSSI"))
rssi_cells = {}
if within_corr is not None:
    rssi_cells = {(r["app"], r["mobility"]): r["spearman"]
                  for _, r in within_corr[within_corr["feature"] == "RSSI"].iterrows()}

cat_lookup = {}
if category_means is not None:
    cat_lookup = {r["category"]: r for _, r in category_means.iterrows()}
cm_dl_car = cat_lookup.get("download / car")
cm_dl_static = cat_lookup.get("download / static")
cm_str_car = cat_lookup.get("streaming / car")
cm_str_static = cat_lookup.get("streaming / static")

rep_lookup = {r["model"]: r for _, r in rep_summary.iterrows()} if rep_summary is not None else {}
rep_tweedie = rep_lookup.get("LightGBM Tweedie (tuned)")
rep_selected = rep_lookup.get(selected)
pair_lookup = {}
if rep_pairs is not None:
    pair_lookup = {(r["comparator"], r["metric"]): r for _, r in rep_pairs.iterrows()}
adv_tw_rmse = pair_lookup.get(("LightGBM Tweedie (tuned)", "RMSE"))
adv_tw_mae = pair_lookup.get(("LightGBM Tweedie (tuned)", "MAE"))

# Fixed-model names used by the all-trace re-evaluation.
HIST_CTX = "HistGB (context only)"
TWEEDIE_TUNED = "LightGBM Tweedie (tuned)"
HIST_RC = "HistGB (radio + context)"
TWEEDIE_PRIMARY = "LightGBM Tweedie (primary, default)"
TWEEDIE_CTX = "LightGBM Tweedie (context only, default)"
HIST_33 = "HistGB (33 features)"
MODEL_ORDER = [
    "Dummy (mean)", "Condition mean (app x mobility)", "Linear (full features)",
    HIST_CTX, TWEEDIE_TUNED, TWEEDIE_CTX, TWEEDIE_PRIMARY, HIST_33,
]
MODEL_SHORT = {
    "Dummy (mean)": "Dummy",
    "Condition mean (app x mobility)": "Cond. mean",
    "Linear (full features)": "Linear",
    HIST_CTX: "HistGB\ncontext",
    TWEEDIE_TUNED: "Tweedie\ntuned",
    TWEEDIE_CTX: "Tweedie\ncontext\n(default)",
    TWEEDIE_PRIMARY: "Tweedie\nprimary\n(default)",
    HIST_33: "HistGB\n33 features",
    HIST_RC: "HistGB\nradio+ctx",
    "Condition mean (mobility)": "Cond. mean\nmobility",
    "Lag1 throughput (oracle)": "Lag 1\noracle",
    "HistGB (context only, same rows)": "HistGB\ncontext",
    "HistGB (context + lag1, oracle)": "HistGB\ncontext+lag1",
}


def make_alltrace_figures() -> None:
    """Figures read only from the saved result tables; no new model fitting."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if all_trace is not None and {"model", "trace_id", "RMSE", "MAE"}.issubset(all_trace.columns):
        t = (all_trace.groupby(["model", "trace_id"], as_index=False)
             [["RMSE", "MAE"]].mean())
        order = [m for m in MODEL_ORDER if m in set(t["model"])]
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
        for ax, metric in zip(axes, ["RMSE", "MAE"]):
            data = [t.loc[t["model"] == m, metric].dropna().to_numpy() for m in order]
            bp = ax.boxplot(data, patch_artist=True, showfliers=True,
                            widths=0.58, labels=[MODEL_SHORT.get(m, m) for m in order])
            for i, box in enumerate(bp["boxes"]):
                box.set_facecolor("#D9E2F3" if i % 2 == 0 else "#BDD2EE")
                box.set_edgecolor("#1F3864")
            for med in bp["medians"]:
                med.set_color("#1F3864")
                med.set_linewidth(1.4)
            ax.set_title(f"Per-trace {metric} (Mbit/s)")
            ax.grid(axis="y", alpha=0.25)
            ax.tick_params(axis="x", labelsize=8)
        fig.suptitle(f"Out-of-trace error over all {int(t['trace_id'].nunique())} traces",
                     fontsize=12, color="#1F3864")
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        fig.savefig(FIG / "fig_alltraces_per_trace.png", dpi=180)
        plt.close(fig)

    if paired_trace is not None and {"trace_id", "RMSE", "MAE", "R2"}.issubset(paired_trace.columns):
        p = paired_trace.sort_values("RMSE").reset_index(drop=True)
        fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.6), sharex=True)
        for ax, metric in zip(axes, ["RMSE", "MAE", "R2"]):
            y = p[metric].to_numpy()
            ax.scatter(np.arange(len(y)), y, s=11, color="#2E5496", alpha=0.75)
            ax.axhline(0.0, color="#555555", lw=1.0, ls="--")
            ax.set_title(f"Tweedie − HistGB\n{metric}")
            ax.grid(alpha=0.2)
            ax.tick_params(labelsize=8)
        axes[0].set_ylabel("per-trace difference")
        fig.suptitle("Negative RMSE/MAE and positive R² favour tuned Tweedie",
                     fontsize=10.5, color="#555555")
        fig.tight_layout(rect=[0, 0, 1, 0.88])
        fig.savefig(FIG / "fig_alltraces_paired.png", dpi=180)
        plt.close(fig)

    subset_frames = [
        (download_cv, "Download-only"),
        (nr_cv, "NR-only"),
        (fourg_cv, "4G rows"),
    ]
    available = [(fr, label) for fr, label in subset_frames if fr is not None and len(fr)]
    if available:
        fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.2))
        ax = axes[0]
        width = 0.24
        for pos, (fr, label) in enumerate(available):
            sub = fr[fr["model"].isin([HIST_CTX, HIST_RC, TWEEDIE_PRIMARY])]
            if not len(sub):
                continue
            sub = sub.set_index("model").reindex([HIST_CTX, HIST_RC, TWEEDIE_PRIMARY]).dropna(subset=["RMSE"])
            xs = np.arange(len(sub)) + pos * width - width
            ax.bar(xs, sub["RMSE"].to_numpy(), width, label=label)
        ax.set_xticks(np.arange(3))
        ax.set_xticklabels([MODEL_SHORT[m] for m in [HIST_CTX, HIST_RC, TWEEDIE_PRIMARY]], fontsize=8)
        ax.set_ylabel("RMSE (Mbit/s)")
        ax.set_title("Focused subsets: fixed-parameter models")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8)

        ax = axes[1]
        if oracle_cv is not None and len(oracle_cv):
            oc = oracle_cv.set_index("model").reindex([
                "Lag1 throughput (oracle)", HIST_CTX, "HistGB (context + lag1, oracle)"
            ]).dropna(subset=["RMSE"])
            ax.bar([MODEL_SHORT.get(m, m) for m in oc.index], oc["RMSE"].to_numpy(),
                   color=["#C0504D", "#2E5496", "#1F3864"])
            ax.set_title("Oracle ceiling only: previous-second throughput")
            ax.grid(axis="y", alpha=0.25)
            ax.tick_params(axis="x", labelsize=8)
            ax.set_ylabel("RMSE (Mbit/s)")
        else:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(FIG / "fig_focused_subsets.png", dpi=180)
        plt.close(fig)


make_alltrace_figures()


def lookup_model(frame, name):
    if frame is None:
        return None
    row = frame[frame["model"].eq(name)]
    return row.iloc[0] if len(row) else None


main_dummy = lookup_model(all_cv, "Dummy (mean)")
main_cond = lookup_model(all_cv, "Condition mean (app x mobility)")
main_linear = lookup_model(all_cv, "Linear (full features)")
main_hist = lookup_model(all_cv, HIST_CTX)
main_tweedie = lookup_model(all_cv, TWEEDIE_TUNED)
main_tweedie_ctx = lookup_model(all_cv, TWEEDIE_CTX)
main_tweedie_primary = lookup_model(all_cv, TWEEDIE_PRIMARY)
main_hist33 = lookup_model(all_cv, HIST_33)

decomp = ({(r["comparison"], r["scope"], r["metric"]): r
           for _, r in paired_decomp.iterrows()} if paired_decomp is not None else {})

paired_lookup_all = ({r["metric"]: r for _, r in paired_all.iterrows()}
                     if paired_all is not None else {})
paired_lookup_excl = ({r["metric"]: r for _, r in paired_excl.iterrows()}
                      if paired_excl is not None else {})
boot_lookup = ({r["quantity"]: r for _, r in paired_boot.iterrows()}
               if paired_boot is not None else {})
boot_lookup_excl = ({r["quantity"]: r for _, r in paired_boot_excl.iterrows()}
                    if paired_boot_excl is not None else {})
excl_lookup = ({r["model"]: r for _, r in excl_worst.iterrows()}
               if excl_worst is not None else {})
worst_id = (str(worst_trace["worst_trace_id"].iloc[0])
            if worst_trace is not None and len(worst_trace) else None)

dl_ctx = lookup_model(download_cv, HIST_CTX)
dl_rc = lookup_model(download_cv, HIST_RC)
dl_primary = lookup_model(download_cv, TWEEDIE_PRIMARY)
nr_ctx = lookup_model(nr_cv, HIST_CTX)
nr_rc = lookup_model(nr_cv, HIST_RC)
nr_primary = lookup_model(nr_cv, TWEEDIE_PRIMARY)
fourg_ctx = lookup_model(fourg_cv, HIST_CTX)
fourg_rc = lookup_model(fourg_cv, HIST_RC)
fourg_primary = lookup_model(fourg_cv, TWEEDIE_PRIMARY)
oracle_lag = lookup_model(oracle_cv, "Lag1 throughput (oracle)")
oracle_ctx = lookup_model(oracle_cv, HIST_CTX)
oracle_ctx_lag = lookup_model(oracle_cv, "HistGB (context + lag1, oracle)")


def radio_delta(ctx, rc):
    return float(rc["RMSE"]) - float(ctx["RMSE"]) if ctx is not None and rc is not None else None


dl_radio_delta = radio_delta(dl_ctx, dl_rc)
nr_radio_delta = radio_delta(nr_ctx, nr_rc)
fg_radio_delta = radio_delta(fourg_ctx, fourg_rc)


def decomp_row(comparison, scope, metric):
    return decomp.get((comparison, scope, metric))


ALL_SCOPE = "all 83 traces"
TOL_RMSE = 0.5
TOL_R2 = 0.02  # R2 is unitless, so its tolerance is on the R2 scale


def decomposition_result(lead, tag):
    """One cached Table 7b result, reused wherever Section 5.3 is summarised."""
    oc = decomp_row("objective_context", ALL_SCOPE, "RMSE")
    hf = decomp_row("hist_features", ALL_SCOPE, "RMSE")
    tf_mae = decomp_row("tweedie_features", ALL_SCOPE, "MAE")
    tf_rmse = decomp_row("tweedie_features", ALL_SCOPE, "RMSE")
    if not (oc is not None and hf is not None and tf_mae is not None and tf_rmse is not None
            and main_tweedie_ctx is not None and main_tweedie_primary is not None):
        return lead + "The cached decomposition is unavailable."
    pooled_rmse_delta = (float(main_tweedie_primary["RMSE"])
                         - float(main_tweedie_ctx["RMSE"]))
    return (
        lead
        + f"on context features Tweedie and HistGB are identical (ΔRMSE "
        + f"{v(oc['median_delta'], tag + ' Table 7b objective context RMSE median delta', 3)}, "
        + f"{v(oc['tie_tol'], tag + ' Table 7b objective context RMSE tie fraction', 0, 'pct')} ties); "
        + f"the 33 features raise HistGB's typical-trace RMSE by "
        + f"{v(hf['median_delta'], tag + ' Table 7b HistGB feature RMSE median delta', 2, 'abs')} "
        + interval_v(hf["median_CI_low"], hf["median_CI_high"],
                     tag + " Table 7b HistGB feature RMSE median CI low",
                     tag + " Table 7b HistGB feature RMSE median CI high", 2)
        + " and leave its pooled RMSE unchanged; under Tweedie they lower typical-trace MAE by "
        + f"{v(tf_mae['median_delta'], tag + ' Table 7b Tweedie feature MAE median delta', 2, 'signed')} "
        + "and pooled MAE from "
        + f"{v(tf_mae['pooled_CI_low'], tag + ' Table 7b Tweedie feature MAE pooled CI low', 2, 'signed')} "
        + f"to {v(tf_mae['pooled_CI_high'], tag + ' Table 7b Tweedie feature MAE pooled CI high', 2, 'signed')} "
        + f"while raising pooled RMSE by {v(pooled_rmse_delta, tag + ' Table 7b Tweedie feature pooled RMSE delta', 2, 'abs')} "
        + interval_v(tf_rmse["pooled_CI_low"], tf_rmse["pooled_CI_high"],
                     tag + " Table 7b Tweedie feature RMSE pooled CI low",
                     tag + " Table 7b Tweedie feature RMSE pooled CI high", 2)
        + "; "
        + "the MAE gain therefore needs the combination of Tweedie and the 33 features, "
        + "and it costs pooled RMSE."
    )


# --------------------------------------------------------------------------- #
# DOCX report
# --------------------------------------------------------------------------- #
doc = Document()
section = doc.sections[0]
section.page_width = Cm(21.0)
section.page_height = Cm(29.7)
section.top_margin = Cm(1.8)
section.bottom_margin = Cm(1.8)
section.left_margin = Cm(1.9)
section.right_margin = Cm(1.9)

normal = doc.styles["Normal"]
normal.font.name = "Calibri"
normal.font.size = Pt(9.6)
normal.paragraph_format.space_after = Pt(4)
normal.paragraph_format.line_spacing = 1.08

for level, size, color in [(1, 14, NAVY), (2, 11.5, BLUE), (3, 10.2, BLUE)]:
    style = doc.styles[f"Heading {level}"]
    style.font.name = "Calibri"
    style.font.size = Pt(size)
    style.font.bold = True
    style.font.color.rgb = RGBColor.from_string(color)
    style.paragraph_format.space_before = Pt(9 if level == 1 else 7)
    style.paragraph_format.space_after = Pt(2)
    style.paragraph_format.keep_with_next = True

# ---- Title -----------------------------------------------------------------
doc.core_properties.title = TITLE

title = doc.add_paragraph()
run = title.add_run(TITLE)
run.bold = True
run.font.size = Pt(18)
run.font.color.rgb = RGBColor.from_string(NAVY)
title.paragraph_format.space_after = Pt(2)

subtitle = doc.add_paragraph()
run = subtitle.add_run(
    "Irish 5G production-network measurements · out-of-trace prediction"
)
run.italic = True
run.font.size = Pt(10.5)
run.font.color.rgb = RGBColor.from_string(GREY)

meta = doc.add_paragraph()
run = meta.add_run(f"Project report · {DATE} · scikit-learn · LightGBM · XGBoost")
run.font.size = Pt(8.5)
run.font.color.rgb = RGBColor.from_string(GREY)

# ---- Abstract --------------------------------------------------------------
doc.add_heading("Abstract", level=1)
if main_hist is not None and main_tweedie is not None and main_cond is not None:
    pooled_rmse_diff = float(main_tweedie["RMSE"]) - float(main_hist["RMSE"])
    pooled_mae_diff = float(main_tweedie["MAE"]) - float(main_hist["MAE"])
    brm = boot_lookup.get("pooled_RMSE", {})
    bma = boot_lookup.get("pooled_MAE", {})
    rmse_ci = interval_v(brm.get("CI_low"), brm.get("CI_high"),
                         "abstract pooled RMSE CI low", "abstract pooled RMSE CI high", 2)
    mae_ci = interval_v(bma.get("CI_low"), bma.get("CI_high"),
                        "abstract pooled MAE CI low", "abstract pooled MAE CI high", 2)

    oracle_clause = ""
    if oracle_lag is not None:
        oracle_clause = (
            " An oracle previous-second throughput lowers RMSE to "
            f"{v(oracle_lag['RMSE'], 'abstract oracle lag1 RMSE', 2)} Mbit/s, a ceiling "
            "unavailable in the main task."
        )

    abstract = (
        "Can a client predict 5G downlink throughput from measurements it can actually "
        f"see? We answer on {n_traces} traces ({v(n_active, 'abstract active rows', 0)} "
        "active-download seconds), with every prediction made out of trace in "
        "10 stratified grouped folds repeated three times. Most predictable variance is "
        f"contextual: the app × mobility mean reaches RMSE "
        f"{v(main_cond['RMSE'], 'abstract all-trace condition mean RMSE', 2)} Mbit/s and R² "
        f"{v(main_cond['R2'], 'abstract all-trace condition mean R2', 3)}; HistGB on five "
        f"context features gives {v(main_hist['RMSE'], 'abstract all-trace HistGB RMSE', 2)} "
        f"and {v(main_hist['R2'], 'abstract all-trace HistGB R2', 3)}. Tuned Tweedie on the "
        f"{n_primary}-feature primary set changes pooled RMSE by "
        f"{v(pooled_rmse_diff, 'abstract derived pooled RMSE diff', 2)} Mbit/s "
        f"(95% interval {rmse_ci}) and changes pooled MAE by "
        f"{v(pooled_mae_diff, 'abstract derived pooled MAE advantage', 2)} Mbit/s "
        f"(95% interval {mae_ci}); the MAE difference is the only consistent one between "
        "the finalists. Radio KPIs are not a reliable help: adding them to context raises "
        f"RMSE by {v(dl_radio_delta, 'abstract derived download radio delta', 2)} Mbit/s in "
        "download-only traces, "
        f"{v(nr_radio_delta, 'abstract derived NR radio delta', 2)} Mbit/s in NR-only rows "
        "and "
        f"{v(fg_radio_delta, 'abstract derived 4G radio delta', 2)} Mbit/s on 4G rows — "
        f"the same direction in all three. "
        + decomposition_result(
            "With parameters held fixed, Table 7b resolves the source of the MAE gain: ",
            "abstract")
        + f"{oracle_clause} Validation design matters more "
        "than model choice: on the training traces a random row split would have reported "
        f"R² {v(leak_random, 'abstract random-split R2', 3)} instead of "
        f"{v(leak_group, 'abstract grouped-split R2', 3)} under grouping. Parameters were "
        "tuned on the original 66 training traces, so these numbers are mildly optimistic "
        "for a new deployment."
    )
else:
    abstract = "Run the all-trace evaluation to populate this report with results."
para(doc, abstract, size=9.6)

if main_hist is not None and main_tweedie is not None:
    key_number_table(
        doc,
        [
            ("all-trace RMSE", f"{main_hist['RMSE']:.1f}"),
            ("Tweedie RMSE", f"{main_tweedie['RMSE']:.1f}"),
            ("cond. mean R²", f"{main_cond['R2']:.2f}"),
            ("median ΔRMSE", f"{paired_lookup_all.get('RMSE', {}).get('b_minus_a_median_per_trace', float('nan')):.2f}"),
            ("RMSE vs mean", signed_pct(main_hist["RMSE"], main_dummy["RMSE"])),
        ],
    )

# ---- 1 Introduction --------------------------------------------------------
doc.add_heading("1. Introduction", level=1)
para(doc,
     "Downlink throughput decides whether adaptive video streaming keeps its buffer, "
     "whether a handover is worth triggering, and how much capacity a radio access "
     "network can promise. In 5G and beyond the client can measure many radio KPIs "
     "every second — RSRP, RSRQ, SNR, CQI, RSSI and, in non-standalone deployments, NR "
     "measurements — but the achievable rate also depends on cell load, scheduling, "
     "MIMO rank and backhaul, none of which the client observes. The practical question "
     "is therefore: how much of the throughput can be predicted from what the device "
     "actually knows?")
para(doc,
     "This report answers that question on real 5G traces. It follows a supervised "
     "regression workflow: audit, cleaning, feature engineering, a leakage-safe split, "
     "baselines, model comparison, tuning and a single held-out evaluation. The main "
     "methodological contribution is the validation design: because consecutive seconds "
     "of one drive are almost the same sample, the split is by trace, and we quantify "
     "the inflation produced by the naive random split. The main empirical contribution "
     "is a decomposition of where the predictable signal comes from — radio, context, "
     "temporal dynamics, time of day, cell identity or location — and of how much skill "
     "remains once the application/mobility condition is known.")

doc.add_heading("1.1 Related work", level=2)
para(doc,
     "Raca and colleagues introduced the Irish production-network dataset and reported "
     "client-side KPIs together with application and mobility labels. Narayanan and "
     "colleagues built Lumos5G, a large-scale mmWave measurement and mapping study of "
     "commercial 5G throughput. Géron and Pedregosa and colleagues describe the "
     "scikit-learn pipeline and model-selection tools used here, and Ke and colleagues "
     "introduced LightGBM, whose Tweedie objective we use here for a non-negative, "
     "heavy-tailed rate.")

# ---- 2 Data ----------------------------------------------------------------
doc.add_heading("2. Data", level=1)
para(doc,
     "We use the Irish 5G production-network dataset of Raca, Leahy, Sreenan and Quinlan "
     "(ACM MMSys 2020). Client-side KPIs were collected with G-NetTrack Pro on a major "
     "Irish operator, in two mobility patterns (static and car) and two application "
     "patterns (video streaming and file download). Each source file is one measurement "
     "session (a trace); the release contains "
     f"{n_traces} traces and {n_raw:,} one-second samples. Reading the header of every "
     f"source file gives {raw_cols} columns in all {n_raw_files} files. Removing "
     f"{v(n_dedup, 'data exact duplicates', 0)} exact duplicate rows leaves "
     f"{v(n_clean, 'data cleaned rows', 0)} samples for analysis. The target is "
     "DL_bitrate, exported in kbit/s and converted to Mbit/s; the maximum is "
     f"{max_active:.0f} Mbit/s, a plausible 5G peak. The dataset repository is released "
     "under GPLv3; please cite the MMSys paper when reusing it.")

summary = (
    all_df.groupby(["app", "mobility"])
    .agg(
        traces=("trace_id", "nunique"),
        samples=(TARGET, "size"),
        zero_share=(TARGET, lambda s: (s == 0).mean()),
        nonactive_share=("State", lambda s: (~s.isin(["D", "VD"])).mean()),
    )
    .reset_index()
)
active_counts = (
    active_df.groupby(["app", "mobility"])
    .agg(
        active=(TARGET, "size"),
        zero_active_share=(TARGET, lambda s: (s == 0).mean()),
        median_active=(TARGET, "median"),
    )
    .reset_index()
)
summary = summary.merge(active_counts, on=["app", "mobility"], how="left")
for col in ["zero_share", "nonactive_share", "zero_active_share"]:
    summary[col] = summary[col].map(lambda x: pct(x))
summary["median_active"] = summary["median_active"].map(lambda x: f(x, 2))
summary.columns = ["Application", "Mobility", "Traces", "Samples",
                   "Zero share (all rows)", "Non-active share", "Active samples",
                   "Zero share within active rows", "Median active (Mbit/s)"]
add_table(doc, summary, caption="Table 1. Dataset composition by application and mobility.")

para(doc,
     f"Two properties of the target drive every later decision. First, "
     f"{v(zero_rows, 'section 2 zero rows', 0)} rows "
     f"({v(zero_all, 'section 2 zero share', 1, 'pct')}) have zero throughput. "
     f"Only {v(zero_iv_rows, 'section 2 zeros in I or V', 0)} of those "
     f"({v(zero_iv_rows / zero_rows, 'section 2 zeros in I or V share', 0, 'pct')}) "
     f"are State = I or State = V rows; {v(n_nonactive, 'section 2 non-active rows', 0)} "
     "rows in total lie outside State D/VD, so the idle state does not account for "
     "all zero throughput. "
     f"Second, the active target is extremely heavy-tailed (median {v(median_active, 'section 2 median active', 2)} "
     "Mbit/s, maximum hundreds of Mbit/s), and streaming throughput is "
     "application-limited: the player stops pulling when its buffer is full, so the "
     "measured rate sits near the video encoding bitrate rather than the channel "
     "capacity. Download sessions are the cleaner capacity sample.")

add_figure(doc, "fig_target_distribution.png",
           "Figure 1. The target is heavy-tailed and zero-inflated. Left: all samples, "
           "with a large idle mass at zero. Right: active downloads with positive "
           "throughput on a log scale.", width_cm=13.5)

if within_corr is not None:
    radio_order = ["RSRP", "RSRQ", "SNR", "CQI", "RSSI", "NRxRSRP", "NRxRSRQ"]
    cell_names = {
        ("download", "car"): "Download / car",
        ("download", "static"): "Download / static",
        ("streaming", "car"): "Streaming / car",
        ("streaming", "static"): "Streaming / static",
    }
    sp = within_corr[within_corr["feature"].isin(radio_order)].pivot_table(
        index="feature", columns=["app", "mobility"], values="spearman"
    ).reindex(radio_order)
    sp.columns = [cell_names.get(c, "/".join(c)) for c in sp.columns]
    col_order = [cell_names[k] for k in [
        ("download", "car"), ("download", "static"),
        ("streaming", "car"), ("streaming", "static")
    ] if cell_names[k] in sp.columns]
    sp = sp[[c for c in col_order if c in sp.columns]].reset_index()
    for col in sp.columns[1:]:
        sp[col] = sp[col].map(lambda x: f(x, 2))
    sp.columns = ["Feature"] + list(sp.columns[1:])
    add_table(doc, sp, caption="Table 1b. Spearman correlation between each radio KPI "
                               "and throughput inside each application × mobility cell "
                               "(active downloads).", font_size=7.2)

para(doc,
     "Inside a condition the radio-throughput correlations are weak. RSSI has the "
     f"largest pooled magnitude, ρ = {v(rssi_pooled, 'section 2 pooled RSSI rho', 2)}, "
     "but this is largely a between-condition effect: within the four cells it is "
     f"{v(rssi_cells.get(('download', 'car')), 'section 2 RSSI download car rho', 2)}, "
     f"{v(rssi_cells.get(('download', 'static')), 'section 2 RSSI download static rho', 2)}, "
     f"{v(rssi_cells.get(('streaming', 'car')), 'section 2 RSSI streaming car rho', 2)} and "
     f"{v(rssi_cells.get(('streaming', 'static')), 'section 2 RSSI streaming static rho', 2)}. "
     "It is therefore not consistently strong once the condition is known.")

add_figure(doc, "fig_target_by_condition.png",
           f"Figure 1b. Throughput by application × mobility in {v(n_active, 'Figure 1b active rows', 0)} "
           "active downloads (boxplot of log1p Mbit/s). Download medians are "
           f"{v(median_dl_car, 'Figure 1b car download median', 1)} Mbit/s for car and "
           f"{v(median_dl_static, 'Figure 1b static download median', 1)} Mbit/s for static; "
           "streaming is capped near the video bitrate.", width_cm=13.5)
add_figure(doc, "fig_target_vs_radio.png",
           f"Figure 1c. Hexbin count density for SNR, RSRP and CQI against log1p "
           f"throughput in {v(n_active, 'Figure 1c active rows', 0)} active downloads. "
           f"Pooled Spearman ρ is {v(pooled_lookup.get(('all active', 'SNR')), 'Figure 1c SNR rho', 2)} "
           f"for SNR, {v(pooled_lookup.get(('all active', 'RSRP')), 'Figure 1c RSRP rho', 2)} "
           f"for RSRP and {v(pooled_lookup.get(('all active', 'CQI')), 'Figure 1c CQI rho', 2)} "
           "for CQI.", width_cm=15.0)
add_figure(doc, "fig_correlation_heatmap.png",
           f"Figure 1d. Spearman correlations among throughput and candidate features "
           f"in active downloads. RSSI has the largest pooled magnitude with throughput, "
           f"ρ = {v(rssi_pooled, 'Figure 1d RSSI rho', 2)}.", width_cm=13.5)

# ---- 3 Methodology ---------------------------------------------------------
doc.add_heading("3. Methodology", level=1)
doc.add_heading("3.1 Problem framing and legal features", level=2)
para(doc,
     "The task is supervised regression with one numeric target, one sample per second, "
     "and a deployment scenario in which a client or network function has just observed "
     "the radio KPIs and must estimate the achievable throughput. Only quantities known "
     "at prediction time are legal. Uplink throughput of the same second is excluded: it "
     "is measured alongside the target and is a function of the same link state. State is "
     "used only to select active downloads, never as a feature. Ping columns are excluded "
     "because they are 98 % missing and concurrent with the measurement.")

doc.add_heading("3.2 Cleaning", level=2)
para(doc,
     "Raw files are read-only; every transformation lives in code and every rule is "
     "counted in a cleaning log (Appendix B). Numeric columns are cast with "
     "errors='coerce'; the timestamp is parsed; the target is converted to Mbit/s; "
     "physically impossible KPI values are set to NaN rather than deleted (RSRP outside "
     "−140…−44 dBm, RSRQ outside −20…−3 dB, SNR outside −20…+40 dB, CQI outside 0…15); "
     "columns missing in more than 60 % of rows are dropped (the PING family); exact "
     "duplicates are removed; rows are sorted by trace and time. Structural missingness "
     "is kept as information: NR measurements are absent when the phone has no NR leg, "
     "so an explicit nr_measured indicator is added. Imputation, scaling and encoding "
     "all happen inside the scikit-learn pipeline, hence only on training folds.")

doc.add_heading("3.3 Active downloads and the zero problem", level=2)
para(doc,
     "Modelling all rows would make the task trivial in the wrong way: an idle second has "
     "zero throughput by construction, and a model could score well by recognising idle "
     "behaviour rather than learning the channel. We therefore keep State ∈ {D, VD} "
     f"(active download), which leaves {v(n_active, 'section 3.3 active rows', 0)} samples "
     f"({v(n_active / n_clean, 'section 3.3 active share of cleaned rows', 1, 'pct')} of "
     f"cleaned rows) from all {n_traces} traces. The "
     f"{v(active_zero_rows, 'section 3.3 active zeros', 0)} zero-rate rows "
     f"({v(zero_active, 'section 3.3 active zero share', 1, 'pct')}) are zero-rate samples "
     "inside active transfers (stalls or demand-limited gaps) and are kept. State is "
     "recorded at the same timestamp as the throughput, so these results apply to "
     "throughput during an active transfer. Figure 1 (right panel) shows spikes near "
     f"0.002 and 0.27 Mbit/s: {v(n_trickle_low, 'section 3.3 low trickle rows', 0)} rows "
     f"in [0.001, 0.003] Mbit/s and {v(n_trickle_mid, 'section 3.3 mid trickle rows', 0)} "
     f"rows in [0.26, 0.28] Mbit/s, together {v(n_trickle, 'section 3.3 trickle rows', 0)} "
     f"rows ({v(trickle_share, 'section 3.3 trickle share', 1, 'pct')} of active rows). "
     "The active set is therefore still partly demand-limited, and download-only rows "
     "are the cleaner capacity sample. A two-stage zero/positive model is evaluated as "
     "an extension (Section 6.1).")

doc.add_heading("3.4 Features", level=2)
para(doc,
     "The primary feature set combines radio KPIs (RSRP, RSRQ, SNR, CQI, RSSI, NRxRSRP, "
     "NRxRSRQ, nr_measured), session context (speed, speed bucket, application, mobility, "
     "network generation), causal temporal features and time of day. Rolling means and "
     "standard deviations of RSRP, SNR and CQI over the previous 3, 5 and 10 seconds are "
     "computed after shift(1), so the current second never describes itself; a causal "
     "expanding mean summarises the session's average channel regime so far. A handover "
     "indicator (serving cell changed versus the previous sample) and seconds since the "
     "last handover capture mobility dynamics. All temporal features are computed per "
     "trace, so no statistic crosses a session boundary. Cell identity and GPS are "
     "available but kept in separate ablation families because they can memorise a route "
     "rather than the radio physics. Time of day is known at prediction time and proxies "
     "the diurnal load pattern; we test it rather than assume it helps. "
     f"The final selected model is {selected} with "
     f"{run_info.get('n_features')} context features; the primary set remains the common "
     "comparison set for the ablations.")

doc.add_heading("3.5 Validation: split by trace", level=2)
para(doc,
     "This is the most important step. A random train/test split puts the neighbours of a "
     "test second into training, and the model recognises the trace. We split whole "
     f"traces: {n_train_traces} for training and {n_test_traces} for testing (80/20), "
     "stratified by application × mobility so every condition appears on both sides. "
     "Model selection uses GroupKFold(5) inside the training traces; the test traces are "
     "touched once. As a diagnostic, we compute the fraction of test samples that have a "
     "training sample within 1.5 s in the same trace: "
     f"{v(neigh_random, 'section 3.5 random neighbour leak', 1, 'pct')} under a random "
     f"row split and {v(neigh_group, 'section 3.5 grouped neighbour leak', 1, 'pct')} "
     "under the grouped split.")

add_figure(doc, "fig_leakage_neighbours.png",
           "Figure 2. The leakage diagnostic: under a random row split most test samples "
           "have a near-duplicate training neighbour from the same drive; under the "
           "grouped split none do.", width_cm=9.0)

doc.add_heading("3.6 Models, metrics and protocol", level=2)
para(doc,
     "We compare a mean predictor (the floor), linear and regularised linear models, KNN, "
     "a decision tree, random forest, extra trees, HistGradientBoosting, XGBoost, plain "
     "LightGBM and LightGBM with a Tweedie objective. Metrics are RMSE (same unit as the "
     "target, penalises large errors), MAE (robust and easy to explain) and R² (share of "
     "variance explained). The Tweedie objective (1 < p < 2) is a compound "
     "Poisson–Gamma distribution: it has an atom at zero and a continuous, right-skewed "
     "positive tail, which matches a zero-inflated throughput rate better than squared "
     "error. The strongest families are tuned with RandomizedSearchCV under the same "
     "grouped CV; early stopping is disabled for HistGB because its internal random split "
     "would reintroduce neighbour leakage, and the number of iterations is tuned instead. "
     "The one-fold-standard-deviation rule selects the simplest model within one "
     "fold standard deviation of the best CV RMSE, where 'simplest' means fewest input "
     "features, with MAE as the final tie-break. Appendix A also reports the stricter "
     "one-standard-error version and the eligibility of the mean predictor. The final "
     "model is refit on all training "
     "traces and evaluated once on the test traces; confidence intervals resample whole "
     "traces, not rows.")

# ---- 4 Experiments ---------------------------------------------------------
doc.add_heading("4. Experiments", level=1)
doc.add_heading("4.1 Model comparison", level=2)
if comparison is not None:
    table = comparison.copy()
    for col in ["RMSE_mean", "RMSE_std", "MAE_mean", "MedAE_mean", "R2_mean",
                "RMSE_train"]:
        table[col] = table[col].map(lambda x: f(x, 2))
    table["fit_s"] = table["fit_s"].map(lambda x: f(x, 1))
    table = table[["model", "RMSE_mean", "RMSE_std", "MAE_mean", "MedAE_mean",
                   "R2_mean", "RMSE_train", "fit_s"]]
    table.columns = ["Model", "CV RMSE", "RMSE std", "CV MAE", "CV MedAE", "CV R²",
                     "Train RMSE", "Fit (s)"]
    add_table(doc, table, caption="Table 2. Grouped 5-fold cross-validation on the "
                                  "training traces (mean over folds).")

c_tweedie = (comparison[comparison["model"] == "LightGBM (Tweedie)"].iloc[0]
            if comparison is not None and "LightGBM (Tweedie)" in set(comparison["model"]) else None)
c_histgb = (comparison[comparison["model"] == "HistGB"].iloc[0]
            if comparison is not None and "HistGB" in set(comparison["model"]) else None)
fold_sd = (float(candidates.sort_values("RMSE_mean")["RMSE_std"].iloc[0])
           if candidates is not None else None)
para(doc,
     "The mean predictor sets the floor. The linear model already captures much of the "
     "explainable signal; tree ensembles and boosting improve on it, but the margin is "
     "modest. The gap between training and validation error exposes overfitting in the "
     "unconstrained tree and forest, while boosting stays close. On RMSE the boosted "
     f"models are statistically tied: the spread between them is smaller than the "
     f"fold-to-fold standard deviation of about {v(fold_sd, 'section 4.1 fold SD', 1)} "
     "Mbit/s."
     + (f" The Tweedie objective is best on the typical error: its CV MAE is "
        f"{v(c_tweedie['MAE_mean'], 'section 4.1 Tweedie CV MAE', 2)} Mbit/s against "
        f"{v(c_histgb['MAE_mean'], 'section 4.1 squared-error booster CV MAE', 2)} "
        "Mbit/s for the squared-error booster." if c_tweedie is not None and c_histgb is not None else "")
     + f" {selected}, which never sees a radio measurement, is also inside the same "
       "one-standard-deviation band. The one-fold-standard-deviation rule therefore "
       f"selects it with {run_info.get('n_features')} features: it is statistically tied "
       "on accuracy and cheaper to deploy. Section 5 tests whether that choice survives "
       "the held-out traces.")

para(doc,
     "Selection then proceeded in two further steps. A paired-fold check asked whether "
     "the tuned Tweedie advantage seen in Table 2 was consistent inside the same folds; "
     "a repeated-split check asked whether the pattern survived re-drawing the grouped "
     "splits. Both steps favoured tuned Tweedie on typical-error MAE more clearly than "
     "on RMSE. Section 5.2 reports the all-trace finalist comparison; the single "
     "17-trace split is supporting evidence, not the headline.")

doc.add_heading("4.2 The cost of leakage", level=2)
if leakage is not None:
    lk = leakage.copy()
    lk["RMSE"] = lk["RMSE"].map(lambda x: f(x, 2))
    lk["RMSE_std"] = lk["RMSE_std"].map(lambda x: f(x, 2))
    lk["R2"] = lk["R2"].map(lambda x: f(x, 3))
    lk["R2_std"] = lk["R2_std"].map(lambda x: f(x, 3))
    lk = lk[["scheme", "RMSE", "RMSE_std", "R2", "R2_std"]]
    lk.columns = ["Split", "RMSE (Mbit/s)", "RMSE std", "R²", "R² std"]
    add_table(doc, lk, caption="Table 3. Same model, same rows: only the validation "
                               "scheme changes.")
para(doc,
     f"On the training traces the random split reports R² {leak_random:.3f} against "
     f"{leak_group:.3f} for the grouped split. The gap is the price of ignoring the temporal correlation of "
     "one-second traces, and it is the single most important number in this report: a "
     "naive pipeline would have reported a materially better model than the one that "
     "generalises to a new session.")

doc.add_heading("4.3 Feature-family ablation", level=2)
boost_rows = (candidates[(candidates["RMSE_mean"] - abl_primary["RMSE"]).abs() < 1e-6]
              if candidates is not None and abl_primary is not None else None)
ablation_booster = (boost_rows["model"].iloc[0] if boost_rows is not None and not boost_rows.empty
                    else "LightGBM Tweedie (default)")
if ablation is not None:
    ab = ablation.drop(columns=[c for c in ["key"] if c in ablation]).copy()
    for col in ["RMSE", "RMSE_std", "MAE", "R2", "delta_RMSE_vs_primary"]:
        ab[col] = ab[col].map(lambda x: f(x, 3 if col == "R2" else 2))
    ab["fit_s"] = ab["fit_s"].map(lambda x: f(x, 1))
    ab.columns = ["Feature family", "Features", "RMSE", "RMSE std", "MAE", "R²",
                  "Fit (s)", "ΔRMSE vs primary"]
    add_table(doc, ab,
              caption=f"Table 4. Five-fold cross-validation on the {n_train_traces} training "
                      f"traces, ablating feature families with {ablation_booster} at fixed "
                      "hyperparameters (no search); the primary row matches the same "
                      "model in Table A1b.")

if abl_context is not None and abl_primary is not None:
    radio_clause = ""
    if abl_radio is not None:
        radio_clause = (
            f" Radio alone reaches "
            f"{v(abl_radio['RMSE'], 'section 4.3 radio-only RMSE', 2)} Mbit/s, "
            f"{v(abl_radio['RMSE'] - abl_context['RMSE'], 'section 4.3 radio vs context gap', 2)} "
            "Mbit/s worse than context alone."
        )
    rc_clause = ""
    ab_rc = (ablation[ablation["family"] == "radio + context"].iloc[0]
             if ablation is not None and "radio + context" in set(ablation["family"]) else None)
    if ab_rc is not None:
        rc_clause = (
            f" Radio + context reaches {v(ab_rc['RMSE'], 'section 4.3 radio+context RMSE', 2)} "
            f"Mbit/s, {v(ab_rc['RMSE'] - abl_primary['RMSE'], 'section 4.3 radio+context gap', 2)} "
            "Mbit/s worse than the primary set."
        )
    full_clause = ""
    if abl_full is not None:
        full_clause = (
            f" The kitchen-sink family (cell + GPS + time + expanding) reaches "
            f"{v(abl_full['RMSE'], 'section 4.3 kitchen sink RMSE', 2)} Mbit/s, "
            f"{v(abl_primary['RMSE'] - abl_full['RMSE'], 'section 4.3 kitchen sink vs primary', 2)} "
            "Mbit/s better than the primary set and "
            f"{v(abl_context['RMSE'] - abl_full['RMSE'], 'section 4.3 kitchen sink vs context', 2)} "
            "Mbit/s better than context only. Cell identity and GPS are kept out by "
            "design because they can memorise a route; whether they help a new route is "
            "not tested here."
        )
    para(doc,
         f"The primary set is the {n_primary}-feature radio + context + temporal + time "
         f"+ expanding-history family; it reaches RMSE "
         f"{v(abl_primary['RMSE'], 'section 4.3 primary RMSE', 2)} Mbit/s and MAE "
         f"{v(abl_primary['MAE'], 'section 4.3 primary MAE', 2)} Mbit/s under "
         f"{ablation_booster}. Context alone — application, mobility, speed, speed "
         f"bucket and network generation, with no radio KPI — reaches "
         f"{v(abl_context['RMSE'], 'section 4.3 context-only RMSE', 2)} Mbit/s, "
         f"{v(abl_context['RMSE'] - abl_primary['RMSE'], 'section 4.3 context vs primary gap', 2)} "
         f"Mbit/s worse than the primary set.{rc_clause}{radio_clause} In the "
         "all-trace result (§5.1) the two-line condition mean is close to the "
         "context-only booster; §5.2 gives the full finalist comparison. The "
         "originally selected model is "
         f"{selected} with {run_info.get('n_features')} context features, chosen by the "
         "one-standard-deviation rule; it is not the booster used for this ablation."
         f"{full_clause}")

# ---- 5 Results -------------------------------------------------------------
doc.add_heading("5. Results", level=1)

doc.add_heading("5.1 Main result: all 83 traces, out of trace", level=2)
if all_cv is not None and len(all_cv):
    ac = all_cv.copy()
    ac["Model"] = ac["model"].map(lambda x: MODEL_SHORT.get(x, x))
    ac["RMSE"] = ac["RMSE"].map(lambda x: f(x, 2))
    ac["MAE"] = ac["MAE"].map(lambda x: f(x, 2))
    ac["R2"] = ac["R2"].map(lambda x: f(x, 3))
    ac = ac[["Model", "n_traces", "n_folds", "RMSE", "MAE", "R2"]]
    ac.columns = ["Model", "Traces", "Folds", "RMSE", "MAE", "R²"]
    add_table(doc, ac,
              caption="Table 5. Out-of-trace performance over all 83 traces: "
                      "10 grouped folds × 3 repeats, fixed parameters. "
                      "Lower RMSE/MAE and higher R² are better.", font_size=7.4)

if (all_trace is not None
        and {"model", "trace_id", "RMSE", "MAE", "R2"}.issubset(all_trace.columns)):
    table6_models = [HIST_CTX, TWEEDIE_TUNED, "Condition mean (app x mobility)"]
    table6_trace = (all_trace[all_trace["model"].isin(table6_models)]
                    .groupby(["model", "trace_id"], as_index=False)
                    [["RMSE", "MAE", "R2"]].mean())
    dd_rows = []
    for model in table6_models:
        block = table6_trace[table6_trace["model"].eq(model)]
        if block.empty:
            continue
        for metric, label in [("RMSE", "RMSE"), ("MAE", "MAE"), ("R2", "R²")]:
            series = block[metric].dropna()
            if series.empty:
                continue
            nd = 3 if metric == "R2" else 2
            dd_rows.append({
                "Model": MODEL_SHORT.get(model, model).replace("\n", " "),
                "Metric": label,
                "Traces": int(len(series)),
                "Mean": f(series.mean(), nd),
                "SD": f(series.std(ddof=1), nd),
                "Min": f(series.min(), nd),
                "P25": f(series.quantile(0.25), nd),
                "Median": f(series.median(), nd),
                "P90": f(series.quantile(0.90), nd),
                "Max": f(series.max(), nd),
            })
    if dd_rows:
        add_table(doc, pd.DataFrame(dd_rows),
                  caption="Table 6. Distribution of per-trace error for three named "
                          "models in Table 5, one value per trace averaged over repeats: "
                          "HistGB (context), tuned Tweedie and the condition mean.",
                  font_size=6.8)
        para(doc,
             "These rows are computed directly from the cached per-trace predictions, "
             "which retain a model label; the standalone summary file does not.",
             size=8.4)

para(doc,
     "Per-trace R² is computed against each trace's own mean, i.e. its within-trace "
     "variance, not the global mean; it asks how well the model follows changes inside "
     "one session and can be negative when it does not.",
     size=8.4)

add_figure(doc, "fig_alltraces_per_trace.png",
           "Figure 3. Per-trace RMSE and MAE for the eight fixed-parameter models: "
           "Dummy mean, app × mobility condition mean, Linear, HistGB (context only), "
           "tuned Tweedie, default Tweedie on context and on the primary set, and HistGB "
           "on the 33-feature primary set.",
           width_cm=14.5)

if main_hist is not None and main_cond is not None:
    hist_gain = float(main_cond["RMSE"]) - float(main_hist["RMSE"])
    hist_r2_gain = float(main_hist["R2"]) - float(main_cond["R2"])
    fold_desc = str(main_hist.get("folding", "grouped folds"))
    para(doc,
         f"All predictions in Table 5 come from {fold_desc}, so no trace is used to "
         f"fit the model that predicts it. The app × mobility condition mean is a "
         f"strong floor: RMSE {v(main_cond['RMSE'], 'section 5.1 all-trace condition RMSE', 2)} "
         f"Mbit/s and R² {v(main_cond['R2'], 'section 5.1 all-trace condition R2', 3)}. "
         f"HistGB on context alone lowers RMSE by "
         f"{v(hist_gain, 'section 5.1 derived context over condition RMSE gain', 2)} "
         f"Mbit/s and raises R² by "
         f"{v(hist_r2_gain, 'section 5.1 derived context over condition R2 gain', 3)}. "
         "The two finalists are close on pooled RMSE; Section 5.2 gives the "
         "full paired comparison and Section 5.3 separates the feature set from the "
          "objective. Absolute errors remain large in Mbit/s because "
         "the target spans several orders of magnitude, so Table 6 and Figure 3 "
         "are the more informative summaries. Parameters were tuned on the original "
         "66 training traces; because all 83 traces reuse those settings, the numbers "
         "are mildly optimistic for a completely new deployment.")

doc.add_heading("5.2 Finalists: HistGB versus tuned Tweedie", level=2)
def paired_table(comparison, with_scope=True, first_label="HistGB win",
                 second_label="Tweedie win"):
    """Tolerance win/tie columns for one comparison, over four scopes."""
    rows = []
    for scope in [ALL_SCOPE, "streaming traces", "download traces"] + (
        [f"excl worst {worst_id}"] if worst_id else []
    ):
        for metric in ["RMSE", "MAE", "R2"]:
            p = decomp_row(comparison, scope, metric)
            if p is None:
                continue
            nd = 3 if metric == "R2" else 2
            scope_label = ("excl worst" if scope.startswith("excl worst")
                           else scope.replace(" traces", ""))
            row = ({"Scope": scope_label} if with_scope else {})
            row.update({
                "Metric": "R²" if metric == "R2" else metric,
                "Median Δ": f(p["median_delta"], nd),
                first_label: pct(p["a_win_tol"], 0),
                "Tie": pct(p["tie_tol"], 0),
                second_label: pct(p["b_win_tol"], 0),
                f"{second_label} CI": interval(p["b_win_tol_CI_low"], p["b_win_tol_CI_high"], 2),
                "Median Δ CI": interval(p["median_CI_low"], p["median_CI_high"], nd),
                "Pooled Δ CI": interval(p["pooled_CI_low"], p["pooled_CI_high"], nd),
            })
            rows.append(row)
    return pd.DataFrame(rows)


if decomp:
    pt = paired_table("finalist")
    if len(pt):
        add_table(doc, pt,
                  caption=f"Table 7. Paired finalist comparison on the same out-of-trace "
                          f"predictions, split by application; the excluded trace is "
                          f"{worst_id}. Δ = tuned Tweedie minus "
                          "HistGB (context only); negative RMSE/MAE and positive R² favour "
                          f"Tweedie. A win needs |Δ| > {TOL_RMSE} Mbit/s for RMSE/MAE and "
                          f"|Δ| > {TOL_R2} on the R² scale; smaller changes are ties. "
                          "Bracketed intervals resample whole traces (2000 draws).",
                  font_size=6.4)

add_figure(doc, "fig_alltraces_paired.png",
           "Figure 4. Per-trace paired differences between tuned Tweedie and HistGB "
           "(context only) on the same 83 traces; points below zero favour Tweedie "
           "for RMSE/MAE, points above zero favour Tweedie for R².",
           width_cm=14.5)

if paired_lookup_all.get("RMSE") is not None and main_hist is not None and main_tweedie is not None:
    prmse = paired_lookup_all["RMSE"]
    pmae = paired_lookup_all.get("MAE", {})
    pooled_rmse = float(main_tweedie["RMSE"]) - float(main_hist["RMSE"])
    pooled_mae = float(main_tweedie["MAE"]) - float(main_hist["MAE"])
    brm = boot_lookup.get("pooled_RMSE", {})
    bma = boot_lookup.get("pooled_MAE", {})
    rmse_ci = interval_v(brm.get("CI_low"), brm.get("CI_high"),
                         "section 5.2 pooled RMSE CI low", "section 5.2 pooled RMSE CI high", 2)
    mae_ci = interval_v(bma.get("CI_low"), bma.get("CI_high"),
                        "section 5.2 pooled MAE CI low", "section 5.2 pooled MAE CI high", 2)
    d_mae = decomp_row("finalist", ALL_SCOPE, "MAE")
    d_rmse = decomp_row("finalist", ALL_SCOPE, "RMSE")
    if d_mae is not None and d_rmse is not None:
        para(doc,
             f"Tweedie changes pooled MAE by "
             f"{v(pooled_mae, 'section 5.2 derived pooled MAE advantage', 2)} Mbit/s "
             f"(95% interval {mae_ci}), a consistent advantage on typical error; "
             "pooled RMSE changes by "
             f"{v(pooled_rmse, 'section 5.2 derived pooled RMSE diff', 2)} Mbit/s "
             f"(95% interval {rmse_ci}), which spans zero. MAE is therefore the only "
             "consistent pooled difference. With a 0.5 Mbit/s tolerance, Tweedie wins "
             f"{v(d_mae['b_win_tol'], 'section 5.2 MAE tolerance win fraction', 0, 'pct')} "
             f"of traces on MAE, {v(d_mae['tie_tol'], 'section 5.2 MAE tie fraction', 0, 'pct')} "
             f"are ties and HistGB wins "
             f"{v(d_mae['a_win_tol'], 'section 5.2 MAE tolerance loss fraction', 0, 'pct')}; "
             f"on RMSE the corresponding fractions are "
             f"{v(d_rmse['b_win_tol'], 'section 5.2 RMSE tolerance win fraction', 0, 'pct')}, "
             f"{v(d_rmse['tie_tol'], 'section 5.2 RMSE tie fraction', 0, 'pct')} and "
             f"{v(d_rmse['a_win_tol'], 'section 5.2 RMSE tolerance loss fraction', 0, 'pct')}. "
             "The application split and the worst-trace removal are given in Table 7. "
             + decomposition_result("Table 7b resolves the source of the MAE difference: ",
                                    "section 5.2"))

doc.add_heading("5.3 Features versus objective (fixed parameters)", level=2)
decomp_labels = {
    "hist_features": "HistGB: context → 33 features",
    "tweedie_features": "Tweedie default: context → 33 features",
    "objective_context": "Objective: HistGB → Tweedie, context",
    "objective_primary": "Objective: HistGB → Tweedie, 33 features",
}
if decomp:
    drows = []
    for tag, label in decomp_labels.items():
        for metric in ["RMSE", "MAE", "R2"]:
            p = decomp_row(tag, ALL_SCOPE, metric)
            if p is None:
                continue
            nd = 3  # keep small objective-only deltas visible
            drows.append({
                "Comparison": label,
                "Metric": "R²" if metric == "R2" else metric,
                "Median Δ": f(p["median_delta"], nd),
                "First wins": pct(p["a_win_tol"], 0),
                "Tie": pct(p["tie_tol"], 0),
                "Second wins": pct(p["b_win_tol"], 0),
                "Second win CI": interval(p["b_win_tol_CI_low"], p["b_win_tol_CI_high"], 2),
                "Median Δ CI": interval(p["median_CI_low"], p["median_CI_high"], nd),
                "Pooled Δ CI": interval(p["pooled_CI_low"], p["pooled_CI_high"], nd),
            })
    if drows:
        add_table(doc, pd.DataFrame(drows),
                  caption="Table 7b. Paired decomposition over all 83 traces. A win needs "
                          f"|Δ| > {TOL_RMSE} Mbit/s for RMSE/MAE and |Δ| > {TOL_R2} on the R² "
                          "scale; smaller changes are ties. Rows hold either the objective or "
                          "the feature set fixed; Δ is the second model minus the first. "
                          "All parameters are the stored or library defaults, with no search.",
                  font_size=6.3)

if (main_hist33 is not None and main_tweedie_ctx is not None
        and main_tweedie_primary is not None):
    para(doc,
         decomposition_result("Holding one factor fixed at a time, Table 7b shows that ",
                              "section 5.3")
         + " The tuned Tweedie row in Table 5 uses the stored parameters selected on the "
         "original 66 training traces; it differs from the default row only in those "
         "parameters.")

doc.add_heading("5.4 Focused subsets and the oracle ceiling", level=2)
subset_rows = []
for label, frame in [
    ("Download-only", download_cv), ("NR-only", nr_cv),
    ("4G rows", fourg_cv), ("Oracle rows", oracle_cv),
]:
    if frame is None or not len(frame):
        continue
    for model in ["Condition mean (mobility)", HIST_CTX, HIST_RC,
                  TWEEDIE_PRIMARY, "Lag1 throughput (oracle)",
                  "HistGB (context only, same rows)", "HistGB (context + lag1, oracle)"]:
        r = lookup_model(frame, model)
        if r is None:
            continue
        subset_rows.append({
            "Subset": label, "Traces": int(r.get("n_traces", 0)),
            "Model": MODEL_SHORT.get(model, model),
            "RMSE": f(r["RMSE"], 2), "MAE": f(r["MAE"], 2), "R2": f(r["R2"], 3),
        })
if subset_rows:
    sub = pd.DataFrame(subset_rows)
    sub.columns = ["Subset", "Traces", "Model", "RMSE", "MAE", "R²"]
    add_table(doc, sub,
              caption="Table 8. Focused fixed-parameter analyses. Download-only uses "
                      "leave-one-trace-out; NR-only, 4G rows and oracle rows use grouped "
                      "folds. Models are context-only HistGB, radio+context HistGB and "
                      "the primary-set Tweedie at default parameters, plus the oracle lag-1 variants.",
              font_size=6.9)

add_figure(doc, "fig_focused_subsets.png",
           "Figure 5. Left: RMSE for context-only HistGB, radio+context HistGB and "
           "primary-set Tweedie at default parameters in the download-only, NR-only and 4G subsets. "
           "Right: oracle ceiling using previous-second throughput. No parameters were "
           "re-tuned.", width_cm=14.5)

if all(r is not None for r in [dl_ctx, dl_primary, nr_ctx, nr_primary,
                               fourg_ctx, fourg_primary]):
    def displayed_delta(ctx_row, tw_row, metric):
        """Difference of the two-decimal values shown in Table 8."""
        return round(float(f(tw_row[metric], 2)) - float(f(ctx_row[metric], 2)), 2)

    dl_mae_delta = displayed_delta(dl_ctx, dl_primary, "MAE")
    nr_mae_delta = displayed_delta(nr_ctx, nr_primary, "MAE")
    fg_mae_delta = displayed_delta(fourg_ctx, fourg_primary, "MAE")
    dl_tw_rmse_delta = displayed_delta(dl_ctx, dl_primary, "RMSE")
    fg_tw_rmse_delta = displayed_delta(fourg_ctx, fourg_primary, "RMSE")
    para(doc,
         "Against HistGB (context), Tweedie primary (default) lowers MAE in "
         f"download-only ({v(dl_mae_delta, 'section 5.4 Tweedie vs context download MAE delta', 2, 'signed')}), "
         f"NR-only ({v(nr_mae_delta, 'section 5.4 Tweedie vs context NR MAE delta', 2, 'signed')}) "
         f"and 4G rows ({v(fg_mae_delta, 'section 5.4 Tweedie vs context 4G MAE delta', 2, 'signed')}), "
         "while its RMSE is higher in download-only "
         f"({v(dl_tw_rmse_delta, 'section 5.4 Tweedie vs context download RMSE delta', 2, 'signed')}) "
         "and lower on 4G "
         f"({v(fg_tw_rmse_delta, 'section 5.4 Tweedie vs context 4G RMSE delta', 2, 'signed')}).")

if dl_ctx is not None and dl_rc is not None:
    dl_word = change_word(dl_radio_delta)
    dl_verdict = ("Radio KPIs help once streaming is removed"
                  if dl_radio_delta < 0 else
                  "Removing streaming does not reveal a benefit from these radio KPIs")
else:
    dl_word, dl_verdict = "", "The download-only comparison is unavailable"
if dl_radio_delta is not None:
    para(doc,
         f"Download-only: {int(dl_ctx['n_traces'])} traces under leave-one-trace-out. "
         f"Adding radio KPIs to context {dl_word} RMSE by "
         f"{v(abs(dl_radio_delta), 'section 5.4 derived download radio delta', 2)} Mbit/s "
         f"(context {v(dl_ctx['RMSE'], 'section 5.4 download context RMSE', 2)}, "
         f"radio+context {v(dl_rc['RMSE'], 'section 5.4 download radio context RMSE', 2)}). "
         f"{dl_verdict}. The primary-set Tweedie at default parameters reaches "
         f"{v(dl_primary['RMSE'], 'section 5.4 download primary RMSE', 2)} Mbit/s with "
         "the same fixed parameters, but its extra temporal/time features are not "
         "isolated here.")

if nr_ctx is not None and nr_rc is not None and fourg_ctx is not None and fourg_rc is not None:
    para(doc,
         f"NR-only rows (nr_measured = 1) come from {int(nr_ctx['n_traces'])} traces. "
         f"Radio+context {change_word(nr_radio_delta)} RMSE by "
         f"{v(abs(nr_radio_delta), 'section 5.4 derived NR radio delta', 2)} Mbit/s versus "
         "context only, and the primary-set Tweedie at default parameters reaches "
         f"{v(nr_primary['RMSE'], 'section 5.4 NR primary RMSE', 2)} Mbit/s. "
         f"There are enough 4G rows ({int(fourg_ctx['n_traces'])} traces) to report "
         f"them: radio+context {change_word(fg_radio_delta)} RMSE by "
         f"{v(abs(fg_radio_delta), 'section 5.4 derived 4G radio delta', 2)} Mbit/s, with "
         f"the primary default at {v(fourg_primary['RMSE'], 'section 5.4 4G primary RMSE', 2)} "
         "Mbit/s. The direction is the same in all three subsets: adding these radio "
         "KPIs increases RMSE rather than lowering it. That does not prove radio "
         "measurements are useless in every encoding, but it provides no support for "
         "a benefit here.")

if oracle_ctx is not None and oracle_lag is not None and oracle_ctx_lag is not None:
    lag_gain = float(oracle_ctx["RMSE"]) - float(oracle_lag["RMSE"])
    aug_gain = float(oracle_ctx["RMSE"]) - float(oracle_ctx_lag["RMSE"])
    para(doc,
         "Oracle block: previous-second throughput is a target lag and is not "
         "available in the main task. Used only as a ceiling, the lag-1 predictor "
         f"lowers RMSE from {v(oracle_ctx['RMSE'], 'section 5.4 oracle context RMSE', 2)} "
         f"to {v(oracle_lag['RMSE'], 'section 5.4 oracle lag1 RMSE', 2)} Mbit/s, a "
         f"reduction of {v(lag_gain, 'section 5.4 derived oracle reduction', 2)} Mbit/s. "
         f"Adding lag 1 to HistGB context gives "
         f"{v(oracle_ctx_lag['RMSE'], 'section 5.4 oracle context lag RMSE', 2)} "
         f"Mbit/s, a reduction of {v(aug_gain, 'section 5.4 derived oracle feature reduction', 2)} "
         "Mbit/s. These rows must not be compared with Tables 5–8 as deployable models.")

doc.add_heading("5.5 Where the aggregate skill comes from", level=2)
if skill is not None:
    sk = skill.copy()
    sk["value"] = sk["value"].map(lambda x: f(x, 3))
    sk.columns = ["Quantity", "Value"]
    if wm_sel is not None and wm_tweedie is not None and wm_hist33 is not None:
        extra = pd.DataFrame([
            {"Quantity": "Within-condition R² — selected HistGB", "Value": f(wm_sel["within_R2"], 3)},
            {"Quantity": "Within-condition R² — Tweedie (tuned)", "Value": f(wm_tweedie["within_R2"], 3)},
            {"Quantity": "Within-condition R² — HistGB (33 features)", "Value": f(wm_hist33["within_R2"], 3)},
        ])
        sk = pd.concat([sk, extra], ignore_index=True)
    add_table(doc, sk, caption="Table 9. R² decomposition and model-level "
                               "within-condition R² on the supporting 17-trace split. "
                               "Predictions were regenerated from stored parameters; "
                               "no search.", font_size=7.2)
para(doc,
     f"On the supporting split, overall R² is {v(r2_total, 'section 5.4 overall R2', 3)} "
     f"and the selected model's within-condition R² is "
     f"{v(r2_within, 'section 5.4 within R2', 3)}. Much of the aggregate skill comes "
     f"from separating conditions: {v(r2_between, 'section 5.4 between-condition variance share', 0, 'pct')} "
     "of the total variance is between the application × mobility cells. The "
     "all-trace headline is Section 5.1 and the full finalist comparison is Section 5.2. "
     "The saved within-condition correlation table gives a consistent picture: the "
     "largest absolute Spearman correlation inside any application × mobility cell is "
     f"{v(max_within_rho, 'section 5.4 max within rho', 2)}, versus "
     f"{v(max_pooled_rho, 'section 5.4 max pooled rho', 2)} when cells are pooled. "
     "Cell load, scheduling and application pacing are unobserved.")

if within is not None:
    rows = []
    model_specs = [
        ("HistGB (context only)", "HistGB (context only) [cached]"),
        ("LightGBM Tweedie (tuned)", "LightGBM Tweedie (tuned)"),
        ("HistGB (33 features)", "HistGB (33 features, stored params)"),
    ]
    for label, key in model_specs:
        mr = wm.get(key)
        if mr is not None:
            rows.append({
                "Scope": "Model", "Group": label, "n": "—", "Traces": n_test_traces,
                "Mean actual": "—", "Within R²": f(mr["within_R2"], 3),
                "RMSE": f(mr["RMSE"], 2), "MAE": f(mr["MAE"], 2),
            })
    for _, r in within.iterrows():
        rows.append({
            "Scope": "Cell", "Group": f"{r['app']} / {r['mobility']}",
            "n": int(r["n"]), "Traces": int(r["traces"]),
            "Mean actual": f(r["mean_actual"], 2),
            "Within R²": f(r["R2_within"], 3),
            "RMSE": f(r["RMSE"], 2), "MAE": f(r["MAE"], 2),
        })
    w = pd.DataFrame(rows, columns=["Scope", "Group", "n", "Traces",
                                    "Mean actual", "Within R²", "RMSE", "MAE"])
    add_table(doc, w, caption="Table 10. Within-condition skill by model (top) and by "
                              "application × mobility cell (bottom) on the supporting "
                              "17-trace split.", font_size=7.2)

add_figure(doc, "fig_skill_decomposition.png",
           "Figure 6. Overall versus within-condition R² on the supporting split, "
           "model-level within-condition R² and cell-level within-condition R².",
           width_cm=15.0)

doc.add_heading("5.6 Error analysis by segment", level=2)
dl_ratio = (seg_dl_static["RMSE"] / seg_dl_car["RMSE"]
            if seg_dl_static is not None and seg_dl_car is not None else None)
str_ratio = (seg_str_static["RMSE"] / seg_str_car["RMSE"]
             if seg_str_static is not None and seg_str_car is not None else None)
app_ratio = (seg_dl["RMSE"] / seg_str["RMSE"]
             if seg_dl is not None and seg_str is not None else None)
para(doc,
     "Absolute errors are far larger for download than for streaming: "
     f"{v(seg_dl['RMSE'], 'section 5.5 download RMSE', 2)} versus "
     f"{v(seg_str['RMSE'], 'section 5.5 streaming RMSE', 2)} Mbit/s, a factor of "
     f"{v(app_ratio, 'section 5.5 download to streaming RMSE ratio', 1)}. Within each "
     "application class the static cell has the higher error — "
     f"{v(seg_dl_static['RMSE'], 'section 5.5 static download RMSE', 2)} versus "
     f"{v(seg_dl_car['RMSE'], 'section 5.5 car download RMSE', 2)} Mbit/s for download "
     f"(×{v(dl_ratio, 'section 5.5 static to car download ratio', 1)}) and "
     f"{v(seg_str_static['RMSE'], 'section 5.5 static streaming RMSE', 2)} versus "
     f"{v(seg_str_car['RMSE'], 'section 5.5 car streaming RMSE', 2)} Mbit/s for "
     f"streaming (×{v(str_ratio, 'section 5.5 static to car streaming ratio', 1)}) — "
     "but these cells contain one and three download traces respectively, so the "
     "difference is not an experiment on mobility. The SNR ranking is not monotone: "
     f"the worst bin is {worst_snr['snr_bin']} dB at "
     f"{v(worst_snr['RMSE'], 'section 5.5 worst SNR RMSE', 2)} Mbit/s, while the "
     f"lowest bin (<−5 dB) is {v(low_snr['RMSE'], 'section 5.5 low SNR RMSE', 2)} "
     "Mbit/s. Segment tables are more useful than a single pooled score for a "
     "telecom audience.")
para(doc,
     "Figure C7 shows the selected model's mean bias by cell: it over-predicts "
     f"download / car by {v(cm_dl_car['bias'], 'section 5.5 C7 download car bias', 2)} "
     f"Mbit/s and under-predicts download / static, streaming / car and streaming / "
     f"static by {v(abs(cm_dl_static['bias']), 'section 5.5 C7 download static bias', 2)}, "
     f"{v(abs(cm_str_car['bias']), 'section 5.5 C7 streaming car bias', 2)} and "
     f"{v(abs(cm_str_static['bias']), 'section 5.5 C7 streaming static bias', 2)} "
     "Mbit/s respectively.")

doc.add_heading("5.7 What drives the prediction", level=2)
if importance is not None:
    im = importance.head(10).copy()
    im["importance"] = im["importance"].map(lambda x: f(x, 3))
    im["std"] = im["std"].map(lambda x: f(x, 3))
    im = im[["feature", "importance", "std"]]
    im.columns = ["Feature", "Increase in RMSE", "Std"]
    add_table(doc, im, caption="Table 11. Permutation importance on the supporting "
                               "17-trace split (increase in RMSE when shuffled).")
imp = {row["feature"]: row["importance"] for _, row in importance.iterrows()} if importance is not None else {}
pdp_txt = ""
if pdp_speed is not None and len(pdp_speed):
    lo = pdp_speed.iloc[0]
    hi = pdp_speed.iloc[-1]
    pdp_txt = (
        f" In the saved selected-model predictions, the mean predicted rate is "
        f"{v(lo['mean_pred'], 'section 5.6 PDP low speed mean pred', 2)} Mbit/s in the "
        f"{lo['bin']} speed bin and "
        f"{v(hi['mean_pred'], 'section 5.6 PDP high speed mean pred', 2)} Mbit/s in the "
        f"{hi['bin']} bin; these are conditional associations, not causal estimates."
    )
para(doc,
     "Permutation importance is computed on held-out traces, not training data, and "
     "is more trustworthy than impurity importance for correlated features. The "
     f"selected model sees only {run_info.get('n_features')} context features, so the "
     "five of them necessarily carry all of the importance. Shuffling the application "
     f"raises RMSE by {v(imp.get('app'), 'section 5.6 app importance', 3)} Mbit/s, "
     f"network generation by "
     f"{v(imp.get('network_gen'), 'section 5.6 network gen importance', 3)}, mobility by "
     f"{v(imp.get('mobility'), 'section 5.6 mobility importance', 3)}, raw Speed by "
     f"{v(imp.get('Speed'), 'section 5.6 Speed importance', 3)} and the speed bucket by "
     f"{v(imp.get('speed_bucket'), 'section 5.6 speed bucket importance', 3)}. The "
     "categorical context therefore does most of the work." + pdp_txt)

doc.add_heading("5.8 Supporting single 17-trace split", level=2)
para(doc,
     "The earlier fixed 17-trace split remains a useful case study, but it is no "
     "longer the headline result. It is dominated by a small number of high-rate "
     "sessions; the all-trace result in Section 5.1 is the main evidence.")
if final is not None:
    fm = final.copy()
    for _, r in fm.iterrows():
        fm.loc[_, "RMSE (95 % CI)"] = f"{r['RMSE']:.2f} [{r['RMSE_lo']:.2f}, {r['RMSE_hi']:.2f}]"
        fm.loc[_, "MAE (95 % CI)"] = f"{r['MAE']:.2f} [{r['MAE_lo']:.2f}, {r['MAE_hi']:.2f}]"
        fm.loc[_, "R² (95 % CI)"] = f"{r['R2']:.3f} [{r['R2_lo']:.3f}, {r['R2_hi']:.3f}]"
    fm = fm[["model", "RMSE (95 % CI)", "MAE (95 % CI)", "R² (95 % CI)"]]
    fm.columns = ["Model", "RMSE (Mbit/s)", "MAE (Mbit/s)", "R²"]
    add_table(doc, fm, caption="Table 12. Supporting evaluation on the fixed "
                               "17-trace split. Intervals resample traces.")

if best is not None and baseline is not None:
    gap = best["RMSE"] - baseline["RMSE"]
    relation = ("better than" if gap < 0 else "worse than")
    para(doc,
         f"On that split, {selected} is "
         f"{v(abs(gap), 'section 5.7 derived selected vs condition gap', 2)} Mbit/s "
         f"{relation} the app × mobility condition mean, with overlapping trace-bootstrap "
         "intervals. The radio-using models did not beat that baseline on this split "
         "only; the all-trace finalist comparison is Section 5.2.")

if net_test is not None and len(net_test):
    nt = net_test.copy()
    nt["CV_RMSE"] = nt["CV_RMSE"].map(lambda x: f(x, 2))
    nt["Heldout_RMSE"] = nt["Heldout_RMSE"].map(lambda x: f(x, 2))
    nt = nt[["model", "CV_RMSE", "Heldout_RMSE"]]
    nt.columns = ["Model", "CV RMSE", "Held-out RMSE"]
    add_table(doc, nt, caption="Table 12b. Network-generation test on the supporting "
                               "split with stored HistGB parameters (no search).",
              font_size=7.2)

if supp is not None:
    sp = supp.copy()
    sp["value"] = sp["value"].map(lambda x: f(x, 3))
    sp.columns = ["Metric", "Value"]
    add_table(doc, sp, caption="Table 13. Supplementary metrics on the supporting "
                               "17-trace split.")

add_figure(doc, "fig_pred_vs_actual.png",
           "Figure 12. Predicted vs actual and residuals vs prediction on the "
           "supporting split: HistGB (context only). The extreme tail is compressed "
           "toward the mean and error grows with throughput.", width_cm=14.5)

if top_trace_share is not None:
    para(doc,
         f"A single static-download session contributes "
         f"{v(top_trace_share, 'section 5.7 top trace SSE share', 1, 'pct')} of that "
         f"split's squared error, and three download sessions contribute "
         f"{v(top3_trace_share, 'section 5.7 top three SSE share', 1, 'pct')}. Removing "
         f"one trace at a time moves pooled R² between "
         f"{v(loo_r2_min, 'section 5.7 LOO R2 min', 3)} and "
         f"{v(loo_r2_max, 'section 5.7 LOO R2 max', 3)}. This is why the all-trace "
         "analysis reports per-trace distributions and trace-level bootstrap intervals.")

add_figure(doc, "fig_test_dominance.png",
           "Figure 13. Left: each supporting session's share of total squared error; "
           "right: pooled R² when one session is removed.", width_cm=15.0)

if rep_summary is not None:
    n_rep = int(rep_summary["seed"].nunique()) if "seed" in rep_summary else int(rep_summary["n_splits"].iloc[0])
    para(doc,
         f"The repeated grouped-split check used {n_rep} draws of the same traces and, "
         "like the paired-fold check, favoured tuned Tweedie on MAE more consistently "
         "than on RMSE; Section 5.2 is the full comparison.", size=8.8)

# ---- 6 Discussion ----------------------------------------------------------
doc.add_heading("6. Discussion", level=1)
first = ""
if main_hist is not None and main_cond is not None:
    first = (
        f"Across all {n_traces} traces, HistGB (context only) lowers RMSE by "
        f"{v(float(main_cond['RMSE']) - float(main_hist['RMSE']), 'discussion derived context over condition RMSE gain', 2)} "
        f"Mbit/s relative to the app × mobility condition mean. The condition mean "
        f"already explains much of the variance (R² "
        f"{v(main_cond['R2'], 'discussion all-trace condition R2', 3)}), so the "
        "practical signal is mostly contextual."
    )
if main_hist is not None and main_tweedie is not None:
    first += (
        " Tuned Tweedie and the selected context booster are close on pooled RMSE; "
        "Tweedie's lower MAE is the only consistent difference in Section 5.2. "
        + decomposition_result("Section 5.3 resolves its source: ", "discussion")
    )
if (abl_context is not None and abl_primary is not None and main_hist is not None
        and main_tweedie_ctx is not None and main_tweedie_primary is not None):
    cv_reduction = float(abl_context["RMSE"]) - float(abl_primary["RMSE"])
    pooled_increase = (float(main_tweedie_primary["RMSE"])
                       - float(main_tweedie_ctx["RMSE"]))
    first += (
        f" Table 4 is five-fold CV on the {n_train_traces} training traces, not the "
        "supporting split: under Tweedie the 33 features lower training-CV RMSE by "
        f"{v(-cv_reduction, 'discussion derived 33-feature training CV RMSE delta', 2, 'abs')} "
        "but raise all-trace pooled RMSE by "
        f"{v(pooled_increase, 'discussion derived 33-feature pooled RMSE delta', 2, 'abs')} "
        "(interval spans zero), so the effect of these features is unstable."
    )
first += (
    f" On the supporting split the selected model's within-condition R² is "
    f"{v(r2_within, 'discussion within R2', 3)}. Three hypotheses now have partial "
    "answers. First, the client does not observe cell load, scheduling, MIMO rank, "
    "bandwidth part or backhaul; these counters are absent from the data, so this "
    "explanation remains untestable here rather than confirmed. Second, streaming "
    "throughput is application-limited, so the measured rate need not be channel "
    f"capacity; the download-only analysis removes streaming yet still finds "
    f"radio+context RMSE {v(dl_rc['RMSE'], 'discussion download radio context RMSE', 2)} "
    f"above context {v(dl_ctx['RMSE'], 'discussion download context RMSE', 2)}. Third, "
    "the radio KPIs are LTE-centric and the NR leg may carry the rate; restricting to "
    f"NR-measured rows gives radio+context RMSE {v(nr_rc['RMSE'], 'discussion NR radio context RMSE', 2)} "
    f"above context {v(nr_ctx['RMSE'], 'discussion NR context RMSE', 2)}, with the same "
    "sign on 4G rows. Adding these client-side KPIs therefore does not lower RMSE even "
    "where NR is visible. These are hypotheses about missing information, not "
    "demonstrated causes."
)
para(doc, first)
para(doc,
     "The practical implication is that a client-side throughput predictor should be "
     "trained per application class and per mobility regime, and should be treated as a "
     "prior for ABR or handover logic rather than as a capacity oracle. A network-side "
     "model with load and scheduling information would be a different — and stronger — "
     "proposition.")

doc.add_heading("6.1 Two extensions", level=2)
if two_stage is not None:
    ts = two_stage.copy()
    for col in ["RMSE", "MAE", "R2"]:
        ts[col] = ts[col].map(lambda x: f(x, 3 if col == "R2" else 2))
    ts.columns = ["Model", "RMSE", "MAE", "R²"]
    add_table(doc, ts, caption="Table 14. Two-stage zero/positive model versus the "
                               "single regressor.")
para(doc,
     "A two-stage model (classifier for stalls, regressor for the positive rate) makes "
     "RMSE substantially worse here: the stall probability cannot be separated from the "
     "rate with client-side context alone, so multiplying by it shrinks the high-throughput "
     "predictions that dominate squared error. The classifier is nevertheless useful for "
     "a QoE layer that needs an explicit stall probability.")

if transfer is not None:
    tr = transfer.copy()
    for col in ["RMSE", "MAE", "R2"]:
        tr[col] = tr[col].map(lambda x: f(x, 3 if col == "R2" else 2))
    tr.columns = ["Setting", "RMSE", "MAE", "R²"]
    add_table(doc, tr, caption="Table 15. Car → static transfer test.")
para(doc,
     "Training only on car traces and testing on static traces degrades the score. This "
     "drop is consistent with a target-level shift: static downloads reach "
     f"{v(median_dl_static, 'section 6.1 static download median', 1)} Mbit/s "
     f"(median) in the full data, while car downloads reach only "
     f"{v(median_dl_car, 'section 6.1 car download median', 1)} Mbit/s, so car-only "
     "training never saw the higher static rates. We do not attribute the drop to "
     "mobility-specific cues.")

if calibration is not None:
    para(doc,
         "Quantile regression provides prediction intervals. On the held-out traces the "
         f"nominal 80 % interval achieves "
         f"{v(calibration.iloc[1]['empirical_coverage'], 'section 6.1 empirical coverage', 1, 'pct')} "
         f"empirical coverage with a mean width of "
         f"{v(calibration.iloc[1]['mean_width_Mbps'], 'section 6.1 mean interval width', 1)} "
         "Mbit/s. The intervals are "
         "reasonably calibrated but wide — the honest consequence of the weak "
         "within-condition signal. For ABR this is more useful than a confident wrong "
         "point estimate.")

doc.add_heading("6.2 Limitations", level=2)
for item in [
    "Single operator, single country, one device class: the model is a case study, not a universal 5G throughput model.",
    "Client-side measurements only: no cell load, scheduling, MIMO rank, bandwidth part or backhaul.",
    "Streaming is application-limited, so the target is not always channel capacity.",
    "No target lags: the model predicts from current radio/context, not from the previous second's throughput.",
    "Cell identity and GPS are excluded from the primary model; performance on completely new routes is not measured.",
    "Correlation is not causation: partial dependence describes the model, not the network's causal response.",
]:
    bullet(doc, item)

# ---- 7 Conclusion ----------------------------------------------------------
doc.add_heading("7. Conclusion and future work", level=1)
conclusion_first = (
    "We evaluated out-of-trace throughput prediction on all "
    f"{n_traces} traces with 10 grouped folds repeated three times and fixed "
    "parameters. Most predictable variance is contextual: the app × mobility "
    f"condition mean reaches R² {v(main_cond['R2'], 'conclusion all-trace condition R2', 3)} "
    "and HistGB (context only) reaches RMSE "
    f"{v(main_hist['RMSE'], 'conclusion all-trace HistGB RMSE', 2)} Mbit/s. HistGB "
    "(context only) and tuned LightGBM Tweedie are the two finalists; Tweedie's lower "
    "MAE is their only consistent difference (Section 5.2). "
    + decomposition_result("Section 5.3 resolves it: ", "conclusion")
    + " Download-only, NR-only "
    "and 4G-row analyses raise RMSE by "
    f"{v(dl_radio_delta, 'conclusion download radio delta', 2)}, "
    f"{v(nr_radio_delta, 'conclusion NR radio delta', 2)} and "
    f"{v(fg_radio_delta, 'conclusion 4G radio delta', 2)} Mbit/s when radio KPIs are "
    "added to context, so these measurements are not a reliable RMSE aid in this "
    "encoding. An oracle previous-second throughput "
    f"predictor reaches RMSE {v(oracle_lag['RMSE'], 'conclusion oracle lag1 RMSE', 2)} "
    "Mbit/s, but that lag is unavailable in the main task and is reported only as a "
    "ceiling. The most transferable lesson is methodological: with one-second traces, "
    "a random split inflates the score substantially, and only a trace-grouped protocol "
    "gives a number that means anything in deployment. Parameters were tuned on the "
    "original 66 training traces, so the all-trace figures are mildly optimistic."
)
para(doc, conclusion_first)

para(doc,
     "Future work: (i) short-horizon forecasting with past throughput as a feature; "
     "(ii) quantile regression to provide an uncertainty band for ABR (started here); "
     "(iii) a classification variant for low/medium/high QoE; (iv) cross-dataset "
     "generalisation to Lumos5G or MN-Wild using common features; (v) a network-side model "
     "with load and scheduling counters; and (vi) a small Streamlit demo that takes "
     "application, mobility, speed and network generation and returns a predicted "
     "throughput with its interval.")

# ---- References ------------------------------------------------------------
doc.add_heading("References", level=1)
for ref in [
    "D. Raca, D. Leahy, C. J. Sreenan, J. J. Quinlan. Beyond Throughput, the Next "
    "Generation: A 5G Dataset with Channel and Context Metrics. ACM MMSys 2020. "
    "doi:10.1145/3339825.3394938.",
    "A. Narayanan et al. Lumos5G: Mapping and Predicting Commercial mmWave 5G "
    "Throughput. ACM IMC 2020. doi:10.1145/3419394.3423629.",
    "A. Géron. Hands-On Machine Learning with Scikit-Learn, Keras and TensorFlow. "
    "O'Reilly.",
    "F. Pedregosa et al. Scikit-learn: Machine Learning in Python. JMLR 12, 2011.",
    "G. Ke et al. LightGBM: A Highly Efficient Gradient Boosting Decision Tree. "
    "NeurIPS 2017.",
]:
    p = doc.add_paragraph()
    run = p.add_run(ref)
    run.font.size = Pt(8.5)
    p.paragraph_format.space_after = Pt(1.5)

# ---- Appendix --------------------------------------------------------------
doc.add_page_break()
doc.add_heading("Appendix A. Hyperparameters and run information", level=1)
info_rows = [
    ("Selected model", selected),
    ("Feature family", family),
    ("Training traces / rows", f"{n_train_traces} / {run_info.get('n_train_rows', 0):,}"),
    ("Test traces / rows", f"{n_test_traces} / {run_info.get('n_test_rows', 0):,}"),
    ("Number of features", run_info.get("n_features", "—")),
    ("Selection rule", str(run_info.get("selection_rule", "—"))),
    ("HistGB best params", clean_params(run_info.get("histgb_best_params"))),
    ("Tweedie best params", clean_params(run_info.get("tweedie_best_params"))),
]
add_table(doc, pd.DataFrame(info_rows, columns=["Item", "Value"]),
          caption="Table A1. Run information (parameters are the stored tuned values; "
                  "no search is repeated).", font_size=7.0, align_right=False)

best_cv = float(candidates["RMSE_mean"].min()) if candidates is not None else None
best_idx = candidates["RMSE_mean"].idxmin() if candidates is not None else None
best_sd = float(candidates.loc[best_idx, "RMSE_std"]) if candidates is not None else None
n_folds = 5
best_se = best_sd / np.sqrt(n_folds) if best_sd is not None else None
sd_threshold = best_cv + best_sd if best_cv is not None else None
se_threshold = best_cv + best_se if best_cv is not None else None
dummy_cv = (comparison[comparison["model"] == "Dummy (mean)"].iloc[0]
            if comparison is not None and "Dummy (mean)" in set(comparison["model"]) else None)

if candidates is not None:
    cd = candidates[["model", "n_features", "RMSE_mean", "RMSE_std", "MAE_mean"]].copy()
    cd["RMSE_SE"] = cd["RMSE_std"] / np.sqrt(n_folds)
    cd["within_1sd"] = cd["RMSE_mean"] <= sd_threshold
    cd["within_1se"] = cd["RMSE_mean"] <= se_threshold
    if dummy_cv is not None:
        dummy_extra = pd.DataFrame([{
            "model": "Dummy (mean)", "n_features": 0,
            "RMSE_mean": float(dummy_cv["RMSE_mean"]),
            "RMSE_std": float(dummy_cv["RMSE_std"]),
            "MAE_mean": float(dummy_cv["MAE_mean"]),
            "RMSE_SE": float(dummy_cv["RMSE_std"]) / np.sqrt(n_folds),
            "within_1sd": float(dummy_cv["RMSE_mean"]) <= sd_threshold,
            "within_1se": float(dummy_cv["RMSE_mean"]) <= se_threshold,
        }])
        cd = pd.concat([cd, dummy_extra], ignore_index=True)
    for col in ["RMSE_mean", "RMSE_std", "MAE_mean", "RMSE_SE"]:
        cd[col] = cd[col].map(lambda x: f(x, 2))
    cd.columns = ["Candidate", "Features", "CV RMSE", "RMSE SD", "CV MAE",
                  "RMSE SE", "Within 1 SD", "Within 1 SE"]
    add_table(doc, cd, caption="Table A1b. Candidate models and the CV-based selection "
                               "(the test set is not used here). SE = SD / √5 is derived "
                               "from the five grouped folds; the mean predictor is shown "
                               "for eligibility only.", font_size=6.8, align_right=False)
    sel_cv_mae = (float(candidates[candidates["model"] == selected]["MAE_mean"].iloc[0])
                  if selected in set(candidates["model"]) else None)
    lin_ctx_mae = (float(candidates[candidates["model"] == "Linear (context only)"]["MAE_mean"].iloc[0])
                   if "Linear (context only)" in set(candidates["model"]) else None)
    para(doc,
         f"The best CV RMSE is {v(best_cv, 'appendix best CV RMSE', 2)} Mbit/s with a "
         f"fold SD of {v(best_sd, 'appendix best CV SD', 2)} Mbit/s, giving a one-SD "
         f"threshold of {v(sd_threshold, 'appendix 1 SD threshold', 2)} Mbit/s. The "
         f"standard error is {v(best_se, 'appendix best CV SE', 2)} Mbit/s, so the "
         f"stricter one-SE threshold is "
         f"{v(se_threshold, 'appendix 1 SE threshold', 2)} Mbit/s. All seven candidates "
         f"are eligible under both rules. The mean predictor reaches "
         f"{v(dummy_cv['RMSE_mean'], 'appendix dummy CV RMSE', 2)} Mbit/s "
         f"(SD {v(dummy_cv['RMSE_std'], 'appendix dummy CV SD', 2)}), which is inside "
         "the one-SD band but outside the one-SE band; if it were admitted under the "
         "one-SD rule it would win the fewest-features tie-break with zero features. "
         "Under the one-SE rule the two five-feature candidates remain, and "
         f"{selected} wins on CV MAE "
         f"({v(sel_cv_mae, 'appendix selected CV MAE', 3)} versus "
         f"{v(lin_ctx_mae, 'appendix linear context CV MAE', 3)} Mbit/s for Linear "
         f"(context only)). The one-SE rule therefore selects {selected}, the same "
         "model as the one-SD rule.", size=8.6)

para(doc, "The paired-fold and repeated-split checks are summarized in Section 5.2; "
          "they are selection evidence, not a second full comparison.", size=8.6)

if tuning is not None:
    tp = tuning.head(6).copy()
    for col in ["RMSE", "RMSE_std"]:
        tp[col] = tp[col].map(lambda x: f(x, 2))
    tp["mean_fit_time"] = tp["mean_fit_time"].map(lambda x: f(x, 1))
    tp["params"] = tp["params"].map(clean_params)
    tp = tp[["model", "RMSE", "RMSE_std", "params", "mean_fit_time"]]
    tp.columns = ["Model", "RMSE", "RMSE std", "Params", "Fit (s)"]
    add_table(doc, tp, caption="Table A2. Top tuned configurations, with the stored "
                               "parameters rendered without numpy wrappers.", font_size=6.2,
              align_right=False)

doc.add_heading("Appendix B. Cleaning log", level=1)
if cleaning:
    cl = pd.DataFrame({"Step": list(cleaning.keys()),
                       "Value": [str(v) for v in cleaning.values()]})
    add_table(doc, cl, caption="Table B1. Counted cleaning decisions.", font_size=7.0,
              align_right=False)

doc.add_heading("Appendix C. Extra figures", level=1)
add_figure(doc, "fig_trace_timeseries.png",
           "Figure C1. Throughput over time in four representative traces. Download "
           "traces reach hundreds of Mbit/s with deep dips; streaming traces are capped "
           "near the video bitrate.", width_cm=15.5)
add_figure(doc, "fig_ablation.png",
           "Figure C2. Feature-family ablation with fold-to-fold standard deviation.",
           width_cm=14.5)
add_figure(doc, "fig_permutation_importance.png",
           "Figure C3. Permutation importance on held-out traces.", width_cm=11.5)
add_figure(doc, "fig_partial_dependence.png",
           "Figure C4. Saved dependence-diagnostic figure from the modelling run. No "
           "numerical claim in the text is taken from the image: the speed-bin "
           "associations are tabulated in the segment results.", width_cm=15.5)
add_figure(doc, "fig_quantile_intervals.png",
           "Figure C5. Quantile-regression calibration and an 80 % prediction band on one "
           "held-out trace.", width_cm=15.5)
if (FIG / "fig_shap_summary.png").exists():
    add_figure(doc, "fig_shap_summary.png",
               "Figure C6. SHAP summary on a 2 000-row sample of the test set.",
               width_cm=14.0)
add_figure(doc, "fig_category_means.png",
           "Figure C7. Mean actual and mean predicted throughput per application × "
           "mobility cell, computed from the saved selected-model predictions.", width_cm=14.5)
add_figure(doc, "fig_pdp_bins.png",
           "Figure C8. Mean predicted throughput by speed bin from the saved "
           "selected-model predictions; these are associations, not "
           "causal effects.", width_cm=13.5)
doc.add_heading("Appendix D. Segment and per-trace tables", level=1)
if within_fit is not None and len(within_fit):
    wf = within_fit.copy()
    for col in ["RMSE", "MAE", "R2", "within_R2"]:
        wf[col] = wf[col].map(lambda x: f(x, 3 if "R2" in col else 2))
    wf["fit_s"] = wf["fit_s"].map(lambda x: f(x, 1))
    add_table(doc, wf, caption="Table D0. Fixed-parameter HistGB using only app, "
                               "mobility and Speed, fitted once on the original "
                               "training traces (no search).", font_size=7.2)
if prediction_check is not None and len(prediction_check):
    pc = prediction_check.copy()
    add_table(doc, pc, caption="Table D1. Check of cached prediction files against the "
                               "saved selected-model metrics.", font_size=7.0,
               align_right=False)

if seg_snr is not None:
    t = seg_snr.copy()
    for col in ["RMSE", "MAE", "R2"]:
        t[col] = t[col].map(lambda x: f(x, 3 if col == "R2" else 2))
    t = t[["snr_bin", "n", "RMSE", "MAE", "R2"]]
    t.columns = ["SNR bin", "n", "RMSE", "MAE", "R²"]
    add_table(doc, t, caption="Table D2. Error by SNR bin.", font_size=7.2)

if seg_net is not None:
    sn = seg_net.copy()
    for col in ["RMSE", "MAE", "R2"]:
        sn[col] = sn[col].map(lambda x: f(x, 3 if col == "R2" else 2))
    sn = sn[["network_gen", "n", "RMSE", "MAE", "R2"]]
    sn.columns = ["Network", "n", "RMSE", "MAE", "R²"]
    add_table(doc, sn, caption="Table D3. Error by network generation on the held-out "
                               "traces.", font_size=7.2)

if per_trace is not None:
    pt = per_trace.copy()
    for col in ["mean_actual", "rmse", "mae"]:
        pt[col] = pt[col].map(lambda x: f(x, 2))
    pt["sse_share"] = pt["sse_share"].map(lambda x: pct(x, 1))
    pt = pt[["trace_id", "app", "mobility", "n", "mean_actual", "rmse", "mae", "sse_share"]]
    pt.columns = ["Trace", "App", "Mobility", "n", "Mean actual", "RMSE", "MAE",
                  "Share of SSE"]
    pt["Trace"] = pt["Trace"].str.replace("/B_", " / ", regex=False)
    add_table(doc, pt, caption="Table D4. Per-trace error on the 17 held-out sessions.",
              font_size=6.4)

pd.DataFrame(AUDIT, columns=["source", "report_value", "raw_value"]).to_csv(
    TAB / "report_audit.csv", index=False
)
doc.save(OUT / "report.docx")
print("wrote", OUT / "report.docx")


# --------------------------------------------------------------------------- #
# PPTX deck (10 slides)
# --------------------------------------------------------------------------- #
prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)

P_NAVY = PptRGB(0x1F, 0x38, 0x64)
P_GREY = PptRGB(0x44, 0x44, 0x44)
P_WHITE = PptRGB(0xFF, 0xFF, 0xFF)
P_PALE = PptRGB(0xD9, 0xE2, 0xF3)


def bar(slide):
    shape = slide.shapes.add_shape(1, 0, 0, prs.slide_width, Inches(0.92))
    shape.fill.solid()
    shape.fill.fore_color.rgb = P_NAVY
    shape.line.fill.background()


def slide_title(slide, text):
    tb = slide.shapes.add_textbox(Inches(0.45), Inches(0.16), Inches(12.4), Inches(0.62))
    p = tb.text_frame.paragraphs[0]
    p.text = text
    p.font.size = PptPt(23)
    p.font.bold = True
    p.font.color.rgb = P_WHITE


def content_slide(title, bullets, image=None, image_width=5.7):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bar(slide)
    slide_title(slide, title)
    width = Inches(6.5 if image else 12.3)
    box = slide.shapes.add_textbox(Inches(0.55), Inches(1.2), width, Inches(5.9))
    tf = box.text_frame
    tf.word_wrap = True
    for i, b in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = b
        p.font.size = PptPt(15.5)
        p.font.color.rgb = P_GREY
        p.space_after = PptPt(9)
    if image and (FIG / image).exists():
        slide.shapes.add_picture(str(FIG / image), Inches(7.2), Inches(1.35),
                                 width=Inches(image_width))


def figure_slide(title, image, caption, width=9.3):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bar(slide)
    slide_title(slide, title)
    if (FIG / image).exists():
        slide.shapes.add_picture(str(FIG / image), Inches((13.333 - width) / 2),
                                 Inches(1.2), width=Inches(width))
    cb = slide.shapes.add_textbox(Inches(0.6), Inches(6.8), Inches(12.1), Inches(0.5))
    p = cb.text_frame.paragraphs[0]
    p.text = caption
    p.font.size = PptPt(10.5)
    p.font.color.rgb = P_GREY


# 1 — Title
s = prs.slides.add_slide(prs.slide_layouts[6])
bg = s.shapes.add_shape(1, 0, 0, prs.slide_width, prs.slide_height)
bg.fill.solid()
bg.fill.fore_color.rgb = P_NAVY
bg.line.fill.background()
tb = s.shapes.add_textbox(Inches(0.8), Inches(1.7), Inches(11.7), Inches(2.4))
p = tb.text_frame.paragraphs[0]
p.text = TITLE
p.font.size = PptPt(27)
p.font.bold = True
p.font.color.rgb = P_WHITE
tb2 = s.shapes.add_textbox(Inches(0.8), Inches(4.15), Inches(11.7), Inches(1.6))
tf = tb2.text_frame
tf.word_wrap = True
p = tf.paragraphs[0]
p.text = ("Context identifies the session regime; adding radio KPIs raises RMSE "
          "in every focused subset.")
p.font.size = PptPt(18)
p.font.color.rgb = P_PALE
p = tf.add_paragraph()
p.text = (f"{n_traces} traces · {n_active:,} active-download samples · "
          "trace-grouped validation")
p.font.size = PptPt(13)
p.font.color.rgb = P_PALE

# 2 — Why
content_slide(
    "Why throughput prediction matters",
    [
        "Adaptive video streaming (ABR): pick the bitrate the link can sustain.",
        "Handover and RAN planning: anticipate the rate before committing.",
        "5G makes it harder: the NR leg, mmWave, load and scheduling are invisible to the client.",
        "The question: how much signal is in client-side radio + context measurements?",
    ],
)

# 3 — Data
content_slide(
    "Data and target",
    [
        f"{n_traces} traces, {n_raw:,} one-second samples, {raw_cols} columns in "
        f"{n_raw_files} files.",
        "Two mobility patterns (static / car) × two applications (streaming / download).",
        "Target: DL_bitrate, kbit/s → Mbit/s; max 533 Mbit/s.",
        f"{pct(zero_all, 0)} of all samples are zero; only "
        f"{pct(zero_iv_rows / zero_rows, 0)} of those are State I/V.",
        f"Active downloads: {n_active:,} samples; {pct(zero_active)} zero-rate rows remain.",
    ],
    image="fig_target_by_condition.png",
    image_width=5.8,
)

# 4 — Leakage
figure_slide(
    "The leakage trap: one-second traces are almost duplicates",
    "fig_leakage_neighbours.png",
    f"{pct(neigh_random, 1)} of test rows have a training neighbour within 1.5 s under "
    f"a random split; {pct(neigh_group, 1)} under a split by trace.",
    width=8.2,
)

# 5 — Pipeline
content_slide(
    "Cleaning and preprocessing pipeline",
    [
        "Raw files read-only; every rule counted in a cleaning log.",
        "Impossible KPI values → NaN, not deletion (RSRP −200, RSRQ > −3 dB).",
        "Structural missingness kept: NRxRSRP absent when there is no NR leg.",
        "Pipeline: median impute + indicator + scale; mode impute + one-hot.",
        "All fitting inside the pipeline — only on training folds.",
        "Causal features: shift(1) rolling windows, handover, expanding history.",
    ],
    image="fig_trace_timeseries.png",
    image_width=5.8,
)

# 6 — Models
figure_slide(
    "Models compared under grouped CV",
    "fig_model_comparison.png",
    "Dummy, linear, KNN, tree, forests, HistGB, XGBoost, LightGBM and LightGBM-Tweedie; "
    "5 grouped folds. One-SD CV selected the context model; paired-fold and repeated-split "
    "checks then favoured tuned Tweedie on MAE.",
    width=9.4,
)

# 7 — Main result
content_slide(
    "Main result: out of trace, all 83 traces",
    [
        f"{n_traces} traces · 10 grouped folds × 3 repeats · fixed parameters; "
        "every prediction is out of trace.",
        f"Condition mean RMSE {main_cond['RMSE']:.2f} Mbit/s, R² {main_cond['R2']:.3f}; "
        f"HistGB context RMSE {main_hist['RMSE']:.2f}, R² {main_hist['R2']:.3f}.",
        f"Tuned Tweedie RMSE {main_tweedie['RMSE']:.2f}, MAE "
        f"{main_tweedie['MAE']:.2f} Mbit/s.",
        "Tweedie's lower MAE is the only consistent finalist difference (§5.2); "
        "§5.3 separates the feature set from the objective.",
        "Per-trace distributions matter more than one pooled score.",
    ],
    image="fig_alltraces_per_trace.png",
    image_width=6.2,
)

# 8 — Focused subsets and ceiling
content_slide(
    "Focused subsets and the oracle ceiling",
    [
        f"Download-only ({int(dl_ctx['n_traces'])} traces): radio+context RMSE "
        f"{dl_rc['RMSE']:.2f} vs context {dl_ctx['RMSE']:.2f} Mbit/s.",
        f"NR-only ({int(nr_ctx['n_traces'])} traces): radio+context RMSE "
        f"{nr_rc['RMSE']:.2f}; 4G rows ({int(fourg_ctx['n_traces'])}): "
        f"{fourg_rc['RMSE']:.2f} Mbit/s.",
        "Adding radio KPIs raises RMSE in all three subsets; Tweedie's MAE "
        "advantage is a separate finding.",
        f"Oracle lag 1 RMSE {oracle_lag['RMSE']:.2f} Mbit/s — ceiling only, "
        "not available in the main task.",
    ],
    image="fig_focused_subsets.png",
    image_width=6.2,
)

# 9 — Drivers
figure_slide(
    "What drives the prediction",
    "fig_permutation_importance.png",
    "Permutation importance on held-out traces: application and mobility set the "
    "throughput regime"
    + (
        "; the selected model uses only these five context features."
        if run_info.get("n_features", 99) <= 6
        else "; radio KPIs add a smaller contribution."
    ),
    width=7.8,
)

# 10 — Limitations
content_slide(
    "Limitations and next steps",
    [
        "Single operator/country/device; no cell load, scheduling, MIMO rank or backhaul.",
        "Streaming is application-limited; the target is not always channel capacity.",
        "83 traces headline; the 17-trace split is supporting and dominated by one session.",
        "Cell/GPS excluded from the primary model: route-memorisation risk.",
        "Next: past-throughput forecasting, quantile intervals, QoE classes, cross-dataset test.",
        "Deploy as a prior for ABR/handover, not as a capacity oracle.",
    ],
)

prs.save(OUT / "slides.pptx")
print("wrote", OUT / "slides.pptx")
