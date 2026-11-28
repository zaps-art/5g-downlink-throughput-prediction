"""Reproduce the entire project from the raw CSVs.

Usage::

    python -m scripts.run_all              # everything
    python -m scripts.run_all --skip-nb    # only rebuild data + report

The raw data under ``data/raw`` is never modified.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(cmd: list[str], label: str) -> None:
    print(f"\n=== {label} ===", flush=True)
    t0 = time.time()
    result = subprocess.run(cmd, cwd=ROOT)
    if result.returncode != 0:
        raise SystemExit(f"step failed: {label} (exit {result.returncode})")
    print(f"--- {label} done in {time.time()-t0:.0f}s ---", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-nb", action="store_true", help="skip notebook execution")
    args = parser.parse_args()

    run([PY, "-m", "src.load"], "load + clean raw traces")
    run([PY, "-m", "src.features"], "engineer features")

    if not args.skip_nb:
        run([PY, "-m", "scripts.build_notebooks"], "build notebooks")
        for nb in [
            "01_audit_eda",
            "02_cleaning_features",
            "03_modeling",
            "04_evaluation_report",
        ]:
            run(
                [PY, "-m", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                 f"notebooks/{nb}.ipynb"],
                f"execute {nb}",
            )

    run([PY, "-m", "scripts.build_report"], "build DOCX report + PPTX deck")
    print("\nAll artefacts written under data/interim and reports/.")


if __name__ == "__main__":
    main()
