"""Convert a percent-format Python script into a Jupyter notebook.

Usage::

    python -m scripts.build_notebooks          # build all four notebooks
    python -m scripts.build_notebooks 01       # build one

The percent format uses ``# %%`` for code cells and ``# %% [markdown]`` for markdown.
Keeping the sources as plain .py makes them easy to review and diff; the committed
artefacts are the executed notebooks.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "scripts"
OUT = ROOT / "notebooks"

NOTEBOOKS = {
    "01": ("nb01_audit_eda.py", "01_audit_eda.ipynb"),
    "02": ("nb02_cleaning_features.py", "02_cleaning_features.ipynb"),
    "03": ("nb03_modeling.py", "03_modeling.ipynb"),
    "04": ("nb04_evaluation_report.py", "04_evaluation_report.ipynb"),
}

CELL_RE = re.compile(r"^#\s*%%(?:\s*\[(markdown)\])?\s*$")


def parse_cells(text: str) -> list[tuple[str, str]]:
    cells: list[tuple[str, str]] = []
    kind: str | None = None
    buf: list[str] = []
    for line in text.splitlines():
        match = CELL_RE.match(line)
        if match:
            if kind is not None:
                cells.append((kind, "\n".join(buf).strip("\n")))
            kind = match.group(1) or "code"
            buf = []
        else:
            buf.append(line)
    if kind is not None:
        cells.append((kind, "\n".join(buf).strip("\n")))
    return cells


def build(key: str) -> Path:
    src_name, nb_name = NOTEBOOKS[key]
    cells = parse_cells((SRC / src_name).read_text(encoding="utf-8"))
    nb = nbformat.v4.new_notebook()
    for kind, content in cells:
        if kind == "markdown":
            nb.cells.append(nbformat.v4.new_markdown_cell(content))
        else:
            nb.cells.append(nbformat.v4.new_code_cell(content))
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python"}
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / nb_name
    nbformat.write(nb, path)
    return path


if __name__ == "__main__":
    keys = sys.argv[1:] or list(NOTEBOOKS)
    for key in keys:
        print("built", build(key))
