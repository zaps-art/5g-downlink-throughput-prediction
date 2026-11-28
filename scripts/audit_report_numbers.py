"""Audit the numbers printed in reports/report.docx against the saved tables.

The generator registers every prose number through ``v()`` and writes those
registrations to reports/tables/report_audit.csv.  This script checks that each
registered value appears in the regenerated DOCX and that its raw value can be
traced to a saved table (or is explicitly marked as derived from saved tables).
It also scans the prose for numeric tokens that were not registered.

    python -m scripts.audit_report_numbers
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "reports" / "tables"
DOCX = ROOT / "reports" / "report.docx"
OUT = TAB / "report_number_audit.csv"

DERIVED_HINTS = (
    "gap", "ratio", "share", "diff", "delta", "SE", "threshold", "LOO", "top",
    "fold SD", "PDP", "trickle", "vs ", "between", "derived", "reduction",
    "advantage",
)
STRUCTURAL = {
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13",
    "14", "15", "16", "17", "18", "19", "20", "21", "22", "23", "24", "25",
    "26", "27", "28", "29", "30", "33", "40", "42", "66", "80", "83", "95",
    "98", "533", "1000", "1019", "2000", "1.5", "0.2", "0.5", "0.8", "0.9",
    "0.95", "0.003", "0.02", "-5", "-20", "-44", "-140", "000", "10.1145",
    "5.1", "5.2", "5.3", "5.4", "5.5", "5.6", "5.7", "5.8", "6.1", "6.2",
}

# Direction words in prose must agree with the sign of the cached delta they cite.
CLAIM_RE = re.compile(
    r"\b(lowers?|lowered|decreases?|decreased|reduces?|reduced|reductions?|"
    r"raises?|raised|raising|increases?|increased|higher|gains?|improves?|improved|"
    r"improvements?|benefits?)\b",
    re.I,
)
DECREASE_WORDS = re.compile(
    r"^(lower|lowers|lowered|decrease|decreases|decreased|reduce|reduces|reduced|reduction|reductions)$",
    re.I,
)
INCREASE_WORDS = re.compile(
    r"^(raise|raises|raised|raising|increase|increases|increased|higher)$", re.I
)
NUMBER_RE = re.compile(r"(?<![\w.])([+-]?\d+(?:[.,]\d+)?%?)")
BRACKET_RE = re.compile(r"\([^)]*\)|\[[^\]]*\]")


def _num_key(text: str) -> str:
    return (norm(text).replace(" ", "").replace(",", "")
            .replace("%", "").lstrip("+"))


def _sign(value: float) -> int:
    return 0 if abs(value) < 1e-9 else (1 if value > 0 else -1)


def claim_direction_rows(prose: str, rows: list) -> None:
    """Check every directional sentence against the raw value behind its numbers.

    A signed token must carry the claimed sign.  An unsigned magnitude is accepted
    when its registered raw delta has the claimed sign, so "lower by 1.29" is valid
    when the cached delta is -1.29 but invalid when the cached delta is +1.29.
    """
    registrations: dict[str, list[tuple[float, str]]] = {}
    path = TAB / "report_audit.csv"
    if path.exists():
        for _, r in pd.read_csv(path).iterrows():
            try:
                raw = float(r["raw_value"])
            except (TypeError, ValueError):
                continue
            registrations.setdefault(_num_key(str(r["report_value"])), []).append(
                (raw, str(r["source"]).lower())
            )

    for sentence in re.split(r"(?<=[.!?])\s+", prose):
        claims = list(CLAIM_RE.finditer(sentence))
        if not claims:
            continue
        # Intervals are uncertainty, not directional claims; single signed
        # deltas inside parentheses are kept.
        def keep(m: re.Match) -> str:
            inside = m.group(0)
            return " " * len(inside) if len(NUMBER_RE.findall(inside)) > 1 else inside

        scan = BRACKET_RE.sub(keep, sentence)
        numbers = list(NUMBER_RE.finditer(scan))

        for i, claim in enumerate(claims):
            stop = claims[i + 1].start() if i + 1 < len(claims) else len(scan)
            hits = [tok for tok in numbers if claim.end() <= tok.start() < stop]
            if not hits:
                continue
            # "lowers RMSE to 20.83" cites a level, not a signed change.
            lead = scan[claim.end():hits[0].start()]
            if re.search(r"\b(from|to)\b", lead, re.I):
                continue
            word = claim.group(0).lower()
            context = scan[max(0, claim.start() - 80): min(len(scan), stop + 80)].lower()
            metric = ("r2" if "r²" in context or "r2" in context
                      else "mae" if "mae" in context
                      else "rmse" if "rmse" in context else None)
            for token in hits[:4]:
                text = token.group(0)
                candidates = registrations.get(_num_key(text), [])
                if not candidates:
                    continue
                if metric:
                    scoped = [c for c in candidates if metric in c[1]]
                    if scoped:
                        candidates = scoped
                if DECREASE_WORDS.match(word):
                    expected = -1
                elif INCREASE_WORDS.match(word):
                    expected = 1
                elif metric in ("rmse", "mae"):
                    expected = -1
                elif metric == "r2":
                    expected = 1
                else:
                    continue
                token_value = float(text.replace(",", "").replace("%", ""))
                explicit = text.startswith(("+", "-"))
                bad_token = explicit and _sign(token_value) != expected
                # Unsigned magnitudes are checked only against sources that store a
                # signed delta.  Sources labelled as a gain/reduction store the
                # absolute size of an already-directional change.
                signed = [(raw, src) for raw, src in candidates
                          if "delta" in src
                          and not any(h in src for h in ("gain", "advantage", "reduction"))]
                bad_raw = (not explicit and bool(signed)
                           and not any(_sign(raw) == expected for raw, _ in signed))
                if bad_token or bad_raw:
                    shown = ", ".join(dict.fromkeys(
                        t.group(0) for t in hits if t.group(0) in [text]))
                    rows.append({
                        "check": "sign_claim", "source": "report prose",
                        "report_value": shown or text, "raw_value": np.nan,
                        "status": "MISMATCH",
                        "detail": f"'{word}' expects {'negative' if expected < 0 else 'positive'} "
                                  f"delta but cites {text}: {sentence[:220]}",
                    })


def norm(text: str) -> str:
    return (text.replace("\u2212", "-").replace("\u2013", "-")
            .replace("\u00b2", "2").replace("\u00a0", " ").replace("\u202f", " ")
            .replace("’", "'"))


def doc_text() -> tuple[str, str]:
    doc = Document(DOCX)
    prose = "\n".join(p.text for p in doc.paragraphs)
    tables = "\n".join(cell.text for t in doc.tables for row in t.rows for cell in row.cells)
    return norm(prose), norm(tables)


def table_numbers() -> set[float]:
    values: set[float] = set()
    for path in TAB.glob("*.csv"):
        try:
            frame = pd.read_csv(path)
        except Exception:
            continue
        for col in frame.select_dtypes(include=[np.number]).columns:
            values.update(float(x) for x in frame[col].dropna().to_numpy())
    return values


def token_whitelist(table_vals: set[float]) -> set[str]:
    out = set(STRUCTURAL)
    for x in table_vals:
        for nd in (0, 1, 2, 3):
            out.add(f"{x:.{nd}f}")
            out.add(f"{abs(x):.{nd}f}")
    return out


def matches_table(raw: float, table_vals: set[float]) -> bool:
    if any(abs(raw - x) < 1e-6 for x in table_vals):
        return True
    for nd in (0, 1, 2, 3):
        rendered = f"{raw:.{nd}f}"
        if any(abs(float(rendered) - x) < 1e-9 for x in table_vals):
            return True
    return False


def main() -> None:
    prose, tables = doc_text()
    whole = prose + "\n" + tables
    audit = pd.read_csv(TAB / "report_audit.csv") if (TAB / "report_audit.csv").exists() else pd.DataFrame()
    table_vals = table_numbers()
    rows = []

    for _, r in audit.iterrows():
        value = str(r["report_value"])
        raw = float(r["raw_value"])
        in_doc = norm(value) in whole or norm(value).replace(",", "") in whole.replace(",", "")
        traced = matches_table(raw, table_vals)
        derived = any(h.lower() in str(r["source"]).lower() for h in DERIVED_HINTS)
        status = "OK" if in_doc and (traced or derived) else "MISMATCH"
        detail = []
        if not in_doc:
            detail.append("formatted value not found in DOCX")
        if not traced and not derived:
            detail.append("raw value absent from saved tables and not marked derived")
        rows.append({"check": "registered_number", "source": r["source"],
                     "report_value": value, "raw_value": raw, "status": status,
                     "detail": "; ".join(detail)})

    whitelist = token_whitelist(table_vals)
    for value in audit["report_value"].astype(str) if len(audit) else []:
        cleaned = norm(value).replace(" ", "").replace(",", "")
        whitelist.add(cleaned)
        whitelist.add(cleaned.replace("%", ""))
        whitelist.add(cleaned.lstrip("+"))
        whitelist.add(cleaned.replace("%", "").lstrip("+"))
    tokens = re.findall(r"(?<![\w.])[+-]?\d+(?:[.,]\d+)?%?", prose)
    seen = set()
    for tok in tokens:
        if tok in seen:
            continue
        seen.add(tok)
        if len(tok) == 4 and tok.isdigit() and 1900 <= int(tok) <= 2099:
            continue  # publication year
        if max(len(part) for part in tok.split(".")) >= 6:
            continue  # DOI fragment
        key = norm(tok).replace("%", "").replace(" ", "").lstrip("+")
        if key not in whitelist and tok not in whitelist:
            idx = prose.find(tok)
            snippet = prose[max(0, idx - 45): idx + len(tok) + 45].replace("\n", " ")
            rows.append({"check": "unregistered_token", "source": "report prose",
                         "report_value": tok, "raw_value": np.nan, "status": "REVIEW",
                         "detail": snippet})

    claim_direction_rows(prose, rows)
    result = pd.DataFrame(rows, columns=["check", "source", "report_value",
                                         "raw_value", "status", "detail"])
    result.to_csv(OUT, index=False)
    mism = result[result["status"] == "MISMATCH"]
    review = result[result["status"] == "REVIEW"]
    print(f"registered values checked: {len(audit)}")
    print(f"mismatches: {len(mism)}")
    if len(mism):
        print(mism.to_string(index=False))
    print(f"unregistered numeric tokens for review: {len(review)}")
    if len(review):
        print(review[["report_value", "detail"]].head(30).to_string(index=False))
    sign_mism = result[(result["check"] == "sign_claim")
                       & (result["status"] == "MISMATCH")]
    print(f"sign-claim mismatches: {len(sign_mism)}")


if __name__ == "__main__":
    main()
