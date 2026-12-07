"""Turn clean public datasets into deliberately messy CSV exports, with ground truth.

Injected problems (deterministic, seeded):
  banner rows above the header, messy column names, a repeated header row mid-file,
  blank rows, an empty column, numbers stored as currency text, placeholder nulls
  ('-', '?', 'missing'), mixed date formats, yes/no/Y/1 booleans, inconsistent
  capitalisation and stray whitespace in categories, and near-duplicate rows.
"""
from __future__ import annotations

import io
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from datadock.ops import is_text, to_snake_case  # noqa: E402

PLACEHOLDERS = ["-", "?", "missing", "--"]


def _messy_name(name: str, rng: random.Random) -> str:
    words = name.split("_")
    style = rng.choice(["title", "camel", "upper", "spaced", "keep"])
    if style == "title":
        return " ".join(w.capitalize() for w in words)
    if style == "camel":
        return words[0] + "".join(w.capitalize() for w in words[1:])
    if style == "upper":
        return " ".join(w.upper() for w in words)
    if style == "spaced":
        return " " + " ".join(w.capitalize() for w in words) + " "
    return name


def _money(v: float) -> str:
    return f"${v:,.2f}"


def make_messy(raw: pd.DataFrame, seed: int = 7):
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)

    truth = raw.copy()
    truth.columns = [to_snake_case(c) for c in truth.columns]
    for c in truth.columns:   # yes/no text is really boolean
        if is_text(truth[c]) and set(truth[c].dropna().str.lower().unique()) <= {"yes", "no"}:
            truth[c] = truth[c].str.lower().eq("yes").where(truth[c].notna())
    truth.insert(0, "record_id", np.arange(100001, 100001 + len(truth)))
    n = len(truth)
    meta = {"corrupted": {}}

    # dates: reuse a timestamp-like text column, otherwise synthesize one
    date_col = None
    for c in truth.columns:
        if is_text(truth[c]):
            parsed = pd.to_datetime(truth[c], errors="coerce", format="mixed")
            if parsed.notna().mean() > 0.95:
                truth[c] = parsed.dt.normalize()
                date_col = c
                break
    if date_col is None:
        date_col = "record_date"
        base = pd.Timestamp("2025-01-01")
        truth[date_col] = base + pd.to_timedelta(nrng.integers(0, 365, n), unit="D")

    num_cols = [c for c in truth.columns if pd.api.types.is_float_dtype(truth[c]) and c != "record_id"]
    bool_cols = [c for c in truth.columns if pd.api.types.is_bool_dtype(truth[c])]
    cat_cols = [c for c in truth.columns if is_text(truth[c]) and truth[c].nunique() <= 50]
    txt_cols = [c for c in truth.columns if is_text(truth[c]) and truth[c].nunique() > 50]

    messy = truth.astype(object).where(truth.notna(), "")
    injected_missing = pd.DataFrame(False, index=truth.index, columns=truth.columns)

    # 1. money column -> "$1,234.50" text, plus placeholders
    money = max(num_cols, key=lambda c: truth[c].abs().mean()) if num_cols else None
    if money:
        truth[money] = truth[money].round(2)
        messy[money] = truth[money].map(lambda v: _money(v) if pd.notna(v) else "")
        meta["corrupted"][money] = "numeric"
    # 2. second numeric column -> placeholders force it to text
    num2 = next((c for c in num_cols if c != money), None)
    for col in [c for c in (money, num2) if c]:
        idx = nrng.choice(n, size=max(1, int(0.03 * n)), replace=False)
        for i in idx:
            messy.iat[i, messy.columns.get_loc(col)] = rng.choice(PLACEHOLDERS)
            injected_missing.iat[i, injected_missing.columns.get_loc(col)] = True
        meta["corrupted"][col] = "numeric"

    # 3. dates in three formats
    fmts = ["%Y-%m-%d", "%d/%m/%Y", "%d %b %Y"]
    messy[date_col] = [
        (d.strftime(rng.choice(fmts)) if pd.notna(d) else "") for d in truth[date_col]
    ]
    meta["corrupted"][date_col] = "date"

    # 4. booleans with many spellings
    reps = {True: ["Yes", "yes", "Y", "TRUE", "1"], False: ["No", "no", "N", "FALSE", "0"]}
    for c in bool_cols:
        messy[c] = [rng.choice(reps[bool(v)]) for v in truth[c]]
        meta["corrupted"][c] = "boolean"

    # 5. categories: case variants + stray whitespace; placeholders in the first one
    for j, c in enumerate(cat_cols):
        col = messy.columns.get_loc(c)
        for i in nrng.choice(n, size=int(0.08 * n), replace=False):
            v = messy.iat[i, col]
            if not v:
                continue
            messy.iat[i, col] = rng.choice([v.lower(), v.upper(), v + " ", "  " + v, v.title()])
        if j == 0:
            for i in nrng.choice(n, size=max(1, int(0.03 * n)), replace=False):
                messy.iat[i, col] = rng.choice(PLACEHOLDERS)
                injected_missing.iat[i, injected_missing.columns.get_loc(c)] = True
        meta["corrupted"][c] = "category"
    for c in txt_cols:
        col = messy.columns.get_loc(c)
        for i in nrng.choice(n, size=int(0.05 * n), replace=False):
            v = messy.iat[i, col]
            if v:
                messy.iat[i, col] = " " + v + "  "
        meta["corrupted"][c] = "text"

    # 6. empty column
    messy["Notes"] = ""

    # 7. near-duplicate rows (copies with a whitespace/case variant), scattered
    dup_idx = nrng.choice(n, size=max(1, int(0.03 * n)), replace=False)
    dups = messy.iloc[dup_idx].copy()
    if cat_cols:
        c = cat_cols[-1]
        dups[c] = dups[c].map(lambda v: (v.strip() + " ") if isinstance(v, str) and v else v)
    meta["duplicates_injected"] = len(dups)
    messy = pd.concat([messy, dups])
    messy = messy.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    # 8. messy names
    messy.columns = [_messy_name(c, rng) if c != "Notes" else c for c in messy.columns]

    # 9. assemble the file: banner, header, data with a repeated header and blank rows
    body = messy.to_csv(index=False)
    lines = body.splitlines()
    header, data = lines[0], lines[1:]
    blank = "," * (len(messy.columns) - 1)
    for pos in sorted(nrng.choice(len(data), size=2, replace=False), reverse=True):
        data.insert(int(pos), blank)
    data.insert(len(data) // 2, header)
    banner = ["Exported from ClientCRM v4.2,,", f"Generated: 2026-11-30 09:14 | rows: {n},,"]
    text = "\n".join(banner + [header] + data) + "\n"

    meta["rows_true"] = n
    return text, truth, injected_missing, meta


def recovery_accuracy(clean: pd.DataFrame, truth: pd.DataFrame, injected: pd.DataFrame, meta) -> dict:
    """Share of corrupted cells that DataDock restored to their true value."""
    if "record_id" not in clean.columns:
        return {"cells_checked": 0, "cells_recovered": 0, "accuracy": float("nan")}
    c = clean.copy()
    c["record_id"] = pd.to_numeric(c["record_id"], errors="coerce")
    c = c.dropna(subset=["record_id"]).drop_duplicates("record_id").set_index("record_id")
    t = truth.set_index("record_id")
    inj = injected.set_index(truth["record_id"])
    checked = recovered = 0
    per_col = {}
    for col, kind in meta["corrupted"].items():
        if col not in c.columns:
            per_col[col] = 0.0
            continue
        ids = t.index.intersection(c.index)
        tv, cv, mask = t.loc[ids, col], c.loc[ids, col], ~inj.loc[ids, col] & t.loc[ids, col].notna()
        tv, cv = tv[mask], cv[mask]
        if kind == "numeric":
            ok = np.isclose(pd.to_numeric(cv, errors="coerce").astype(float), tv.astype(float), rtol=1e-6)
        elif kind == "date":
            ok = pd.to_datetime(cv, errors="coerce").dt.normalize().values == tv.values
        elif kind == "boolean":
            ok = cv.map(lambda v: str(v).strip().lower() in ("true", "1", "yes", "y")).values == tv.astype(bool).values
        else:
            ok = cv.astype(str).values == tv.astype(str).values
        ok = np.asarray(ok, dtype=bool)
        per_col[col] = float(ok.mean()) if len(ok) else 1.0
        checked += len(ok)
        recovered += int(ok.sum())
    return {"cells_checked": checked, "cells_recovered": recovered,
            "accuracy": recovered / checked if checked else float("nan"), "per_column": per_col}


if __name__ == "__main__":
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.glob("*.csv")):
        text, *_ = make_messy(pd.read_csv(f))
        (dst / f"{f.stem}_messy.csv").write_text(text)
        print("wrote", dst / f"{f.stem}_messy.csv")
