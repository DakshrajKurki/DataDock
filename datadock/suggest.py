"""Turn a profile into concrete, reviewable fix suggestions."""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .ops import OPS
from .profiler import DatasetProfile, profile_dataframe

# Pipeline stages: fixes always run in this order, whatever order they are approved in.
STAGES = {
    1: "Structure",
    2: "Column names",
    3: "Whitespace",
    4: "Missing placeholders",
    5: "Types",
    6: "Categories",
    7: "Duplicates",
    8: "Missing values",
    9: "Outliers",
}


@dataclass
class Suggestion:
    id: str
    stage: int
    title: str
    rationale: str
    op: str
    params: dict
    column: str | None = None
    severity: str = "medium"
    impact: int = 0
    default_on: bool = True
    editable: list = field(default_factory=list)

    @property
    def category(self) -> str:
        return STAGES[self.stage]


def suggest_fixes(profile: DatasetProfile, df: pd.DataFrame | None = None) -> list[Suggestion]:
    """Build suggestions. Pass the DataFrame too: row-level structural problems
    (repeated headers, blank rows) are removed on a preview copy first, so they
    don't distort type detection for every other column."""
    out: list[Suggestion] = []
    add = out.append

    # ---- 1. structure ------------------------------------------------------
    if profile.repeated_header_rows:
        add(Suggestion("drop_repeated_headers", 1, "Remove repeated header rows",
                       (f"{profile.repeated_header_rows} row{'s' if profile.repeated_header_rows != 1 else ''} inside the data "
                        f"repeat{'' if profile.repeated_header_rows != 1 else 's'} the column names, "
                        "usually from files that were pasted together. They break every numeric column."),
                       "drop_repeated_header_rows", {}, severity="high", impact=profile.repeated_header_rows))
    if profile.empty_rows:
        add(Suggestion("drop_empty_rows", 1, "Remove empty rows",
                       f"{profile.empty_rows} row{'s' if profile.empty_rows != 1 else ''} with no values at all.",
                       "drop_empty_rows", {}, severity="medium", impact=profile.empty_rows))
    if out and df is not None:
        preview = df
        for sug in out:
            preview = OPS[sug.op](preview, **sug.params)
        profile = profile_dataframe(preview.reset_index(drop=True))

    empty_cols = [c.name for c in profile.columns if c.semantic == "empty"]
    if empty_cols:
        add(Suggestion("drop_empty_columns", 1, f"Drop {len(empty_cols)} empty column(s)",
                       "These columns contain no data: " + ", ".join(empty_cols[:6]),
                       "drop_columns", {"columns": empty_cols}, severity="high", impact=len(empty_cols)))

    # ---- 2. names ----------------------------------------------------------
    mapping = {}
    used = set()
    for c in profile.columns:
        if c.name in empty_cols:
            continue
        new = profile.bad_names.get(c.name, c.name) or f"column_{len(mapping) + 1}"
        base, i = new, 2
        while new in used:
            new, i = f"{base}_{i}", i + 1
        used.add(new)
        mapping[c.name] = new      # identity entries too: next month's file may spell them differently
    changed = {k: v for k, v in mapping.items() if k != v}
    if changed:
        examples = ", ".join(f"'{k.strip()}' → '{v}'" for k, v in list(changed.items())[:3])
        add(Suggestion("rename_columns", 2, f"Standardise {len(changed)} column name(s) to snake_case",
                       f"Consistent names make joins and code reliable. e.g. {examples}",
                       "standardize_column_names", {"mapping": mapping}, severity="medium",
                       impact=len(changed), editable=["mapping"]))

    for c in profile.columns:
        if c.semantic == "empty":
            continue
        # ---- 3. whitespace ------------------------------------------------
        if c.whitespace:
            add(Suggestion(f"trim::{c.name}", 3, f"Trim whitespace in '{c.name}'",
                           (f"{c.whitespace} value{'s have' if c.whitespace != 1 else ' has'} leading, trailing or doubled "
                            f"spaces, e.g. '{c.whitespace_example}', so it counts as different from "
                            f"'{' '.join(c.whitespace_example.split())}'."),
                           "trim_whitespace", {"columns": [c.name]}, column=c.name, severity="low",
                           impact=c.whitespace))
        # ---- 4. placeholders ----------------------------------------------
        if c.disguised_missing:
            toks = ", ".join(repr(t) for t in c.disguised_tokens[:5])
            add(Suggestion(f"missing_tokens::{c.name}", 4, f"Treat placeholders in '{c.name}' as missing",
                           f"{c.disguised_missing} cells contain {toks}, which mean 'no value' but look like data.",
                           "standardize_missing", {"columns": [c.name]}, column=c.name, severity="medium",
                           impact=c.disguised_missing))
        # ---- 5. types -----------------------------------------------------
        if c.semantic == "numeric_text":
            lost = f" {c.unparseable} value(s) can't be read as numbers and will become missing." if c.unparseable else ""
            add(Suggestion(f"numeric::{c.name}", 5, f"Convert '{c.name}' to numbers",
                           "Values like '$1,200' or '45%' are stored as text, so you can't sum or average them."
                           + lost, "convert_numeric", {"column": c.name}, column=c.name, severity="high",
                           impact=c.count - c.total_missing))
        if c.semantic == "date_text":
            fmt = f"{c.date_formats} different formats are mixed. " if c.date_formats > 1 else ""
            order = "day-first (DD/MM)" if c.dayfirst else "month-first (MM/DD)"
            amb = " Day/month order is ambiguous in this file, so check the setting." if c.dayfirst_ambiguous else ""
            lost = f" {c.unparseable} value(s) can't be parsed and will become missing." if c.unparseable else ""
            add(Suggestion(f"dates::{c.name}", 5, f"Parse '{c.name}' as dates",
                           f"{fmt}Detected {order} order.{amb}{lost}",
                           "parse_dates", {"column": c.name, "dayfirst": bool(c.dayfirst)}, column=c.name,
                           severity="high", impact=c.count - c.total_missing, editable=["dayfirst"]))
        if c.semantic == "boolean_text":
            reps = ", ".join(repr(r) for r in c.stats.get("representations", [])[:6])
            add(Suggestion(f"bool::{c.name}", 5, f"Convert '{c.name}' to true/false",
                           f"Found {reps}. One boolean type makes filters and counts reliable.",
                           "standardize_boolean", {"column": c.name}, column=c.name, severity="medium",
                           impact=c.count - c.total_missing))
        # ---- 6. categories ------------------------------------------------
        if c.case_groups:
            # most frequent spelling wins; ties go to Title-case over lower/UPPER
            def rank(t):
                raw = t[0].strip()
                return (t[1], raw[:1].isupper() and not raw.isupper(), raw == t[0], raw)
            cmap = {k: max(v, key=rank)[0].strip() for k, v in c.case_groups.items()}
            ex = next(iter(c.case_groups.values()))
            ex_txt = " / ".join(repr(r) for r, _ in ex[:3])
            add(Suggestion(f"categories::{c.name}", 6, f"Merge spelling variants in '{c.name}'",
                           f"{len(cmap)} categories appear in several spellings (e.g. {ex_txt}). "
                           "Each is mapped to its most common spelling.",
                           "normalize_categories", {"column": c.name, "mapping": cmap}, column=c.name,
                           severity="medium", impact=sum(n for g in c.case_groups.values() for _, n in g)))

    # ---- 7. duplicates -----------------------------------------------------
    n_dup = profile.duplicate_rows + profile.near_duplicate_rows
    if n_dup:
        near = (f" ({profile.near_duplicate_rows} of them only differ in spacing or capitalisation)"
                if profile.near_duplicate_rows else "")
        add(Suggestion("dedupe", 7, "Remove duplicate rows",
                       f"{n_dup} rows repeat another row{near}. This runs after the text fixes, "
                       "so those near-duplicates become exact and are removed too.",
                       "remove_duplicates", {}, severity="high", impact=n_dup))

    # ---- 8. missing values ------------------------------------------------
    for c in profile.columns:
        if c.semantic in ("empty", "identifier") or c.total_missing == 0:
            continue
        rate = c.missing_rate
        pct = f"{100 * rate:.1f}%"
        if rate >= 0.8:
            add(Suggestion(f"drop_sparse::{c.name}", 8, f"Drop mostly-empty column '{c.name}'",
                           f"{pct} of values are missing, which is too sparse to fill reliably.",
                           "drop_columns", {"columns": [c.name]}, column=c.name, severity="high",
                           impact=c.total_missing))
            continue
        numeric = c.semantic in ("numeric", "numeric_text")
        if c.semantic in ("date_text", "datetime"):
            add(Suggestion(f"flag_missing::{c.name}", 8, f"Flag missing dates in '{c.name}'",
                           f"{pct} missing. Dates shouldn't be invented, so add a '{c.name}_was_missing' "
                           "column instead of filling them.",
                           "add_missing_indicator", {"column": c.name}, column=c.name,
                           severity="low", impact=c.total_missing, default_on=False))
            continue
        if rate >= 0.05:
            add(Suggestion(f"flag_missing::{c.name}", 8, f"Add a missing-value flag for '{c.name}'",
                           f"{pct} missing. A '{c.name}_was_missing' column keeps track of which values were "
                           "filled, so nothing is hidden.",
                           "add_missing_indicator", {"column": c.name}, column=c.name, severity="low",
                           impact=c.total_missing))
        if numeric:
            skew = c.stats and abs(c.stats.get("mean", 0) - c.stats.get("median", 0)) > 0.1 * (c.stats.get("std") or 1)
            heavy = rate >= 0.3
            add(Suggestion(f"fill::{c.name}", 8, f"Fill missing '{c.name}' with the median",
                           f"{c.total_missing} values ({pct}) missing. The median is robust to outliers"
                           + (" and this column is skewed." if skew else ".")
                           + (" Off by default: with this many gaps a single filled value would distort "
                              "the distribution, so the flag column alone may be safer." if heavy else ""),
                           "fill_missing", {"column": c.name, "strategy": "median"}, column=c.name,
                           severity="medium" if rate >= 0.05 else "low", impact=c.total_missing,
                           default_on=not heavy, editable=["strategy"]))
        elif c.semantic == "boolean_text" or c.semantic == "boolean":
            add(Suggestion(f"fill::{c.name}", 8, f"Fill missing '{c.name}' with the most common value",
                           f"{c.total_missing} values ({pct}) missing.",
                           "fill_missing", {"column": c.name, "strategy": "mode"}, column=c.name,
                           severity="low", impact=c.total_missing, default_on=False, editable=["strategy"]))
        else:
            add(Suggestion(f"fill::{c.name}", 8, f"Fill missing '{c.name}' with 'Unknown'",
                           f"{c.total_missing} values ({pct}) missing. An explicit 'Unknown' label is "
                           "clearer in reports and charts than a blank.",
                           "fill_missing", {"column": c.name, "strategy": "constant", "value": "Unknown"},
                           column=c.name, severity="medium" if rate >= 0.05 else "low",
                           impact=c.total_missing, editable=["strategy", "value"]))

    # ---- 9. outliers (opt-in: unusual is not the same as wrong) -------------
    for c in profile.columns:
        if c.outliers and c.semantic in ("numeric", "numeric_text") and c.outliers / max(c.count, 1) >= 0.001:
            add(Suggestion(f"outliers::{c.name}", 9, f"Flag outliers in '{c.name}'",
                           f"{c.outliers} values fall outside 1.5×IQR. Adds '{c.name}_is_outlier' for "
                           "review and never deletes rows.",
                           "flag_outliers", {"column": c.name, "k": 1.5}, column=c.name, severity="info",
                           impact=c.outliers, default_on=False, editable=["k"]))
    out.sort(key=lambda s: s.stage)  # stable: keeps column order within a stage
    return out
