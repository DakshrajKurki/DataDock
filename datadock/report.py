"""Before/after quality report, key-column summary and an HTML export."""
from __future__ import annotations

import html
import math

import numpy as np
import pandas as pd

from .profiler import WEIGHTS, DatasetProfile


def _fmt(x) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    if isinstance(x, (int, np.integer)) or (isinstance(x, float) and float(x).is_integer() and abs(x) < 1e12):
        return f"{int(x):,}"
    ax = abs(x)
    return f"{x:,.2f}" if ax >= 1 else f"{x:.3g}"


def key_columns(df: pd.DataFrame, profile: DatasetProfile, n: int = 5) -> list[dict]:
    """Rank the most informative columns and describe each in one sentence."""
    ranked = []
    for c in profile.columns:
        if c.semantic in ("empty", "identifier") or c.unique <= 1:
            continue
        if c.name.endswith(("_was_missing", "_is_outlier")):
            continue
        s = df[c.name]
        completeness = 1 - c.missing_rate
        low_card = c.semantic in ("numeric", "numeric_text") and c.unique <= 10
        if c.semantic in ("numeric", "numeric_text") and not low_card:
            info = 1.0
        elif c.semantic in ("datetime", "date_text"):
            info = 0.85
        elif low_card or c.semantic in ("categorical", "boolean", "boolean_text"):
            p = s.value_counts(normalize=True, dropna=True).values
            info = float(-(p * np.log(p)).sum() / np.log(len(p))) if len(p) > 1 else 0.0
            info = 0.4 + 0.5 * info
        else:
            info = 0.3
        ranked.append((completeness * info, c, s))
    ranked.sort(key=lambda t: -t[0])

    out = []
    for _, c, s in ranked[:n]:
        miss = f"{100 * c.missing_rate:.1f}% missing" if c.missing_rate else "no gaps"
        flag = f"{c.name}_was_missing"
        if flag in df.columns and df[flag].any():
            miss = f"{int(df[flag].sum()):,} gaps filled (flagged in {flag})"
        if pd.api.types.is_bool_dtype(s) or str(s.dtype) == "boolean":
            rate = s.mean()
            text = f"true/false; {100 * rate:.1f}% true, {miss}."
        elif pd.api.types.is_numeric_dtype(s) and c.unique <= 10:
            vc = s.value_counts(normalize=True)
            text = (f"{c.unique} distinct values; most common {_fmt(vc.index[0])} "
                    f"({100 * vc.iloc[0]:.0f}%), {miss}.")
        elif pd.api.types.is_numeric_dtype(s):
            x = s.dropna()
            text = (f"numeric; median {_fmt(x.median())}, range {_fmt(x.min())} to {_fmt(x.max())}, {miss}"
                    + (f", {c.outliers} outliers" if c.outliers else "") + ".")
        elif pd.api.types.is_datetime64_any_dtype(s):
            x = s.dropna()
            text = f"dates from {x.min():%Y-%m-%d} to {x.max():%Y-%m-%d}, {miss}."
        else:
            vc = s.value_counts(normalize=True)
            top = vc.index[0] if len(vc) else "—"
            text = (f"{c.unique} categories; most common '{top}' ({100 * vc.iloc[0]:.0f}%), {miss}."
                    if len(vc) else f"text, {miss}.")
        out.append({"column": c.name, "summary": text})
    return out


def comparison_table(before: DatasetProfile, after: DatasetProfile) -> pd.DataFrame:
    rows = [{"metric": "Quality score", "before": before.score, "after": after.score}]
    for k in WEIGHTS:
        rows.append({"metric": k.capitalize(), "before": round(100 * before.dimensions[k], 1),
                     "after": round(100 * after.dimensions[k], 1)})
    rows += [
        {"metric": "Rows", "before": before.rows, "after": after.rows},
        {"metric": "Columns", "before": len(before.columns), "after": len(after.columns)},
        {"metric": "Missing cells", "before": sum(c.total_missing for c in before.columns),
         "after": sum(c.total_missing for c in after.columns)},
        {"metric": "Duplicate rows", "before": before.duplicate_rows, "after": after.duplicate_rows},
        {"metric": "Open issues", "before": before.n_issues, "after": after.n_issues},
    ]
    return pd.DataFrame(rows)


def html_report(name: str, before: DatasetProfile, after: DatasetProfile, step_log, key_cols,
                load_info: dict | None = None) -> str:
    comp = comparison_table(before, after)
    comp_rows = "".join(
        f"<tr><td>{html.escape(r.metric)}</td><td>{_fmt(r.before)}</td><td>{_fmt(r.after)}</td></tr>"
        for r in comp.itertuples())
    steps = "".join(
        f"<tr><td>{i}</td><td>{html.escape(s.title)}</td><td>{s.rows_before:,} → {s.rows_after:,}</td>"
        f"<td>{s.cols_before} → {s.cols_after}</td><td>{s.cells_changed:,}</td></tr>"
        for i, s in enumerate(step_log, 1)) or "<tr><td colspan=5>No fixes applied</td></tr>"
    keys = "".join(f"<li><b>{html.escape(k['column'])}</b>: {html.escape(k['summary'])}</li>" for k in key_cols)
    cols_before = before.summary_table().to_html(index=False, classes="t", border=0, escape=True)
    cols_after = after.summary_table().to_html(index=False, classes="t", border=0, escape=True)
    bars = "".join(
        f"""<div class=dim><span>{k.capitalize()}</span>
        <div class=bar><i style="width:{100 * before.dimensions[k]:.0f}%" class=b></i></div>
        <div class=bar><i style="width:{100 * after.dimensions[k]:.0f}%" class=a></i></div>
        <em>{100 * before.dimensions[k]:.0f} → {100 * after.dimensions[k]:.0f}</em></div>"""
        for k in WEIGHTS)
    load = ""
    if load_info:
        load = ("<p class=muted>Loaded with encoding <b>{encoding}</b>, delimiter <b>{delimiter}</b>; "
                "{banner_rows_skipped} banner row(s) and {malformed_lines_skipped} malformed line(s) "
                "skipped.</p>").format(**load_info)
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>DataDock report: {html.escape(name)}</title>
<style>
body{{font-family:-apple-system,Segoe UI,Inter,sans-serif;max-width:1100px;margin:40px auto;padding:0 24px;color:#1f2430}}
h1{{margin-bottom:4px}} h2{{margin-top:36px;border-bottom:1px solid #e6e8ee;padding-bottom:6px}}
.muted{{color:#6b7280}} .hero{{display:flex;gap:16px;margin:24px 0}}
.card{{flex:1;border:1px solid #e6e8ee;border-radius:12px;padding:16px}}
.card b{{font-size:28px;display:block;white-space:nowrap}}
.t{{border-collapse:collapse;width:100%;font-size:13px}} .t th,.t td{{text-align:left;padding:6px 8px;border-bottom:1px solid #eef0f4}}
table.s{{border-collapse:collapse;width:100%;font-size:14px}} table.s td,table.s th{{padding:6px 8px;border-bottom:1px solid #eef0f4;text-align:left}}
.dim{{display:grid;grid-template-columns:120px 1fr 1fr 90px;gap:10px;align-items:center;margin:6px 0;font-size:14px}}
.bar{{background:#f1f3f7;border-radius:6px;height:12px;overflow:hidden}} .bar i{{display:block;height:100%}}
.b{{background:#c7cbd6}} .a{{background:#2f6fed}} em{{font-style:normal;color:#6b7280}}
</style></head><body>
<h1>DataDock quality report</h1>
<div class=muted>{html.escape(name)}</div>{load}
<div class=hero>
 <div class=card>Quality score before<b>{before.score:.0f}</b></div>
 <div class=card>Quality score after<b style="color:#2f6fed">{after.score:.0f}</b></div>
 <div class=card>Rows<b>{before.rows:,} → {after.rows:,}</b></div>
 <div class=card>Fixes applied<b>{len(step_log)}</b></div>
</div>
<h2>Quality dimensions <span class=muted style="font-size:13px">(grey = before, blue = after)</span></h2>{bars}
<h2>Before vs after</h2><table class=s><tr><th>Metric</th><th>Before</th><th>After</th></tr>{comp_rows}</table>
<h2>Most important columns</h2><ul>{keys}</ul>
<h2>Cleaning steps</h2><table class=s><tr><th>#</th><th>Step</th><th>Rows</th><th>Columns</th><th>Cells changed</th></tr>{steps}</table>
<h2>Column profile: before</h2>{cols_before}
<h2>Column profile: after</h2>{cols_after}
<p class=muted style="margin-top:40px">Generated by DataDock</p>
</body></html>"""
