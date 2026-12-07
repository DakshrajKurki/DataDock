"""DataDock: Streamlit front end.

Run locally:  streamlit run app.py
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd
try:
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except ImportError:            # e.g. the in-browser demo: fall back to Altair (ships with Streamlit)
    import altair as alt
    HAS_PLOTLY = False
import streamlit as st

from datadock import (
    STAGES, Recipe, comparison_table, html_report, key_columns, load_csv, profile_dataframe, suggest_fixes,
)
from datadock.ops import OPS, parse_number
from datadock.profiler import WEIGHTS

ROOT = Path(__file__).parent
SAMPLES = ROOT / "sample_data"
BLUE, GREY, INK = "#2F6FED", "#C7CBD6", "#1F2430"
SEV_BADGE = {"high": ":red-badge[High]", "medium": ":orange-badge[Medium]",
             "low": ":blue-badge[Low]", "info": ":gray-badge[Optional]"}

st.set_page_config(page_title="DataDock", page_icon="⚓", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1300px}
div[data-testid="stMetricValue"] {font-size: 1.8rem}
.dd-hero h1 {font-size: 2.6rem; margin-bottom: 0}
.dd-step {border: 1px solid #E6E8EE; border-radius: 12px; padding: 16px 18px; height: 100%}
.dd-step b {color: #2F6FED}
.dd-muted {color: #6B7280; font-size: 0.9rem}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Cached computation
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False, max_entries=8)
def load(data: bytes):
    return load_csv(data)


@st.cache_data(show_spinner=False, max_entries=8)
def analyse(data: bytes):
    df, info = load(data)
    prof = profile_dataframe(df)
    return prof, suggest_fixes(prof, df)


@st.cache_data(show_spinner=False, max_entries=8)
def structural_base(data: bytes, ops_key: tuple):
    """Raw data with only the row-level structural fixes, used for previews."""
    df, _ = load(data)
    for op in ops_key:
        df = OPS[op](df)
    return df.reset_index(drop=True)


@st.cache_data(show_spinner=False, max_entries=4)
def run_recipe(data: bytes, recipe_json: str):
    df, _ = load(data)
    recipe = Recipe.from_json(recipe_json)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        clean, log = recipe.apply(df)
    return clean, log, profile_dataframe(clean), buf.getvalue()


# --------------------------------------------------------------------------- #
# Charts
# --------------------------------------------------------------------------- #
def gauge(score: float, title: str = "Quality score"):
    if not HAS_PLOTLY:
        return _gauge_alt(score, title)
    color = "#D64545" if score < 60 else "#E8A33D" if score < 80 else "#2E9E6A"
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=score, number={"suffix": "", "font": {"size": 44, "color": INK}},
        title={"text": title, "font": {"size": 14, "color": "#6B7280"}},
        gauge={"axis": {"range": [0, 100], "tickwidth": 0, "tickcolor": "white", "showticklabels": False},
               "bar": {"color": color, "thickness": 0.75}, "bgcolor": "#F1F3F7", "borderwidth": 0},
    ))
    fig.update_layout(height=210, margin=dict(l=20, r=20, t=40, b=0))
    return fig


def dimension_chart(before: dict, after: dict | None = None):
    if not HAS_PLOTLY:
        return _dimension_alt(before, after)
    names = [k.capitalize() for k in WEIGHTS]
    fig = go.Figure()
    fig.add_bar(y=names, x=[100 * before[k] for k in WEIGHTS], orientation="h",
                name="Before" if after else "Score", marker_color=GREY if after else BLUE,
                text=[f"{100 * before[k]:.0f}" for k in WEIGHTS], textposition="outside")
    if after:
        fig.add_bar(y=names, x=[100 * after[k] for k in WEIGHTS], orientation="h", name="After",
                    marker_color=BLUE, text=[f"{100 * after[k]:.0f}" for k in WEIGHTS], textposition="outside")
    fig.update_layout(barmode="group", height=260 if not after else 320, xaxis=dict(range=[0, 110], visible=False),
                      yaxis=dict(autorange="reversed"), margin=dict(l=0, r=10, t=10, b=0),
                      legend=dict(orientation="h", y=1.12, x=0), plot_bgcolor="white", bargap=0.25)
    return fig


def column_chart(s: pd.Series, semantic: str):
    if not HAS_PLOTLY:
        return _column_alt(s, semantic)
    if semantic in ("numeric", "numeric_text", "identifier"):
        x = s.map(parse_number).dropna() if semantic == "numeric_text" else pd.to_numeric(s, errors="coerce").dropna()
        fig = go.Figure(go.Histogram(x=x, nbinsx=40, marker_color=BLUE))
        fig.update_layout(height=260, margin=dict(l=0, r=0, t=10, b=0), plot_bgcolor="white", bargap=0.05)
        return fig
    vc = s.astype(str).value_counts().head(15)[::-1]
    fig = go.Figure(go.Bar(x=vc.values, y=[v if v.strip() else repr(v) for v in vc.index], orientation="h",
                           marker_color=BLUE))
    fig.update_layout(height=max(200, 22 * len(vc) + 40), margin=dict(l=0, r=0, t=10, b=0), plot_bgcolor="white")
    return fig


# Altair fallbacks, used only when plotly isn't installed ---------------------- #
def _gauge_alt(score: float, title: str):
    color = "#D64545" if score < 60 else "#E8A33D" if score < 80 else "#2E9E6A"
    data = pd.DataFrame({"part": ["score", "rest"], "v": [score, 100 - score]})
    arc = alt.Chart(data).mark_arc(innerRadius=62, outerRadius=82).encode(
        theta=alt.Theta("v:Q", stack=True),
        color=alt.Color("part:N", scale=alt.Scale(domain=["score", "rest"], range=[color, "#F1F3F7"]), legend=None),
        order=alt.Order("part:N", sort="descending"))
    txt = alt.Chart(pd.DataFrame({"t": [f"{score:.0f}"]})).mark_text(fontSize=38, color=INK, dy=-6).encode(text="t:N")
    lab = alt.Chart(pd.DataFrame({"t": [title]})).mark_text(fontSize=12, color="#6B7280", dy=24).encode(text="t:N")
    return (arc + txt + lab).properties(height=200)


def _dimension_alt(before: dict, after: dict | None):
    rows = [{"dimension": k.capitalize(), "phase": "Before" if after else "Score", "value": 100 * before[k]}
            for k in WEIGHTS]
    if after:
        rows += [{"dimension": k.capitalize(), "phase": "After", "value": 100 * after[k]} for k in WEIGHTS]
    df = pd.DataFrame(rows)
    order = [k.capitalize() for k in WEIGHTS]
    domain = ["Before", "After"] if after else ["Score"]
    rng = [GREY, BLUE] if after else [BLUE]
    base = alt.Chart(df).encode(
        y=alt.Y("dimension:N", sort=order, title=None),
        yOffset=alt.YOffset("phase:N", sort=domain),
        x=alt.X("value:Q", scale=alt.Scale(domain=[0, 110]), axis=None))
    bars = base.mark_bar().encode(color=alt.Color("phase:N", scale=alt.Scale(domain=domain, range=rng),
                                                  legend=alt.Legend(orient="top", title=None) if after else None))
    labels = base.mark_text(align="left", dx=4, color="#6B7280").encode(text=alt.Text("value:Q", format=".0f"))
    return (bars + labels).properties(height=320 if after else 260)


def _column_alt(s: pd.Series, semantic: str):
    if semantic in ("numeric", "numeric_text", "identifier"):
        x = s.map(parse_number).dropna() if semantic == "numeric_text" else pd.to_numeric(s, errors="coerce").dropna()
        return alt.Chart(pd.DataFrame({"value": x.astype(float)})).mark_bar(color=BLUE).encode(
            x=alt.X("value:Q", bin=alt.Bin(maxbins=40), title=None), y=alt.Y("count()", title=None)
        ).properties(height=260)
    vc = s.astype(str).value_counts().head(15)
    df = pd.DataFrame({"value": [v if v.strip() else repr(v) for v in vc.index], "rows": vc.values})
    return alt.Chart(df).mark_bar(color=BLUE).encode(
        y=alt.Y("value:N", sort="-x", title=None), x=alt.X("rows:Q", title=None)
    ).properties(height=max(200, 22 * len(vc) + 40))


def show(container, fig):
    if HAS_PLOTLY:
        container.plotly_chart(fig, config={"displayModeBar": False})
    else:
        container.altair_chart(fig)


# --------------------------------------------------------------------------- #
# Sidebar: input
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("## ⚓ DataDock")
    st.caption("Self-service onboarding for messy CSV data")
    upload = st.file_uploader("Upload a CSV", type=["csv", "txt", "tsv"])
    samples = sorted(SAMPLES.glob("*.csv")) if SAMPLES.exists() else []
    sample = None
    if samples:
        sample = st.selectbox("…or try a deliberately messy sample", ["—"] + [p.name for p in samples])
    st.divider()
    st.markdown(
        "**How it works**\n\n1. Upload a file and read the profile\n2. Review every suggested fix\n"
        "3. Download the clean data, the report and a reusable Python recipe")
    st.caption("Files are processed in memory and never stored.")

if upload is not None:
    data, fname = upload.getvalue(), upload.name
elif sample and sample != "—":
    data, fname = (SAMPLES / sample).read_bytes(), sample
else:
    data, fname = None, None

# --------------------------------------------------------------------------- #
# Landing
# --------------------------------------------------------------------------- #
if data is None:
    st.markdown('<div class="dd-hero"><h1>DataDock</h1></div>', unsafe_allow_html=True)
    st.markdown("#### Turn a messy client export into analysis-ready data, with a recipe you can rerun next month.")
    st.write("")
    c1, c2, c3 = st.columns(3)
    c1.markdown('<div class="dd-step"><b>1 · Profile</b><br>Types, missing values, duplicates, outliers '
                'and format problems for every column, plus one quality score.</div>', unsafe_allow_html=True)
    c2.markdown('<div class="dd-step"><b>2 · Review</b><br>Concrete fixes with a before/after preview. '
                'Nothing changes until you approve it.</div>', unsafe_allow_html=True)
    c3.markdown('<div class="dd-step"><b>3 · Export</b><br>Clean CSV, a before/after quality report, and the '
                'cleaning steps as a standalone Python script.</div>', unsafe_allow_html=True)
    st.write("")
    st.info("Upload a CSV in the sidebar, or pick one of the messy samples to see it in action.", icon="👈")
    st.stop()

# --------------------------------------------------------------------------- #
# Analysis state
# --------------------------------------------------------------------------- #
digest = hashlib.md5(data).hexdigest()
with st.spinner("Profiling your data…"):
    try:
        raw_df, info = load(data)
        before, suggestions = analyse(data)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Couldn't read this file as a CSV: {exc}")
        st.stop()

if st.session_state.get("digest") != digest:
    st.session_state.digest = digest
    st.session_state.params = {s.id: dict(s.params) for s in suggestions}
    for s in suggestions:
        st.session_state[f"sug_{digest}_{s.id}"] = s.default_on
    st.session_state.pop("result", None)

params = st.session_state.params
struct_ops = tuple(s.op for s in suggestions if s.stage == 1 and s.op != "drop_columns")
base_df = structural_base(data, struct_ops)


def approved_ids() -> set:
    return {s.id for s in suggestions if st.session_state.get(f"sug_{digest}_{s.id}")}


def current_recipe() -> Recipe:
    sugs = []
    for s in suggestions:
        sugs.append(replace(s, params=params[s.id]))
    return Recipe.from_suggestions(sugs, approved_ids(), source=fname)


st.markdown(f"### {fname}")
st.caption(f"{before.rows:,} rows × {len(before.columns)} columns · encoding {info['encoding']} · "
           f"delimiter '{info['delimiter']}' · {info['banner_rows_skipped']} banner row(s) and "
           f"{info['malformed_lines_skipped']} malformed line(s) skipped on load")

tab_profile, tab_fix, tab_result, tab_rerun = st.tabs(
    ["① Profile", f"② Review fixes ({len(suggestions)})", "③ Results & export", "↻ Rerun a recipe"])

# --------------------------------------------------------------------------- #
# 1. Profile
# --------------------------------------------------------------------------- #
with tab_profile:
    g, m = st.columns([1, 2])
    with g:
        show(st, gauge(before.score))
    with m:
        cells = before.rows * max(len(before.columns), 1)
        missing = sum(c.total_missing for c in before.columns)
        a, b, c, d = st.columns(4)
        a.metric("Rows", f"{before.rows:,}")
        b.metric("Columns", len(before.columns))
        c.metric("Missing cells", f"{100 * missing / max(cells, 1):.1f}%")
        d.metric("Issues found", before.n_issues)
        show(st, dimension_chart(before.dimensions))

    if before.issues:
        st.markdown("**File-level problems**")
        for i in before.issues:
            st.markdown(f"{SEV_BADGE[i.severity]} {i.message}")

    st.markdown("#### Columns")
    st.dataframe(
        before.summary_table(), hide_index=True,
        column_config={"quality": st.column_config.ProgressColumn("quality", min_value=0, max_value=100, format="%d"),
                       "issues": st.column_config.TextColumn(width="large")},
    )

    st.markdown("#### Inspect a column")
    col_name = st.selectbox("Column", [c.name for c in before.columns], label_visibility="collapsed")
    cp = before.column(col_name)
    left, right = st.columns([1, 2])
    with left:
        st.markdown(f"**Detected type:** `{cp.semantic}` (stored as `{cp.dtype}`)")
        st.markdown(f"**Missing:** {cp.total_missing:,} ({100 * cp.missing_rate:.1f}%)"
                    + (f", of which {cp.disguised_missing} are placeholders" if cp.disguised_missing else ""))
        st.markdown(f"**Unique values:** {cp.unique:,}")
        if cp.stats and "median" in cp.stats:
            st.markdown(" · ".join(f"**{k}** {v:,.3g}" for k, v in cp.stats.items()))
        if cp.outliers:
            st.markdown(f"**Outliers (1.5×IQR):** {cp.outliers:,}")
        for i in cp.issues:
            st.markdown(f"{SEV_BADGE[i.severity]} {i.message}")
        if not cp.issues:
            st.success("No problems found in this column.")
    with right:
        if cp.semantic != "empty":
            show(st, column_chart(raw_df[col_name].dropna(), cp.semantic))

    with st.expander("Raw data preview"):
        st.dataframe(raw_df.head(200))

    with st.expander("Full ydata-profiling report (optional)"):
        try:
            try:
                from data_profiling import ProfileReport  # successor package
            except ImportError:
                from ydata_profiling import ProfileReport
            if st.button("Generate full report (can take a minute on large files)"):
                with st.spinner("Running ydata-profiling…"):
                    rep = ProfileReport(raw_df, minimal=len(raw_df) > 20000, title=fname, progress_bar=False)
                    st.components.v1.html(rep.to_html(), height=900, scrolling=True)
        except ImportError:
            st.caption("Install `ydata-profiling` (see requirements-full.txt) to enable the full exploratory report.")

# --------------------------------------------------------------------------- #
# 2. Review fixes
# --------------------------------------------------------------------------- #
def preview(sug) -> None:
    """Show what one fix would change, on the structurally-cleaned data."""
    sample = base_df.head(5000)
    p = params[sug.id]
    if sug.op in ("drop_repeated_header_rows", "drop_empty_rows"):
        st.caption(f"{sug.impact} row(s) will be removed.")
        return
    if sug.op == "remove_duplicates":
        st.caption("Duplicates are checked after the text fixes above, so the final count can be higher.")
        return
    if sug.op == "drop_columns":
        st.caption("Columns removed: " + ", ".join(p["columns"]))
        return
    if sug.op == "standardize_column_names":
        table = pd.DataFrame({"current name": list(p["mapping"]), "new name": list(p["mapping"].values())})
        edited = st.data_editor(table, hide_index=True, disabled=["current name"],
                                key=f"map_{digest}")
        params[sug.id] = {"mapping": dict(zip(edited["current name"], edited["new name"]))}
        return
    col = sug.column
    if sug.op == "parse_dates":
        p["dayfirst"] = st.toggle("Day comes first (DD/MM/YYYY)", value=p["dayfirst"], key=f"df_{digest}_{sug.id}")
    if sug.op == "fill_missing":
        opts = ["median", "mean", "mode", "constant"]
        p["strategy"] = st.selectbox("Fill with", opts, index=opts.index(p.get("strategy", "median")),
                                     key=f"fs_{digest}_{sug.id}")
        if p["strategy"] == "constant":
            p["value"] = st.text_input("Value", value=str(p.get("value") or "Unknown"), key=f"fv_{digest}_{sug.id}")
    if sug.op == "flag_outliers":
        p["k"] = st.slider("IQR multiplier", 1.0, 5.0, float(p.get("k", 1.5)), 0.5, key=f"k_{digest}_{sug.id}")
    if col not in sample.columns:
        return
    try:
        after = OPS[sug.op](sample, **p)
    except Exception as exc:  # noqa: BLE001
        st.caption(f"Preview unavailable: {exc}")
        return
    new_cols = [c for c in after.columns if c not in sample.columns]
    if new_cols:
        st.caption(f"Adds column {', '.join(new_cols)}: {int(after[new_cols[0]].sum())} rows flagged in the preview.")
        if sug.op != "add_missing_indicator":
            return
    b = sample[col].astype("string").fillna("∅")
    a = after[col].astype("string").fillna("∅")
    changed = pd.DataFrame({"before": b, "after": a})[b != a]
    if changed.empty:
        st.caption("No visible change in the preview sample.")
        return
    summary = changed.value_counts().reset_index().rename(columns={"count": "rows"}).head(10)
    st.dataframe(summary, hide_index=True)


with tab_fix:
    st.markdown("Every fix is explained, previewed and reversible until you apply it. "
                "Recommended fixes are pre-selected; optional ones are off.")
    b1, b2, b3, _ = st.columns([1.2, 1, 1, 3])
    if b1.button("Select recommended"):
        for s in suggestions:
            st.session_state[f"sug_{digest}_{s.id}"] = s.default_on
        st.rerun()
    if b2.button("Select all"):
        for s in suggestions:
            st.session_state[f"sug_{digest}_{s.id}"] = True
        st.rerun()
    if b3.button("Clear all"):
        for s in suggestions:
            st.session_state[f"sug_{digest}_{s.id}"] = False
        st.rerun()

    if not suggestions:
        st.success("No fixes needed. This file is already clean.")
    for stage, label in STAGES.items():
        group = [s for s in suggestions if s.stage == stage]
        if not group:
            continue
        st.markdown(f"##### {label}")
        for s in group:
            row = st.container(border=True)
            c1, c2 = row.columns([0.06, 0.94])
            c1.checkbox("apply", key=f"sug_{digest}_{s.id}", label_visibility="collapsed")
            c2.markdown(f"**{s.title}** {SEV_BADGE[s.severity]}")
            c2.caption(s.rationale)
            with c2.expander("Preview & options"):
                preview(s)

    st.divider()
    n_sel = len(approved_ids())
    if st.button(f"Apply {n_sel} selected fix(es)", type="primary", disabled=n_sel == 0, width="stretch"):
        recipe = current_recipe()
        with st.spinner("Cleaning…"):
            clean, log, after, warnings_txt = run_recipe(data, recipe.to_json())
        st.session_state.result = {"recipe": recipe, "clean": clean, "log": log, "after": after,
                                   "approved": approved_ids()}
        st.success(f"Done. Quality score {before.score:.0f} → {after.score:.0f}. Open **③ Results & export**.")

# --------------------------------------------------------------------------- #
# 3. Results
# --------------------------------------------------------------------------- #
with tab_result:
    res = st.session_state.get("result")
    if not res:
        st.info("Review the fixes in step ② and click **Apply** to see results here.")
    else:
        if res["approved"] != approved_ids():
            st.warning("Your selection changed since the last run. Click **Apply** in step ② to update.")
        after, clean, recipe, log = res["after"], res["clean"], res["recipe"], res["log"]
        g1, g2, m = st.columns([1, 1, 2])
        show(g1, gauge(before.score, "Before"))
        show(g2, gauge(after.score, "After"))
        with m:
            x, y = st.columns(2)
            x.metric("Rows", f"{after.rows:,}", f"{after.rows - before.rows:,}", delta_color="off")
            y.metric("Issues", after.n_issues, f"{after.n_issues - before.n_issues}", delta_color="inverse")
            mb = sum(c.total_missing for c in before.columns)
            ma = sum(c.total_missing for c in after.columns)
            x.metric("Missing cells", f"{ma:,}", f"{ma - mb:,}", delta_color="inverse")
            y.metric("Fixes applied", len(recipe.steps))

        l, r = st.columns([1, 1])
        with l:
            st.markdown("#### Quality dimensions")
            show(st, dimension_chart(before.dimensions, after.dimensions))
        with r:
            st.markdown("#### Most important columns")
            keys = key_columns(clean, after)
            for k in keys:
                st.markdown(f"- **{k['column']}**: {k['summary']}")

        st.markdown("#### Downloads")
        if sys.platform == "emscripten":   # running in the in-browser demo (stlite / Pyodide)
            st.caption("This in-browser preview can't save files. Copy the recipe from **Recipe script** "
                       "below, or run DataDock locally / on Streamlit Cloud to download everything.")
        stem = Path(fname).stem
        d1, d2, d3, d4 = st.columns(4)
        d1.download_button("⬇ Cleaned CSV", clean.to_csv(index=False).encode(), f"{stem}_clean.csv",
                           "text/csv", width="stretch", type="primary")
        d2.download_button("⬇ Recipe (.py)", recipe.to_python().encode(), f"clean_{stem}.py",
                           "text/x-python", width="stretch")
        d3.download_button("⬇ Recipe (.json)", recipe.to_json().encode(), f"{stem}_recipe.json",
                           "application/json", width="stretch")
        d4.download_button("⬇ Quality report (.html)",
                           html_report(fname, before, after, log, keys, info).encode(),
                           f"{stem}_report.html", "text/html", width="stretch")

        with st.expander("Before vs after"):
            st.dataframe(comparison_table(before, after), hide_index=True)
        with st.expander("Cleaning log"):
            st.dataframe(pd.DataFrame([{
                "#": i, "step": s.title, "rows": f"{s.rows_before:,} → {s.rows_after:,}",
                "columns": f"{s.cols_before} → {s.cols_after}", "cells changed": s.cells_changed,
                "ms": round(1000 * s.seconds, 1)} for i, s in enumerate(log, 1)]),
                hide_index=True)
        with st.expander("Cleaned data"):
            st.dataframe(clean.head(500))
        with st.expander("Recipe script"):
            code = recipe.to_python()
            st.code(code[code.index("def clean("):], language="python")
            st.caption("The downloaded script also contains DataDock's cleaning functions, so it runs "
                       "anywhere with just pandas installed.")

# --------------------------------------------------------------------------- #
# 4. Rerun a saved recipe
# --------------------------------------------------------------------------- #
with tab_rerun:
    st.markdown("Got next month's export? Load the recipe you saved and get the same cleaning in one click.")
    rj = st.file_uploader("Recipe (.json)", type=["json"], key="rerun_recipe")
    rc = st.file_uploader("New CSV", type=["csv", "txt", "tsv"], key="rerun_csv")
    if rj and rc:
        try:
            recipe2 = Recipe.from_json(rj.getvalue())
        except ValueError as exc:
            st.error(str(exc))
        else:
            new_bytes = rc.getvalue()
            new_df, _ = load(new_bytes)
            with st.spinner("Applying recipe…"):
                clean2, log2, after2, warn = run_recipe(new_bytes, recipe2.to_json())
            b2 = profile_dataframe(new_df)
            a, b, c = st.columns(3)
            a.metric("Quality score", f"{after2.score:.0f}", f"{after2.score - b2.score:+.0f}")
            b.metric("Rows", f"{len(clean2):,}", f"{len(clean2) - len(new_df):,}", delta_color="off")
            c.metric("Steps applied", sum(1 for s in log2) - warn.count("skipped"))
            if warn.strip():
                st.warning("Some steps were skipped because their column wasn't in this file:\n\n"
                           + "\n".join(f"- {ln.replace('[datadock] ', '')}" for ln in warn.strip().splitlines()))
            st.dataframe(clean2.head(200))
            st.download_button("⬇ Cleaned CSV", clean2.to_csv(index=False).encode(),
                               f"{Path(rc.name).stem}_clean.csv", "text/csv", type="primary")
