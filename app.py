"""DataDock: Streamlit front end.

Run locally:  streamlit run app.py
"""
from __future__ import annotations

import contextlib
import hashlib
import html
import io
import json
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd
import streamlit as st

from datadock import (
    STAGES, Recipe, comparison_table, html_report, key_columns, load_csv, profile_dataframe, suggest_fixes,
)
from datadock.ops import OPS, parse_number
from datadock.profiler import WEIGHTS

try:
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except ImportError:            # e.g. an in-browser build without plotly: fall back to Altair
    import altair as alt
    HAS_PLOTLY = False

ROOT = Path(__file__).parent
SAMPLES = ROOT / "sample_data"
BENCH = ROOT / "benchmarks" / "results.json"
BLUE, INK, MUTED = "#2F5BEA", "#14171F", "#667085"
E = html.escape

SAMPLE_INFO = {
    "titanic": ("Titanic passengers", "Booleans as Yes/Y/1, fares as \"$7.25\", a repeated header"),
    "taxis": ("NYC taxi trips", "Timestamps in three formats, money as text, near-duplicates"),
    "penguins": ("Palmer penguins", "SEX / sex / Sex, placeholder nulls, banner rows"),
    "tips": ("Restaurant tips", "Smoker as Yes/N/0, bill amounts with currency symbols"),
    "mpg": ("Car fuel economy", "Stray spaces in car names, displacement as text"),
    "planets": ("Exoplanets", "A column that is 52% empty, mixed date formats"),
    "healthexp": ("Health spending", "Spending as \"$1,234.50\", messy country labels"),
    "diamonds": ("Diamond prices", "55k rows. The large one: try it for speed"),
}

st.set_page_config(page_title="DataDock · clean messy CSVs", page_icon="⚓", layout="wide",
                   initial_sidebar_state="collapsed")

# --------------------------------------------------------------------------- #
# Styles
# --------------------------------------------------------------------------- #
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');
html, body, [class*="css"], .stMarkdown, .stButton button, input, textarea, select {font-family: Inter, -apple-system, "Segoe UI", sans-serif}
code, pre, .mono {font-family: "JetBrains Mono", ui-monospace, monospace !important}
.block-container {padding-top: 1.6rem; padding-bottom: 4rem; max-width: 1240px}
header[data-testid="stHeader"] {background: transparent; height: 0}
[data-testid="stSidebarCollapsedControl"], section[data-testid="stSidebar"] {display: none}
h1, h2, h3, h4 {letter-spacing: -0.02em; color: #14171F}
div[data-testid="stVerticalBlockBorderWrapper"] {border-radius: 14px}

/* brand bar */
.dd-bar {display:flex; align-items:center; gap:12px; margin-bottom: 4px}
.dd-logo {width:34px; height:34px; border-radius:10px; background:#14171F; display:grid; place-items:center}
.dd-brand {font-weight:800; font-size:19px; letter-spacing:-0.02em; color:#14171F}
.dd-tag {color:#667085; font-size:14px}

/* hero */
.dd-hero {background: radial-gradient(1200px 400px at 85% -20%, #DCE5FF 0%, rgba(220,229,255,0) 60%), #F7F8FB;
  border:1px solid #E7E9F0; border-radius: 22px; padding: 44px 44px 36px; margin: 14px 0 22px}
.dd-hero h1 {font-size: clamp(32px, 4vw, 48px) !important; line-height:1.05 !important; margin:0 0 14px; font-weight:800 !important; color:#14171F !important; padding:0 !important}
.dd-hero h1 span {color:inherit !important}
.dd-hero h1 span.hl {color:#2F5BEA !important}
.dd-hero p {font-size:18px; color:#475467; max-width: 640px; margin:0}
.dd-stats {display:flex; gap:28px; flex-wrap:wrap; margin-top:28px}
.dd-stat b {display:block; font-size:26px; font-weight:800; color:#14171F; letter-spacing:-0.02em}
.dd-stat span {font-size:13px; color:#667085}

/* cards */
.dd-card {background:#fff; border:1px solid #E7E9F0; border-radius:16px; padding:20px 22px; height:100%}
.dd-card h4 {margin:0 0 6px; font-size:16px}
.dd-card p {margin:0; color:#667085; font-size:14px; line-height:1.5}
.dd-step-n {width:28px; height:28px; border-radius:8px; background:#EEF2FF; color:#2F5BEA; font-weight:700;
  display:grid; place-items:center; font-size:14px; margin-bottom:12px}
.dd-label {font-size:12px; font-weight:600; color:#667085; text-transform:none; margin: 2px 0 10px}

/* file header */
.dd-file {display:flex; align-items:center; gap:14px; flex-wrap:wrap}
.dd-file h2 {margin:0; font-size:24px}
.dd-chip {display:inline-flex; align-items:center; gap:6px; padding:4px 10px; border-radius:999px; background:#F2F4F7;
  color:#344054; font-size:12.5px; font-weight:500; white-space:nowrap}
.dd-chip.warn {background:#FFF4E5; color:#9A5B00}

/* score ring + kpis */
.dd-score {display:flex; align-items:center; gap:22px}
.dd-ring {position:relative; width:132px; height:132px; flex:none}
.dd-ring svg {transform: rotate(-90deg)}
.dd-ring .v {position:absolute; inset:0; display:grid; place-items:center; text-align:center}
.dd-ring .v b {font-size:38px; font-weight:800; letter-spacing:-0.03em; line-height:1; color:#14171F}
.dd-ring .v span {font-size:11px; color:#667085; display:block; margin-top:2px}
.dd-grade {display:inline-block; padding:3px 10px; border-radius:999px; font-size:12px; font-weight:600}
.dd-kpis {display:grid; grid-template-columns: repeat(4, minmax(0,1fr)); gap:12px}
.dd-kpi {background:#fff; border:1px solid #E7E9F0; border-radius:14px; padding:14px 16px}
.dd-kpi span {font-size:12.5px; color:#667085}
.dd-kpi b {display:block; font-size:24px; font-weight:700; letter-spacing:-0.02em; color:#14171F; margin-top:2px}
.dd-kpi i {font-style:normal; font-size:12px; font-weight:600}
@media (max-width: 900px) {.dd-kpis {grid-template-columns: repeat(2, minmax(0,1fr))}}

/* dimension bars */
.dd-dim {display:grid; grid-template-columns: 112px minmax(0,1fr) 64px; align-items:center; gap:12px; margin:10px 0}
.dd-dim .n {font-size:13.5px; color:#344054; font-weight:500}
.dd-track {position:relative; height:10px; border-radius:99px; background:#F0F2F6; overflow:hidden}
.dd-track i {position:absolute; left:0; top:0; bottom:0; border-radius:99px}
.dd-dim .s {font-size:13px; color:#344054; text-align:right; font-variant-numeric: tabular-nums; white-space:nowrap}
.dd-legend {display:flex; gap:16px; font-size:12.5px; color:#667085; margin-bottom:4px}
.dd-legend i {display:inline-block; width:10px; height:10px; border-radius:3px; margin-right:6px; vertical-align:-1px}

/* issue list */
.dd-issue {display:flex; align-items:flex-start; gap:10px; padding:9px 0; border-bottom:1px solid #F0F2F6; font-size:14px; color:#344054}
.dd-issue:last-child {border-bottom:none}
.dd-sev {flex:none; font-size:11px; font-weight:700; padding:2px 8px; border-radius:6px; margin-top:1px}
.sev-high {background:#FEE4E2; color:#B42318} .sev-medium {background:#FEF0C7; color:#93370D}
.sev-low {background:#E0EAFF; color:#2F5BEA} .sev-info {background:#F2F4F7; color:#475467}

/* review rows */
.dd-fix-t {font-weight:600; font-size:14.5px; color:#14171F}
.dd-fix-r {font-size:13px; color:#667085; margin-top:2px; line-height:1.45}
.dd-fix-m {font-size:12px; color:#667085; text-align:right; white-space:nowrap}
.dd-stage {display:flex; align-items:center; gap:10px; margin: 18px 0 6px}
.dd-stage b {font-size:15px} .dd-stage span {font-size:12.5px; color:#667085}

/* results */
.dd-win {background: linear-gradient(135deg, #14171F 0%, #1E2A55 100%); color:#fff; border-radius:20px; padding:28px 30px;
  display:flex; align-items:center; justify-content:space-between; gap:24px; flex-wrap:wrap; margin-bottom: 18px}
.dd-win .big {font-size: clamp(38px, 5vw, 56px); font-weight:800; letter-spacing:-0.03em; line-height:1}
.dd-win .big em {font-style:normal; color:#8FB0FF}
.dd-win .sub {color:#B8C2DC; font-size:14px; margin-top:6px}
.dd-win .facts {display:grid; grid-template-columns: repeat(4, auto); gap: 8px 28px}
.dd-win .facts b {display:block; font-size:22px; font-weight:700} .dd-win .facts span {color:#B8C2DC; font-size:12.5px}
@media (max-width: 900px) {.dd-win .facts {grid-template-columns: repeat(2, auto)}}
.dd-key {padding:12px 0; border-bottom:1px solid #F0F2F6} .dd-key:last-child {border-bottom:none}
.dd-key b {font-size:14px; color:#14171F} .dd-key p {margin:2px 0 0; font-size:13.5px; color:#475467}
.dd-dl h4 {margin:8px 0 4px; font-size:15px} .dd-dl p {margin:0 0 12px; font-size:13px; color:#667085; min-height: 38px}
.dd-ico {width:36px; height:36px; border-radius:10px; display:grid; place-items:center; background:#EEF2FF}
.dd-foot {margin-top:48px; padding-top:18px; border-top:1px solid #E7E9F0; color:#98A2B3; font-size:13px; display:flex; justify-content:space-between; flex-wrap:wrap; gap:8px}
.dd-foot a {color:#667085}
</style>
""", unsafe_allow_html=True)

LOGO = ('<div class="dd-logo"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#fff" '
        'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 7h16M4 12h10M4 17h6"/>'
        '<path d="M17 15l2 2 3-4"/></svg></div>')
ICONS = {
    "csv": '<path d="M4 4h10l6 6v10H4z"/><path d="M14 4v6h6"/><path d="M8 14h8M8 17h5"/>',
    "py": '<path d="M8 8l-4 4 4 4M16 8l4 4-4 4M13 6l-2 12"/>',
    "json": '<path d="M8 4H7a2 2 0 0 0-2 2v4l-2 2 2 2v4a2 2 0 0 0 2 2h1M16 4h1a2 2 0 0 1 2 2v4l2 2-2 2v4a2 2 0 0 1-2 2h-1"/>',
    "report": '<path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/>',
}


def icon(name: str) -> str:
    return (f'<div class="dd-ico"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="{BLUE}" '
            f'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{ICONS[name]}</svg></div>')


# --------------------------------------------------------------------------- #
# Cached computation
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False, max_entries=8)
def load(data: bytes):
    return load_csv(data)


@st.cache_data(show_spinner=False, max_entries=8)
def analyse(data: bytes):
    df, _ = load(data)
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


@st.cache_data(show_spinner=False)
def sample_meta():
    out = []
    for p in sorted(SAMPLES.glob("*_messy.csv")) if SAMPLES.exists() else []:
        key = p.stem.replace("_messy", "")
        with p.open("rb") as fh:
            rows = sum(1 for _ in fh) - 3
        title, blurb = SAMPLE_INFO.get(key, (key.title(), ""))
        out.append({"file": p.name, "title": title, "blurb": blurb, "rows": rows})
    order = list(SAMPLE_INFO)
    return sorted(out, key=lambda d: order.index(d["file"].replace("_messy.csv", "")) if
                  d["file"].replace("_messy.csv", "") in order else 99)


@st.cache_data(show_spinner=False)
def bench_summary():
    try:
        return json.loads(BENCH.read_text())["summary"]
    except Exception:  # noqa: BLE001
        return None


# --------------------------------------------------------------------------- #
# HTML building blocks
# --------------------------------------------------------------------------- #
def grade(score: float):
    """(label, text colour, background, bar/ring colour)"""
    if score >= 90:
        return "Excellent", "#067647", "#DCFAE6", "#12B76A"
    if score >= 75:
        return "Good", "#2F5BEA", "#E0EAFF", "#2F5BEA"
    if score >= 60:
        return "Needs work", "#93370D", "#FEF0C7", "#F79009"
    return "Poor", "#B42318", "#FEE4E2", "#F04438"


def ring(score: float, label: str = "quality score", size: int = 132) -> str:
    r, w = 54, 11
    c = 2 * 3.14159 * r
    fg = grade(score)[3]
    off = c * (1 - max(0.0, min(score, 100)) / 100)
    return (f'<div class="dd-ring" style="width:{size}px;height:{size}px"><svg width="{size}" height="{size}" '
            f'viewBox="0 0 132 132"><circle cx="66" cy="66" r="{r}" fill="none" stroke="#F0F2F6" stroke-width="{w}"/>'
            f'<circle cx="66" cy="66" r="{r}" fill="none" stroke="{fg}" stroke-width="{w}" stroke-linecap="round" '
            f'stroke-dasharray="{c:.1f}" stroke-dashoffset="{off:.1f}"/></svg>'
            f'<div class="v"><div><b>{score:.0f}</b><span>{E(label)}</span></div></div></div>')


def grade_pill(score: float) -> str:
    name, fg, bg, _ = grade(score)
    return f'<span class="dd-grade" style="color:{fg};background:{bg}">{name}</span>'


def dims_html(before: dict, after: dict | None = None) -> str:
    rows = []
    for k in WEIGHTS:
        b = 100 * before[k]
        if after:
            a = 100 * after[k]
            bars = (f'<i style="width:{a:.1f}%;background:{BLUE}"></i>'
                    f'<i style="width:{b:.1f}%;background:#B9C3D9"></i>')
            val = f'{b:.0f} → <b>{a:.0f}</b>'
        else:
            col = grade(b)[3]
            bars = f'<i style="width:{b:.1f}%;background:{col}"></i>'
            val = f'<b>{b:.0f}</b>'
        rows.append(f'<div class="dd-dim"><div class="n">{k.capitalize()}</div><div class="dd-track">{bars}</div>'
                    f'<div class="s">{val}</div></div>')
    legend = ('<div class="dd-legend"><span><i style="background:#B9C3D9"></i>Before</span>'
              f'<span><i style="background:{BLUE}"></i>After</span></div>') if after else ""
    return legend + "".join(rows)


def issue_rows(items) -> str:
    return "".join(
        f'<div class="dd-issue"><span class="dd-sev sev-{sev}">{ {"info": "INFO"}.get(sev, sev.upper()) }</span>'
        f'<span>{E(msg)}</span></div>' for sev, msg in items)


def kpi(label: str, value: str, note: str = "", color: str = MUTED) -> str:
    n = f'<i style="color:{color}">{E(note)}</i>' if note else ""
    return f'<div class="dd-kpi"><span>{E(label)}</span><b>{E(value)}</b>{n}</div>'


def column_chart(s: pd.Series, semantic: str):
    if semantic in ("numeric", "numeric_text", "identifier"):
        x = s.map(parse_number).dropna() if semantic == "numeric_text" else pd.to_numeric(s, errors="coerce").dropna()
        if not HAS_PLOTLY:
            return alt.Chart(pd.DataFrame({"value": x.astype(float)})).mark_bar(color=BLUE).encode(
                x=alt.X("value:Q", bin=alt.Bin(maxbins=40), title=None), y=alt.Y("count()", title=None)
            ).properties(height=260)
        fig = go.Figure(go.Histogram(x=x, nbinsx=40, marker_color=BLUE, marker_line_width=0))
    else:
        vc = s.astype(str).value_counts().head(12)
        labels = [v if v.strip() else repr(v) for v in vc.index]
        if not HAS_PLOTLY:
            return alt.Chart(pd.DataFrame({"value": labels, "rows": vc.values})).mark_bar(color=BLUE).encode(
                y=alt.Y("value:N", sort="-x", title=None), x=alt.X("rows:Q", title=None)
            ).properties(height=max(200, 24 * len(vc) + 40))
        fig = go.Figure(go.Bar(x=vc.values[::-1], y=labels[::-1], orientation="h", marker_color=BLUE))
    fig.update_layout(height=280, margin=dict(l=0, r=8, t=8, b=0), plot_bgcolor="white", paper_bgcolor="white",
                      bargap=0.15, font=dict(family="Inter, sans-serif", size=12, color="#475467"))
    fig.update_xaxes(showgrid=True, gridcolor="#F0F2F6", zeroline=False)
    fig.update_yaxes(showgrid=False, zeroline=False)
    return fig


def show_chart(fig):
    if HAS_PLOTLY:
        st.plotly_chart(fig, config={"displayModeBar": False})
    else:
        st.altair_chart(fig)


def brand_bar():
    st.markdown(f'<div class="dd-bar">{LOGO}<span class="dd-brand">DataDock</span>'
                '<span class="dd-tag">· messy CSV in, analysis-ready data out</span></div>', unsafe_allow_html=True)


def footer():
    st.markdown('<div class="dd-foot"><span>DataDock · files are processed in memory and never stored</span>'
                '<a href="https://github.com/DakshrajKurki/DataDock" target="_blank">Source on GitHub</a></div>',
                unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Source selection (landing page)
# --------------------------------------------------------------------------- #
ss = st.session_state
ss.setdefault("src", None)
ss.setdefault("up_n", 0)


def open_sample(fname: str):
    ss.src = {"name": fname, "data": (SAMPLES / fname).read_bytes()}
    ss.nav = "Profile"


def new_file():
    ss.src = None
    ss.up_n += 1
    ss.pop("result", None)


if ss.src is None:
    brand_bar()
    bs = bench_summary()
    stats = ""
    if bs:
        stats = ('<div class="dd-stats">'
                 f'<div class="dd-stat"><b>{bs["avg_score_before"]:.0f} → {bs["avg_score_after"]:.0f}</b>'
                 '<span>average quality score on benchmark files</span></div>'
                 f'<div class="dd-stat"><b>{bs["total_issues_before"]} → {bs["total_issues_after"]}</b>'
                 '<span>data problems found → left over</span></div>'
                 f'<div class="dd-stat"><b>{100 * bs["recovery_accuracy"]:.0f}%</b>'
                 f'<span>of {bs["cells_checked"]:,} damaged cells restored</span></div>'
                 f'<div class="dd-stat"><b>~{bs["avg_seconds"]:.0f} s</b><span>per file</span></div></div>')
    st.markdown(f"""<div class="dd-hero">
      <h1>Messy client export in.<br><span class="hl">Analysis-ready data</span> out.</h1>
      <p>DataDock profiles any CSV, explains every problem it finds, lets you approve each fix, and saves the
      cleaning as a Python recipe you can rerun on next month's file.</p>{stats}</div>""", unsafe_allow_html=True)

    left, right = st.columns([1, 1.35], gap="large")
    with left:
        st.markdown('<div class="dd-label">UPLOAD YOUR OWN FILE</div>', unsafe_allow_html=True)
        up = st.file_uploader("Drop a CSV here", type=["csv", "txt", "tsv"], key=f"up_{ss.up_n}",
                              label_visibility="collapsed")
        if up is not None:
            ss.src = {"name": up.name, "data": up.getvalue()}
            ss.nav = "Profile"
            st.rerun()
        st.caption("CSV, TSV or TXT up to 200 MB. Handles Excel-style BOMs, Latin-1 text, semicolon, pipe and "
                   "tab delimiters, and title rows above the header.")
    with right:
        st.markdown('<div class="dd-label">OR OPEN A DELIBERATELY MESSY SAMPLE</div>', unsafe_allow_html=True)
        metas = sample_meta()
        grid = st.columns(2)
        for i, m in enumerate(metas):
            with grid[i % 2].container(border=True):
                st.markdown(f"**{m['title']}** <span style='color:{MUTED};font-size:12.5px'>· {m['rows']:,} rows</span>"
                            f"<div style='color:{MUTED};font-size:13px;margin:2px 0 8px;min-height:38px'>"
                            f"{E(m['blurb'])}</div>", unsafe_allow_html=True)
                st.button("Open", key=f"open_{m['file']}", on_click=open_sample, args=(m["file"],),
                          width="stretch")

    st.write("")
    c1, c2, c3 = st.columns(3, gap="medium")
    for col, n, t, d in [
        (c1, 1, "Profile", "Every column is typed and checked for gaps, placeholders like “-” or “?”, stray "
                           "spaces, spelling variants, outliers and format problems. One 0–100 score."),
        (c2, 2, "Review", "Each problem becomes a fix with a plain-English reason and a before/after preview. "
                          "Nothing changes until you approve it."),
        (c3, 3, "Export & rerun", "Download clean data, a quality report and a standalone Python script that "
                                  "repeats the same cleaning next month."),
    ]:
        col.markdown(f'<div class="dd-card"><div class="dd-step-n">{n}</div><h4>{t}</h4><p>{d}</p></div>',
                     unsafe_allow_html=True)
    footer()
    st.stop()

# --------------------------------------------------------------------------- #
# Workspace
# --------------------------------------------------------------------------- #
data, fname = ss.src["data"], ss.src["name"]
digest = hashlib.md5(data).hexdigest()
with st.spinner("Profiling your data…"):
    try:
        raw_df, info = load(data)
        before, suggestions = analyse(data)
    except Exception as exc:  # noqa: BLE001
        brand_bar()
        st.error(f"DataDock couldn't read **{fname}** as a table: {exc}")
        st.button("Try another file", on_click=new_file, type="primary")
        st.stop()

if raw_df.shape[1] < 2 or raw_df.empty:
    brand_bar()
    st.error(f"**{fname}** doesn't look like a table: found {raw_df.shape[0]} rows and {raw_df.shape[1]} column(s).")
    st.button("Try another file", on_click=new_file, type="primary")
    st.stop()

if ss.get("digest") != digest:
    ss.digest = digest
    ss.params = {s.id: json.loads(json.dumps(s.params)) for s in suggestions}
    for s in suggestions:
        ss[f"sug_{digest}_{s.id}"] = s.default_on
    ss.pop("result", None)
    ss.nav = "Profile"

params = ss.params
struct_ops = tuple(s.op for s in suggestions if s.stage == 1 and s.op != "drop_columns")
base_df = structural_base(data, struct_ops)


def approved_ids() -> set:
    return {s.id for s in suggestions if ss.get(f"sug_{digest}_{s.id}")}


def current_recipe() -> Recipe:
    return Recipe.from_suggestions([replace(s, params=params[s.id]) for s in suggestions],
                                   approved_ids(), source=fname)


def apply_fixes():
    recipe = current_recipe()
    clean, log, after, _ = run_recipe(data, recipe.to_json())
    ss.result = {"recipe": recipe, "clean": clean, "log": log, "after": after, "approved": approved_ids()}
    ss.nav = "Results"


def set_all(mode: str):
    for s in suggestions:
        ss[f"sug_{digest}_{s.id}"] = {"recommended": s.default_on, "all": True, "none": False}[mode]


# header -------------------------------------------------------------------- #
top_l, top_r = st.columns([5, 1])
with top_l:
    brand_bar()
with top_r:
    st.button("↺ New file", on_click=new_file, width="stretch")

chips = [f"{before.rows:,} rows", f"{len(before.columns)} columns", f"encoding {info['encoding']}",
         f"delimiter “{info['delimiter']}”"]
warn_chips = []
if info["banner_rows_skipped"]:
    warn_chips.append(f"{info['banner_rows_skipped']} banner row(s) skipped")
if info["malformed_lines_skipped"]:
    warn_chips.append(f"{info['malformed_lines_skipped']} malformed line(s) skipped")
st.markdown(
    f'<div class="dd-file" style="margin:14px 0 6px"><h2>{E(fname)}</h2>'
    + "".join(f'<span class="dd-chip">{E(c)}</span>' for c in chips)
    + "".join(f'<span class="dd-chip warn">{E(c)}</span>' for c in warn_chips) + "</div>",
    unsafe_allow_html=True)

n_sel = len(approved_ids())
res = ss.get("result")
NAV = ["Profile", f"Review fixes", "Results", "Rerun recipe"]
if ss.get("nav") not in NAV:
    ss.nav = "Profile"
st.segmented_control("Step", NAV, key="nav", label_visibility="collapsed",
                     format_func=lambda o: {"Profile": "① Profile", "Review fixes": f"② Review fixes · {n_sel}/{len(suggestions)}",
                                            "Results": "③ Results & export", "Rerun recipe": "↻ Rerun a recipe"}[o])
page = ss.nav or "Profile"
st.write("")

# --------------------------------------------------------------------------- #
# 1. Profile
# --------------------------------------------------------------------------- #
if page == "Profile":
    cells = before.rows * max(len(before.columns), 1)
    missing = sum(c.total_missing for c in before.columns)
    type_cols = sum(1 for c in before.columns if c.has_type_issue)
    a, b = st.columns([1.05, 1], gap="large")
    with a.container(border=True):
        st.markdown(
            f'<div class="dd-score">{ring(before.score)}<div><div style="margin-bottom:8px">{grade_pill(before.score)}</div>'
            f'<div style="font-size:15px;color:#344054;max-width:340px">'
            f'<b>{before.n_issues}</b> problems across <b>{len(before.columns)}</b> columns. '
            f'DataDock suggests <b>{len(suggestions)}</b> fixes, <b>{sum(s.default_on for s in suggestions)}</b> '
            f'of them recommended.</div></div></div>', unsafe_allow_html=True)
        st.write("")
        st.button("Review the fixes →", type="primary", key="go_review",
                  on_click=lambda: ss.update(nav="Review fixes"))
    with b.container(border=True):
        st.markdown('<div class="dd-label">QUALITY BY DIMENSION</div>' + dims_html(before.dimensions),
                    unsafe_allow_html=True)

    st.markdown('<div class="dd-kpis" style="margin:16px 0">'
                + kpi("Rows", f"{before.rows:,}")
                + kpi("Missing cells", f"{100 * missing / max(cells, 1):.1f}%", f"{missing:,} cells incl. placeholders")
                + kpi("Duplicate rows", f"{before.duplicate_rows + before.near_duplicate_rows:,}",
                      f"{before.near_duplicate_rows:,} near-duplicates" if before.near_duplicate_rows else "")
                + kpi("Columns with wrong type", f"{type_cols}", "numbers, dates or booleans stored as text")
                + "</div>", unsafe_allow_html=True)

    if before.issues:
        with st.container(border=True):
            st.markdown('<div class="dd-label">FILE-LEVEL PROBLEMS</div>'
                        + issue_rows((i.severity, i.message) for i in before.issues), unsafe_allow_html=True)

    st.markdown("#### Columns")
    table = before.summary_table()
    st.dataframe(
        table, hide_index=True, height=min(38 * (len(table) + 1) + 4, 520),
        column_config={
            "column": st.column_config.TextColumn("Column", width="medium"),
            "type": st.column_config.TextColumn("Detected type"),
            "stored as": st.column_config.TextColumn("Stored as"),
            "missing %": st.column_config.NumberColumn("Missing", format="%.1f%%"),
            "unique": st.column_config.NumberColumn("Unique", format="%d"),
            "outliers": st.column_config.NumberColumn("Outliers", format="%d"),
            "quality": st.column_config.ProgressColumn("Quality", min_value=0, max_value=100, format="%d"),
            "issues": st.column_config.TextColumn("Problems", width="large"),
        })

    st.markdown("#### Inspect a column")
    with st.container(border=True):
        names = [c.name for c in before.columns]
        worst = min(before.columns, key=lambda c: c.quality).name
        col_name = st.selectbox("Column", names, index=names.index(worst), label_visibility="collapsed")
        cp = before.column(col_name)
        left, right = st.columns([1, 1.6], gap="large")
        with left:
            facts = [("Detected type", cp.semantic.replace("_", " ")), ("Stored as", cp.dtype),
                     ("Missing", f"{cp.total_missing:,} ({100 * cp.missing_rate:.1f}%)"),
                     ("Unique values", f"{cp.unique:,}")]
            if cp.disguised_missing:
                facts.append(("Placeholders", ", ".join(repr(t) for t in cp.disguised_tokens[:5])))
            if cp.stats and "median" in cp.stats:
                facts.append(("Median · range", f"{cp.stats['median']:,.4g} · {cp.stats['min']:,.4g} to "
                                                f"{cp.stats['max']:,.4g}"))
            if cp.outliers:
                facts.append(("Outliers (1.5×IQR)", f"{cp.outliers:,}"))
            st.markdown("".join(f'<div class="dd-issue"><span style="width:140px;color:{MUTED};flex:none">{E(k)}</span>'
                                f'<span><b>{E(str(v))}</b></span></div>' for k, v in facts), unsafe_allow_html=True)
            probs = [(i.severity, i.message) for i in cp.issues]
            st.markdown(issue_rows(probs) if probs else
                        '<div class="dd-issue"><span class="dd-sev" style="background:#DCFAE6;color:#067647">OK</span>'
                        '<span>No problems in this column.</span></div>', unsafe_allow_html=True)
        with right:
            if cp.semantic != "empty":
                show_chart(column_chart(raw_df[col_name].dropna(), cp.semantic))
            else:
                st.info("This column is empty.")

    with st.expander("Raw data preview (first 200 rows)"):
        st.dataframe(raw_df.head(200))

    with st.expander("Full ydata-profiling report (optional)"):
        try:
            try:
                from data_profiling import ProfileReport  # successor package name
            except ImportError:
                from ydata_profiling import ProfileReport
        except ImportError:
            st.caption("Not installed on this deployment. Run locally with `pip install -r requirements-full.txt` "
                       "for the full exploratory report.")
        else:
            if st.button("Generate full report (can take a minute on large files)"):
                with st.spinner("Running ydata-profiling…"):
                    rep = ProfileReport(raw_df, minimal=len(raw_df) > 20000, title=fname, progress_bar=False)
                    st.components.v1.html(rep.to_html(), height=900, scrolling=True)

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
        st.caption("Duplicates are checked after the text fixes, so rows that only differ in spacing or "
                   "capitalisation are caught too.")
        return
    if sug.op == "drop_columns":
        st.caption("Columns removed: " + ", ".join(p["columns"]))
        return
    if sug.op == "standardize_column_names":
        st.caption("Edit any new name before applying.")
        table = pd.DataFrame({"current name": list(p["mapping"]), "new name": list(p["mapping"].values())})
        edited = st.data_editor(table, hide_index=True, disabled=["current name"], key=f"map_{digest}")
        mapping = {}
        for old, new in zip(edited["current name"], edited["new name"]):
            new = str(new).strip() if new is not None and str(new).strip() else old
            mapping[old] = new
        if len(set(mapping.values())) < len(mapping):
            st.warning("Two columns would get the same name. Duplicates keep their current name.")
            seen = set()
            for k, v in list(mapping.items()):
                if v in seen:
                    mapping[k] = k
                seen.add(mapping[k])
        params[sug.id] = {"mapping": mapping}
        return
    col = sug.column
    if sug.op == "parse_dates":
        p["dayfirst"] = st.toggle("Day comes first (DD/MM/YYYY)", value=p["dayfirst"], key=f"df_{digest}_{sug.id}")
    if sug.op == "fill_missing":
        opts = ["median", "mean", "mode", "constant"]
        cur = p.get("strategy", "median")
        p["strategy"] = st.selectbox("Fill with", opts, index=opts.index(cur) if cur in opts else 0,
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
    if new_cols and sug.op != "fill_missing":
        st.caption(f"Adds column `{new_cols[0]}`: {int(after[new_cols[0]].sum()):,} rows flagged in the preview.")
        return
    def shown(x):
        return x.map(lambda v: "∅ missing" if pd.isna(v) else (f"“{v}”" if isinstance(v, str) else str(v)))
    b, a = shown(sample[col]), shown(after[col])
    changed = pd.DataFrame({"before": b, "after": a})[b != a]
    if changed.empty:
        st.caption("No visible change in the preview sample.")
        return
    summary = changed.value_counts().reset_index().rename(columns={"count": "rows"}).head(10)
    st.caption(f"{len(changed):,} cells change in the first {len(sample):,} rows. Most common changes:")
    st.dataframe(summary, hide_index=True)


if page == "Review fixes":
    with st.container(border=True):
        l, m1, m2, m3, r = st.columns([2.4, 1, 0.8, 0.8, 1.6], vertical_alignment="center")
        l.markdown(f"<div style='font-size:15px'><b>{n_sel}</b> of {len(suggestions)} fixes selected"
                   f"<div style='color:{MUTED};font-size:13px'>Recommended fixes are pre-selected. Optional ones, like "
                   f"filling heavy gaps or flagging outliers, are off.</div></div>", unsafe_allow_html=True)
        m1.button("Recommended", on_click=set_all, args=("recommended",), width="stretch")
        m2.button("All", on_click=set_all, args=("all",), width="stretch")
        m3.button("None", on_click=set_all, args=("none",), width="stretch")
        r.button(f"Apply {n_sel} fixes →", type="primary", disabled=n_sel == 0, on_click=apply_fixes,
                 width="stretch", key="apply_top")

    if not suggestions:
        st.success("No fixes needed. This file is already clean.")
    for stage, label in STAGES.items():
        group = [s for s in suggestions if s.stage == stage]
        if not group:
            continue
        sel = sum(1 for s in group if ss.get(f"sug_{digest}_{s.id}"))
        st.markdown(f'<div class="dd-stage"><b>{E(label)}</b><span>{sel} of {len(group)} selected</span></div>',
                    unsafe_allow_html=True)
        with st.container(border=True):
            for i, s in enumerate(group):
                c0, c1, c2, c3 = st.columns([0.05, 0.67, 0.14, 0.14], vertical_alignment="center")
                c0.checkbox("apply", key=f"sug_{digest}_{s.id}", label_visibility="collapsed")
                c1.markdown(f'<div class="dd-fix-t">{E(s.title)}</div><div class="dd-fix-r">{E(s.rationale)}</div>',
                            unsafe_allow_html=True)
                sev = {"info": "optional"}.get(s.severity, s.severity)
                unit = "rows" if s.op in ("drop_repeated_header_rows", "drop_empty_rows", "remove_duplicates") else \
                       "columns" if s.op in ("standardize_column_names", "drop_columns") and not s.column else "cells"
                c2.markdown(f'<div class="dd-fix-m"><span class="dd-sev sev-{s.severity}">{sev.upper()}</span>'
                            f'<div style="margin-top:6px">{s.impact:,} {unit if s.impact != 1 else unit[:-1]}</div></div>', unsafe_allow_html=True)
                with c3.popover("Preview", width="stretch"):
                    st.markdown(f"**{s.title}**")
                    preview(s)
                if i < len(group) - 1:
                    st.markdown('<div style="border-top:1px solid #F0F2F6;margin:2px 0"></div>', unsafe_allow_html=True)

    st.write("")
    st.button(f"Apply {n_sel} selected fixes and see results →", type="primary", disabled=n_sel == 0,
              on_click=apply_fixes, width="stretch", key="apply_bottom")

# --------------------------------------------------------------------------- #
# 3. Results
# --------------------------------------------------------------------------- #
if page == "Results":
    if not res:
        with st.container(border=True):
            st.markdown("#### Nothing applied yet")
            st.write("Review the suggested fixes, then apply them to see the cleaned data, the before/after "
                     "report and the reusable recipe.")
            st.button("Go to review →", type="primary", on_click=lambda: ss.update(nav="Review fixes"))
    else:
        if res["approved"] != approved_ids():
            st.warning("Your selection changed since the last run. Apply again to update these results.")
            st.button("Apply again", on_click=apply_fixes, type="primary")
        after, clean, recipe, log = res["after"], res["clean"], res["recipe"], res["log"]
        mb = sum(c.total_missing for c in before.columns)
        ma = sum(c.total_missing for c in after.columns)
        changed_cells = sum(s.cells_changed for s in log)
        st.markdown(f"""<div class="dd-win"><div>
            <div class="big">{before.score:.0f} <em>→ {after.score:.0f}</em></div>
            <div class="sub">Quality score after {len(recipe.steps)} cleaning steps · {grade(after.score)[0]}</div></div>
            <div class="facts">
              <div><b>{before.n_issues - after.n_issues:,}</b><span>problems fixed</span></div>
              <div><b>{before.rows - after.rows:,}</b><span>junk/duplicate rows removed</span></div>
              <div><b>{max(mb - ma, 0):,}</b><span>missing cells resolved</span></div>
              <div><b>{changed_cells:,}</b><span>cells changed</span></div>
            </div></div>""", unsafe_allow_html=True)

        l, r = st.columns([1, 1], gap="large")
        with l.container(border=True):
            st.markdown('<div class="dd-label">QUALITY BY DIMENSION</div>'
                        + dims_html(before.dimensions, after.dimensions), unsafe_allow_html=True)
        with r.container(border=True):
            keys = key_columns(clean, after)
            st.markdown('<div class="dd-label">MOST IMPORTANT COLUMNS</div>'
                        + "".join(f'<div class="dd-key"><b>{E(k["column"])}</b><p>{E(k["summary"])}</p></div>'
                                  for k in keys), unsafe_allow_html=True)

        st.markdown("#### Downloads")
        if sys.platform == "emscripten":   # in-browser build (stlite / Pyodide) can't save files
            st.caption("This in-browser preview can't save files. Copy the recipe from the Recipe tab below.")
        stem = Path(fname).stem
        dls = [
            ("csv", "Cleaned data", f"{len(clean):,} rows × {clean.shape[1]} columns, ready for analysis.",
             clean.to_csv(index=False).encode(), f"{stem}_clean.csv", "text/csv"),
            ("py", "Python recipe", "Standalone script. Run it on next month's file with just pandas.",
             recipe.to_python().encode(), f"clean_{stem}.py", "text/x-python"),
            ("json", "Recipe (JSON)", "Load it in “Rerun a recipe” to clean a new file in one click.",
             recipe.to_json().encode(), f"{stem}_recipe.json", "application/json"),
            ("report", "Quality report", "Before/after HTML report to share with the client or your team.",
             html_report(fname, before, after, log, keys, info).encode(), f"{stem}_report.html", "text/html"),
        ]
        cols = st.columns(4, gap="medium")
        for col, (ic, title, desc, payload, name, mime) in zip(cols, dls):
            with col.container(border=True):
                st.markdown(f'<div class="dd-dl">{icon(ic)}<h4>{title}</h4><p>{desc}</p></div>',
                            unsafe_allow_html=True)
                st.download_button("Download", payload, name, mime, width="stretch",
                                   type="primary" if ic == "csv" else "secondary", key=f"dl_{ic}")

        st.write("")
        t1, t2, t3, t4 = st.tabs(["Clean data", "Before vs after", "Cleaning log", "Recipe"])
        with t1:
            st.dataframe(clean.head(500), hide_index=True)
            st.caption(f"Showing the first {min(500, len(clean)):,} of {len(clean):,} rows.")
        with t2:
            st.dataframe(comparison_table(before, after), hide_index=True)
        with t3:
            st.dataframe(pd.DataFrame([{
                "#": i, "step": s.title, "rows": f"{s.rows_before:,} → {s.rows_after:,}",
                "columns": f"{s.cols_before} → {s.cols_after}", "cells changed": s.cells_changed,
                "time (ms)": round(1000 * s.seconds, 1)} for i, s in enumerate(log, 1)]), hide_index=True)
        with t4:
            code = recipe.to_python()
            st.caption("The cleaning steps you approved. The downloaded script also contains DataDock's cleaning "
                       "functions, so it runs anywhere with only pandas installed.")
            st.code(code[code.index("def clean("):], language="python")

# --------------------------------------------------------------------------- #
# 4. Rerun a saved recipe
# --------------------------------------------------------------------------- #
if page == "Rerun recipe":
    with st.container(border=True):
        st.markdown("#### Rerun a saved recipe")
        st.write("Got next month's export? Load the recipe JSON you saved from Results and the new CSV. "
                 "DataDock repeats the same cleaning, even if column names are capitalised differently.")
        a, b = st.columns(2, gap="medium")
        rj = a.file_uploader("Recipe (.json)", type=["json"], key="rerun_recipe")
        rc = b.file_uploader("New CSV", type=["csv", "txt", "tsv"], key="rerun_csv")
    if rj and rc:
        try:
            recipe2 = Recipe.from_json(rj.getvalue())
        except (ValueError, json.JSONDecodeError) as exc:
            st.error(f"That file isn't a DataDock recipe: {exc}")
        else:
            new_bytes = rc.getvalue()
            try:
                new_df, _ = load(new_bytes)
                with st.spinner("Applying recipe…"):
                    clean2, log2, after2, warn = run_recipe(new_bytes, recipe2.to_json())
            except Exception as exc:  # noqa: BLE001
                st.error(f"Couldn't apply the recipe to {rc.name}: {exc}")
            else:
                b2 = profile_dataframe(new_df)
                skipped = warn.count("skipped")
                st.markdown(f"""<div class="dd-win"><div>
                    <div class="big">{b2.score:.0f} <em>→ {after2.score:.0f}</em></div>
                    <div class="sub">{E(rc.name)} cleaned with {E(rj.name)}</div></div>
                    <div class="facts">
                      <div><b>{len(log2) - skipped}</b><span>steps applied</span></div>
                      <div><b>{skipped}</b><span>steps skipped</span></div>
                      <div><b>{len(new_df) - len(clean2):,}</b><span>rows removed</span></div>
                      <div><b>{b2.n_issues - after2.n_issues:,}</b><span>problems fixed</span></div>
                    </div></div>""", unsafe_allow_html=True)
                if warn.strip():
                    st.warning("Some steps were skipped because their column isn't in this file:\n\n"
                               + "\n".join(f"- {ln.replace('[datadock] skipped ', '')}"
                                           for ln in warn.strip().splitlines()))
                st.dataframe(clean2.head(300), hide_index=True)
                st.download_button("Download cleaned CSV", clean2.to_csv(index=False).encode(),
                                   f"{Path(rc.name).stem}_clean.csv", "text/csv", type="primary")

footer()
