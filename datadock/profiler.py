"""Column profiling, type inference and the data-quality score."""
from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd

from .ops import (
    FALSE_TOKENS, MISSING_TOKENS, TRUE_TOKENS, is_text, norm_text, to_datetime_safe, parse_number, to_snake_case,
)

SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2, "info": 3}
_MISSING = {t.casefold() for t in MISSING_TOKENS}
_DATEISH = re.compile(
    r"(?:\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4})|"
    r"(?:\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{1,2})|"
    r"(?:\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*)",
    re.IGNORECASE,
)
_ID_NAME = re.compile(r"(^|_)(id|uuid|key|code|number|no)$")

WEIGHTS = {"completeness": 25, "validity": 25, "consistency": 20, "uniqueness": 15, "structure": 15}


@dataclass
class Issue:
    code: str
    severity: str
    message: str
    count: int = 0


@dataclass
class ColumnProfile:
    name: str
    dtype: str
    semantic: str
    count: int
    missing: int
    disguised_missing: int
    unique: int
    top: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    outliers: int = 0
    whitespace: int = 0
    whitespace_example: str = ""
    case_groups: dict = field(default_factory=dict)
    disguised_tokens: list = field(default_factory=list)
    date_formats: int = 0
    dayfirst: bool = False
    dayfirst_ambiguous: bool = False
    unparseable: int = 0
    issues: list = field(default_factory=list)

    @property
    def total_missing(self) -> int:
        return self.missing + self.disguised_missing

    @property
    def missing_rate(self) -> float:
        return self.total_missing / self.count if self.count else 0.0

    @property
    def has_type_issue(self) -> bool:
        return any(i.code in ("numeric_as_text", "dates_as_text", "boolean_as_text") for i in self.issues)

    @property
    def has_consistency_issue(self) -> bool:
        return any(i.code in ("whitespace", "inconsistent_case", "mixed_date_formats") for i in self.issues)

    @property
    def quality(self) -> float:
        """0-100 score for a single column."""
        q = 100 * (1 - self.missing_rate)
        q -= 25 if self.has_type_issue else 0
        q -= 15 if self.has_consistency_issue else 0
        return float(max(0.0, q))

    def to_dict(self):
        d = asdict(self)
        d["missing_rate"] = self.missing_rate
        d["quality"] = self.quality
        return d


@dataclass
class DatasetProfile:
    rows: int
    columns: list
    duplicate_rows: int
    empty_rows: int
    repeated_header_rows: int
    bad_names: dict
    duplicate_names: list
    near_duplicate_rows: int
    dimensions: dict
    score: float
    issues: list

    def column(self, name) -> ColumnProfile:
        return next(c for c in self.columns if c.name == name)

    @property
    def n_issues(self) -> int:
        n = sum(1 for i in self.issues if i.severity != "info")
        n += sum(1 for c in self.columns for i in c.issues if i.severity != "info")
        return n

    def summary_table(self) -> pd.DataFrame:
        rows = []
        for c in self.columns:
            rows.append({
                "column": c.name,
                "type": c.semantic,
                "stored as": c.dtype,
                "missing %": round(100 * c.missing_rate, 1),
                "unique": c.unique,
                "outliers": c.outliers,
                "quality": round(c.quality),
                "issues": "; ".join(i.message for i in c.issues if i.severity != "info") or "—",
            })
        return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
def _severity_for_rate(rate: float) -> str:
    return "high" if rate >= 0.3 else "medium" if rate >= 0.05 else "low"


def _shape(v: str) -> str:
    return re.sub(r"\d", "9", re.sub(r"[A-Za-z]+", "a", v))


def _date_info(vc: pd.Series):
    """vc: value counts of stripped string values. Returns (ratio, formats, dayfirst, ambiguous, unparsed)."""
    values = vc.index.astype(str)
    weights = vc.values
    total = weights.sum()
    dateish = values.str.contains(_DATEISH)
    if total == 0 or weights[dateish].sum() / total < 0.8:
        return 0.0, 0, False, False, 0
    first, second = [], []
    for v in values[dateish]:
        m = re.match(r"^\s*(\d{1,2})[-/.](\d{1,2})[-/.]\d{2,4}", v)
        if m:
            first.append(int(m.group(1)))
            second.append(int(m.group(2)))
    dayfirst = any(a > 12 for a in first) and not any(b > 12 for b in second)
    ambiguous = bool(first) and not any(a > 12 for a in first) and not any(b > 12 for b in second)
    parsed = to_datetime_safe(pd.Series(values), dayfirst)
    ok = parsed.notna().values
    ratio = weights[ok].sum() / total
    shapes = {_shape(v) for v in values[ok]}
    unparsed = int(weights[~ok].sum())
    return ratio, len(shapes), dayfirst, ambiguous, unparsed


def profile_column(s: pd.Series, name: str) -> ColumnProfile:
    n = len(s)
    missing = int(s.isna().sum())
    non_null = s.dropna()
    dtype = str(s.dtype)
    p = ColumnProfile(name=str(name), dtype=dtype, semantic="empty", count=n, missing=missing,
                      disguised_missing=0, unique=int(non_null.nunique()))

    if pd.api.types.is_bool_dtype(s):
        p.semantic = "boolean"
    elif pd.api.types.is_datetime64_any_dtype(s):
        p.semantic = "datetime"
    elif pd.api.types.is_numeric_dtype(s):
        p.semantic = "numeric"
        _numeric_stats(p, pd.to_numeric(non_null, errors="coerce").dropna())
        if p.unique == len(non_null) and len(non_null) > 20 and _ID_NAME.search(to_snake_case(name)):
            p.semantic = "identifier"
    elif len(non_null):
        _profile_text(p, non_null.astype(str))

    if p.unique == 0 and p.total_missing == n:
        p.semantic = "empty"
    vc = non_null.astype(str).value_counts()
    p.top = [(str(k), int(v)) for k, v in vc.head(5).items()]
    _column_issues(p)
    return p


def _numeric_stats(p: ColumnProfile, x: pd.Series):
    if x.empty:
        return
    q1, q3 = x.quantile(0.25), x.quantile(0.75)
    iqr = q3 - q1
    p.outliers = int(((x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)).sum()) if iqr > 0 else 0
    p.stats = {
        "mean": float(x.mean()), "median": float(x.median()), "std": float(x.std()) if len(x) > 1 else 0.0,
        "min": float(x.min()), "max": float(x.max()),
    }


def _profile_text(p: ColumnProfile, s: pd.Series):
    stripped = s.str.strip()
    ws_mask = s != s.str.replace(r"\s+", " ", regex=True).str.strip()
    p.whitespace = int(ws_mask.sum())
    if p.whitespace:
        p.whitespace_example = str(s[ws_mask].iloc[0])[:40]
    lowered = stripped.str.casefold()
    is_tok = lowered.isin(_MISSING)
    p.disguised_missing = int(is_tok.sum())
    p.disguised_tokens = sorted(set(stripped[is_tok].unique().tolist()))
    real = stripped[~is_tok]
    if real.empty:
        p.semantic = "empty"
        p.unique = 0
        return
    p.unique = int(real.nunique())
    vc = real.value_counts()
    total = vc.sum()
    keys = vc.index.str.casefold()

    # Boolean stored as text
    keyset = set(keys)
    if keyset <= (TRUE_TOKENS | FALSE_TOKENS) and not keyset <= {"0", "1", "1.0", "0.0"}:
        p.semantic = "boolean_text"
        p.stats = {"representations": sorted(set(vc.index.tolist()))}
        return

    # Numbers stored as text
    nums = pd.Series(vc.index).map(parse_number)
    ok = nums.notna().values
    if total and vc.values[ok].sum() / total >= 0.9:
        p.semantic = "numeric_text"
        p.unparseable = int(vc.values[~ok].sum())
        expanded = np.repeat(nums[ok].to_numpy(dtype="float64"), vc.values[ok].astype(np.intp))
        _numeric_stats(p, pd.Series(expanded))
        return

    # Dates stored as text
    ratio, formats, dayfirst, ambiguous, unparsed = _date_info(vc)
    if ratio >= 0.8:
        p.semantic = "date_text"
        p.date_formats, p.dayfirst, p.dayfirst_ambiguous, p.unparseable = formats, dayfirst, ambiguous, unparsed
        return

    # Category spelling variants ("Male", "male ", "MALE")
    norm = pd.Series(vc.index).map(norm_text)
    groups = {}
    for raw, key, cnt in zip(vc.index, norm, vc.values):
        groups.setdefault(key, []).append((raw, int(cnt)))
    p.case_groups = {k: v for k, v in groups.items() if len(v) > 1}
    n_norm = len(groups)
    if n_norm <= 50 and n_norm <= 0.5 * total:
        p.semantic = "categorical"
    elif p.unique == total and _ID_NAME.search(to_snake_case(p.name)):
        p.semantic = "identifier"
    else:
        p.semantic = "text"


def _column_issues(p: ColumnProfile):
    out = []
    if p.semantic == "empty":
        out.append(Issue("empty_column", "high", "column is completely empty", p.count))
        p.issues = out
        return
    if p.total_missing:
        out.append(Issue("missing", _severity_for_rate(p.missing_rate),
                         f"{100 * p.missing_rate:.1f}% missing", p.total_missing))
    if p.disguised_missing:
        toks = ", ".join(repr(t) for t in p.disguised_tokens[:4])
        out.append(Issue("disguised_missing", "medium",
                         f"{p.disguised_missing} placeholder values ({toks}) hide missing data", p.disguised_missing))
    if p.whitespace:
        out.append(Issue("whitespace", "low", f"{p.whitespace} value{'s' if p.whitespace != 1 else ''} with stray spaces", p.whitespace))
    if p.semantic == "numeric_text":
        out.append(Issue("numeric_as_text", "high", "numbers stored as text", p.count - p.total_missing))
    if p.semantic == "date_text":
        out.append(Issue("dates_as_text", "high", "dates stored as text", p.count - p.total_missing))
        if p.date_formats > 1:
            out.append(Issue("mixed_date_formats", "medium", f"{p.date_formats} different date formats", p.date_formats))
    if p.semantic == "boolean_text":
        reps = p.stats.get("representations", [])
        out.append(Issue("boolean_as_text", "medium",
                         f"yes/no stored as text ({len(reps)} spellings)", p.count - p.total_missing))
    if p.case_groups:
        n = sum(c for g in p.case_groups.values() for _, c in g)
        out.append(Issue("inconsistent_case", "medium",
                         f"{len(p.case_groups)} categories spelled inconsistently", n))
    if p.outliers:
        out.append(Issue("outliers", "info", f"{p.outliers} outliers (1.5×IQR)", p.outliers))
    if p.unique == 1 and p.count > 1:
        out.append(Issue("constant", "info", "only one distinct value", p.count))
    p.issues = out


def profile_dataframe(df: pd.DataFrame) -> DatasetProfile:
    cols = [profile_column(df.iloc[:, i], df.columns[i]) for i in range(df.shape[1])]
    rows = len(df)

    # dataset-level checks
    try:
        dup = int(df.duplicated().sum())
    except TypeError:
        dup = int(df.astype(str).duplicated().sum())
    norm = df.apply(lambda s: s.map(lambda v: norm_text(v) if isinstance(v, str) else v) if is_text(s) else s)
    try:
        near_dup = int(norm.duplicated().sum()) - dup
    except TypeError:
        near_dup = 0
    blank = df.apply(lambda s: s.isna() | s.astype(str).str.strip().eq("")).all(axis=1) if rows else pd.Series(dtype=bool)
    empty_rows = int(blank.sum())
    names = [str(c).strip().casefold() for c in df.columns]
    hits = pd.Series(0, index=df.index)
    for col, name in zip(df.columns, names):
        hits += df[col].astype(str).str.strip().str.casefold().eq(name).astype(int)
    rep_headers = int((hits >= max(2, 0.5 * len(names))).sum()) if len(names) else 0
    bad_names = {}
    for c in df.columns:
        snake = to_snake_case(c)
        if str(c) != snake:
            bad_names[str(c)] = snake
    duplicate_names = [str(c) for c in df.columns if re.search(r"\.\d+$", str(c))
                       and re.sub(r"\.\d+$", "", str(c)) in [str(x) for x in df.columns]]

    issues = []
    if rep_headers:
        issues.append(Issue("repeated_header", "high", f"{rep_headers} row{'s' if rep_headers != 1 else ''} repeat{'' if rep_headers != 1 else 's'} the header", rep_headers))
    if empty_rows:
        issues.append(Issue("empty_rows", "medium", f"{empty_rows} completely empty row{'s' if empty_rows != 1 else ''}", empty_rows))
    if dup:
        issues.append(Issue("duplicates", "high" if dup / max(rows, 1) > 0.01 else "medium",
                            f"{dup} exact duplicate row{'s' if dup != 1 else ''}", dup))
    if near_dup:
        issues.append(Issue("near_duplicates", "medium",
                            f"{near_dup} more row{'s' if near_dup != 1 else ''} duplicate another once spacing and capitalisation are ignored", near_dup))
    if bad_names:
        issues.append(Issue("column_names", "medium",
                            f"{len(bad_names)} column names are not clean snake_case", len(bad_names)))

    dims = _dimensions(cols, rows, dup + near_dup, empty_rows, rep_headers, bad_names)
    score = sum(WEIGHTS[k] * v for k, v in dims.items()) / sum(WEIGHTS.values()) * 100
    return DatasetProfile(rows=rows, columns=cols, duplicate_rows=dup, near_duplicate_rows=near_dup, empty_rows=empty_rows,
                          repeated_header_rows=rep_headers, bad_names=bad_names,
                          duplicate_names=duplicate_names, dimensions=dims, score=round(score, 1),
                          issues=issues)


def _dimensions(cols, rows, dup, empty_rows, rep_headers, bad_names):
    ncols = max(len(cols), 1)
    cells = max(rows * len(cols), 1)
    missing_cells = sum(c.total_missing for c in cols)
    empty_cols = sum(1 for c in cols if c.semantic == "empty")
    return {
        "completeness": 1 - missing_cells / cells,
        "validity": 1 - sum(1 for c in cols if c.has_type_issue) / ncols,
        "consistency": 1 - sum(1 for c in cols if c.has_consistency_issue) / ncols,
        "uniqueness": 1 - dup / max(rows, 1),
        "structure": float(np.mean([
            1 - len(bad_names) / ncols,
            1 - empty_cols / ncols,
            0.0 if rep_headers else 1.0,
            1 - empty_rows / max(rows, 1),
        ])),
    }
