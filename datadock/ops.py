"""DataDock cleaning operations.

Everything in this module depends only on the standard library, numpy and pandas.
The exported cleaning recipe embeds this file verbatim, so the script a user
downloads runs exactly the same code that the app ran.
"""
from __future__ import annotations

import csv
import functools
import io
import math
import re
import warnings

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Shared vocabulary
# --------------------------------------------------------------------------- #
MISSING_TOKENS = [
    "", "na", "n/a", "n.a.", "null", "none", "nan", "-", "--", "---", "?",
    "missing", "#n/a", "nil", "not available", "undefined", "(blank)",
]
TRUE_TOKENS = {"yes", "y", "true", "t", "1", "1.0"}
FALSE_TOKENS = {"no", "n", "false", "f", "0", "0.0"}
ENCODINGS = ["utf-8-sig", "utf-8", "cp1252", "latin-1"]
DELIMITERS = [",", ";", "\t", "|"]

_CURRENCY_RE = re.compile(r"[\s$€£₹¥%]|usd|inr|eur|gbp|rs\.?", re.IGNORECASE)
_THOUSANDS_RE = re.compile(r"^\d{1,3}(,\d{3})+(\.\d+)?$")
_WS_RE = re.compile(r"\s+")


def _is_missing(v) -> bool:
    if v is None or v is pd.NA or v is pd.NaT:
        return True
    if isinstance(v, float) and math.isnan(v):
        return True
    return False


def is_text(s: pd.Series) -> bool:
    """True for object and string dtypes (pandas 3 reads text as 'str', pandas 2 as object)."""
    return pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)


def norm_text(v) -> str:
    """Normalisation key used for comparing category spellings."""
    return _WS_RE.sub(" ", str(v)).strip().casefold()


def to_snake_case(name) -> str:
    s = str(name).strip()
    if re.fullmatch(r"Unnamed: \d+", s):
        return ""
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s)       # camelCase -> camel_Case
    s = re.sub(r"[^0-9a-zA-Z]+", "_", s).strip("_").lower()
    s = re.sub(r"_+", "_", s)
    if s and s[0].isdigit():
        s = "col_" + s
    return s


def parse_number(v):
    """Turn messy numeric text ("$1,200.50", "(300)", "45 %", "1.234,5") into a float."""
    if _is_missing(v):
        return np.nan
    if isinstance(v, (bool, np.bool_)):
        return float(v)
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v)
    s = str(v).strip()
    if not s:
        return np.nan
    neg = s.startswith("(") and s.endswith(")")
    s = s.strip("()")
    s = _CURRENCY_RE.sub("", s)
    if s.endswith("-") and s[:-1].replace(".", "").replace(",", "").isdigit():
        neg, s = True, s[:-1]
    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):          # European: 1.234,56
            s = s.replace(".", "").replace(",", ".")
        else:                                     # 1,234.56
            s = s.replace(",", "")
    elif "," in s:
        if _THOUSANDS_RE.match(s):
            s = s.replace(",", "")
        elif s.count(",") == 1 and re.fullmatch(r"-?\d+,\d{1,2}", s):
            s = s.replace(",", ".")
        else:
            s = s.replace(",", "")
    try:
        out = float(s)
    except ValueError:
        return np.nan
    if math.isinf(out):
        return np.nan
    return -out if neg else out


# --------------------------------------------------------------------------- #
# Robust CSV loading
# --------------------------------------------------------------------------- #
def _decode(data: bytes):
    for enc in ENCODINGS:
        try:
            return data.decode(enc), enc
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1", errors="replace"), "latin-1"


def _sample_rows(text: str, delimiter: str, n: int = 60):
    lines = [ln for ln in text.splitlines() if ln.strip()][:n]
    try:
        return list(csv.reader(lines, delimiter=delimiter))
    except csv.Error:
        return [ln.split(delimiter) for ln in lines]


def sniff_delimiter(text: str) -> str:
    best, best_score = ",", -1.0
    for d in DELIMITERS:
        rows = _sample_rows(text, d)
        if not rows:
            continue
        widths = [len(r) for r in rows]
        modal = max(set(widths), key=widths.count)
        if modal < 2:
            continue
        score = widths.count(modal) / len(widths) + modal / 1000
        if score > best_score:
            best, best_score = d, score
    return best


def detect_header_row(text: str, delimiter: str) -> int:
    """Index of the real header line, skipping title/export banners above it."""
    lines = text.splitlines()
    rows = []
    for idx, ln in enumerate(lines[:80]):
        try:
            cells = next(csv.reader([ln], delimiter=delimiter)) if ln.strip() else []
        except (csv.Error, StopIteration):
            cells = ln.split(delimiter)
        rows.append((idx, sum(1 for c in cells if c.strip())))
    counts = [c for _, c in rows if c > 0]
    if not counts:
        return 0
    modal = max(set(counts), key=counts.count)
    need = max(2, math.ceil(0.6 * modal))
    for idx, c in rows:
        if c >= need:
            return idx
    return 0


def load_csv(source):
    """Load a messy CSV. Returns (DataFrame, info dict).

    `source` may be a path, raw bytes, or a file-like object.
    Handles BOM/encodings, ; | and tab delimiters, banner rows above the
    header, and malformed lines (skipped and counted).
    """
    if isinstance(source, (bytes, bytearray)):
        data = bytes(source)
    elif hasattr(source, "read"):
        data = source.read()
        if isinstance(data, str):
            data = data.encode("utf-8")
    else:
        with open(source, "rb") as fh:
            data = fh.read()
    text, encoding = _decode(data)
    delimiter = sniff_delimiter(text)
    header_row = detect_header_row(text, delimiter)
    bad_lines = []

    def _bad(line):
        bad_lines.append(line)
        return None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df = pd.read_csv(
            io.StringIO(text), sep=delimiter, skiprows=header_row, engine="python",
            on_bad_lines=_bad, skip_blank_lines=True,
        )
    info = {
        "encoding": encoding,
        "delimiter": {"\t": "tab"}.get(delimiter, delimiter),
        "banner_rows_skipped": header_row,
        "malformed_lines_skipped": len(bad_lines),
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
    }
    return df, info


# --------------------------------------------------------------------------- #
# Cleaning operations. Every op takes a DataFrame and returns a new one.
# Ops that target a column skip (with a warning) if the column is absent, so a
# recipe keeps working when next month's file is missing a column.
# --------------------------------------------------------------------------- #
def _column_op(fn):
    @functools.wraps(fn)
    def wrapper(df, column, *args, **kwargs):
        if column not in df.columns:
            print(f"[datadock] skipped {fn.__name__}: column '{column}' not found")
            return df
        return fn(df.copy(), column, *args, **kwargs)
    return wrapper


def _strmap(s: pd.Series, fn) -> pd.Series:
    return s.map(lambda v: fn(v) if isinstance(v, str) else v)


def drop_repeated_header_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Remove rows that repeat the header (common when files are concatenated)."""
    if df.empty:
        return df
    names = [str(c).strip().casefold() for c in df.columns]
    hits = pd.Series(0, index=df.index)
    for col, name in zip(df.columns, names):
        hits += df[col].astype(str).str.strip().str.casefold().eq(name).astype(int)
    return df[hits < max(2, 0.5 * len(names))].copy()


def drop_empty_rows(df: pd.DataFrame) -> pd.DataFrame:
    blank = df.apply(lambda s: s.isna() | s.astype(str).str.strip().eq("")).all(axis=1)
    return df[~blank].copy()


def drop_columns(df: pd.DataFrame, columns) -> pd.DataFrame:
    present = [c for c in columns if c in df.columns]
    return df.drop(columns=present)


def standardize_column_names(df: pd.DataFrame, mapping: dict) -> pd.DataFrame:
    """Rename columns. Matches exact names first, then by snake_case key, so
    'Order Date' next month still maps even if it was 'ORDER DATE' this month."""
    by_key = {to_snake_case(k): v for k, v in mapping.items()}
    renames = {}
    for c in df.columns:
        if c in mapping:
            renames[c] = mapping[c]
        elif to_snake_case(c) in by_key and to_snake_case(c) not in df.columns:
            renames[c] = by_key[to_snake_case(c)]
    return df.rename(columns=renames)


def trim_whitespace(df: pd.DataFrame, columns) -> pd.DataFrame:
    df = df.copy()
    for c in columns:
        if c in df.columns and is_text(df[c]):
            df[c] = _strmap(df[c], lambda v: _WS_RE.sub(" ", v).strip())
    return df


def standardize_missing(df: pd.DataFrame, columns, tokens=None) -> pd.DataFrame:
    tokens = {t.casefold() for t in (tokens or MISSING_TOKENS)}
    df = df.copy()
    for c in columns:
        if c in df.columns:
            df[c] = df[c].map(
                lambda v: np.nan if isinstance(v, str) and v.strip().casefold() in tokens else v
            )
            df[c] = df[c].infer_objects()
    return df


@_column_op
def convert_numeric(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Strip currency symbols, %, thousands separators; (x) -> -x."""
    values = df[column].map(parse_number).astype("float64")
    non_null = values.dropna()
    if len(non_null) and (non_null % 1 == 0).all() and non_null.abs().max() < 2**53:
        df[column] = values.astype("Int64")
    else:
        df[column] = values
    return df


_ISO_RE = r"^\s*\d{4}[-/.]\d{1,2}[-/.]\d{1,2}"


def to_datetime_safe(values, dayfirst: bool = False) -> pd.Series:
    """Parse mixed date strings. Year-first values (2024-01-05) are always read
    as Y-M-D; `dayfirst` only decides DD/MM vs MM/DD for the rest. (pandas 3
    would otherwise apply dayfirst to ISO dates too.)"""
    s = pd.Series(values).astype("string").str.strip()
    iso = s.str.match(_ISO_RE).fillna(False).astype(bool)
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for mask, first in ((iso, False), (~iso, dayfirst)):
            if mask.any():
                part = pd.to_datetime(s[mask], errors="coerce", dayfirst=first, format="mixed", utc=False)
                if getattr(part.dt, "tz", None) is not None:
                    part = part.dt.tz_localize(None)
                out[mask] = part.astype("datetime64[ns]")
    return out


@_column_op
def parse_dates(df: pd.DataFrame, column: str, dayfirst: bool = False) -> pd.DataFrame:
    """Parse mixed date formats ("2024-01-05", "05/01/2024", "Jan 5 2024") into one type."""
    df[column] = to_datetime_safe(df[column], dayfirst).set_axis(df.index)
    return df


@_column_op
def standardize_boolean(df: pd.DataFrame, column: str) -> pd.DataFrame:
    def to_bool(v):
        if _is_missing(v):
            return pd.NA
        k = str(v).strip().casefold()
        if k in TRUE_TOKENS:
            return True
        if k in FALSE_TOKENS:
            return False
        return pd.NA
    df[column] = df[column].map(to_bool).astype("boolean")
    return df


@_column_op
def normalize_categories(df: pd.DataFrame, column: str, mapping: dict) -> pd.DataFrame:
    """Map spelling variants ("male", " MALE ", "Male") onto one canonical label."""
    df[column] = df[column].map(
        lambda v: mapping.get(norm_text(v), v) if isinstance(v, str) else v
    )
    return df


def remove_duplicates(df: pd.DataFrame, subset=None) -> pd.DataFrame:
    if subset:
        subset = [c for c in subset if c in df.columns] or None
    return df.drop_duplicates(subset=subset, keep="first")


@_column_op
def add_missing_indicator(df: pd.DataFrame, column: str) -> pd.DataFrame:
    df[f"{column}_was_missing"] = df[column].isna()
    return df


@_column_op
def fill_missing(df: pd.DataFrame, column: str, strategy: str = "median", value=None) -> pd.DataFrame:
    """Fill gaps. Statistics are computed on the file being cleaned, so next
    month's file gets next month's median, not this month's."""
    s = df[column]
    if strategy == "median":
        fill = s.median()
    elif strategy == "mean":
        fill = s.mean()
    elif strategy == "mode":
        m = s.mode(dropna=True)
        fill = m.iloc[0] if len(m) else None
    elif strategy == "constant":
        fill = value
    elif strategy == "ffill":
        df[column] = s.ffill()
        return df
    else:
        raise ValueError(f"unknown strategy {strategy}")
    if fill is None or _is_missing(fill):
        return df
    if pd.api.types.is_integer_dtype(s) and isinstance(fill, float) and not float(fill).is_integer():
        s = s.astype("float64")
    df[column] = s.fillna(fill)
    return df


@_column_op
def flag_outliers(df: pd.DataFrame, column: str, k: float = 1.5) -> pd.DataFrame:
    """Add <column>_is_outlier using the IQR rule. Never deletes rows."""
    s = pd.to_numeric(df[column], errors="coerce")
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    df[f"{column}_is_outlier"] = ((s < q1 - k * iqr) | (s > q3 + k * iqr)).fillna(False)
    return df


def finalize(df: pd.DataFrame) -> pd.DataFrame:
    return df.reset_index(drop=True)


OPS = {
    fn.__name__: fn
    for fn in [
        drop_repeated_header_rows, drop_empty_rows, drop_columns, standardize_column_names,
        trim_whitespace, standardize_missing, convert_numeric, parse_dates,
        standardize_boolean, normalize_categories, remove_duplicates,
        add_missing_indicator, fill_missing, flag_outliers,
    ]
}


def run_steps(df: pd.DataFrame, steps) -> pd.DataFrame:
    """Apply a list of {"op": name, "params": {...}} steps."""
    for step in steps:
        df = OPS[step["op"]](df, **step.get("params", {}))
    return finalize(df)
