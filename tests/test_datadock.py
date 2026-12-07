import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

from datadock import Recipe, auto_clean, load_csv, profile_dataframe, suggest_fixes  # noqa: E402
from datadock.ops import parse_number, to_snake_case  # noqa: E402

MESSY = b"""Exported from CRM,,,,
Report date: 2026-11-30,,,,
Customer ID,Order Date,Amount,Paid?,City
1,2024-01-05,"$1,200.50",Yes,Delhi
2,05/02/2024,$300,no,delhi
3,"Mar 3, 2024",(45.00),Y, Mumbai
,,,,
Customer ID,Order Date,Amount,Paid?,City
4,2024-01-20,N/A,N,MUMBAI
5,15/03/2024,-,1,Pune
5,15/03/2024,-,1,Pune
"""


# ---------------------------------------------------------------- parsing
@pytest.mark.parametrize("raw,expected", [
    ("$1,200.50", 1200.5), ("(45.00)", -45.0), ("45 %", 45.0), ("1.234,56", 1234.56),
    ("12,5", 12.5), ("₹ 3,00,000", 300000.0), ("USD 99", 99.0), ("abc", np.nan), (7, 7.0),
])
def test_parse_number(raw, expected):
    out = parse_number(raw)
    assert (np.isnan(out) and np.isnan(expected)) or out == pytest.approx(expected)


@pytest.mark.parametrize("raw,expected", [
    ("Customer ID", "customer_id"), ("orderDate", "order_date"), (" Paid? ", "paid"),
    ("2024 Sales", "col_2024_sales"), ("Unnamed: 4", ""),
])
def test_snake_case(raw, expected):
    assert to_snake_case(raw) == expected


# ---------------------------------------------------------------- loading
def test_load_skips_banner_rows():
    df, info = load_csv(MESSY)
    assert info["banner_rows_skipped"] == 2
    assert list(df.columns)[:2] == ["Customer ID", "Order Date"]


def test_load_semicolon_latin1():
    text = "nom;prix;ville\nCafé;1.234,50;Paris\nThé;12,00;Lyon\n".encode("latin-1")
    df, info = load_csv(text)
    assert info["delimiter"] == ";" and info["encoding"] in ("cp1252", "latin-1")
    assert df.iloc[0, 0] == "Café"
    clean, *_ = auto_clean(df)
    assert clean["prix"].tolist() == [1234.5, 12.0]


def test_load_tab_and_bom():
    df, info = load_csv("﻿a\tb\n1\t2\n3\t4\n".encode("utf-8"))
    assert info["delimiter"] == "tab" and list(df.columns) == ["a", "b"]


# ---------------------------------------------------------------- profiling
def test_profile_detects_problems():
    df, _ = load_csv(MESSY)
    p = profile_dataframe(df)
    codes = {i.code for i in p.issues}
    assert {"repeated_header", "empty_rows", "duplicates", "column_names"} <= codes
    # after structural fixes the types are detected
    sugs = suggest_fixes(p, df)
    ops = {(s.op, s.column) for s in sugs}
    assert ("convert_numeric", "Amount") in ops
    assert ("parse_dates", "Order Date") in ops
    assert ("standardize_boolean", "Paid?") in ops
    assert ("normalize_categories", "City") in ops
    assert 0 <= p.score <= 100


def test_clean_file_gets_few_suggestions():
    df = pd.DataFrame({"id": range(100), "price": np.linspace(1, 100, 100), "city": ["A", "B"] * 50})
    p = profile_dataframe(df)
    assert p.score == 100
    assert [s for s in suggest_fixes(p, df) if s.default_on] == []


def test_identifier_not_filled():
    df = pd.DataFrame({"order_id": [f"INV-{i:04d}" for i in range(50)], "x": [1.0] * 49 + [None]})
    sugs = suggest_fixes(profile_dataframe(df), df)
    assert not any(s.column == "order_id" for s in sugs)


# ---------------------------------------------------------------- cleaning
def test_auto_clean_end_to_end():
    df, _ = load_csv(MESSY)
    clean, recipe, before, after, log = auto_clean(df, "messy.csv")
    assert list(clean.columns)[:5] == ["customer_id", "order_date", "amount", "paid", "city"]
    assert len(clean) == 5                                   # header, blank and duplicate rows gone
    assert pd.api.types.is_datetime64_any_dtype(clean["order_date"])
    assert clean.loc[1, "order_date"] == pd.Timestamp("2024-02-05")   # 05/02 read day-first
    assert clean["amount"].iloc[0] == 1200.5 and clean["amount"].iloc[2] == -45.0
    assert clean["paid"].tolist() == [True, False, True, False, True]
    assert set(clean["city"]) == {"Delhi", "Mumbai", "Pune"}
    assert after.score > before.score
    assert len(log) == len(recipe.steps)


def test_user_choice_respected():
    df, _ = load_csv(MESSY)
    p = profile_dataframe(df)
    sugs = suggest_fixes(p, df)
    approved = {s.id for s in sugs if s.op != "standardize_column_names"}
    clean, _ = Recipe.from_suggestions(sugs, approved).apply(df)
    assert "Customer ID" in clean.columns                    # rename rejected, later steps still apply
    assert pd.api.types.is_datetime64_any_dtype(clean["Order Date"])


def test_ops_never_mutate_input():
    df, _ = load_csv(MESSY)
    snapshot = df.copy()
    auto_clean(df)
    pd.testing.assert_frame_equal(df, snapshot)


# ---------------------------------------------------------------- recipes
def test_recipe_json_roundtrip():
    df, _ = load_csv(MESSY)
    clean, recipe, *_ = auto_clean(df)
    again, _ = Recipe.from_json(recipe.to_json()).apply(df)
    pd.testing.assert_frame_equal(clean, again)


def test_recipe_rejects_unknown_ops():
    with pytest.raises(ValueError):
        Recipe.from_json('{"steps": [{"op": "os_system", "params": {}}]}')


def test_exported_script_reproduces_app(tmp_path):
    src = tmp_path / "messy.csv"
    src.write_bytes(MESSY)
    df, _ = load_csv(str(src))
    clean, recipe, *_ = auto_clean(df, "messy.csv")
    script = tmp_path / "clean_messy.py"
    script.write_text(recipe.to_python())
    out = tmp_path / "out.csv"
    subprocess.run([sys.executable, str(script), str(src), str(out)], check=True, capture_output=True)
    assert out.read_text() == clean.to_csv(index=False)


def test_recipe_survives_next_months_file():
    import make_messy
    raw = pd.read_csv(ROOT / "benchmarks" / "raw" / "penguins.csv")
    t1, *_ = make_messy.make_messy(raw, seed=1)
    t2, truth, injected, meta = make_messy.make_messy(raw, seed=2)
    _, recipe, *_ = auto_clean(load_csv(t1.encode())[0])
    clean2, _ = recipe.apply(load_csv(t2.encode())[0])
    assert make_messy.recovery_accuracy(clean2, truth, injected, meta)["accuracy"] > 0.99
