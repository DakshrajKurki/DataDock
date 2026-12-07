# ⚓ DataDock

**Self-service onboarding for messy CSV data.** Upload a client export, see exactly what's wrong with it, approve the fixes you want, and walk away with clean data, a before-and-after quality report, and a Python script that repeats the same cleaning on next month's file.

[**Live demo**](https://datadock.streamlit.app) · Python · pandas · Streamlit · Plotly

![DataDock](docs/landing.png)

---

## Why this exists

The first days of most analytics deployments go into cleaning the customer's own data. Exports arrive with banner rows above the header, inconsistent column names, dates in three formats, revenue stored as `"$1,200.50"`, `"-"` and `"?"` standing in for missing values, `Yes / Y / 1 / TRUE` in the same column, and duplicates that differ only by a trailing space. Analysts and Forward Deployed Engineers fix this by hand, once per client and again every month.

DataDock turns that step into a guided, repeatable process:

1. **Profile.** Every column is typed, checked for missing values, placeholder nulls, stray whitespace, spelling variants, outliers and format problems, and the file gets one 0–100 quality score.
2. **Review.** Each problem becomes a concrete fix with a plain-English reason and a before/after preview. Nothing is applied silently. Recommended fixes are pre-selected, risky ones (filling heavy gaps, flagging outliers) are opt-in, and parameters like day-first dates, fill strategy and new column names are editable.
3. **Export.** Clean CSV, an HTML quality report, and the approved fixes as a **cleaning recipe** in JSON and as a standalone Python script.
4. **Rerun.** Load the recipe next month and the new file is cleaned the same way, even if the header capitalisation changed.

## Results

Benchmarked on 8 public datasets (Titanic, Penguins, Tips, MPG, Planets, Health Expenditure, NYC Taxis, Diamonds; 254 to 55,561 rows). Each was deliberately corrupted with the problems listed above and then cleaned using only DataDock's default fixes, with no manual edits. Full table: [`benchmarks/results.md`](benchmarks/results.md).

| Metric | Result |
|---|---|
| Average quality score | **64.6 → 99.8** |
| Data-quality issues detected → remaining | **290 → 1** |
| Corrupted cells restored to their exact original value | **100% of 402,335** |
| Row count matches the original after cleaning | **8 / 8 datasets** |
| Processing time per file | **0.95 s on average** (5.5 s for 55k rows) |
| Saved recipe applied to a *new* messy file | **64.5 → 99.4** average score, 99.95% recovery |

> These numbers are measured on corruption types DataDock was built to handle, with ground truth known. They show the pipeline is correct and reproducible, not that it fixes every real-world file. The remaining issue (Planets) is a column that is 52% empty, where DataDock deliberately does not invent values by default.

Reproduce:

```bash
python benchmarks/run_benchmark.py
```

## Screenshots

| Profile | Review fixes | Results & export |
|---|---|---|
| ![Profile](docs/profile.png) | ![Review](docs/review.png) | ![Results](docs/results.png) |

## What it detects and fixes

| Problem | Detection | Fix (recipe op) |
|---|---|---|
| Banner rows above the header | header-row detection on load | skipped automatically |
| `;` `\t` `\|` delimiters, BOM, Latin-1/CP1252 | sniffing and encoding fallback | handled on load |
| Header repeated mid-file | row matches column names | `drop_repeated_header_rows` |
| Blank rows / empty columns | all-null check | `drop_empty_rows`, `drop_columns` |
| Messy column names | snake_case comparison | `standardize_column_names` (editable) |
| Stray / doubled spaces | whitespace diff | `trim_whitespace` |
| `-`, `?`, `missing`, `N/A`… | placeholder vocabulary | `standardize_missing` |
| Numbers as text: `$1,200.50`, `(45)`, `45%`, `1.234,56`, `₹ 3,00,000` | ≥90% parseable | `convert_numeric` |
| Mixed date formats | ≥80% parse, format shapes, day-first inference | `parse_dates` (day-first toggle) |
| `Yes/Y/1/TRUE` booleans | token vocabulary | `standardize_boolean` |
| `Delhi / delhi / DELHI ` | case- and space-insensitive grouping | `normalize_categories` |
| Exact and near-duplicate rows | duplicates after normalisation | `remove_duplicates` |
| Missing values | per-column rate | `add_missing_indicator` + `fill_missing` (median / mean / mode / constant), or drop if ≥80% empty |
| Outliers | 1.5×IQR | `flag_outliers` (adds a flag, never deletes) |

### Quality score

A weighted average of five dimensions, each 0–100:

| Dimension | Weight | Measures |
|---|---:|---|
| Completeness | 25 | share of non-missing cells (placeholders count as missing) |
| Validity | 25 | share of columns stored as their real type |
| Consistency | 20 | share of columns free of whitespace, spelling and date-format variants |
| Uniqueness | 15 | share of rows that aren't exact or near duplicates |
| Structure | 15 | clean names, no empty columns, no repeated headers, no blank rows |

## The cleaning recipe

Every approved fix is stored as a step. Fixes always run in a fixed pipeline order (structure → names → whitespace → placeholders → types → categories → duplicates → missing values → outliers), whatever order you approve them in. The exported script embeds DataDock's cleaning functions, so it runs anywhere with only pandas installed:

```python
def clean(df: pd.DataFrame) -> pd.DataFrame:
    # 1. Remove repeated header rows
    df = drop_repeated_header_rows(df)
    # 4. Standardise 10 column name(s) to snake_case
    df = standardize_column_names(df, mapping={'RECORD ID': 'record_id', ' Fare ': 'fare', ...})
    # 13. Convert 'fare' to numbers
    df = convert_numeric(df, column='fare')
    # 17. Parse 'record_date' as dates
    df = parse_dates(df, column='record_date', dayfirst=True)
    ...
```

```bash
python clean_titanic.py next_month.csv next_month_clean.csv
```

Design choices that make recipes safe to rerun:

- **Statistics are recomputed on each file.** A median fill uses next month's median, not this month's.
- **Renames match by normalised name**, so `Order Date` still maps if next month's export says `ORDER DATE`.
- **Missing columns are skipped with a warning** instead of crashing the run.
- **The script and the app run the same code.** A test checks that the exported script's output is byte-identical to the app's.

## Architecture

```mermaid
flowchart LR
    A[CSV upload] --> B[load_csv<br/>encoding · delimiter · header row]
    B --> C[profile_dataframe<br/>types · issues · score]
    C --> D[suggest_fixes<br/>reviewable suggestions]
    D -->|user approves / edits| E[Recipe]
    E --> F[apply → clean DataFrame]
    E --> G[recipe.json / clean_x.py]
    F --> H[profile again → report.html]
```

```
DataDock/
├── app.py                  Streamlit UI (profile · review · results · rerun)
├── datadock/
│   ├── ops.py              loader + pure-pandas cleaning ops (embedded in exported scripts)
│   ├── profiler.py         type inference, issues, quality score
│   ├── suggest.py          issues → reviewable fix suggestions
│   ├── recipe.py           build / apply / export recipes (JSON + Python)
│   ├── report.py           before/after table, key-column summary, HTML report
│   └── __main__.py         CLI
├── benchmarks/
│   ├── raw/                original public datasets
│   ├── make_messy.py       seeded corruption + ground truth + recovery metric
│   ├── run_benchmark.py
│   └── results.md
├── sample_data/            the messy files, selectable in the app
└── tests/                  27 pytest tests
```

## Run it

```bash
git clone https://github.com/DakshrajKurki/DataDock.git
cd DataDock
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Command line:

```bash
python -m datadock profile sample_data/titanic_messy.csv
python -m datadock clean sample_data/titanic_messy.csv -o clean.csv \
    --recipe recipe.json --script clean_titanic.py --report report.html
python -m datadock apply recipe.json next_month.csv -o next_month_clean.csv
```

Tests:

```bash
pip install pytest && pytest -q
```

Optional full exploratory report (ydata-profiling) in the Profile tab:

```bash
pip install -r requirements-full.txt
```

It is kept optional because it is heavy and pins older pandas versions. DataDock's own profiler covers everything the cleaning needs. Tested on pandas 2.3 and 3.1.

## Deploy (Streamlit Community Cloud)

1. Push this repo to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) → **Create app** → pick the repo, branch `main`, main file `app.py`.
3. Under **Advanced settings**, choose Python 3.12.
4. Deploy. This repo runs at https://datadock.streamlit.app.

## Limitations and next steps

- Day/month order is inferred per column. When every date is ambiguous (all values ≤ 12), the default is month-first and the UI says so.
- Type detection uses thresholds (90% numeric, 80% dates), so a column that's half numbers and half codes stays text.
- Next: Excel input, column-level validation rules (e.g. `age` between 0 and 120), and fuzzy category matching (`Bangalore` ↔ `Bengaluru`).

## License

MIT
