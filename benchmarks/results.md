# DataDock benchmark

Each public dataset is corrupted with the same kinds of problems found in client exports (banner rows, messy headers, a repeated header row, blank rows, an empty column, currency text, placeholder nulls, three mixed date formats, yes/no/Y/1 booleans, inconsistent capitalisation, stray whitespace and ~3% near-duplicate rows). DataDock then cleans it with its default fixes and no manual edits. *Recovery* is the share of corrupted cells restored to their exact original value. *Rerun* applies the saved recipe, unchanged, to a second messy copy generated with a different random seed (different header spellings, rows and placeholders): the 'next month's file' case.

| Dataset | Rows | Cols | Score before | Score after | Issues before → after | Recovery | Time (s) | Rerun score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| diamonds | 55,561 | 13 | 67.4 | 100.0 | 38 → 0 | 100.00% | 5.48 | 67.7 → 100.0 |
| healthexp | 285 | 7 | 66.0 | 100.0 | 23 → 0 | 100.00% | 0.1 | 62.6 → 100.0 |
| mpg | 412 | 12 | 63.2 | 100.0 | 35 → 0 | 100.00% | 0.2 | 63.5 → 100.0 |
| penguins | 357 | 10 | 64.0 | 100.0 | 32 → 0 | 100.00% | 0.14 | 63.2 → 100.0 |
| planets | 1,069 | 9 | 62.5 | 98.8 | 28 → 1 | 100.00% | 0.21 | 61.2 → 98.8 |
| taxis | 6,628 | 16 | 63.4 | 100.0 | 48 → 0 | 100.00% | 1.04 | 64.4 → 100.0 |
| tips | 254 | 10 | 65.0 | 100.0 | 33 → 0 | 100.00% | 0.12 | 67.4 → 97.8 |
| titanic | 920 | 18 | 65.0 | 100.0 | 53 → 0 | 100.00% | 0.3 | 66.2 → 98.9 |

**Average quality score: 64.6 → 99.8** across 8 datasets. Issues 290 → 1. 100.00% of 402,335 corrupted cells recovered exactly. Row count matched the original in 8/8 datasets. Average processing time 0.95 s per file (max 5.48 s). Saved recipe on a new messy file: 64.5 → 99.4.
