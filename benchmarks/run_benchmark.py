"""Benchmark DataDock on deliberately messy versions of public datasets.

    python benchmarks/run_benchmark.py            # uses benchmarks/raw/*.csv
Writes benchmarks/results.md and benchmarks/results.json, and the messy files
to sample_data/ so they can be tried in the app.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

from datadock import Recipe, auto_clean, load_csv, profile_dataframe  # noqa: E402
from make_messy import make_messy, recovery_accuracy  # noqa: E402

RAW = ROOT / "benchmarks" / "raw"
SAMPLES = ROOT / "sample_data"


def main():
    SAMPLES.mkdir(exist_ok=True)
    results = []
    for f in sorted(RAW.glob("*.csv")):
        raw = pd.read_csv(f)
        text, truth, injected, meta = make_messy(raw, seed=7)
        (SAMPLES / f"{f.stem}_messy.csv").write_text(text)

        t0 = time.perf_counter()
        df, info = load_csv(text.encode())
        clean, recipe, before, after, log = auto_clean(df, f"{f.stem}_messy.csv")
        seconds = time.perf_counter() - t0
        acc = recovery_accuracy(clean, truth, injected, meta)

        # "next month": same source, different random mess, cleaned only by the saved recipe
        text2, truth2, inj2, meta2 = make_messy(raw, seed=99)
        df2, _ = load_csv(text2.encode())
        clean2, _ = Recipe.from_json(recipe.to_json()).apply(df2)
        rerun_before = profile_dataframe(df2).score
        rerun_after = profile_dataframe(clean2).score
        rerun_acc = recovery_accuracy(clean2, truth2, inj2, meta2)["accuracy"]

        row = {
            "dataset": f.stem, "rows_raw": len(df), "rows_clean": len(clean), "rows_true": len(truth),
            "columns": df.shape[1], "issues_before": before.n_issues, "issues_after": after.n_issues,
            "score_before": before.score, "score_after": after.score, "fixes": len(recipe.steps),
            "recovery_accuracy": round(acc["accuracy"], 4), "cells_checked": acc["cells_checked"],
            "seconds": round(seconds, 2),
            "rerun_score_before": rerun_before, "rerun_score_after": rerun_after,
            "rerun_recovery_accuracy": round(rerun_acc, 4),
        }
        results.append(row)
        print(f"{f.stem:<10} score {before.score:5.1f} -> {after.score:5.1f}  issues {before.n_issues:3} -> "
              f"{after.n_issues:2}  recovery {100 * acc['accuracy']:.2f}%  {seconds:.2f}s  "
              f"| rerun {rerun_before:.1f} -> {rerun_after:.1f}")

    r = pd.DataFrame(results)
    summary = {
        "datasets": len(r),
        "avg_score_before": round(r.score_before.mean(), 1),
        "avg_score_after": round(r.score_after.mean(), 1),
        "total_issues_before": int(r.issues_before.sum()),
        "total_issues_after": int(r.issues_after.sum()),
        "cells_checked": int(r.cells_checked.sum()),
        "recovery_accuracy": round(float((r.recovery_accuracy * r.cells_checked).sum() / r.cells_checked.sum()), 4),
        "avg_seconds": round(r.seconds.mean(), 2),
        "max_seconds": round(r.seconds.max(), 2),
        "row_count_exact": int((r.rows_clean == r.rows_true).sum()),
        "avg_rerun_score_before": round(r.rerun_score_before.mean(), 1),
        "avg_rerun_score_after": round(r.rerun_score_after.mean(), 1),
        "avg_rerun_recovery": round(r.rerun_recovery_accuracy.mean(), 4),
    }
    (ROOT / "benchmarks" / "results.json").write_text(json.dumps({"summary": summary, "datasets": results}, indent=2))

    md = ["# DataDock benchmark", "",
          "Each public dataset is corrupted with the same kinds of problems found in client exports "
          "(banner rows, messy headers, a repeated header row, blank rows, an empty column, currency text, "
          "placeholder nulls, three mixed date formats, yes/no/Y/1 booleans, inconsistent capitalisation, "
          "stray whitespace and ~3% near-duplicate rows). DataDock then cleans it with its default fixes "
          "and no manual edits. *Recovery* is the share of corrupted cells restored to their exact "
          "original value. *Rerun* applies the saved recipe, unchanged, to a second messy copy generated "
          "with a different random seed (different header spellings, rows and placeholders): the "
          "'next month's file' case.", "",
          "| Dataset | Rows | Cols | Score before | Score after | Issues before → after | Recovery | Time (s) | Rerun score |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for x in results:
        md.append(f"| {x['dataset']} | {x['rows_raw']:,} | {x['columns']} | {x['score_before']} | {x['score_after']} | "
                  f"{x['issues_before']} → {x['issues_after']} | {100 * x['recovery_accuracy']:.2f}% | "
                  f"{x['seconds']} | {x['rerun_score_before']} → {x['rerun_score_after']} |")
    s = summary
    md += ["", f"**Average quality score: {s['avg_score_before']} → {s['avg_score_after']}** across "
           f"{s['datasets']} datasets. Issues {s['total_issues_before']} → {s['total_issues_after']}. "
           f"{100 * s['recovery_accuracy']:.2f}% of {s['cells_checked']:,} corrupted cells recovered exactly. "
           f"Row count matched the original in {s['row_count_exact']}/{s['datasets']} datasets. "
           f"Average processing time {s['avg_seconds']} s per file (max {s['max_seconds']} s). "
           f"Saved recipe on a new messy file: {s['avg_rerun_score_before']} → {s['avg_rerun_score_after']}."]
    (ROOT / "benchmarks" / "results.md").write_text("\n".join(md) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
