"""Command line interface.

    python -m datadock profile messy.csv
    python -m datadock clean messy.csv -o clean.csv --recipe recipe.json --script clean.py --report report.html
    python -m datadock apply recipe.json next_month.csv -o next_month_clean.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import Recipe, auto_clean, html_report, key_columns, load_csv, profile_dataframe, suggest_fixes


def _profile(args):
    df, info = load_csv(args.file)
    p = profile_dataframe(df)
    print(f"{args.file}: {p.rows:,} rows × {len(p.columns)} columns | quality score {p.score}/100")
    print(f"loaded as {info['encoding']}, delimiter '{info['delimiter']}', "
          f"{info['banner_rows_skipped']} banner rows skipped\n")
    print(p.summary_table().to_string(index=False, max_colwidth=60))
    print("\nSuggested fixes:")
    for s in suggest_fixes(p, df):
        print(f"  [{'x' if s.default_on else ' '}] {s.category:<20} {s.title}")


def _clean(args):
    df, info = load_csv(args.file)
    clean, recipe, before, after, log = auto_clean(df, Path(args.file).name)
    out = args.output or str(Path(args.file).with_name(Path(args.file).stem + "_clean.csv"))
    clean.to_csv(out, index=False)
    print(f"quality {before.score} -> {after.score} | rows {before.rows:,} -> {after.rows:,} | "
          f"{len(recipe.steps)} fixes | written to {out}")
    if args.recipe:
        Path(args.recipe).write_text(recipe.to_json())
    if args.script:
        Path(args.script).write_text(recipe.to_python())
    if args.report:
        Path(args.report).write_text(html_report(Path(args.file).name, before, after, log,
                                                 key_columns(clean, after), info))


def _apply(args):
    recipe = Recipe.from_json(Path(args.recipe).read_text())
    df, _ = load_csv(args.file)
    clean, _ = recipe.apply(df)
    out = args.output or str(Path(args.file).with_name(Path(args.file).stem + "_clean.csv"))
    clean.to_csv(out, index=False)
    print(f"quality {profile_dataframe(df).score} -> {profile_dataframe(clean).score} | written to {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="datadock", description="Profile and clean messy CSV files.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("profile", help="profile a CSV and list suggested fixes")
    p.add_argument("file")
    p.set_defaults(fn=_profile)
    c = sub.add_parser("clean", help="apply all default fixes")
    c.add_argument("file")
    c.add_argument("-o", "--output")
    c.add_argument("--recipe", help="save the recipe as JSON")
    c.add_argument("--script", help="save the recipe as a standalone Python script")
    c.add_argument("--report", help="save an HTML before/after report")
    c.set_defaults(fn=_clean)
    a = sub.add_parser("apply", help="rerun a saved recipe on a new file")
    a.add_argument("recipe")
    a.add_argument("file")
    a.add_argument("-o", "--output")
    a.set_defaults(fn=_apply)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
