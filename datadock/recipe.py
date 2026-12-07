"""Reproducible cleaning recipes: build, apply with a change log, export."""
from __future__ import annotations

import inspect
import json
import time
from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd

from . import ops
from .suggest import Suggestion

RECIPE_VERSION = 1


@dataclass
class StepResult:
    title: str
    op: str
    rows_before: int
    rows_after: int
    cols_before: int
    cols_after: int
    cells_changed: int
    seconds: float


@dataclass
class Recipe:
    steps: list = field(default_factory=list)   # [{"op", "params", "title"}]
    source: str = ""
    created: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M"))

    # ------------------------------------------------------------------ build
    @classmethod
    def from_suggestions(cls, suggestions: list[Suggestion], approved: set[str], source: str = "") -> "Recipe":
        chosen = [s for s in suggestions if s.id in approved]
        chosen.sort(key=lambda s: s.stage)                 # stable: keeps column order inside a stage
        rename = next((s.params["mapping"] for s in chosen if s.op == "standardize_column_names"), {})

        def tr(name):
            return rename.get(name, name)

        steps = []
        for s in chosen:
            params = json.loads(json.dumps(s.params))       # deep copy, JSON-safe
            if s.stage > 2:                                 # runs after renaming
                if "column" in params:
                    params["column"] = tr(params["column"])
                if "columns" in params:
                    params["columns"] = [tr(c) for c in params["columns"]]
            title = s.title
            if s.stage > 2 and s.column and tr(s.column) != s.column:
                title = title.replace(f"'{s.column}'", f"'{tr(s.column)}'")
            steps.append({"op": s.op, "params": params, "title": title})
        steps = _merge_column_lists(steps)
        return cls(steps=steps, source=source)

    # ------------------------------------------------------------------ run
    def apply(self, df: pd.DataFrame):
        """Apply every step. Returns (clean_df, [StepResult])."""
        log = []
        for step in self.steps:
            t0 = time.perf_counter()
            before = df
            df = ops.OPS[step["op"]](df, **step.get("params", {}))
            log.append(StepResult(
                title=step.get("title", step["op"]), op=step["op"],
                rows_before=len(before), rows_after=len(df),
                cols_before=before.shape[1], cols_after=df.shape[1],
                cells_changed=_cells_changed(before, df), seconds=time.perf_counter() - t0,
            ))
        return ops.finalize(df), log

    # ------------------------------------------------------------------ io
    def to_json(self) -> str:
        return json.dumps({"datadock_recipe": RECIPE_VERSION, "source": self.source,
                           "created": self.created, "steps": self.steps}, indent=2, default=str)

    @classmethod
    def from_json(cls, text: str | bytes) -> "Recipe":
        data = json.loads(text)
        if "steps" not in data:
            raise ValueError("Not a DataDock recipe (no 'steps').")
        for s in data["steps"]:
            if s.get("op") not in ops.OPS:
                raise ValueError(f"Unknown operation in recipe: {s.get('op')}")
        return cls(steps=data["steps"], source=data.get("source", ""), created=data.get("created", ""))

    def to_python(self) -> str:
        """A standalone script: DataDock's ops module + one readable call per step."""
        ops_src = inspect.getsource(ops)
        ops_src = ops_src.split('"""', 2)[2].lstrip("\n")    # drop module docstring
        body = []
        for i, step in enumerate(self.steps, 1):
            args = ", ".join(f"{k}={v!r}" for k, v in step.get("params", {}).items())
            body.append(f"    # {i}. {step.get('title', step['op'])}")
            body.append(f"    df = {step['op']}(df{', ' + args if args else ''})")
        body_txt = "\n".join(body) if body else "    pass"
        return f'''#!/usr/bin/env python3
"""DataDock cleaning recipe
Source file : {self.source or "unknown"}
Created     : {self.created}
Steps       : {len(self.steps)}

Rerun the exact same cleaning on a new file (e.g. next month's export):

    python {_script_name(self.source)} new_file.csv cleaned.csv

Requires: pandas, numpy
"""
{ops_src}

# =========================================================================== #
# Recipe
# =========================================================================== #
def clean(df: pd.DataFrame) -> pd.DataFrame:
{body_txt}
    return finalize(df)


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        sys.exit("usage: python {_script_name(self.source)} input.csv [output.csv]")
    src = sys.argv[1]
    dst = sys.argv[2] if len(sys.argv) > 2 else src.rsplit(".", 1)[0] + "_clean.csv"
    raw, info = load_csv(src)
    out = clean(raw)
    out.to_csv(dst, index=False)
    print(f"[datadock] {{len(raw)}} rows in -> {{len(out)}} rows out, written to {{dst}}")
'''


def _script_name(source: str) -> str:
    stem = (source or "data").rsplit("/", 1)[-1].rsplit(".", 1)[0]
    stem = "".join(ch if ch.isalnum() else "_" for ch in stem).strip("_").lower() or "data"
    return f"clean_{stem}.py"


def _merge_column_lists(steps):
    """Collapse consecutive trim/missing-token steps into one call each."""
    merged = []
    for s in steps:
        prev = merged[-1] if merged else None
        if (prev and s["op"] == prev["op"] and s["op"] in ("trim_whitespace", "standardize_missing")
                and set(s["params"]) == {"columns"} and set(prev["params"]) == {"columns"}):
            prev["params"]["columns"] += s["params"]["columns"]
            n = len(prev["params"]["columns"])
            prev["title"] = ("Trim whitespace" if s["op"] == "trim_whitespace"
                             else "Treat placeholder values as missing") + f" in {n} columns"
        else:
            merged.append(s)
    return merged


def _cells_changed(a: pd.DataFrame, b: pd.DataFrame) -> int:
    if a.shape[0] != b.shape[0]:
        return abs(a.shape[0] - b.shape[0]) * max(a.shape[1], 1)
    changed = 0
    for col in b.columns:
        if col not in a.columns:
            changed += len(b)
            continue
        x, y = a[col], b[col]
        if x is y or (x.dtype == y.dtype and x.equals(y)):
            continue
        xs = x.astype("string").fillna("<NA>").reset_index(drop=True)
        ys = y.astype("string").fillna("<NA>").reset_index(drop=True)
        changed += int((xs != ys).sum())
    renamed = len(set(b.columns) - set(a.columns)) if a.shape[1] == b.shape[1] else 0
    return changed if not renamed else renamed
