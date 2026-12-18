"""Read the table.csv of a training run's inputs, joined on the PR key.

    from mskit.tables import load_tables
    columns, values = load_tables(spec)          # every input of the cell that is a table
    row = values["apache/kafka#11574"]           # the numbers in the order of `columns`

Column names are prefixed with the input's name when two inputs share one, so nothing is silently dropped.
"""

from __future__ import annotations

import csv
import os
from typing import Dict, List, Tuple


def read_table(path: str) -> Tuple[List[str], Dict[str, List[float]]]:
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        if not header or header[0] != "key":
            raise SystemExit(f"{path}: the first column must be key")
        values = {row[0]: [float(v) for v in row[1:]] for row in reader}
    return header[1:], values


def load_tables(spec) -> Tuple[List[str], Dict[str, List[float]]]:
    """Every table input of the run, joined: PRs missing from any table are left out (the harness's
    covered_by filter keeps them out of the slice)."""
    columns: List[str] = []
    joined: Dict[str, List[float]] = {}
    first = True
    for item in spec.get("inputs") or []:
        path = os.path.join(item["dir"], "table.csv")
        if not os.path.isfile(path):
            raise SystemExit(f"input {item['name']} has no table.csv: it is not a table")
        names, values = read_table(path)
        clash = set(names) & set(columns)
        names = [f"{item['name']}.{n}" if n in clash else n for n in names]
        columns += names
        if first:
            joined = {k: list(v) for k, v in values.items()}
            first = False
        else:
            joined = {k: joined[k] + values[k] for k in joined if k in values}
    if first:
        raise SystemExit("this model needs at least one table input")
    return columns, joined


def matrix(rows: List[Dict[str, str]], values: Dict[str, List[float]]) -> List[List[float]]:
    missing = [r["key"] for r in rows if r["key"] not in values]
    if missing:
        raise SystemExit(f"{len(missing)} PRs of the slice have no row in the input tables, for example "
                         f"{missing[:3]}. Add the table to the experiment's filter covered_by.")
    return [values[r["key"]] for r in rows]
