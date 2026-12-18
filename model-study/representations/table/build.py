"""Stored features as a table: one row per PR, one column per feature of a feature set.

    params:
      features      a set from feature-sets.toml (size, review, review_no_process, review_confirmed)
      columns       or an explicit list of columns, instead of a set
      fill_missing  the value for a feature a PR does not have (default 0.0, as the graph builders do)

Writes table.csv (key, then the columns), and build.json with each column's group and when it is known
(the export's columns.json), and how many values were filled.
"""

import csv
import os
import time
import tomllib

from mskit.corpus import Export, numeric
from mskit.outputs import write_build, write_index
from mskit.spec import load

HERE = os.path.dirname(os.path.abspath(__file__))


def select(columns, rule):
    keep = []
    for name, info in sorted(columns.items()):
        if info["type"] not in ("number", "bool"):
            continue
        if "known_at" in rule and info["known_at"] not in rule["known_at"]:
            continue
        if "process" in rule and info["process"] != rule["process"]:
            continue
        if "uncertain" in rule and info["uncertain"] != rule["uncertain"]:
            continue
        keep.append(name)
    return keep


def main():
    started = time.time()
    spec = load()
    fill = float(spec.param("fill_missing", 0.0))
    with Export(spec["export"]) as export:
        known = export.columns
        if spec.param("columns"):
            wanted, note = list(spec.param("columns")), "explicit columns"
        else:
            with open(os.path.join(HERE, "feature-sets.toml"), "rb") as f:
                sets = tomllib.load(f)
            name = spec.param("features")
            if name not in sets:
                raise SystemExit(f"features = {name!r} is not a set in feature-sets.toml: {sorted(sets)}")
            rule = sets[name]
            wanted = list(rule["columns"]) if "columns" in rule else select(known, rule)
            note = rule.get("note", "")
        unknown = [c for c in wanted if c not in known]
        if unknown:
            raise SystemExit(f"columns not in the export's columns.json: {unknown}")
        keys = [row["key"] for row in spec.key_rows()]
        fills = {c: 0 for c in wanted}
        table, index = [], []
        for record in export.records(keys):
            features = record.get("features") or {}
            if not features:
                index.append({"key": record["key"], "status": "no features"})
                continue
            row = {"key": record["key"]}
            for c in wanted:
                value = numeric(features.get(c))
                if value is None:
                    value = fill
                    fills[c] += 1
                row[c] = value
            table.append(row)
            index.append({"key": record["key"], "status": "ok", "file": "table.csv"})
    with open(os.path.join(spec.out, "table.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["key", *wanted])
        writer.writeheader()
        writer.writerows(table)
    write_build(spec.out, write_index(spec.out, index), started, note=note, fill_missing=fill,
                columns={c: {k: known[c][k] for k in ("group", "known_at", "uncertain", "process")} for c in wanted},
                filled=fills)


if __name__ == "__main__":
    main()
