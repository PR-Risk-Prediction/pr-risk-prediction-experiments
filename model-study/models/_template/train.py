"""Rank PRs by one column of the input table, with no training: the smallest working model.

    params:
      column   the column to rank by (default total_churn)
      sign     1 ranks larger values as riskier, -1 smaller ones (default 1)

It is also a real baseline: ranking by size alone is what every model has to beat.

The steps every trainer follows:
  1. read the spec (mskit.spec.load): params, seed, the slice (key, repo, pr, split, label) and the inputs
  2. fit on the slice's train PRs only, choosing anything else on validation
  3. write predictions.csv for every validation and test PR (mskit.outputs.write_predictions) and run.json
     with status "finished" (mskit.outputs.write_run)
"""

import math
import time

from mskit.outputs import write_predictions, write_run
from mskit.spec import load
from mskit.tables import load_tables, matrix


def main():
    started = time.time()
    spec = load()
    column = spec.param("column", "total_churn")
    sign = float(spec.param("sign", 1))
    columns, values = load_tables(spec)
    if column not in columns:
        raise SystemExit(f"column {column!r} is not in the input tables: {columns}")
    rows = [r for r in spec.slice_rows() if r["split"] in ("val", "test")]
    position = columns.index(column)
    x = [v[position] for v in matrix(rows, values)]
    # A logistic squash keeps scores in (0, 1); the order, which is all ranking measures read, is unchanged.
    scores = [1.0 / (1.0 + math.exp(-sign * math.copysign(math.log1p(abs(v)), v))) for v in x]
    write_predictions(spec.out, [{"key": r["key"], "split": r["split"], "label": r["label"], "score": s}
                                 for r, s in zip(rows, scores)])
    write_run(spec.out, started, column=column, sign=sign, seed=spec.get("seed"))


if __name__ == "__main__":
    main()
