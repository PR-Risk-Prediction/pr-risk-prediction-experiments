"""The smallest working builder: one numeric column of the export's index.csv as a one-column table.

    params: column = "total_churn"

Copy this folder to start a representation. The steps every builder follows:

  1. read the spec (mskit.spec.load): the export folder, the export's PRs (key_rows), params, out
  2. write its own files into out
  3. write index.csv (one row per PR: "ok" or why not) and build.json (mskit.outputs)
"""

import csv
import os
import time

from mskit.outputs import write_build, write_index
from mskit.spec import load


def main():
    started = time.time()
    spec = load()
    column = spec.param("column", "total_churn")
    index, table = [], []
    for row in spec.key_rows():
        value = row.get(column, "")
        if value in ("", None):
            index.append({"key": row["key"], "status": f"no {column}"})
            continue
        table.append({"key": row["key"], column: value})
        index.append({"key": row["key"], "status": "ok", "file": "table.csv"})
    with open(os.path.join(spec.out, "table.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["key", column])
        writer.writeheader()
        writer.writerows(table)
    write_build(spec.out, write_index(spec.out, index), started, columns=[column])


if __name__ == "__main__":
    main()
