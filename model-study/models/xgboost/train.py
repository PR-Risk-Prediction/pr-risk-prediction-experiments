"""Stage 1's XGBoost on the input tables (study/s2_tabular.py), early-stopped on the validation split.

    params (defaults are S2's): n_estimators 1000, learning_rate 0.05, max_depth 4, subsample 0.8,
    colsample_bytree 0.8, early_stopping_rounds 50, n_jobs 4, tree_method "hist"

The seed is XGBoost's random_state. Raw columns, no scaling, as S2. Rows in (repo, PR number) order.
run.json keeps the best iteration and each column's total gain.
"""

import time

import numpy as np
from xgboost import XGBClassifier

from mskit.outputs import write_predictions, write_run
from mskit.spec import load
from mskit.tables import load_tables, matrix

DEFAULTS = {"n_estimators": 1000, "learning_rate": 0.05, "max_depth": 4, "subsample": 0.8, "colsample_bytree": 0.8,
            "early_stopping_rounds": 50, "n_jobs": 4, "tree_method": "hist"}


def main():
    started = time.time()
    spec = load()
    rows = sorted(spec.slice_rows(), key=lambda r: (r["repo"], int(r["pr"])))
    columns, values = load_tables(spec)
    X = np.asarray(matrix(rows, values), dtype=float)
    y = np.array([int(r["label"]) for r in rows])
    split = np.array([r["split"] for r in rows])
    settings = {**DEFAULTS, **spec.params}
    model = XGBClassifier(eval_metric="logloss", random_state=int(spec["seed"]), **settings)
    model.fit(X[split == "train"], y[split == "train"], eval_set=[(X[split == "val"], y[split == "val"])],
              verbose=False)
    scores = model.predict_proba(X)[:, 1]
    write_predictions(spec.out, [{"key": r["key"], "split": r["split"], "label": r["label"], "score": s}
                                 for r, s in zip(rows, scores)])
    gain = model.get_booster().get_score(importance_type="total_gain")
    write_run(spec.out, started, packages=("numpy", "xgboost"), seed=spec["seed"], settings=settings,
              best_iteration=int(model.best_iteration), columns=len(columns),
              total_gain={c: gain.get(f"f{i}", 0.0) for i, c in enumerate(columns)})


if __name__ == "__main__":
    main()
