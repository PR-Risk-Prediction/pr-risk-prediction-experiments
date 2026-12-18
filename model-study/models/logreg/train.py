"""Stage 1's logistic regression on the input tables (study/s2_tabular.py lr_model and its use).

    params:
      signed_log   sign(x) * log(1 + |x|) on every column first (default true, as S2)
      balanced     class_weight="balanced" (default true, as S2)
      max_iter     default 5000, as S2

Fits StandardScaler then LogisticRegression on the slice's train PRs, in (repo, PR number) order as S2 did,
and scores every PR. The solver has no randomness, so every seed gives the same model.
"""

import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mskit.outputs import write_predictions, write_run
from mskit.spec import load
from mskit.tables import load_tables, matrix


def main():
    started = time.time()
    spec = load()
    rows = sorted(spec.slice_rows(), key=lambda r: (r["repo"], int(r["pr"])))
    columns, values = load_tables(spec)
    X = np.asarray(matrix(rows, values), dtype=float)
    y = np.array([int(r["label"]) for r in rows])
    train = np.array([r["split"] == "train" for r in rows])
    if spec.param("signed_log", True):
        X = np.sign(X) * np.log1p(np.abs(X))
    model = make_pipeline(StandardScaler(), LogisticRegression(
        max_iter=int(spec.param("max_iter", 5000)), class_weight="balanced" if spec.param("balanced", True) else None))
    model.fit(X[train], y[train])
    scores = model.predict_proba(X)[:, 1]
    write_predictions(spec.out, [{"key": r["key"], "split": r["split"], "label": r["label"], "score": s}
                                 for r, s in zip(rows, scores)])
    coefficients = dict(zip(columns, model[-1].coef_[0].tolist()))
    write_run(spec.out, started, packages=("numpy", "scikit-learn"), seed=spec.get("seed"), columns=len(columns),
              n_train=int(train.sum()), iterations=int(model[-1].n_iter_[0]), coefficients=coefficients)


if __name__ == "__main__":
    main()
