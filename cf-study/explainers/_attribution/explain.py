"""Factual graph attribution through the score-only cf-study protocol."""

import argparse
import math
from functools import partial

from cfstudy.protocol import run_explainer
from explainers._attribution.players import players_for, score_rows


def kernel_shap(predict, size, params, seed):
    import numpy as np
    import shap

    budget = params.get("samples", 2 * size + 2048)
    if budget < 1:
        raise ValueError("samples must be positive")
    # KernelExplainer 0.50.0 uses NumPy's global RNG. Restart per key so resume is reproducible.
    np.random.seed(seed)
    explainer = shap.KernelExplainer(predict, np.zeros((1, size)))
    # Keep every player instead of the library's default ten-feature selection.
    values = explainer.shap_values(np.ones((1, size)), nsamples=budget, l1_reg=0, silent=True)
    return values[0], {"base_value": float(explainer.expected_value), "samples": budget, "l1_reg": 0}


def lime_weights(predict, size, params, seed):
    import numpy as np
    from lime.lime_image import LimeImageExplainer
    from sklearn.metrics import pairwise_distances

    samples = params.get("samples", 2000)
    width = params.get("kernel_width", 0.25)
    if samples < 2 or not math.isfinite(width) or width <= 0:
        raise ValueError("LIME needs at least two samples and a positive finite kernel_width")
    # Reuse lime_image's own LimeBase, kernel and RNG. Graph players take the place of segments.
    lime = LimeImageExplainer(kernel_width=width, random_state=seed)
    rows = lime.random_state.randint(0, 2, size=(samples, size))
    rows[0] = 1
    scores = predict(rows)
    labels = np.column_stack((1 - scores, scores))
    distances = pairwise_distances(rows, rows[:1], metric="cosine").ravel()
    intercept, weights, fit, local = lime.base.explain_instance_with_data(
        rows, labels, distances, label=1, num_features=size, feature_selection="none"
    )
    # LimeBase sorts by absolute weight, not by input column.
    by_column = dict(weights)
    return [by_column[i] for i in range(size)], {
        "base_value": float(predict(np.zeros((1, size)))[0]),
        "samples": samples, "kernel_width": width, "fit_score": float(fit),
        "intercept": float(intercept), "local_prediction": float(local[0]),
        "sample_masks": ["".join(map(str, row)) for row in rows.tolist()],
    }


def explain_one(model, key, ctx, *, method):
    graph = model.instance(key, ctx.view, detail="full")
    players = players_for(ctx.info, graph)
    # Keep missing units in the schema. No model edit exists for them, so don't fit noise to them.
    active = [p for p in players if p.edits]
    params = ctx.params
    seed = params.get("seed", 0)
    batch_size = params.get("batch_size", 64)
    values = {p.name: 0.0 for p in players}
    details = {"base_value": ctx.original_score, "samples": 0}

    def predict(rows):
        import numpy as np

        scores = score_rows(model, key, ctx.view, active, rows, batch_size)
        return np.asarray(scores, dtype=float)

    if active:
        explain = {"kernel-shap": kernel_shap, "lime": lime_weights}[method]
        weights, details = explain(predict, len(active), params, seed)
        values.update((p.name, float(w)) for p, w in zip(active, weights, strict=True))
        if not all(map(math.isfinite, values.values())):
            raise ValueError("non-finite player attribution")

    if method == "kernel-shap":
        residual = math.fsum(values.values()) - (ctx.original_score - details["base_value"])
        if not math.isfinite(residual) or abs(residual) > 1e-6:
            raise ValueError(f"SHAP additivity failed for {key}, residual {residual}")
        details["additivity_error"] = residual

    return {
        "found": False, "edits": [], "final_score": ctx.original_score,
        "full_value": ctx.original_score, "seed": seed, "batch_size": batch_size,
        "players": {p.name: {"kind": p.kind, "group": p.group} for p in players},
        "active_players": [p.name for p in active], "attributions": values, **details,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=["kernel-shap", "lime"])
    args, remaining = parser.parse_known_args()
    run_explainer(partial(explain_one, method=args.method), remaining)
