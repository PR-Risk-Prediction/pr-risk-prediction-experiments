"""The explainer side of the contract, as a toy: a greedy search over the features view.

Each round scores, in one batch, every single-feature change from the current point (setting the
feature to params["baseline"][feature], or 0), keeps the change that lowers the score most, and stops
when the prediction flips or params["max_edits"] is reached.

run_explainer does the rest: it reads the spec, connects to the model, skips instances that are done
or not flagged, times each one, counts the model calls and writes the records. An explainer only
writes explain_one.
"""
from cfstudy.protocol import run_explainer


def explain_one(model, key, ctx):
    features = model.instance(key, ctx.view)
    baseline = ctx.params.get("baseline", {})
    max_edits = int(ctx.params.get("max_edits", 3))
    edits, score = [], ctx.original_score
    while len(edits) < max_edits and score >= ctx.threshold:
        used = set(edit["feature"] for edit in edits)
        options = [{"op": "set", "feature": name, "value": baseline.get(name, 0)}
                   for name in sorted(features) if name not in used]
        if not options:
            break
        scores = model.predict(key, ctx.view, [edits + [option] for option in options])
        best = min(range(len(options)), key=lambda i: scores[i])
        if scores[best] >= score:
            break
        edits.append(options[best])
        score = scores[best]
    return {"found": score < ctx.threshold, "edits": edits, "final_score": score}


if __name__ == "__main__":
    run_explainer(explain_one)
