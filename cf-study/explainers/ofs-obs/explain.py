"""Run the paper's OFS followed by OBS through the cf-study black-box transport."""

from random import Random

from perturbations import GraphView
from search import edit_distance, forward_search, obs

from cfstudy.protocol import run_explainer


def probability(value, name):
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be a finite number in [0, 1]")
    return float(value)


def explain_one(model, key, ctx):
    info = ctx.info
    views = info.get("views")
    if ctx.view != "graph" or not isinstance(views, list) or "graph" not in views:
        raise ValueError("OFS/OBS requires the graph view")
    ops = info.get("edit_ops")
    domain = info.get("graph_domain")
    if domain not in ("simple_undirected", "typed_relations"):
        raise ValueError(f"incompatible adapter: unsupported graph_domain {domain!r}")
    if not isinstance(ops, list) or "add_edge" not in ops or "drop_edge" not in ops:
        raise ValueError("incompatible adapter: require add_edge and drop_edge on every declared logical edge")
    params = ctx.params
    unknown = params.keys() - {"k", "eta", "seed", "only_flagged", "threshold"}
    if unknown:
        raise ValueError(f"unsupported OFS/OBS parameters: {sorted(unknown)}")
    seed = params.get("seed")
    if seed is not None and type(seed) is not int:
        raise ValueError("seed must be an integer")
    threshold = probability(info.get("threshold"), "model threshold")
    if threshold != probability(ctx.threshold, "threshold"):
        raise ValueError("OFS/OBS requires the original model threshold")
    original_score = probability(ctx.original_score, "original score")
    if original_score < threshold:
        return {"skipped": "not flagged", "found": False, "edits": [], "final_score": original_score}

    graph = GraphView.from_instance(model.instance(key, ctx.view, detail="full"), domain, info.get("relations"))
    domain_info = {"graph_domain": domain, "eligible_edges": len(graph.universe),
                   "original_logical_edges": len(graph.original)}
    final_score = original_score

    def classify(candidate):
        nonlocal final_score
        scores = model.predict(key, ctx.view, [graph.edits(candidate)])
        if not isinstance(scores, list) or len(scores) != 1:
            raise ValueError("predict must return one probability per graph")
        score = probability(scores[0], "candidate score")
        label = int(score >= threshold)
        if label == 0:
            final_score = score  # Every opposite-class trial becomes the retained CF.
        return label

    settings = {name: params[name] for name in ("k", "eta") if name in params}
    rng = Random(seed)
    first = forward_search(graph.universe, graph.original, 1, classify, rng=rng, **settings)
    if first.graph is None:
        return {**domain_info, "found": False, "edits": [], "final_score": original_score,
                "stop_reason": "forward_" + first.stop_reason, "empty_pool": first.empty_pool,
                "forward_scored": first.queries,
                "forward_distance": None, "backward_scored": 0}
    last = obs(graph.original, first.graph, 1, classify, rng=rng, **settings)
    return {**domain_info, "found": True, "edits": graph.edits(last.graph), "final_score": final_score,
            "forward_distance": edit_distance(graph.original, first.graph),
            "distance": edit_distance(graph.original, last.graph), "stop_reason": "backward_" + last.stop_reason,
            "forward_scored": first.queries, "backward_scored": last.queries}


if __name__ == "__main__":
    run_explainer(explain_one)
