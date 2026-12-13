"""CF2's optimisation (Tan et al., WWW 2022) through an adapter's soft_forward. Needs PyTorch.

For one PR it learns a mask value per logical edge and, in the feature version, one per input of each node,
then keeps the ones above the mask threshold as the explanation. README.md says where this follows the
authors' code and where it does not.
"""

from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import dataclass

import torch
from cf2_domain import families_of, instance_seed, logical_edges, settings


class Masks(torch.nn.Module):
    """
    The learnable masks of one graph.

    Edges: one parameter per stored direction of every logical edge, as the code keeps one per ordered node
    pair. A logical edge's mask is the mean of its directions' sigmoids, the code's (m + m^T) / 2, and both
    directions are weighed by it. Features: one parameter per node and input unit.
    """

    def __init__(self, data, edges, units, generator):
        super().__init__()
        gain = torch.nn.init.calculate_gain("relu")
        nodes = int(data.num_nodes)
        self.edges = edges
        self.stores = sorted({store for edge in edges for store, _ in edge.entries})
        sizes = [int(data[store].edge_index.size(1)) for store in self.stores]
        offsets = dict(zip(self.stores, [sum(sizes[:i]) for i in range(len(sizes))], strict=True))
        owner = torch.full((sum(sizes),), -1, dtype=torch.long)
        for number, edge in enumerate(edges):
            for store, position in edge.entries:
                owner[offsets[store] + position] = number
        if bool((owner < 0).any()):
            raise ValueError("a stored direction belongs to no logical edge, so it could not be masked")
        self.owner = owner
        self.sizes = sizes
        self.count = torch.bincount(owner, minlength=len(edges)).to(torch.float32)
        std = gain * math.sqrt(2.0 / (nodes + nodes))
        self.edge_params = torch.nn.Parameter(torch.empty(len(owner)).normal_(1.0, std, generator=generator))
        self.units = units or {}
        self.feature_params = torch.nn.ParameterDict()
        for node_type, listed in self.units.items():
            n = int(data[node_type].num_nodes)
            if n and listed:
                std = gain * math.sqrt(2.0 / (nodes + len(listed)))
                self.feature_params[node_type] = torch.nn.Parameter(
                    torch.empty(n, len(listed)).normal_(1.0, std, generator=generator))

    def edge_mask(self):
        """One value in (0, 1) per logical edge."""
        total = torch.zeros(len(self.edges)).index_add(0, self.owner, torch.sigmoid(self.edge_params))
        return total / self.count

    def feature_mask(self):
        return {node_type: torch.sigmoid(p) for node_type, p in self.feature_params.items()}

    def edge_weights(self, mask):
        """The weight of every stored direction, by store, for soft_forward."""
        return dict(zip(self.stores, torch.split(mask[self.owner], self.sizes), strict=True))

    def size(self, mask, features):
        """The L1 size term: the mask over every stored direction, as the code sums its symmetric masked
        adjacency, plus the feature mask."""
        return mask[self.owner].sum() + sum((f.sum() for f in features.values()), torch.zeros(()))


def hinges(p_factual, p_counterfactual, threshold, gam, flagged=True):
    """
    The two pairwise losses, written as the code writes them for its single probability, with the run's
    threshold as the decision boundary. A flagged PR's explanation should keep the score above the
    threshold on its own (factual) and bring it below when removed (counterfactual). For a PR that is not
    flagged, both turn round.
    """
    if flagged:
        return torch.relu(gam + threshold - p_factual), torch.relu(gam + p_counterfactual - threshold)
    return torch.relu(gam + p_factual - threshold), torch.relu(gam + threshold - p_counterfactual)


def objective(size, factual, counterfactual, lam, alp):
    """Eq. 12: size + lambda * (alpha * L_f + (1 - alpha) * L_c)."""
    return size + lam * (alp * factual + (1 - alp) * counterfactual)


@dataclass
class Learned:
    edge_values: list
    feature_values: dict
    loss: dict
    seconds: float


def optimise(handler, data, edges, threshold, chosen, seed, units=None, flagged=True) -> Learned:
    """Learn the masks of one graph with Adam, as the code does, and return their final values."""
    started = time.time()
    masks = Masks(data, edges, units, torch.Generator().manual_seed(seed))
    params = list(masks.parameters())
    optimiser = torch.optim.Adam(params, lr=chosen["lr"], weight_decay=0)
    last = {}
    for _ in range(chosen["epochs"]):
        optimiser.zero_grad()
        mask, features = masks.edge_mask(), masks.feature_mask()
        p_factual = handler.soft_forward(data, masks.edge_weights(mask), features or None)[0]
        p_counter = handler.soft_forward(data, masks.edge_weights(1 - mask),
                                         {t: 1 - f for t, f in features.items()} or None)[0]
        factual, counterfactual = hinges(p_factual, p_counter, threshold, chosen["gam"], flagged)
        size = masks.size(mask, features)
        total = objective(size, factual, counterfactual, chosen["lam"], chosen["alp"])
        # Only the masks learn: the model's own weights take no gradient.
        for param, grad in zip(params, torch.autograd.grad(total, params), strict=True):
            param.grad = grad
        optimiser.step()
        last = {"size": float(size), "factual": float(factual), "counterfactual": float(counterfactual),
                "total": float(total), "p_factual": float(p_factual), "p_counterfactual": float(p_counter)}
    with torch.no_grad():
        edge_values = masks.edge_mask().tolist()
        feature_values = {t: f.tolist() for t, f in masks.feature_mask().items()}
    return Learned(edge_values, feature_values, last, time.time() - started)


def explain_instance(model, key, ctx, features=False) -> dict:
    """One PR: learn the masks, threshold them, and score the explanation through the model's edits."""
    handler = getattr(model, "handler", None)
    if handler is None or not callable(getattr(handler, "soft_forward", None)):
        raise ValueError('CF2 runs in the model\'s process (coupling = "in-process") on an adapter with '
                         "soft_forward (docs/contract.md)")
    if ctx.view != "graph":
        raise ValueError("CF2 edits the graph view")
    chosen = settings(ctx.params)
    threshold = float(ctx.threshold)
    flagged = float(ctx.original_score) >= threshold
    data = handler.graph_data(key)
    edges = logical_edges(families_of(ctx.info.get("relations")),
                          {r: data[r].edge_index.t().tolist() for r in data.edge_types})
    units = handler.feature_units(data) if features else None
    seed = instance_seed(chosen["seed"], key)
    learned = optimise(handler, data, edges, threshold, chosen, seed, units, flagged)

    cut = chosen["mask_thresh"]
    kept = [(edge, value) for edge, value in zip(edges, learned.edge_values, strict=True) if value > cut]
    kept_edges = {id(edge) for edge, _ in kept}
    removal = [edge.drop() for edge, _ in kept]
    keep_only = [edge.drop() for edge in edges if id(edge) not in kept_edges]
    explained_inputs = []
    for node_type, rows in learned.feature_values.items():
        listed = units[node_type]
        for node, row in enumerate(rows):
            for unit, value in zip(listed, row, strict=True):
                edit = {"op": "mask_feature", "node_type": node_type, "node": node, "unit": unit["unit"]}
                if value > cut:
                    removal.append(edit)
                    explained_inputs.append({"node_type": node_type, "node": node, "unit": unit["unit"],
                                             "group": unit["group"], "kind": unit["kind"],
                                             "mask": round(value, 4)})
                else:
                    keep_only.append(edit)
    final_score, ps_score = model.predict(key, "graph", [removal, keep_only])
    on_the_other_side = (lambda s: s < threshold) if flagged else (lambda s: s >= threshold)
    record = {
        "version": "features" if features else "faithful",
        "found": bool(removal) and on_the_other_side(final_score),
        "edits": removal,
        "final_score": final_score,
        "size": len(removal),
        "size_edges": len(kept),
        "ps": not on_the_other_side(ps_score),
        "ps_score": ps_score,
        "empty": not removal,
        "edge_masks": [round(value, 4) for _, value in kept],
        "families": dict(Counter(",".join(edge.relation) for edge, _ in kept)),
        "domain_edges": len(edges),
        "loss": {k: round(v, 6) for k, v in learned.loss.items()},
        "forward_passes": 2 * chosen["epochs"],
        "optimise_seconds": round(learned.seconds, 3),
        "settings": chosen,
        "instance_seed": seed,
        "relaxation": "re-averaged mean",
    }
    if features:
        record.update(size_features=len(explained_inputs), inputs=explained_inputs,
                      kinds=dict(Counter(i["kind"] for i in explained_inputs)),
                      domain_inputs=sum(len(rows) * len(units[t]) for t, rows in learned.feature_values.items()))
    return record
