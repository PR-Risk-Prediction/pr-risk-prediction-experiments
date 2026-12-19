"""CFExplainer optimisation (Chu et al., ISSTA 2024) through an adapter's soft_forward. Needs PyTorch.

For one PR, CFExplainer freezes the GNN and learns a continuous edge mask weight sigma(m_e) in (0, 1)
for each declared logical edge using:

    L = alpha * L_pred + (1 - alpha) * L_dist

where L_pred pushes the risky probability down (Eq. 12) and L_dist = BCE(sigma(m), 1) penalises
dropping edges (Eq. 13). After optimisation, edges are ranked from lowest mask weight to highest and
the smallest flipping prefix up to max_edits is verified through model.predict().
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from cfexplainer_domain import (
    families_of,
    instance_seed,
    logical_edges,
    rank_edges,
    select_prefix,
    settings,
)

_EPS = 1e-6


class EdgeMask(torch.nn.Module):
    """One learnable mask parameter per logical edge, shared across its stored directions."""

    def __init__(self, data, edges, generator):
        super().__init__()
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
        # Randomly initialised continuous edge mask (Chu et al., Sec. 3.1).
        self.edge_params = torch.nn.Parameter(torch.empty(len(edges)).normal_(0.0, 1.0, generator=generator))

    def mask(self) -> torch.Tensor:
        """One weight in (0, 1) per logical edge: near 1 = keep, near 0 = drop."""
        return torch.sigmoid(self.edge_params)

    def edge_weights(self, mask: torch.Tensor) -> dict:
        """Expand each logical edge's weight to every stored direction, by store, for soft_forward."""
        return dict(zip(self.stores, torch.split(mask[self.owner], self.sizes), strict=True))


def loss_terms(p_risky: torch.Tensor, mask: torch.Tensor, alpha: float, flagged: bool = True):
    """Eq. 12–14 of Chu et al. (ISSTA 2024): prediction loss, BCE distance loss, and weighted sum."""
    pred_loss = p_risky if flagged else (1.0 - p_risky)
    safe_mask = mask.clamp(_EPS, 1.0 - _EPS)
    dist_loss = F.binary_cross_entropy(safe_mask, torch.ones_like(safe_mask))
    total = alpha * pred_loss + (1.0 - alpha) * dist_loss
    return pred_loss, dist_loss, total


@dataclass
class Learned:
    edge_values: list[float]
    loss: dict[str, float]
    seconds: float


def optimise(handler, data, edges, chosen: dict, seed: int, flagged: bool = True) -> Learned:
    """Optimise the edge mask for one PR with Adam while keeping the GNN weights frozen."""
    started = time.time()
    if not edges:
        return Learned([], {}, 0.0)
    masks = EdgeMask(data, edges, torch.Generator().manual_seed(seed))
    params = [masks.edge_params]
    optimiser = torch.optim.Adam(params, lr=chosen["lr"])
    last: dict[str, float] = {}
    for _ in range(chosen["epochs"]):
        optimiser.zero_grad()
        mask = masks.mask()
        p_risky = handler.soft_forward(data, masks.edge_weights(mask))[0]
        pred_loss, dist_loss, total = loss_terms(p_risky, mask, chosen["alpha"], flagged)
        # Only the edge mask learns: the model's own weights never take gradients.
        (grad,) = torch.autograd.grad(total, params)
        masks.edge_params.grad = grad
        optimiser.step()
        last = {
            "pred": float(pred_loss),
            "dist": float(dist_loss),
            "total": float(total),
            "p_counterfactual": float(p_risky),
        }
    with torch.no_grad():
        edge_values = masks.mask().tolist()
    return Learned(edge_values, last, time.time() - started)


def explain_instance(model, key, ctx) -> dict:
    """Explain one PR: learn the edge mask, rank lowest edges, and verify the smallest flipping prefix."""
    handler = getattr(model, "handler", None)
    if handler is None or not callable(getattr(handler, "soft_forward", None)):
        raise ValueError(
            'CFExplainer runs in the model\'s process (coupling = "in-process") on an adapter with '
            "soft_forward (docs/contract.md)"
        )
    if ctx.view != "graph":
        raise ValueError("CFExplainer edits the graph view")
    chosen = settings(ctx.params)
    threshold = float(ctx.threshold)
    original_score = float(ctx.original_score)
    flagged = original_score >= threshold
    data = handler.graph_data(key)
    edges = logical_edges(
        families_of(ctx.info.get("relations")),
        {r: data[r].edge_index.t().tolist() for r in data.edge_types},
    )
    seed = instance_seed(chosen["seed"], key)
    if not edges:
        return {
            "found": False,
            "edits": [],
            "final_score": original_score,
            "size": 0,
            "empty": True,
            "edge_masks": [],
            "families": {},
            "domain_edges": 0,
            "loss": {},
            "forward_passes": 0,
            "optimise_seconds": 0.0,
            "settings": chosen,
            "instance_seed": seed,
        }

    learned = optimise(handler, data, edges, chosen, seed, flagged)
    ranked = rank_edges(edges, learned.edge_values, chosen["max_edits"])
    prefix_edit_sets = [[edge.drop() for edge, _ in ranked[:k]] for k in range(1, len(ranked) + 1)]
    scores = model.predict(key, "graph", prefix_edit_sets)
    found, chosen_edges, final_score = select_prefix(ranked, scores, threshold, flagged)
    edits = [edge.drop() for edge, _ in chosen_edges]
    return {
        "found": found,
        "edits": edits,
        "final_score": original_score if final_score is None else final_score,
        "size": len(edits),
        "empty": not edits,
        "edge_masks": [round(value, 4) for _, value in chosen_edges],
        "families": dict(Counter(",".join(edge.relation) for edge, _ in chosen_edges)),
        "domain_edges": len(edges),
        "loss": {k: round(v, 6) for k, v in learned.loss.items()},
        "forward_passes": chosen["epochs"],
        "optimise_seconds": round(learned.seconds, 3),
        "settings": chosen,
        "instance_seed": seed,
    }
