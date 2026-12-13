"""Check CF2's optimisation on a toy model, in an environment with PyTorch and PyG (the model's):

    python -m cfstudy exec models/pr-hetero-gnn -- python ../../explainers/cf2/check.py

Every check prints PASS or FAIL, and the script fails if any does.

1. The loss: on hand-picked probabilities the two hinges and Eq. 12 give the code's values, and with a
   threshold of 0.5 the hinges are the code's own.
2. A toy graph where one relationship decides the prediction: CF2 keeps that relationship and no other,
   removing it flips the toy, and keeping it alone does not.
3. The same seed gives the same masks. Another key gives other starting values.
4. Fixed outputs: the faithful version's masks on the toy, to five places, as when this check was written.
   A change that moves them changes the faithful version, so it must be deliberate.
5. The feature version (cf2-features) on a toy where one input of the PR node decides: that input is the
   explanation and no edge is, and masking it flips the toy.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch_geometric.data import HeteroData

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cf2 import Masks, hinges, objective, optimise  # noqa: E402
from cf2_domain import families_of, instance_seed, logical_edges, settings  # noqa: E402

FAILED = []
# The toy's masks from the faithful version on 14 December 2026 (torch 2.10, CPU).
FIXED = [0.00432, 0.00413, 0.99811]


def verdict(name: str, passed: bool, detail: str) -> None:
    print(f"{'PASS' if passed else 'FAIL'}  {name}: {detail}")
    if not passed:
        FAILED.append(name)


RELATIONS = [
    {"relation": ["commit", "belongs_to", "pr"], "directed": False, "reverse": ["pr", "rev_belongs_to", "commit"]},
    {"relation": ["author", "created", "pr"], "directed": False, "reverse": ["pr", "rev_created", "author"]},
]


def toy_graph() -> HeteroData:
    """One PR, two commits and one author, both ways round."""
    data = HeteroData()
    data["pr"].x = torch.zeros(1, 2)
    data["commit"].x = torch.zeros(2, 2)
    data["author"].x = torch.zeros(1, 2)
    data["commit", "belongs_to", "pr"].edge_index = torch.tensor([[0, 1], [0, 0]])
    data["pr", "rev_belongs_to", "commit"].edge_index = torch.tensor([[0, 0], [1, 0]])
    data["author", "created", "pr"].edge_index = torch.tensor([[0], [0]])
    data["pr", "rev_created", "author"].edge_index = torch.tensor([[0], [0]])
    return data


class Toy:
    """A model whose score depends on the author link only: removing it flips the prediction."""

    def soft_forward(self, data, edge_weights=None, feature_weights=None):
        weights = edge_weights or {}
        link = sum(weights.get(r, torch.ones(1)).mean() for r in
                   (("author", "created", "pr"), ("pr", "rev_created", "author")))
        return torch.sigmoid(2.0 * link - 1.5).reshape(1)


TOY_UNITS = {
    "pr": [{"unit": "a", "start": 0, "end": 1, "group": "size", "kind": "code"},
           {"unit": "b", "start": 1, "end": 2, "group": "text", "kind": "process"}],
    "commit": [{"unit": "a", "start": 0, "end": 1, "group": "size", "kind": "code"}],
    "author": [{"unit": "a", "start": 0, "end": 1, "group": "author_history", "kind": "process"}],
}


class ToyInput:
    """A model whose score depends on the PR node's first input only: masking it flips the prediction."""

    def soft_forward(self, data, edge_weights=None, feature_weights=None):
        weights = (feature_weights or {}).get("pr")
        first = weights[0, 0] if weights is not None else torch.tensor(1.0)
        return torch.sigmoid(3.0 * first - 1.5).reshape(1)


def check_loss():
    factual, counterfactual = hinges(torch.tensor(0.7), torch.tensor(0.4), 0.58, 0.5)
    total = objective(torch.tensor(10.0), factual, counterfactual, 1000.0, 0.6)
    expected = 10 + 1000 * (0.6 * 0.38 + 0.4 * 0.32)
    verdict("loss on hand values", abs(float(total) - expected) < 1e-3, f"{float(total):.3f} against {expected:.3f}")
    code_f, code_c = hinges(torch.tensor(0.7), torch.tensor(0.4), 0.5, 0.5)
    # The code: bpr1 = relu(gam + 0.5 - pred1), bpr2 = relu(gam + pred2 - 0.5)
    verdict("hinges at a threshold of 0.5 are the code's", abs(float(code_f) - 0.3) < 1e-6
            and abs(float(code_c) - 0.4) < 1e-6, f"{float(code_f):.3f} and {float(code_c):.3f}")
    turned_f, turned_c = hinges(torch.tensor(0.4), torch.tensor(0.7), 0.58, 0.5, flagged=False)
    verdict("hinges for a PR that is not flagged turn round", abs(float(turned_f) - 0.32) < 1e-6
            and abs(float(turned_c) - 0.38) < 1e-6, f"{float(turned_f):.3f} and {float(turned_c):.3f}")


def run(key="toy#1", seed=0):
    data = toy_graph()
    edges = logical_edges(families_of(RELATIONS), {r: data[r].edge_index.t().tolist() for r in data.edge_types})
    chosen = settings({"seed": seed})
    learned = optimise(Toy(), data, edges, 0.5, chosen, instance_seed(seed, key))
    return data, edges, learned


def check_toy():
    data, edges, learned = run()
    names = [f"{e.relation[1]}#{e.index}" for e in edges]
    kept = [n for n, v in zip(names, learned.edge_values, strict=True) if v > 0.5]
    verdict("the toy's deciding relationship is the explanation", kept == ["created#0"],
            f"masks {dict(zip(names, [round(v, 4) for v in learned.edge_values], strict=True))}")
    toy = Toy()
    ones = {r: torch.ones(data[r].edge_index.size(1)) for r in data.edge_types}
    removed = {**ones, ("author", "created", "pr"): torch.zeros(1), ("pr", "rev_created", "author"): torch.zeros(1)}
    only = {r: (w if r[1].endswith("created") else torch.zeros_like(w)) for r, w in ones.items()}
    before, after, alone = (float(toy.soft_forward(data, w)[0]) for w in (ones, removed, only))
    verdict("removing it flips the toy, keeping it alone does not", before > 0.5 > after and alone > 0.5,
            f"{before:.3f} unedited, {after:.3f} without it, {alone:.3f} with it alone")
    return learned


def check_seeds(learned):
    again = run()[2]
    verdict("the same seed gives the same masks", again.edge_values == learned.edge_values,
            f"{[round(v, 6) for v in again.edge_values]}")
    data = toy_graph()
    edges = logical_edges(families_of(RELATIONS), {r: data[r].edge_index.t().tolist() for r in data.edge_types})
    first = Masks(data, edges, None, torch.Generator().manual_seed(instance_seed(0, "toy#1"))).edge_params
    other = Masks(data, edges, None, torch.Generator().manual_seed(instance_seed(0, "toy#2"))).edge_params
    verdict("another key starts from other masks", not torch.equal(first, other), "starting values differ")


def check_fixed(learned):
    values = [round(v, 5) for v in learned.edge_values]
    if FIXED is None:
        verdict("fixed outputs", False, f"none recorded yet. The faithful version gives {values}")
    else:
        verdict("fixed outputs", values == FIXED, f"{values} against {FIXED}")


def check_features():
    data = toy_graph()
    edges = logical_edges(families_of(RELATIONS), {r: data[r].edge_index.t().tolist() for r in data.edge_types})
    learned = optimise(ToyInput(), data, edges, 0.5, settings({}), instance_seed(0, "toy#1"), units=TOY_UNITS)
    inputs = [f"{t}#{n}.{TOY_UNITS[t][u]['unit']}" for t, rows in learned.feature_values.items()
              for n, row in enumerate(rows) for u, value in enumerate(row) if value > 0.5]
    kept_edges = [f"{e.relation[1]}#{e.index}" for e, v in zip(edges, learned.edge_values, strict=True) if v > 0.5]
    values = {t: [[round(v, 4) for v in row] for row in rows] for t, rows in learned.feature_values.items()}
    verdict("features: the deciding input is the explanation, and no edge", inputs == ["pr#0.a"] and not kept_edges,
            f"inputs kept {inputs}, edges kept {kept_edges}, input masks {values}")
    toy = ToyInput()
    ones = {t: torch.ones(int(data[t].num_nodes), len(u)) for t, u in TOY_UNITS.items()}
    masked = {**ones, "pr": torch.tensor([[0.0, 1.0]])}
    before, after = (float(toy.soft_forward(data, None, w)[0]) for w in (ones, masked))
    verdict("features: masking that input flips the toy", before > 0.5 > after, f"{before:.3f} to {after:.3f}")


def main() -> int:
    torch.set_num_threads(1)
    check_loss()
    learned = check_toy()
    check_seeds(learned)
    check_fixed(learned)
    check_features()
    print(f"\n{'all checks passed' if not FAILED else 'failed: ' + ', '.join(FAILED)}")
    return 0 if not FAILED else 1


if __name__ == "__main__":
    sys.exit(main())
