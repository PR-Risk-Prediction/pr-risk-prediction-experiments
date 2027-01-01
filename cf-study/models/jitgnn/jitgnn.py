"""JITGNN itself: the authors' model, fed with the tables of inputs.py, and a trained run that scores commits."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from fetch_upstream import UPSTREAM
from inputs import METRICS, features, links, scaled
from trees import RELATIONS, CommitGraph

MESSAGE_SIZE = 32                                   # the authors' setting


class Dropout:
    """The authors call F.dropout without saying whether the model is training, and PyTorch then takes it that it is. So
    a fifth of the numbers is dropped at random while the model scores too, and a commit gets a new score at every call.
    on = False switches it off, which is what a counterfactual needs."""
    on = True

    def __call__(self, x, p):
        return F.dropout(x, p, training=self.on)


def authors_model(words):
    """Their model from models.py, unchanged, and the switch of its dropout."""
    path = UPSTREAM / "src" / "models.py"
    if not path.is_file():
        raise SystemExit("The authors' code is not there yet. Run fetch_upstream.py first.")
    spec = importlib.util.spec_from_file_location("jitgnn_authors_models", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    dropout = Dropout()
    module.F = SimpleNamespace(relu=F.relu, dropout=dropout)
    return module.JITGNN(words + 2, MESSAGE_SIZE, len(METRICS)), dropout


def tensor(table):
    place = torch.from_numpy(np.stack([table.row, table.column]))
    return torch.sparse_coo_tensor(place, torch.from_numpy(table.value), table.shape, is_coalesced=True,
                                   check_invariants=False)


def commit_tensors(before, after, table, metrics, words):
    """The five inputs of the model: features and links before, features and links after, metrics."""
    found = []
    for graph in (before, after):
        found += [tensor(features(graph, table, words)), tensor(links(graph))]
    return [*found, torch.from_numpy(scaled(metrics))]


class Trained:
    """A run folder of train.py. Scores are the probability that a commit brings a bug, without dropout."""

    def __init__(self, run, device="cpu", cores=1):
        torch.set_num_threads(cores)                # a commit is small: 24 threads take 80 times as long as one
        run = Path(run)
        self.about = json.loads((run / "run.json").read_text(encoding="utf-8"))
        saved = torch.load(run / "model.pt", map_location="cpu", weights_only=True)
        self.vocabulary, self.epoch, self.device = saved["vocabulary"], saved["epoch"], device
        self.place = {word: i for i, word in enumerate(self.vocabulary)}
        self.model, self.dropout = authors_model(len(self.vocabulary))
        self.model.load_state_dict(saved["model"])
        self.model.to(device).eval().requires_grad_(False)
        self.dropout.on = False

    def open(self, files, metrics):
        """files: (before, after) for each changed file, as AstDiff.many() gives them."""
        return CommitGraph(files, self.place.get, metrics)

    @torch.no_grad()
    def score(self, commit, edited=None):
        *tables, metrics = commit.tables(edited or commit.edit([]), len(self.vocabulary))
        inputs = [*map(tensor, tables), torch.from_numpy(metrics)]
        return float(torch.sigmoid(self.model(*(x.to(self.device) for x in inputs))[0]))

    def soft_score(self, commit, weights):
        """The same score, as a tensor, when every link has a weight from 0 to 1. weights: {relation: one weight per
        link}, and 1 for links that are not named. Gradients go to the weights.

        A node takes the mean of itself and its neighbours. Here it divides by the kept weight, 1 + the sum of its
        links' weights, so that a weight of 0 is exactly a dropped link and a weight of 1 an untouched one. The authors'
        extra node is left out: it takes from all nodes, gives to none, and their attention does not read it."""
        model, device, vectors = self.model, self.device, []
        stages = ((model.gnn11, model.gnn12, model.gnn13, model.gnn14),
                  (model.gnn21, model.gnn22, model.gnn23, model.gnn24))
        for version, layers in enumerate(stages):
            one, other = (torch.from_numpy(e.astype(np.int64)).to(device) for e in commit.links[version])
            weight = weights.get(RELATIONS[version])
            weight = torch.ones(len(one), device=device) if weight is None else weight.to(device)
            x = tensor(commit.features(version, len(self.vocabulary))).to(device)
            total = torch.ones(x.shape[0], device=device).index_add(0, one, weight).index_add(0, other, weight)
            for layer in layers:
                sent = torch.mm(x, layer.weight)
                taken = sent.index_add(0, one, weight[:, None] * sent[other])
                taken = taken.index_add(0, other, weight[:, None] * sent[one])
                x = F.relu(taken / total[:, None] + layer.bias)
            vectors.append(model.attention(x[:-1]).flatten())
        compared = model.tensor_net(*vectors).flatten()
        metrics = torch.from_numpy(commit.metric_values()).to(device)
        return torch.sigmoid(model.fc(torch.hstack([compared, metrics])))


class GraphData:
    """A commit's links in the form that CF2 and CFExplainer read: data.edge_types, data[relation].edge_index (the
    parents and the children) and data.num_nodes."""

    def __init__(self, commit, offered):
        self.commit, self.edge_types = commit, list(offered)
        self.num_nodes = sum(len(graph.label) for graph in commit.graphs)

    def __getitem__(self, relation):
        ends = self.commit.links[RELATIONS.index(tuple(relation))]
        return SimpleNamespace(edge_index=torch.from_numpy(ends.astype(np.int64)))
