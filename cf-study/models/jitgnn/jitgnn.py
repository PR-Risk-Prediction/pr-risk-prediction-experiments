"""JITGNN itself: the authors' model, fed with the tables of inputs.py, and a trained run that scores commits."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from fetch_upstream import UPSTREAM
from inputs import METRICS, NOTHING, features, links, scaled, table_of, whole_graph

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

    def __init__(self, run, device="cpu"):
        run = Path(run)
        self.about = json.loads((run / "run.json").read_text(encoding="utf-8"))
        saved = torch.load(run / "model.pt", map_location="cpu", weights_only=True)
        self.vocabulary, self.epoch, self.device = saved["vocabulary"], saved["epoch"], device
        self.place = {word: i for i, word in enumerate(self.vocabulary)}
        self.model, self.dropout = authors_model(len(self.vocabulary))
        self.model.load_state_dict(saved["model"])
        self.model.to(device).eval()
        self.dropout.on = False

    @torch.no_grad()
    def score(self, before, after, table, metrics):
        inputs = commit_tensors(before, after, table, metrics, len(self.vocabulary))
        return float(torch.sigmoid(self.model(*(x.to(self.device) for x in inputs))[0]))

    def score_files(self, files, metrics):
        """files: (before, after) for each changed file, as AstDiff.many() gives them. A commit without any changed node
        gets the authors' node for an empty version on both sides. They leave such a commit out."""
        files = [f for f in files if f and (f[0].labels or f[1].labels)]
        labels, versions = [], ([], [])
        for sides in files:
            for version, side in zip(versions, sides, strict=True):
                version.append((np.arange(len(labels), len(labels) + len(side.labels)), side.parent, side.changed))
                labels += side.labels
        empty = np.empty(0, np.int64)
        for version in versions:
            version += [] if files else [(empty, empty, empty)]
        table = table_of([*labels, NOTHING], self.place.get)
        return self.score(*(whole_graph(v, len(labels)) for v in versions), table, metrics)
