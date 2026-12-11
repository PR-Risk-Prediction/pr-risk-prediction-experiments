"""The model side of the contract, as a toy: a logistic model over five change metrics.

An adapter loads a trained run and answers five questions (docs/contract.md):

    info()                          name, views, decision threshold
    keys()                          the instances it can score
    instance(key, view)             one instance as the view shows it, so a method can plan edits
    predict(key, view, edit_sets)   a score for each edited version (an empty edit set is the original)
    locate(key, view, edits)        where edits land in the code (optional)

This toy has only the "features" view and no code behind its numbers, so it has no locate. A
metric-only defect model is the same: its explanations cannot land on code.

Only the standard library is used here, so the template runs anywhere. Real adapters import their
model's own code.
"""
import json
import math
import os

FEATURES = ["la", "ld", "nf", "entropy", "exp"]


def load(run, instances, options):
    return ToyModel(run, instances, options)


def apply_edits(features, edits):
    """The features after an edit set. The features view has one edit: set a feature's value."""
    edited = dict(features)
    for edit in edits:
        if edit.get("op") != "set" or edit.get("feature") not in edited:
            raise ValueError("unsupported edit %r (the features view allows op 'set' on %s)" % (edit, FEATURES))
        edited[edit["feature"]] = float(edit["value"])
    return edited


class ToyModel(object):
    def __init__(self, run, instances, options):
        with open(os.path.join(run, "weights.json"), encoding="utf-8") as f:
            self.weights = json.load(f)
        self.rows = {}
        with open(instances, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    self.rows[row["key"]] = row
        self.threshold = float(options.get("threshold", 0.5))

    def info(self):
        return {"name": "_template", "views": ["features"], "threshold": self.threshold, "features": FEATURES}

    def keys(self):
        return sorted(self.rows)

    def instance(self, key, view):
        self._check(view)
        return dict(self.rows[key]["features"])

    def predict(self, key, view, edit_sets):
        self._check(view)
        base = self.rows[key]["features"]
        return [self.score(apply_edits(base, edits)) for edits in edit_sets]

    def score(self, features):
        w = self.weights
        z = w["bias"] + sum(w["coef"][f] * (features[f] - w["mean"][f]) / w["std"][f] for f in FEATURES)
        return 1.0 / (1.0 + math.exp(-z))

    @staticmethod
    def _check(view):
        if view != "features":
            raise ValueError("this model has only the 'features' view, not %r" % (view,))
