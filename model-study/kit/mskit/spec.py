"""The job the harness gives a component, as spec.json.

A builder or a trainer is started as `<command> --spec <path>`. It calls `load()` and reads what it needs:

    build spec   kind, representation, builder, params, dataset, export, keys (a CSV of the export's PRs), out
    train spec   kind, experiment, cell, model, params, seed, device, deterministic, dataset, export,
                 slice (a CSV of key, repo, pr, split, label), inputs (name, builder, dir), out
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from typing import Dict, List, Optional


class Spec(dict):
    """spec.json as a dictionary, with a few helpers."""

    @property
    def out(self) -> str:
        return self["out"]

    @property
    def params(self) -> dict:
        return self.get("params") or {}

    def param(self, name: str, default=None):
        return self.params.get(name, default)

    def input(self, name: Optional[str] = None) -> dict:
        """One input build (name, builder, dir). Without a name, the only one."""
        inputs = self.get("inputs") or []
        if name is None:
            if len(inputs) != 1:
                raise SystemExit(f"this model takes one input, and the cell gives {len(inputs)}")
            return inputs[0]
        for item in inputs:
            if item["name"] == name:
                return item
        raise SystemExit(f"no input called {name}")

    def slice_rows(self) -> List[Dict[str, str]]:
        """The PRs to train and score on: key, repo, pr, split, label (training specs)."""
        return read_csv(self["slice"])

    def key_rows(self) -> List[Dict[str, str]]:
        """The export's PRs (build specs)."""
        rows = read_csv(self["keys"])
        limit = self.get("limit")
        return rows[:limit] if limit else rows


def load(argv=None) -> Spec:
    parser = argparse.ArgumentParser(description="run one job of the model-study harness")
    parser.add_argument("--spec", required=True, help="spec.json written by the harness")
    args, _ = parser.parse_known_args(argv)
    with open(args.spec, encoding="utf-8") as f:
        spec = Spec(json.load(f))
    os.makedirs(spec.out, exist_ok=True)
    return spec


def read_csv(path: str) -> List[Dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))
