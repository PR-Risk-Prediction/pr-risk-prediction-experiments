"""Train the toy model and write a run folder that api.py can load.

    python -m cfstudy exec models/_template -- python train.py

Training belongs to the model component, and its output goes to runs/models/<model>/<run name>/.
An experiment file then names that folder as the pair's run. The toy fits a logistic regression by
gradient descent on the training split, with the standard library only.
"""
import argparse
import json
import math
import os

from api import FEATURES

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(os.path.dirname(HERE))


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def fit(rows, epochs=2000, rate=0.1):
    mean = {f: sum(r["features"][f] for r in rows) / len(rows) for f in FEATURES}
    std = {f: (sum((r["features"][f] - mean[f]) ** 2 for r in rows) / len(rows)) ** 0.5 or 1.0 for f in FEATURES}
    xs = [[(r["features"][f] - mean[f]) / std[f] for f in FEATURES] for r in rows]
    ys = [r["label"] for r in rows]
    coef, bias = [0.0] * len(FEATURES), 0.0
    for _ in range(epochs):
        grad, grad_bias = [0.0] * len(FEATURES), 0.0
        for x, y in zip(xs, ys):
            p = 1.0 / (1.0 + math.exp(-(bias + sum(c * v for c, v in zip(coef, x)))))
            grad = [g + (p - y) * v for g, v in zip(grad, x)]
            grad_bias += p - y
        coef = [c - rate * g / len(xs) for c, g in zip(coef, grad)]
        bias -= rate * grad_bias / len(xs)
    return {"bias": bias, "coef": dict(zip(FEATURES, coef)), "mean": mean, "std": std}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--instances", default=os.path.join(STUDY, "datasets", "_toy", "instances.jsonl"))
    parser.add_argument("--out", default=os.path.join(STUDY, "runs", "models", "_template", "toy"))
    args = parser.parse_args()
    rows = read(args.instances)
    weights = fit([r for r in rows if r.get("split") == "train"])
    if not os.path.isdir(args.out):
        os.makedirs(args.out)
    with open(os.path.join(args.out, "weights.json"), "w", encoding="utf-8") as f:
        json.dump(weights, f, indent=2)
    print("wrote", os.path.join(args.out, "weights.json"))


if __name__ == "__main__":
    main()
