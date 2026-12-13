"""CF2 (Tan et al., WWW 2022) on a model's graph view, in the model's own process. See README.md.

    explainers/cf2            entry ["python", "explain.py"]: the faithful version, edge masks only
    explainers/cf2-features   entry ["python", "../cf2/explain.py", "--features"]: edge and feature masks

The version comes from the component's entry, so an experiment cannot switch it by a parameter.
"""

from __future__ import annotations

import sys

from cf2 import explain_instance

from cfstudy.protocol import run_explainer

FEATURES = "--features" in sys.argv[1:]


def explain_one(model, key, ctx):
    return explain_instance(model, key, ctx, features=FEATURES)


if __name__ == "__main__":
    run_explainer(explain_one)
