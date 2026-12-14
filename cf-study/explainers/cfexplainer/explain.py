"""CFExplainer (Chu et al., ISSTA 2024) on a model's graph view, in the model's own process."""

from __future__ import annotations

from cfexplainer import explain_instance

from cfstudy.protocol import run_explainer


def explain_one(model, key, ctx):
    return explain_instance(model, key, ctx)


if __name__ == "__main__":
    run_explainer(explain_one)
