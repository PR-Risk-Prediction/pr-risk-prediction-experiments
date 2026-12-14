# KernelSHAP graph attribution

Lundberg and Lee, [A Unified Approach to Interpreting Model Predictions](https://arxiv.org/abs/1705.07874),
NeurIPS 2017. We install [shap 0.50.0](https://pypi.org/project/shap/0.50.0/) (MIT,
[release source](https://github.com/shap/shap/tree/e7277dc49ea3afd83bcf117424cf99a440b54873)).
The library is unchanged. The [shared wrapper](../_attribution/) maps binary vectors to graph edits
and calls the adapter through the score-only protocol.

## What a contribution measures

One player covers a named input on every node of its type. Switching it off masks that unit on
all those nodes. On the Kafka model that means the training mean for a numeric input or the empty
encoding for a whole embedding. A relation player removes all edges of its family, including their
reverse directions via the adapter. Players without any edits stay in the report at zero.

With M editable players, `KernelExplainer` receives one all-zero background row and explains one
all-one row. We use the identity link, seed 0, batches of 64, and a requested budget of
`2 * M + 2048` unless `params.samples` overrides it. SHAP can enumerate fewer coalitions on small
graphs. We pass `l1_reg=0` to retain every player, since this release defaults to selecting ten.
The library estimates the contributions. The wrapper checks each sum against
`full_value - base_value` with an absolute tolerance of 1e-6. A failed check becomes an error record.

Each JSON line contains the [shared fields](../_attribution/README.md) plus `l1_reg` and the signed `additivity_error`.
`samples` is the requested budget and the harness's `scored` counts actual graph scores,
including the library's endpoint queries. Counterfactual summary columns such as validity do not apply.

## Running

From `cf-study/`, with the [shared prerequisites](../_attribution/README.md) in place, run

```bash
python -m cfstudy env create explainers/kernel-shap
python -m cfstudy run experiments/attribution-kafka-smoke.toml --pair kernel-shap
python -m explainers._attribution.aggregate runs/experiments/attribution-kafka-smoke/kernel-shap
```

The [shared guide](../_attribution/README.md) describes the records, both-method comparison and
timing check. The environment was frozen on Windows with Python 3.13 in [env](env/).

## Limits

Values are relative to the all-absent baseline. A different background can change the attribution.
Independent masking can create combinations that never occur in real PRs. Sampling introduces
uncertainty even when the sum is exact. The companion LIME method also varies between runs, so
both components record their seed.
