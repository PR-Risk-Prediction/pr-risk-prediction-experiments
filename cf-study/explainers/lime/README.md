# LIME graph attribution

Ribeiro, Singh and Guestrin, ["Why Should I Trust You?" Explaining the Predictions of Any Classifier](https://arxiv.org/abs/1602.04938),
KDD 2016. We use the unmodified [lime 0.2.0.1](https://pypi.org/project/lime/0.2.0.1/) release
(BSD, [authors' repository](https://github.com/marcotcr/lime)). The PyPI source archive has SHA-256
`76960e4f055feb53e89b5022383bafc87b63f25bac6265984b0a333d1a57f781`. We pin that release because
the repository has no matching release tag.

## What a weight measures

The [shared wrapper](../_attribution/) substitutes graph players for image segments. One player
masks a named unit on every node of its type. On Kafka, absence means the training mean for
a number or the empty encoding for a whole embedding. A relation player drops its entire family,
including reverse directions handled by the adapter. Players with no available edits stay at zero.

We use the library's `LimeImageExplainer` to obtain its `lime.lime_base.LimeBase` and default
kernel. We draw 2,000 binary rows with seed 0 and set the first row to all ones. We score these
in batches of 64 through the protocol and pass cosine distances to the first row, labels
`[1 - p, p]` and label index 1 to `explain_instance_with_data`. Feature selection is disabled
to retain every editable player. The library fits its default weighted ridge regression with
kernel width 0.25. Set `samples`, `seed`, `batch_size` and `kernel_width` in the experiment params.

In addition to the [shared fields](../_attribution/README.md), each record gives `samples` (count),
`sample_masks` (bit strings in `active_players` order), `kernel_width`, `fit_score` (weighted R²),
`intercept` and `local_prediction` (the surrogate at all ones). A separate all-zero query measures
`base_value`. Counterfactual summary columns such as validity do not apply.

## Running

From `cf-study/`, with the [shared prerequisites](../_attribution/README.md) in place, run

```bash
python -m cfstudy env create explainers/lime
python -m cfstudy run experiments/attribution-kafka-smoke.toml --pair lime
python -m explainers._attribution.aggregate runs/experiments/attribution-kafka-smoke/lime
```

See the [shared guide](../_attribution/README.md) for the comparison and timing check.
The environment was frozen on Windows with Python 3.13 in [env](env/).

## Limits

All-absent defines the reference for the binary inputs. LIME estimates local effects of presence.
The fitted intercept can differ from the measured all-absent score, and the weights need not sum
to the score difference. Switching off inputs independently can yield combinations no real PR has.
LIME varies between runs, so we record the seed and the sampled masks. Check fit quality before
interpreting small coefficients.
