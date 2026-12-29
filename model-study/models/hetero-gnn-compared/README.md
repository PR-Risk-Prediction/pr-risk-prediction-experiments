# hetero-gnn-compared

[hetero-gnn](../hetero-gnn/) that also learns from real bug fixes. Its labels say which PRs were buggy, never where the bug
was, so a model can be right about a PR and still give it the same score after the bug is fixed. This one is also shown
the same PR in several versions, and has to score the fixed one lowest.

```toml
[[cells]]
name = "compared"
model = "hetero-gnn-compared"
inputs = ["methods", "fix-pairs"]
params = { comparison_weight = 1.0, readout = "per_type", num_layers = 3 }
```

**Inputs:** the graphs to train on, then a [fix-pairs](../../representations/fix-pairs/) build of the same graphs.

**A comparison** is a buggy training PR as it was, with a later fix put in, with a random edit and with an ordinary commit
of about the same size. The fixed version should score at least 0.5 lower than each of the others, before the softmax.
What it misses is the loss. The fixed version gets no label of its own, because a PR can need more than one fix.

There are two ways to learn from them:

1. **`with_labels`:** every training step adds up two parts, 16 PRs with their yes or no as in hetero-gnn, and four
   comparisons.
2. **`after_labels`:** the model is trained on the labels alone, exactly as hetero-gnn does it. Then one linear layer is
   added that reads the code's text summed over the PR's files and methods, and only that layer learns from the
   comparisons. An edit changes one method of many, and in a sum its change does not depend on how many there are.

| Param | What it does | Default |
|---|---|---|
| `comparison_stage` | which of the two ways | `with_labels` |
| `comparison_weight` | how much the comparisons together count. In the first way 1 is as much as the labels together | 1 |
| `comparison_margin` | how much lower the fixed version has to score, before the softmax | 0.5 |
| `comparison_keep` | second way: how strongly the added layer is kept from moving whole PRs | 10 |
| any other | a param of hetero-gnn | |

**Which fixes it may use** ([choose.py](choose.py), [decisions](../../docs/decisions.md), 49):

- the PR is in the training part, and so is every other PR that the fix repaired;
- the fix was made before the first scored PR opened, and so was every ordinary commit it is compared with;
- of those ordinary commits, the ones that take out some of the PR's own lines, if there are any.

If the experiment scores held-out training PRs (`[split]`), the validation PRs give comparisons too. They are only
measured, never trained on.

**What it writes** beside hetero-gnn's files: `comparisons.csv`, the versions it trained on, and in `run.json` under
`fixes` what was used and left out, and under `comparisons` what was measured after each epoch, or before and after the
added layer was fitted.

The loss itself is in PR_Risk_Main, `graph_training/comparisons.py`. Whether it works is tested by the
[fix replay](../../tools/fix-replay/) on PRs the model never saw.
