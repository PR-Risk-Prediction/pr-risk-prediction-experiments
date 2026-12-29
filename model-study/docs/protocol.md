# The judging rule

This is how a new structure is judged against the model we have. It follows Stage 2's architecture revisit
(PR_Risk_Main `docs/studies/S11_ARCHITECTURE_REVISIT.md`), so results stay comparable. `python -m modelstudy
score` applies it. An experiment's `[rule]` table can change the numbers below, but a change after seeing
results has to be reported as one.

## References

Every experiment includes the references, trained or imported on the same slice:

| Reference | Why |
|---|---|
| size-only logistic regression | churn, files and commits. The floor any model must beat (Stage 1: 0.734) |
| logistic regression on the 41 inputs | what our GNN reads, without the graph (Stage 1: 0.758) |
| XGBoost on the 41 inputs | a strong non-linear model on the same inputs (Stage 1: 0.748) |
| the current GNN | config E on the six repositories, the Stage 1 GNNs on Kafka |

A structure that does not beat logistic regression on the same inputs has not shown that the structure
helps.

## Selection, on validation only

- **Phase.** The experiment has `phase = "selection"`. The scorer reads only the validation split.
- **Seeds.** Each candidate runs with 3 seeds (42, 43 and 44). Deterministic models need one.
- **Threshold.** It is chosen on validation by the best MCC, exactly as PR_Risk_Main's
  `graph_training/run_files.py` `choose_threshold` does. The port picks the same threshold on all 205 stored
  Stage 1 and 2 runs.
- **Rule.** A candidate is selected only if its mean validation ROC-AUC beats every reference by at least
  0.02. A smaller gain is not called a gain.
- **Ties.** List candidates in the tie order: fewer parameters first, then fewer node types. On an exact
  tie, the earlier one wins.
- **Grid.** Fix the grid of candidates before any of them runs, as Stage 2 did. Adding candidates after
  seeing the results is an exploratory analysis and is labelled so.

## Test, read once

When a candidate is selected, freeze everything: the code, the params and the slice. Then set
`phase = "test"` and `seeds = [42, 43, 44, 45, 46]`, train and score. The scorer then reports on the test
split:

- ROC-AUC, PR-AUC, MCC, recall at 20% effort and flag rate, each as the mean and spread over seeds;
- the same per repository;
- paired bootstrap 95% intervals over the test PRs. The same resamples serve every model and seed
  (1,000 resamples, seed 0), so the differences between models are paired.

The bootstrap draws with Python's random module, so its intervals differ a little from Stage 1's numpy
draws. The point estimates are identical.

The GNN trainer evaluates test itself after training. In a selection-phase experiment its output stops on the
screen before those numbers; they go to the run's `gnn/trainer.log` and `gnn/run.json`. Do not open them before
selection.

## Inside the training PRs

An experiment with a `[split]` table reads the dataset's training PRs only, cut again in time order. `train` and `val`
are shares of them, and the newest rest is held out:

```toml
[split]
train = 0.55        # the oldest PRs
val = 0.15          # the next ones choose the epoch and the threshold
```

The rule is applied to the held-out part, which chose nothing, and the intervals count the training seeds too. Use it to
repeat a close call on more PRs, or to compare versions without wearing out the validation split. The phase stays
`selection`. In the slice and in `predictions.csv` the held-out part is called `test`: it is never the dataset's test
split. A run of an earlier experiment can be imported if it was made with the same `[split]` and filter. Any other run is
refused, because it may have trained on the held-out PRs.

With `test` as a third share, only that many PRs are scored, and the newest ones after them are left out too. This is for
choosing something, such as a weight, on older PRs before the held-out ones test it:

```toml
[split]
train = 0.385       # the oldest PRs
val = 0.105
test = 0.21         # the PRs that are scored. The newest 30% stay unused
```

## Code-input check

A candidate that reads code writes `predictions_code_zeroed.csv` next to its predictions: the same PRs scored with
its code input zeroed. The GNN trainer does this for every run on version 6 graphs: it reloads the model, checks
that it repeats its own scores, and zeroes the embeddings of the file diffs, method diffs and statements (the
numbers, such as a method's complexity, stay). The scorer reports the mean and the largest score change, and how many
flags flip at the run's threshold. It uses the phase's split, so validation during selection.

Few flips mean the model barely reads code. Config E's model flipped 0 of 313 flagged PRs, so code-edit
counterfactuals cannot explain it. Read this check next to the AUC: a structure added to make code count
should make code count.

## What the scorer writes

`runs/<experiment>/scores/`:

- `summary.md`: the tables;
- `summary.json`: every number, the rule and the decision;
- `runs.csv`: one row per run and split, with its threshold.

An experiment's `[expect]` table holds known test ROC-AUCs. The scorer checks them within
`rule.tolerance` and exits with an error if one fails. `stage1-check` uses it to prove the whole path
reproduces Stage 1.
