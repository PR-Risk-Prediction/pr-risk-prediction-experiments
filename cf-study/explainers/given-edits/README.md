# given-edits: what does a model say to edits whose meaning we know?

Not a counterfactual method, it searches nothing. It asks a model for its score of edits that are given: the known fix of
a bug, and random edits, ordinary commits and the change undone to compare it with
([datasets/apachejit-fixes](../../datasets/apachejit-fixes/)). If the real fix does not lower the score, a counterfactual
that does lower it says nothing about repairing the code.

## The rule

On the commits that the model flags, it reacts to real fixes when all three hold:

1. its score falls when the fix goes in, with a 95% interval above zero;
2. it falls more than for random edits of the same size;
3. it falls more than for ordinary later commits of about that size.

2 and 3 each need a paired Wilcoxon p below 0.05 and an A12 of at least 0.56. The unit is the commit. The rule and its
limits come from the model study, where they were set before any model was asked.

## Run it

The model needs a `code` view that takes the edit `rewrite` ([contract](../../docs/contract.md)). For KG-Commit:

```bash
python -m cfstudy run experiments/kg-commit-real-fix.toml --pair kafka      # or all projects, without --pair
python -m cfstudy exec explainers/given-edits -- python report.py ../../runs/experiments/kg-commit-real-fix \
    --out ../../models/kg-commit/results/real-fix --name KG-Commit
```

To ask another model, copy the experiment file and change `model`, `run` and `options`. Projects can run side by side,
because each one is its own pair.

`only_flagged = false` also asks about commits that the model does not flag. They are reported apart and do not count for
the rule.

## The record

| Field | Meaning |
|---|---|
| `versions` | one entry per edit: `kind`, `n`, `source` (the commit it comes from), `size` (lines put in, own lines taken out, older lines taken out), `score`, and `reads`, whether the model's own parser reads the edited files |
| `found`, `final_score` | whether the real fix removes the flag, and the score with it |
| `locations` | the lines that the real fix changes: the answer key for counterfactual methods |
| `fix` | the commit that fixed the bug |

A version that the model's parser cannot read does not count, because the model would skip the file.
