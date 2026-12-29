# fix-cases

The edited files of every buggy training PR: with a later bug fix put in, and with other edits of about the same size. A
model can learn from them ([hetero-gnn-compared](../../models/hetero-gnn-compared/)), and the
[fix replay](../../tools/fix-replay/) of held-out training PRs takes its edits from here too.

```toml
[[representations]]
name = "fix-cases"
builder = "fix-cases"
```

It takes no params. It runs the replay tool's first stage ([cases.py](../../tools/fix-replay/cases.py), whose README
describes the kinds of edit) on all buggy training PRs at once.

| File | What it holds |
|---|---|
| `cases.jsonl.xz` | the edited files, one line per edit |
| `cohort.csv` | every later fix to a source file of these PRs, with why it was left out |
| `fixes.csv` | for each fix that could be put on: when it was made (UTC), and every PR it repaired |
| `ordinary.csv` | for each ordinary commit that was put on: when it was made (UTC) |
| `index.csv` | every buggy training PR, `ok` if at least one fix could be put on |

The PRs in `fixes.csv` include validation and test PRs, by number only: a fix that also repaired one of those must not be
trained on. The dates are there because a run may only learn from commits made before its first scored PR opened. No graph,
model or score is read.

**Where to build it.** It needs git, the repository's clone and the corpus export, but no GPU. The clone and the table of
later fixes are given by the dataset (`clone` and `fixes` in its `component.toml`). The folder's name is the same on every
machine, so build it where the clone is and copy the folder:

```bash
MS_WORKERS=4 python -m modelstudy build experiments/compare-trial.toml --only fix-cases
scp -r data/prism-kafka/reps/fix-cases-<id> <server>:<data>/prism-kafka/reps/
```

On the server the table of later fixes has to be there too (`study/data/kafka_damaged_lines.csv.gz` in PR_Risk_Main, which
git ignores), because its content is part of the folder's name.
