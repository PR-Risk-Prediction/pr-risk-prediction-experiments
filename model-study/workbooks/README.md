# workbooks

The Excel workbooks the team reads, in the look of the team's journal sheet. They are uploaded to Drive, where Google
Sheets opens them with their colours, dropdowns and formulas.

| File | What it is |
|---|---|
| [experiments.toml](experiments.toml) | the experiment plan in plain words: every model, what it reads, what it is compared with, and notes |
| [tracker.py](tracker.py) | writes the experiment tracker from the plan, the harness's builds and runs, and the scorer |
| [style.py](style.py) | the look, shared with [features/inventory.py](../features/inventory.py): themes, pills, tables, dropdowns |

## The experiment tracker

From the repository root, with PR_Risk_Main's environment:

```bash
../PR_Risk_Main/.venv/Scripts/python.exe model-study/workbooks/tracker.py
```

It writes `workbooks/Model_Study_Experiments_Kafka.xlsx`, which is committed, so everyone has the latest one after a
pull. Upload the same file to the shared Google Sheet. The tabs:

- **Overview**: the goal, how models are compared, how far each experiment is, and the words used;
- **Experiments**: one row per model, with its inputs, role, seeds, machine, status and notes;
- **Results**: validation ROC-AUC, the gain over the best reference, how many decisions change without the code text,
  and the test columns for the final test;
- **Draft features**: what the draft feature list keeps, the runs that test its rules with their limits, the further
  tests made inside the training PRs, and the models once more with the draft, beside their scores with the 41 inputs;
- **Graph features**: every input of the graph, whether it is about the code, and whether a code change can move it, from
  [features/graph_inputs.toml](../features/graph_inputs.toml) and the measurement of [features/moves.py](../features/moves.py);
- **Real-fix replay**: whether M4's score falls when later bug fixes are put onto the pull requests, read from
  `results/fix-replay/`;
- **Joern problems**: what went wrong with Joern and what was done.

**Where its content comes from.** A model's name, description and notes come from `experiments.toml`. As soon as its
experiment file exists, its status comes from the builds and runs on this machine and its numbers from the scorer. No
result is typed in, except an interval quoted in a check's remark. The small checks (`[[checks]]`) read their run's
stored summary. A model marked Waiting in the plan stays so until it runs. An experiment in its test phase is only
read, never scored, so the tracker cannot read the test split on its own.

**The 95% intervals in Draft features.** They are for the change between two models on the same validation PRs. They
count which PRs are in the split (`paired_auc_variance` in [modelstudy/metrics.py](../modelstudy/metrics.py)) and the
training seeds. Three seeds say little about one model, so the GNNs share one spread between seeds. The predictions come
from `results/`, so an interval appears once the whole experiment has been scored. The tests inside the training PRs have
more seeds, so each of their models uses its own spread, and their intervals come from the scorer.

**The tests inside the training PRs** are `[[draft.tests]]` in the plan. Each is a table whose runs are compared with its
first row (`base` names it in the header). A row has a `limit` and either `fails`, for a rule that may break, or `passes`,
for a bar to clear. Up to 0.01 below a bar is called close.

**Runs made on another machine.** Scoring a finished experiment copies its scores to [results/](../results/), which git
keeps. Commit that folder there and pull it here. A model that has not run on this machine then takes its status and
numbers from it. So score, refresh the tracker, and commit `model-study/results` and `model-study/workbooks` together.

**Conflicts.** The workbook is a binary file. If two people refreshed it, take either version, pull both results, and
run `tracker.py` again.

**Editing the uploaded sheet.** Statuses can be picked from a dropdown there, and the colours and the Overview follow.
A new upload replaces the sheet, so a note that should stay belongs in `experiments.toml`.

**Adding a model.** Add it to its group in `experiments.toml`, with the `cell` name it has in the experiment file.
`python -m pytest model-study/tests/test_ms_tracker.py` checks the plan.
