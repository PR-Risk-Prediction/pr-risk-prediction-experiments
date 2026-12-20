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

It writes `model-study/data/tracker/Model_Study_Experiments_Kafka.xlsx` (not committed). The tabs:

- **Overview**: the goal, how models are compared, how far each experiment is, and the words used;
- **Experiments**: one row per model, with its inputs, role, seeds, machine, status and notes;
- **Results**: validation ROC-AUC, the gain over the best reference, how many decisions change without the code text,
  and the test columns for the final test.

**Where its content comes from.** A model's name, description and notes come from `experiments.toml`. As soon as its
experiment file exists, its status comes from the builds and runs on this machine and its numbers from the scorer. No
result is typed in, except an interval quoted in a check's remark. The small checks (`[[checks]]`) read their run's
stored summary. A model marked Waiting in the plan stays so until it runs. An experiment in its test phase is only read, never scored, so the tracker cannot read the test
split on its own.

**Runs made on the server.** Copy `runs/<experiment>/` to this machine first: `slice.csv`, `slice.json`, and each
seed's `run.json`, `predictions.csv` and `predictions_code_zeroed.csv`. The `gnn/` folders hold the models and are
not needed.

**Editing the uploaded sheet.** Statuses can be picked from a dropdown there, and the colours and the Overview follow.
A new upload replaces the sheet, so a note that should stay belongs in `experiments.toml`.

**Adding a model.** Add it to its group in `experiments.toml`, with the `cell` name it has in the experiment file.
`python -m pytest model-study/tests/test_ms_tracker.py` checks the plan.
