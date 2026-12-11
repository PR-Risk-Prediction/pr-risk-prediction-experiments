# runs

Every output, none of it committed except this file:

- `runs/models/<model>/<run>/` holds trained models, written by each model's training.
- `runs/experiments/<experiment>/<pair>/` holds `spec.json`, `explanations.jsonl`, `explainer.log` and
  `run.json` for each pair.

Results worth keeping go into the reports, with the experiment file and the code version that made
them (`run.json` records the commit).
