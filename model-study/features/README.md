# features

The feature revisit: what is stored, what the seniors' model reads, what we could add, and which of it to use.

| File | What it is |
|---|---|
| [suggestions.toml](suggestions.toml) | a suggestion and its reason for every stored field, every input of the seniors' model and every candidate |
| [inventory.py](inventory.py) | measures each one on the training split and writes the workbook beside the suggestions |
| [specs/](specs/) | feature specs: the inputs a run uses. `seniors-41.toml` is today's set, and the team's picks become the next one |

## The workbook

From the repository root, with PR_Risk_Main's environment and MongoDB running:

```bash
../PR_Risk_Main/.venv/Scripts/python.exe model-study/features/inventory.py
```

It reads `Features_apache_kafka` (the 134 stored fields), the prism-kafka export (split and labels) and the
newest `stage1-table` build (the seniors' 41 inputs), and writes
`model-study/data/features/Feature_Inventory_Kafka.xlsx` (not committed). The tabs:

- **Read me**: how each number is made and the principles behind the suggestions;
- **Summary**: counts by group, including your decisions as you fill them in;
- **All 134 fields**: type, when it is known, where the seniors use it, missing share, distinct values, ROC-AUC
  alone, Spearman with churn, suggestion, reason, your decision;
- **Seniors' 41 inputs**: how each is computed, Stage 1's group, process or change, ROC-AUC alone, suggestion,
  reason, your decision;
- **Candidates to add**: features we could compute, with the effort.

Every statistic uses the 3,079 training PRs only. A field that leaks the outcome can look useful (time to merge has
ROC-AUC 0.61 alone): the "Known when" column says which ones a model at review must not read.
