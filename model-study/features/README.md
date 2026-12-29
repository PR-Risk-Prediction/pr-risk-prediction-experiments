# features

The feature revisit: what is stored, what the seniors' model reads, what we could add, and which of it to use.

| File | What it is |
|---|---|
| [suggestions.toml](suggestions.toml) | a suggestion and its reason for every stored field, every input of the seniors' model and every candidate |
| [inventory.py](inventory.py) | measures each one on the training split and writes the workbook beside the suggestions |
| [selection.py](selection.py) | drafts the choice among the 41 inputs in the steps of decision 24, and measures what each step and each part left out costs |
| [graph_inputs.toml](graph_inputs.toml) | what each input of the graph says and how a code change reaches it: the tracker's Graph features tab |
| [moves.py](moves.py) | measures which of these inputs really move when a later bug fix is put into a PR. The lines of the code graphs were measured on compare-trial's PRs only |
| [specs/](specs/) | feature specs: the inputs a run uses. `seniors-41.toml` is today's set, `draft-1.toml` the draft, and the team's picks become the next one |

## Choosing the inputs

The method is decisions 24 to 31 in [docs/decisions.md](../docs/decisions.md): drop what is not valid, drop what is not
recomputed when the code changes, drop repeats, test the rules, then freeze the list. From the repository root, with
PR_Risk_Main's environment and its `study/graphs/kafka_E`:

```bash
../PR_Risk_Main/.venv/Scripts/python.exe model-study/features/selection.py
```

It takes less than a minute, reads training PRs only, and prints what each step drops and why, the close calls, what
each step costs, and what each part left out would give back. With `--methods` it also runs step 3 on the numbers of a
method node, which takes two minutes more and `study/graphs/kafka_S9`.
The second step is the team's and the supervisors' to decide. Give the script their decisions and it finds the repeats
again:

```bash
../PR_Risk_Main/.venv/Scripts/python.exe model-study/features/selection.py --keep author:prior_prs --prefer pr:src_churn
```

The team's Google Sheet is the live copy of the workbook below. It has one column more, "Draft by the method", added on
27 December 2026. For the 41 inputs it holds this script's answers. The other two tabs apply the same steps to the stored
fields and the candidates. That was done once, and this script does not print it.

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
