# scoring

Phase F: every method's explanations scored the same way, as section 7 of the
[methods report](../docs/methods-report/) promises. One scoring file per model and set of runs.

| File | Role |
|---|---|
| `kafka-dev.toml` | the Kafka development model: the methods' record folders, the dataset, the answer key (Stage 2's S10) and the kind of every input and relation |
| `kafka-dev.sheet.toml` | the tabs, titles and hand-written findings of its Google Sheet |
| `workbook.py` | builds that sheet as an .xlsx from the score tables (needs openpyxl, which PR_Risk_Main's `.venv` has) |

From `cf-study/`:

```bash
python -m cfstudy windows scoring/kafka-dev.toml     # once: serves the model, saves each flagged PR's code window
python -m cfstudy score scoring/kafka-dev.toml       # reads files only, writes runs/scores/kafka-dev/
../../PR_Risk_Main/.venv/Scripts/python.exe scoring/workbook.py scoring/kafka-dev.sheet.toml
```

`score` writes, per method, one CSV row per flagged PR (`per_pr/<method>.csv`), and across methods:
`summary`, `by_label`, `actionability`, `fix_proximity`, `windows`, `paired`, `categories`, `per_pr` and
`examples.md`. The module docstring of `cfstudy/score.py` describes each table. For another model, copy
`kafka-dev.toml` and change the record folders. Check the findings in the sheet file after every new run.

Minimality, necessity and sufficiency for every method, and stability need the model again. They are the
next step.
