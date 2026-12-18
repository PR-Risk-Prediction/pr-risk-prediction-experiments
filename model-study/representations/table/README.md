# table

The stored features of each PR (ML_Features, plus the stored file count) as one table, chosen by a feature
set from [feature-sets.toml](feature-sets.toml) or by an explicit column list.

```toml
[[representations]]
name = "size"
builder = "table"
params = { features = "size" }
```

| Set | Columns |
|---|---|
| `size` | `total_churn`, `stored_files`, `num_commits`: Stage 1's size-only model |
| `review` | every number known at review |
| `review_no_process` | the same without the author, timing, text, intent and linked-issue groups |
| `review_confirmed` | `review` without the columns whose tag is a judgement call |

When a column is known comes from the export's `columns.json`, drafted by
[kit/mskit/columns.py](../../kit/mskit/columns.py). The team confirms those tags before any feature
experiment. Missing values become `fill_missing` (0.0 by default) and `build.json` counts them per column.
Models apply their own transforms (logreg takes the signed log, as Stage 1 did).
