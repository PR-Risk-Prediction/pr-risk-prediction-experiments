# stage1-table

The 41 numbers our GNN reads, one row per PR, flattened by PR_Risk_Main's own `study/s2_tabular.py`
`flatten()` (imported, not copied):

- the PR's 13 numbers and its author's 8;
- the commit and file numbers summed over the PR, with commit timing averaged and the file extension taken
  as the most common.

These are the inputs of Stage 1's logistic regression and XGBoost baselines, so with the kafka_A graphs
this builder reproduces their tables. A PR whose graph has no file nodes is marked "no file nodes", as S2
skipped those.

```toml
[[representations]]
name = "stage1-41"
builder = "stage1-table"
params = { graphs = "{pr_risk_main}/study/graphs/kafka_A" }
```

The E graphs (config E, six repositories) carry the same 41 numbers before their embeddings, so the same
builder gives "LR on the current model's inputs" there. Their commit and file sizes are log-scaled where
A's are raw, so tables from A and E are not the same numbers.
