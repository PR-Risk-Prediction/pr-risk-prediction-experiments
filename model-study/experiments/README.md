# Experiments

One TOML file per experiment: the dataset, the filter that makes the slice, the representations, the cells
(model, inputs, params, role, seeds), runs to import, and the rule. [docs/components.md](../docs/components.md)
lists every key.

| File | What it is |
|---|---|
| [stage1-check.toml](stage1-check.toml) | reproduces Stage 1's Kafka test table. Run it first on a new machine or after changing the harness |
| [prrisk-references.toml](prrisk-references.toml) | the references on the six repositories, the table every structure experiment cites |
| [gnn-smoke.toml](gnn-smoke.toml) | checks the GNN path in a few minutes (`--limit 100`). Its numbers mean nothing |
| [_template.toml](_template.toml) | a candidate against the references, on validation. Copy it to start |
