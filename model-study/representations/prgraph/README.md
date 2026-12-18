# prgraph

A pointer to graphs PR_Risk_Main already built, so the current GNN can be trained here without rebuilding
anything. `index.csv` says which PRs have a graph, and `build.json` keeps the folder's `build_config.json`
files, which name the graph code and settings.

```toml
[[representations]]
name = "graphs-E"
builder = "prgraph"
params = { graphs = "{pr_risk_main}/study/graphs/prrisk_E" }
```

A new graph structure is a new builder that writes its own graphs, not a change here.
