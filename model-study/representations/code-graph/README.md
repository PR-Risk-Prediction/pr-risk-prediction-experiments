# code-graph

A method graph with the line nodes of [code-lines](../code-lines/) added, joined by the edges of one variant.

```toml
[[representations]]
name = "graphs-pdg"
builder = "code-graph"
params = { source = "@graphs-methods", lines = "@lines", edges = ["cdg", "ddg"] }   # ["ddg"]: DFG, ["cfg"]: CFG
```

- **Nodes.** Every graph gets a `stmt` node per kept line, whatever the variant, so the variants differ only in edges.
  `x` is the 21 numbers of code-lines and the 768 of the line's CodeBERT embedding. `lines` and `method_index` are kept for
  the CF step.
- **Edges.** Each chosen kind is a relation with its reverse (`stmt cdg stmt`, `stmt rev_cdg stmt`, ...), and every line
  with a method node is joined to it (`stmt in_method method`, `method rev_in_method stmt`).
- **The record.** `graph_schema.extras` declares the `stmt` columns and the relations, and `text_embeddings` says
  `stmt_max_length`. A PR without lines gets zero rows.

The GNN trainer pools `stmt` nodes by mean and maximum in the `per_type` readout, and `standardize_code_text` covers their
embeddings. `drop_groups = "stmt"` removes them.
