# Feature specs

A spec is the list of inputs a model-study run reads. An experiment names one at its top, and every component that
reads features takes it, so redoing the code-representation runs with other features changes one line:

```toml
feature_spec = "seniors-41"
```

| Part | What it does | Cost of changing it |
|---|---|---|
| `[keep]` | per node type, `"all"` or the column names to keep. The GNN trainer zeroes the others after normalisation (the training mean, so the model learns nothing from them). The tabular references leave those columns out | retraining only |
| `[add] pr` | stored features appended to the PR node by the `pr-extras` builder, and as `pr_<name>` columns in the tabular references. Only numbers known at review | the `pr-extras` step, never an embedding |

`pr`, `author`, `commit` and `file` hold the seniors' columns; `method` holds S9's 39 method numbers. Embeddings and
whole node types are not listed here: a cell drops them with its `drop_groups`. `message_text` is the embeddings of the
PR's title and description and of the commit messages, `code_text` those of the code, and `author` is the author node.

**Redoing runs with a new spec.** Copy the experiment file under a new name and change its `feature_spec` line, so
the old results stay beside the new ones. (Changing the spec inside an experiment that has run marks its runs as
out of date; they are kept until you pass `--force`.)

| Spec | Inputs |
|---|---|
| [seniors-41.toml](seniors-41.toml) | the 41 inputs of the seniors' graphs, as they are |
| [draft-1.toml](draft-1.toml) | the draft (decisions 28 to 30): 18 of the 41 and 21 of the 39 method numbers. Its cells also drop `author` and `message_text` |
| [draft-1-wording.toml](draft-1-wording.toml), [draft-1-author-timing.toml](draft-1-author-timing.toml), [draft-1-repeats.toml](draft-1-repeats.toml) | the draft with one part put back, for `experiments/draft-rules.toml` and `experiments/draft-list.toml` |
| [draft-1-author.toml](draft-1-author.toml), [draft-1-timing.toml](draft-1-timing.toml) | the draft with one half of the author and timing part put back, for `experiments/draft-repeat.toml` |
| [code-only.toml](code-only.toml) | no numbers at all, for `draft-rules` and `draft-list` |
