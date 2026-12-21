# method-diff

A graph build whose method nodes carry an embedding of their own diff, with no AST. It is Phase 5 of the model study.

```toml
[[representations]]
name = "methods-512"
builder = "method-diff"
params = { source = "@graphs-512", methods = "{pr_risk_main}/study/graphs/kafka_S9", max_length = 512 }
```

- **The source** is a graph build with the PR, commit, file and author nodes and empty method and AST stores
  (`graphs-512` in `code-512`). **`methods`** is Stage 2's graph folder (`kafka_S9`), which holds the method nodes.
- **What is copied from S9:** each method's 39 numbers, name, file, line span before and after the change, the
  `degraded` flag, and the relations `method part_of file` and `file rev_part_of method`. The AST store stays empty,
  and every method gets an empty token bag.
- **A method's text** is the difflib diff of its lines in the base version against its lines in the head version,
  cut by S9's spans (from line 1, both ends included). An added method diffs from `""`, and so does a removed one. The
  contents come from the export (`change.files`, `base_blob`, `head_blob`). The text then goes through PR_Risk_Main's
  `embeddable` and `clean_code_patch`, as the files' diffs do.
- **File scope nodes** (`<file-scope>`, column 21 of the numbers is 1) stand for the changed lines outside every
  method. Their text is the file's lines that no method owns, base against head, found with `mskit.code.line_owners`.
- **The embedding** is CodeBERT at `max_length` tokens (512 covers 73% of Kafka's method diff text). The 768 numbers
  are appended to the 39, and the build record says `method_embedding_dim = 768` and `method_max_length`.
- **A PR is left out**, with its reason in `index.csv`, when its S9 graph is missing, when its file list differs from the
  source's, or when the export's base and head commits are not S9's.
- **The check:** for the first 20 PRs, every non-blank changed line of a Java file is looked for in the diff texts of
  that file's method nodes. `build.json` gives how many were checked and how many were not found.

It needs PR_Risk_Main's environment (PyTorch, tree-sitter), `microsoft/codebert-base` in the Hugging Face cache and
the corpus export. About 110,000 method nodes: 30 to 50 minutes on a small GPU.
