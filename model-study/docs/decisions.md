# Decisions

Choices that shape the model study, with what else was possible, the evidence and how to change them later.
Newest first.

## 20 December 2026: feature revisit and code representations on Kafka

The task: list every stored feature beside the seniors' inputs so they can be hand-picked; then represent the code
better: a 512-token window, method nodes with diff embeddings, and code graphs other than the AST. Every run must be
repeatable with the revised features.

| # | Decision | Chosen | Other options | Why | How to change it |
|---|---|---|---|---|---|
| 1 | How the feature inventory is delivered | An Excel workbook to upload (`features/inventory.py`) | A Google Sheet built in Drive | The Google connectors were off in that session | Rerun `inventory.py`; upload the file to Drive |
| 2 | Which Kafka corpus the code runs use | Stages 1 and 2's (`prism-kafka`, frozen split, 4,395 PRs with graphs) | Config E's Kafka (`prrisk`, server) | The 128-token E_kafka model, the export and S9's method nodes exist for it, and Stage 1's references are reproduced on it | `dataset` in the experiment files. `prrisk` needs S9 method nodes built first |
| 3 | The window for file diffs | One 512-token CodeBERT window | 512 plus chunking that reads every token | The user's choice: method nodes carry what a file window cuts | `max_length` of `representations/file-diff`. Chunking would be a new param |
| 4 | What a method node holds | A 512-token embedding of the method's own diff, plus S9's 39 method numbers. No AST, no sub-token bags | Embedding only; embedding, numbers and tokens | Keeps the change kind and complexity, with the embedding as the main signal | Params of `representations/method-diff` |
| 5 | Other code graphs | PDG, DFG and CFG, built by Joern on the server | tree-sitter in Python on the laptop | Joern is the standard (Devign, ReVeal, Chu et al.), installed on the server with Java 21 | `edges` of `representations/code-graph` |
| 6 | What a statement node holds | A CodeBERT embedding of its code, plus changed flags, kind and distance to the change | Kind and flags only | As Devign, ReVeal and Chu et al. | Params of `representations/code-graph` |
| 7 | How much of a method the graph keeps | The changed lines and every line within 2 steps of them over all three edge kinds, so all variants share one node set | Whole changed methods | Keeps graphs small and on the change; about 130,000 changed methods in Kafka | `hops` of `representations/code-graph` |
| 8 | How fine a statement node is | **One node per source line.** The user asked to keep this on record in case it changes | Joern's own expression-level nodes (a call, an assignment, a condition; several per line), as Devign and ReVeal | Fewer nodes, close to how developers read code, as Chu et al. built their graphs, and it lines up with Stage 2's damaged-line answer key for CF later | `granularity` of `representations/code-graph`. The Joern cache keeps the expression-level nodes and edges, so switching only reruns the grouping step and the statement stores, not Joern |
| 9 | The judging rule | Stage 2's: choose on validation with 3 seeds, a candidate must beat every reference by 0.02 ROC-AUC, test read once with 5 seeds | Report all on test | Comparable with Stage 2, and no picking on test | [protocol.md](protocol.md) |
| 10 | What the code graphs are compared with | The references, the 512-token file model, and the method-node models with the same readout | The references only | A code graph is a method graph with lines added. If it does not beat the same graph without them, the lines add nothing | `beats` in `workbooks/experiments.toml`, and the references of the experiment file |
| 11 | Where experiments are recorded for the team | A workbook made from the plan and the scored runs (`workbooks/tracker.py`), uploaded to the team's Drive folder | A sheet filled in by hand | The connectors were off, and results that come from the scorer cannot be mistyped | `workbooks/experiments.toml` |

### Evidence behind 3 and 4

CodeBERT tokens of the cleaned diffs, measured on Kafka:

| Scope | Median tokens | Over 128 | Over 512 | Tokens read at 128 | Tokens read at 512 |
|---|---|---|---|---|---|
| file diffs (400 PRs) | 449 | 89% | 46% | 11% | 33% |
| method diffs (200 PRs) | 168 | | 14% | | 73% |
| file scope, the lines outside methods | 222 | | 18% | | |

### Two feature tags corrected while checking

- `author_account_age_days` is the PR's creation minus the account's creation (`author_created_at`) on all 9,586
  Kafka PRs, so it is known at review. It had been tagged "later". `kit/mskit/columns.py` is fixed. An export made
  before the fix still says "later" in its `columns.json` until it is made again.
- `linked_issue_age_days` is always years more than the issue's age at the PR (5,078 PRs with a linked issue), so it
  was measured later. Its tag was a judgement call and is now settled.
