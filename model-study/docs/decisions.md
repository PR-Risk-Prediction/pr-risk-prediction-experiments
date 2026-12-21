# Decisions

Choices that shape the model study, with what else was possible, the evidence and how to change them later.
Newest first.

## 21 December 2026: Phase 6, the code-graph builder

Written before any Phase 6 run, on the laptop, with Joern's output stood in for. Joern itself has not run yet, so the first
20 PR trial on the server is also the test of how the builder reads Joern's export (`representations/code-graph/cpg.py`).

| # | Decision | Chosen | Other options | Why | How to change it |
|---|---|---|---|---|---|
| 14 | How Joern's output is read and kept | `joern-parse --language javasrc`, then `joern-export --repr=all --format=neo4jcsv`, read with the standard library. Joern's expression-level nodes and the CFG, CDG and REACHING_DEF edges are kept per file, in a cache named by the SHA-1 of the head version | A Joern script in Scala; dot files per method | The CSV layout is a documented, stable interface; a script depends on Joern's version. A cache per file means the three edge choices, other hops and a finer node never run Joern again | `cpg.py`; the cache folder is `cache` of `representations/code-graph` |
| 15 | When a PR is left out | When Joern cannot read one of its changed Java files (after halving the batch down to that file). The reason is in `index.csv`, every file's status is in `files.csv`, and `filter.covered_by` keeps all models on the same PRs | Build the PR without that file | A graph with a silently missing file is a different input. Failures are not cached, so a rerun tries again | `build.py` |
| 16 | What a line node is | A line with an expression node that takes part in control flow, control dependence or data flow, or is a method's signature. Its edges are Joern's edges between nodes on different lines. Edges to a method's return node are dropped | Every line of the method; all of Joern's nodes | Comments and braces carry nothing; return nodes would join every return to the signature | `linegraph.py` |
| 17 | Which method a line belongs to | The innermost method node of the Phase 5 graph whose head span holds the line, else the file's `<file-scope>` node. A line no node owns is dropped and counted | Joern's method | Keeps `in_method` on the nodes the graph already has, so a method node is the same node in Phase 5 and Phase 6 | `owner_of` in `build.py` |
| 18 | What a line node holds | `changed`, `added`, `modified`, `distance` (0 to 2), and one of five kinds (signature, control, return, assignment, call), then the 64-token CodeBERT embedding of the physical line | The whole statement's text; more kinds | Matches decision 6. A statement that spans lines is cut at its first line, because Joern gives each node its start line | `COLUMNS` of `linegraph.py` |

Known approximations. `added` and `modified` pair a replaced block's new lines with its old lines by position, since git's
hunks do not say which old line a new one replaces. A deletion with no new line (a pure deletion) leaves no changed line
in the head version, so it adds no node. Changed lines outside any method (imports, fields, comments) have no node, and
the build counts them (`changed_lines_without_node`), as Phase 5 counted the lines outside its method nodes. The builder
stops if Joern's export has methods but no data flow edge, so a graph without data flow is never built by accident.

## 21 December 2026: Phase 5, method nodes with diff embeddings

Decided after the `code-512` results (`results/code-512/summary.md`) and before any method cell was trained.

| # | Decision | Chosen | Other options | Why | How to change it |
|---|---|---|---|---|---|
| 13 | The code embeddings and the references of M1 to M4 | M1 to M4 train with standardised file and method embeddings. Their references are R1 to R4, F3, S3 and S4, imported from `results/code-512/` | Raw embeddings; the references the plan listed (R1 to R4 and F3) | In `code-512` the raw models flipped 0 to 2 of 440 flags when the code was blanked out, and the standardised ones 12 to 81, so only standardised embeddings are read. S3 and S4 are the same files with the same readouts as M1 to M4, so the method nodes must beat them to show that methods add something. No `code-512` candidate passed the rule, so none is added as a reference for passing it | `standardize_code_text` of the cells and `[[imports]]` of `experiments/code-methods.toml`, and `beats` of the group in `workbooks/experiments.toml` |

The method diffs come from the real change, as the files' diffs do, so a method edited in several commits has one diff
of the whole PR. About 14.6% of the method texts fill the 512-token window (16,065 of 109,674), and 226 are blank and
get zero embeddings.

**What the method nodes do not cover.** Stage 2's graphs hold only changed methods and, for some files, a
`<file-scope>` node. In 20 PRs, 14% of the changed non-blank lines of Java files (965 of 6,803 in the build's own check,
885 of 5,509 in a second count) are in no node's diff text. Most are comments and imports, and they sit in files where
S9 gave no file scope node. The builder does not add nodes: that would change the node counts and the 39 numbers
against Stage 2. If the team wants them, `representations/method-diff` needs a file scope node for every file with a
changed line outside its methods, and the build is made again (31 minutes).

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
| 11 | Where experiments are recorded for the team | A workbook made from the plan and the scored runs (`workbooks/tracker.py`), uploaded to the team's Drive folder | A sheet filled in by hand | The connectors were off, and results that come from the scorer cannot be mistyped. The workbook and the scores (`results/`) are committed, so every machine has them | `workbooks/experiments.toml` |
| 12 | Whether the code embeddings are standardised | Both: today's raw embeddings (R4, F1 to F3) and standardised ones (S1 to S4) | Raw only; standardised only | Raw embeddings are not used by the model, and keeping both shows what standardising changes. Decided before any run of `code-512` | `standardize_code_text` in a GNN cell's params |

### Evidence behind 12: what standardising does, and why

Standardising a column takes its mean away and divides by its standard deviation, both measured on the training PRs.
Every column then varies by about 1. The trainer always did this for the plain numbers, and left CodeBERT's columns as
they were. Across Kafka's file diffs one of those columns varies by 0.0065, about 150 times less than a number, and two
random diffs have a cosine similarity of 0.956. The model hardly sees a difference between two diffs, and with small
weights and early stopping it does not learn to enlarge it. Standardising adds no information and does not change
CodeBERT. It makes the differences that are there large enough to use.

An exploratory probe on config E's design (Kafka, PR node only, validation, `runs/scale-probe`):

| File embeddings | Seeds | ROC-AUC | Decisions that change without the code text |
|---|---|---|---|
| raw | 3 | 0.754 | 0.1% |
| all columns scaled by one number, to the total spread of the file's numbers | 1 | 0.750 | 0.0% |
| each column standardised | 3 | 0.765 | 8.6% |
| logistic regression on the 41 inputs | 1 | 0.766 | |

The raw model ignored the code at kept epochs 1, 4 and 7, so short training is not the reason. The gain in ROC-AUC is
0.011 with a 95% interval from -0.003 to 0.026, so it is not established. S1 repeats the probe's third row, so its
result is not new evidence on its own.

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
