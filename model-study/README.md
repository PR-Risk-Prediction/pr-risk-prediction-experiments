# model-study: data models and structures for PR risk

This area is where we try other ways to represent a pull request and other model structures, and judge
them fairly against the model we have. A candidate can be:

- a different code graph: an AST replaced by a PDG or a DFG, or a CFG;
- a different PR graph, with other node or edge types;
- a non-graph model: a table of features, token sequences, or a pretrained code model;
- a revised feature set.

Every candidate is trained on the same PRs and splits, scored the same way and judged by one fixed rule. The
structure that wins goes to [cf-study](../cf-study/), where the counterfactual methods are run on it
([docs/to-cf-study.md](docs/to-cf-study.md)).

## Why it is built this way

Stage 2 found that the AST nodes add nothing: removing them changed the Kafka test ROC-AUC by -0.001.
The finding is broader than the AST, though, and the area is built around three lessons:

1. **Simple references in every comparison.**
   - No code-aware GNN has beaten logistic regression on the flattened inputs: 0.758 in Stage 1, 0.757 in
     Stage 2.
   - None has beaten Stage 1's GNN without process inputs either (0.758).
   - Size alone gets 0.734.

   A new structure only counts if it beats all of these.
2. **Check that the model reads its code input.** Config E's model ignores code. Zeroing every file's code
   embedding flipped 0 of 313 flagged PRs. A model like that cannot be explained by code edits, whatever its
   AUC. Each code-aware candidate reports how its scores move when its code input is zeroed.
3. **Only use what is known at review.**
   - Some of ML_Features' 132 columns are known only after merge, such as time to merge.
   - Others describe the author or the issue as they are today, such as followers or the issue's
     resolution.
   - The stored author bug counts use labels found later.

   The export tags every column with when it is known, and feature sets use only those known at review.

## How it fits together

```
datasets/<corpus>/            where the PRs are: MongoDB, the split files, the git clones
      |  python -m modelstudy export <corpus>
      v
data/<corpus>/export/         every PR once: features, text, commits, the real change, both versions of
      |                       every changed file (docs/data.md)
      |  python -m modelstudy build experiments/<x>.toml
      v
representations/<builder>/  -> data/<corpus>/reps/<builder>-<id>/     a table, graphs, sequences, ...
      |  python -m modelstudy train experiments/<x>.toml
      v
models/<model>/             -> runs/<x>/<cell>/seed<N>/predictions.csv
      |  python -m modelstudy score experiments/<x>.toml
      v
runs/<x>/scores/summary.md    every run scored the same way, and the rule's decision (docs/protocol.md)
```

The harness (`modelstudy/`) runs in the repository's tooling environment and needs only the standard
library. Each component runs in its own environment, as in cf-study. The ones that reuse PR_Risk_Main's code
run in its `.venv`. The kit (`kit/mskit/`) is what components share: reading the spec and the export,
writing outputs, and the code base every code structure starts from (`mskit/code.py`: changed files, lines
and methods).

## Folders

| Folder | What it holds |
|---|---|
| [modelstudy/](modelstudy/) | the harness: settings, environments, export, builds, the slice, training, scoring |
| [kit/mskit/](kit/mskit/) | shared by components: spec, export reader, outputs, tables, code base, column tags, the exporter |
| [datasets/](datasets/) | `prism-kafka` (laptop, Stages 1 and 2) and `prrisk` (server, six repositories) |
| [representations/](representations/) | builders: `table`, `stage1-table`, `prgraph`, `file-diff`, `method-diff`, `code-lines`, `code-graph`, `pr-extras`, `fix-cases`, `fix-pairs`, `fix-lines`, `_template` |
| [features/](features/) | the feature inventory workbook, its suggestions, and the feature specs a run reads |
| [workbooks/](workbooks/) | the experiment tracker for the team: plan, status and results of every model |
| [models/](models/) | trainers: `logreg`, `xgboost`, `hetero-gnn`, `hetero-gnn-compared`, `_template` |
| [tools/](tools/) | [graph-viewer](tools/graph-viewer/README.md): a PR's graph in every version an experiment builds, as an HTML page ([how to use it](tools/graph-viewer/HOW_TO_USE.md)). [fix-replay](tools/fix-replay/README.md): puts later bug fixes onto the PRs and tests whether a model's score falls |
| [results/](results/) | the scores of finished experiments. Committed, so every machine has them |
| [experiments/](experiments/) | `stage1-check`, `code-512`, `code-methods`, `code-graphs`, `draft-rules`, `draft-repeat`, `draft-fix`, `draft-list`, `draft-files`, `draft-methods`, `draft-graphs`, `compare-trial`, `compare-graphs`, `replay-graphs`, `prrisk-references`, `gnn-smoke`, `_template` |
| [docs/](docs/) | [protocol](docs/protocol.md), [data](docs/data.md), [components](docs/components.md), [to-cf-study](docs/to-cf-study.md), [decisions](docs/decisions.md), the [code representations report](docs/representations-report/README.md) |
| [tests/](tests/) | run with `python -m pytest` from the repository root |
| `data/`, `runs/` | exports, builds and runs. Not committed |

## Quick start (laptop, Kafka)

From `model-study/`, with the tooling environment's Python and `local.toml` set up (the repository
README, and the `[model-study]` part of `local.example.toml`):

```bash
python -m modelstudy list                                   # components and their environments
python -m modelstudy check --tools                          # files valid; git, Java, Joern, PR_Risk_Main
python -m modelstudy export prism-kafka                     # about 17 minutes, 320 MB
python -m modelstudy run experiments/stage1-check.toml      # builds and trains in about 3 minutes
python -m modelstudy score experiments/stage1-check.toml    # must match Stage 1's test table
```

On the department server the corpus is `prrisk`, and `experiments/prrisk-references.toml` gives the
reference table for the six repositories (`datasets/prrisk/README.md`).

## Adding a structure

1. Write a builder in `representations/` that turns the export into your structure. Start from `_template`,
   and from `mskit/code.py` for anything built from code.
2. Write a trainer in `models/`, or reuse one.
3. Copy `experiments/_template.toml`. Keep its references, add your candidate, `run`, then `score`. The
   rule decides on validation. Test is read once, for a frozen finalist.

[docs/components.md](docs/components.md) has the contract for builders and trainers.

## State on 29 December 2026

| Part | State |
|---|---|
| harness, kit, templates, tests | done |
| Kafka export (`prism-kafka`) | done: 4,399 PRs, 4,395 with a resolved change, matched to MongoDB and git |
| Stage 1 reproduction (`stage1-check`) | passes: all five test ROC-AUCs, and the other Stage 1 measures, match |
| GNN path (`gnn-smoke`) | works: config E's model trains through the wrapper |
| changed methods (`mskit/code.py`) | agrees with S9's method nodes on 99.3% of them (200 PRs, [docs/data.md](docs/data.md)) |
| feature inventory | done: the 134 stored fields and the 41 inputs, with suggestions and a draft by the selection method (decisions 24 to 27). The team picks from it |
| feature specs and build chains | done: one line in an experiment changes the features of every run ([features/specs](features/specs/README.md)) |
| GNN trainer extensions | done, in PR_Risk_Main's `main`. The draft runs also need its branch `feature/draft-input-switches`, which can leave out the author node and the PR and commit texts, can make the model read its numbers (`log_counts`, `number_path`) and can teach it with real fixes (`comparisons`) |
| experiment tracker | done: [workbooks](workbooks/README.md). Scores are kept in [results](results/README.md) |
| six-repository export and references | commands ready, run on the server |
| 512-token window ([code-512](experiments/code-512.toml)) | done: no candidate passes. Raw code embeddings are not used, standardised ones are ([results](results/code-512/summary.md)) |
| method nodes ([code-methods](experiments/code-methods.toml)) | done: no candidate passes. The best, M4, reaches 0.779 on validation ([results](results/code-methods/summary.md)) |
| graph viewer ([tools/graph-viewer](tools/graph-viewer/README.md)) | done: `python -m modelstudy view <experiment> --pr <n>` draws every version of a PR |
| PDG, DFG and CFG ([code-graphs](experiments/code-graphs.toml)) | done: no candidate passes. The best, the CFG with 2 layers, reaches 0.781 on validation ([results](results/code-graphs/summary.md), [decisions](docs/decisions.md), 14 to 23) |
| draft feature list ([draft-1](features/specs/draft-1.toml)) | settled: tested three times ([decisions](docs/decisions.md), 28 to 39), and with the trainer that reads the numbers all four rules hold. The first test ([results](results/draft-rules/summary.md)) used the old trainer |
| the close call ([draft-repeat](experiments/draft-repeat.toml)) | done ([results](results/draft-repeat/summary.md)), and replaced by `draft-list`. The author and the timing gained 0.031 because the GNN hardly read its numbers |
| a trainer that reads the numbers ([draft-fix](experiments/draft-fix.toml)) | done ([results](results/draft-fix/summary.md)): the draft on M4 scores 0.790 instead of 0.711. That is level with logistic regression on the same inputs (0.791), not above it ([what the two runs found](docs/decisions.md)) |
| the rules again ([draft-list](experiments/draft-list.toml)) | done ([results](results/draft-list/summary.md)): the wording, the author and timing, and the repeats stay out (each adds 0.006 or less), and the numbers stay in (0.085) |
| every model with the settled list ([draft-files](experiments/draft-files.toml), [draft-methods](experiments/draft-methods.toml), [draft-graphs](experiments/draft-graphs.toml)) | done: no candidate passes. The file-diff models S2 and S4 score highest, 0.782 on validation, and methods and lines add nothing to them. The draft list costs nothing: in the same trainer, M4 scores 0.779 with it and 0.758 with the 41 inputs ([decisions](docs/decisions.md), "Every model with the settled list") |
| real fixes replayed on M4 ([tools/fix-replay](tools/fix-replay/README.md)) | done: M4 does not react to them. A real fix lowers the score no more than a random edit of the same size, on the 923 held-out training PRs ([results](results/fix-replay/draft-fix.draft/summary.md)) and on validation ([results](results/fix-replay/draft-methods.methods-per_type-3/summary.md)). What it means is in the [decisions](docs/decisions.md), 41 to 46 |
| learning from real fixes ([compare-trial](experiments/compare-trial.toml)) | tried in six ways on older training PRs ([results](results/compare-trial/summary.md)). Taught this way, M4 lowers the score for a real fix more than for a random edit, but not more than for an ordinary commit. The test on the held-out PRs waits for a setting that does both ([decisions](docs/decisions.md), 47 to 53) |
| real fixes replayed on the code graphs | done: none of G1 to G6 reacts either ([G1 on validation](results/fix-replay/draft-graphs.pdg-per_type-2/summary.md)). On older training PRs G1 told a real fix from an ordinary commit ([compare-graphs](experiments/compare-graphs.toml)), but on the held-out PRs that was gone ([replay-graphs](experiments/replay-graphs.toml), [results](results/fix-replay/replay-graphs.pdg-per_type-2/summary.md)). So M4 stays the model for the counterfactuals ([decisions](docs/decisions.md), 54 to 59) |
| next | open: how to check that an edit is a repair. A model taught with other projects' fixes goes by the kind of change and scores an undone fix like the fix (decision 55). The team still fills in its choices in the feature sheet |
