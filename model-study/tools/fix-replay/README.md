# fix-replay: does the score fall when the code is really fixed?

A counterfactual tells a developer "change this code and the risk falls". That is only useful if the model's score falls
when the code is really fixed. This tool tests it. It takes the bug fixes that came later, puts each one onto the pull
request that needed it, builds the PR's graph again and scores it with the trained models.

The rule, and why each choice was made, is in [docs/decisions.md](../../docs/decisions.md), 41 to 46 and 51. The model
reacts to real fixes when all of these hold:

1. its score falls when a fix goes in, with a 95% interval above zero;
2. it falls more than for random edits of the same size;
3. it falls more than for ordinary later commits of about that size.

The results are in [results/fix-replay](../../results/fix-replay/).

## Run it

From `model-study/`, with the tooling environment:

```bash
python -m modelstudy replay experiments/draft-fix.toml draft
```

The first argument is an experiment, the second one of its cells: a GNN on graphs that go down to the methods or to the
lines. The experiment has to be scored first. The tool replays the buggy PRs that the cell is scored on: the validation PRs, or the
held-out training PRs of an experiment with a `[split]`. It refuses the dataset's test PRs.

It runs in PR_Risk_Main's environment, named in `local.toml` under `[model-study.components."tools/fix-replay"]`.

**Three stages.** Each reads only what the one before it left in `<runs>/replays/<experiment>.<cell>/`, so they can run
on different machines:

| `--stage` | What it does | What it needs | Time for 211 PRs |
|---|---|---|---|
| `cases` | makes the edited files | git, the repository's clone, the corpus export, Stage 2's table of damaged lines | 1 minute |
| `score` | rebuilds the edited PRs, embeds the new diffs and scores them | the graphs, the trained models, a GPU, the export | 1.5 minutes |
| `report` | applies the rule and writes `results/fix-replay/<experiment>.<cell>/` | the scores | seconds |

The clone is on the laptop, and the graphs and models are on the department server. So:

```bash
# laptop
python -m modelstudy replay experiments/draft-fix.toml draft --stage cases
scp -r runs/replays/draft-fix.draft <server>:<runs>/replays/
# server
python -m modelstudy replay experiments/draft-fix.toml draft --stage score --workers 9
python -m modelstudy replay experiments/draft-fix.toml draft --stage report
```

If the experiment cuts the training PRs again and has a [fix-cases](../../representations/fix-cases/) build, the first
stage takes the edited files from there. It then needs no clone, so all three stages run on the server.

**A code graph** (PDG, DFG or CFG) needs new line nodes after every edit. The score stage then runs Joern on all changed Java
files of each version of a PR, so it also needs Joern and Java 21, as [code-lines](../../representations/code-lines/) does.
For the 573 versions of the validation PRs that takes about 13 minutes with `MS_JOERN_WORKERS=4` (6 GB of heap each at most). The
output is cached beside the export, so the next model on the same edits needs no Joern.

`--limit 10` tries it on ten PRs and keeps the results out of `results/`. `--workers` sets how many processes make files
and graphs (4 by default). Each one of the score stage takes about 0.6 GB.

## The edits

| Kind | What it is |
|---|---|
| `real` | a later bug fix, put onto every Java source file of the PR that it changes, by git's three-way merge |
| `random` | up to five edits of the same files that add and remove as many lines, at random places: whole statements and members taken out, and copies of others put in |
| `ordinary` | up to five later commits to the same files that fixed no bug and are about as big |
| `undo` | the PR's own change taken back where the fix touches it. A control: this should lower the score |
| `same` | no edit. The rebuild has to give the PR's stored graph, embeddings and scores, or the PR is left out |

A fix is left out when a file conflicts with the PR's version, no longer parses, or was removed, added or renamed by the
fix. `cohort.csv` has the reason for every fix.

## The files

| File | What it holds |
|---|---|
| [edits.py](edits.py) | edits to one file as text: the merge, the random edit, the size of an edit |
| [cases.py](cases.py) | which fixes can be replayed, and the edited files of every kind |
| [rebuild.py](rebuild.py) | the graph of a PR after some of its files change. A search for counterfactual edits needs this step too |
| [line_nodes.py](line_nodes.py) | the line nodes of an edited PR, for models of a code graph. [fix-lines](../../representations/fix-lines/) uses it too |
| [scoring.py](scoring.py) | the scores, split into the numbers that count size, the numbers that count what the code contains, the other numbers, the GNN part, and the added layer of a model that has one ([hetero-gnn-compared](../../models/hetero-gnn-compared/)) |
| [report.py](report.py) | the rule, the comparisons and the summary |

## What it writes

In `results/fix-replay/<experiment>.<cell>/`, which git keeps:

- `summary.md` and `summary.json`: the rule's answer and every table.
- `replays.csv`: one row per edit, averaged over the models: its size, the score before and after, and the parts.
- `cohort.csv`: one row per fix, with why it was left out.

The work folder keeps the edited files (`cases/cases.jsonl.xz`), every model's score (`scores.csv`) and each number's share
of the score (`contributions.npz`).

## What it cannot show

- A fix's changes to files that the PR does not touch are not replayed, because the graph has no node for them.
- About two thirds of the fixes conflict with the PR's version, because the code moved on before the bug was fixed. The
  ones that can be replayed are the smaller and earlier ones.
- "Bug fix" and "line that caused it" come from Stage 2's table (SZZ). Some of those commits also change other things.
- An ordinary commit is about as big as the fix, but it need not take out any of the PR's own lines, as every fix does. Only
  one in five does. `own_lines_removed` in `replays.csv` tells them apart.
- Some of a code graph's data links depend on the other files that Joern reads with a PR, so a few differ from the stored
  ones even without an edit. The log says how many.
