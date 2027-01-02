# cf-study: defect models and counterfactual methods

Stage 3 of the project. The supervisors asked us to:

1. Gather the counterfactual (CF) methods that exist, both graph-based and model-agnostic.
2. Gather the commit-level and PR-level defect prediction models, including the previous team's PR GNN.
3. Wrap the methods around each model, and judge how actionable the explanations are and whether they
   land on code.

This folder is where the models and methods are wired together and run. Which models and methods take
part is decided at the shortlist. Until then the folder holds the harness, working templates and our
own model.

## How it fits together

```
experiments/<name>.toml          which pairs to run, on which dataset, with which settings
        |
python -m cfstudy run            writes a spec for each pair and starts the explainer
        |
explainers/<method>/             runs in the method's own environment
        |   one JSON request per line: info, keys, instance, predict, locate
        v
models/<model>/api.py            served in the model's own environment, loads a trained run
        |
runs/experiments/<name>/<pair>/  explanations.jsonl, one record per instance, then cfstudy summary
```

A model and a method talk only through that small protocol, so each one keeps its own Python, PyTorch
and Java versions. A method that needs the model itself, such as a gradient-based one, runs inside the
model's environment instead (in-process coupling). See [docs/contract.md](docs/contract.md) and
[docs/environments.md](docs/environments.md). To add a model or a method, follow
[docs/setup.md](docs/setup.md).

## Folders

| Folder | What it holds |
|---|---|
| [cfstudy/](cfstudy/) | the harness: the protocol, environments, runner, summary and command line |
| [models/](models/) | one folder per defect model: environment, training, `api.py`. [pr-hetero-gnn](models/pr-hetero-gnn/) is ours |
| [explainers/](explainers/) | one folder per CF method: environment and `explain.py` |
| [datasets/](datasets/) | one folder per dataset: how to prepare its `instances.jsonl` |
| [experiments/](experiments/) | experiment files: pairs, the dataset slice and settings |
| [docs/](docs/) | the setup guide, the contract, the environments guide and the [methods report](docs/methods-report/) |
| [tests/](tests/) | the harness tests (`python -m pytest` from the repository root) |
| `data/`, `runs/` | prepared data and every output. Not committed |

The `_template` model and explainer and the `_toy` dataset are working examples. Copy them to start a
new component.

## Quick start

Run these from `cf-study/` with the tooling environment's Python (repository README). Copy
`local.example.toml` to `local.toml` at the repository root first.

```bash
python -m cfstudy list                                    # components and their environments
python -m cfstudy env create models/_template             # build an environment
python -m cfstudy env create explainers/_template
python -m cfstudy exec models/_template -- python train.py
python -m cfstudy run experiments/smoke.toml              # the toy model explained two ways
python -m cfstudy summary runs/experiments/smoke
```

`python -m cfstudy check` validates every `component.toml` and experiment file.

## State on 11 December 2026

| Part | State |
|---|---|
| harness, templates, tests | done |
| our model ([models/pr-hetero-gnn](models/pr-hetero-gnn/)) | training wrapper and adapter. Scoring, edge removal and `locate` for method and ast nodes, checked against the Stage 2 run (S9 D, seed 42) |
| our dataset ([datasets/prism-kafka](datasets/prism-kafka/)) | Kafka PRs with the frozen Stage 1 split. All repositories later |
| KG-Commit ([models/kg-commit](models/kg-commit/)) | since 1 January 2027: the full model on eleven Apache projects ([datasets/apachejit](datasets/apachejit/)), the adapter, and the real-fix test ([explainers/given-edits](explainers/given-edits/)) |
| JITGNN ([models/jitgnn](models/jitgnn/)) | since 1 January 2027: its graphs from git, the trained model (AUC 0.799, paper 0.809), the adapter and the experiments. CF² and CFExplainer fit it. It does not react to real bug fixes |
| other models and methods | after the shortlist |
| scoring beyond the first numbers | after the shortlist. The measures are in section 7 of the methods report |
