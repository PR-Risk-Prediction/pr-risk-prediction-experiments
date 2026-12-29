# Writing a representation, a model or a tool

A component is a folder with a `component.toml`, a script and a README. The harness starts the script in
the component's environment as `<command> --spec <spec.json>`, from the component's folder. The kit
(`kit/mskit/`) and the component's own folder are on `PYTHONPATH`. `PRRISK_MAIN` names the PR_Risk_Main
checkout from local.toml. The kit needs Python 3.8 or later and the standard library only.

## component.toml

```toml
description = "one line for python -m modelstudy list"

[env]                             # leave it out to run with the tooling interpreter (standard library only)
manager = "venv"                  # venv, conda, external (an interpreter named in local.toml) or current
python = "3.11"                   # venv: the Python version
requirements = "env/requirements.txt"
java = "17"                       # optional: a JDK from local.toml [java], for example for Joern

[representation]                  # or [model], or [tool]
build = ["python", "build.py"]    # a model has train = ["python", "train.py"], a tool run = [...]
feature_spec = ["keep", "add"]    # the parts of a feature spec a builder reads; a model has feature_spec = true
reads_clone = true                # optional: the builder needs the repositories' clones and the table of later fixes
uses = ["tools/fix-replay/cases.py"]     # optional: files of other components that the script runs (a model has it too)
```

Environments are the same as cf-study's ([cf-study/docs/environments.md](../../cf-study/docs/environments.md)).
They are created under `.envs/ms-<kind>-<name>/` by `python -m modelstudy env create <kind>s/<name>`. A
component that uses PR_Risk_Main's environment names its interpreter in local.toml:

```toml
[model-study.components."models/my-model"]
python = "../PR_Risk_Main/.venv/Scripts/python.exe"
```

## A representation builder

**The spec** (`mskit.spec.load()`):

| Key | Holds |
|---|---|
| `params` | the experiment's `params` for this representation, with `{pr_risk_main}` filled in. `"@name"` values arrive as the named build's folder, and `feature_spec` as the parts the builder declares |
| `export` | the export folder. Read it with `mskit.corpus.Export` |
| `keys` | the export's `index.csv`. `spec.key_rows()` gives its rows |
| `clones`, `fixes` | only with `reads_clone`: each repository's clone on this machine, and the dataset's table of the lines that a PR added and a later bug fix changed |
| `out` | the build folder. Write everything there |

**It writes:**

- its own files, in any format: `table.csv` (key, then columns) for tables, one file per PR for graphs,
  and so on;
- `index.csv`, one row per export PR: `key`, `status` (`ok`, or why not) and `file`. Use
  `mskit.outputs.write_index`;
- `build.json` with `"status": "finished"`. Use `mskit.outputs.write_build`.

**Folders.** The harness names the build folder `<builder>-<id>`, where `<id>` is a digest of:

- the builder's code (its folder, READMEs left out, and the files it names under `uses`);
- the params, with the folder names of the builds it reads and the content of its feature spec;
- the `build_config.json` of a graph folder a param names, so graphs rebuilt in PR_Risk_Main are noticed;
- the export's manifest;
- the table of later fixes, for a builder that reads the clone.

A change to any of them gives a new folder, so no build is ever stale. An unchanged build is reused. A builder without a
folder of this machine in its params has the same name everywhere, so its build can be copied to another machine
([fix-cases](../representations/fix-cases/README.md) is made where the clone is).

**A code structure** starts from `mskit.code`: `changed_files` and `MethodFinder` give each changed Java
file's two versions, changed lines and changed methods ([data.md](data.md)). Its build must not drop PRs
silently. A PR it cannot build gets a status in `index.csv`, and the experiment's `filter.covered_by` then
keeps every model on the PRs it covers.

## A model trainer

**The spec:**

| Key | Holds |
|---|---|
| `params`, `seed` | the cell's params and this run's seed. `feature_spec` holds its name, path, `keep` and `add` |
| `phase` | `selection` or `test`. In selection, a trainer does not show test results |
| `scored` | the split the models are compared on: `test` when the experiment has a `[split]` (held-out training PRs), otherwise `val` |
| `device` | the experiment's device (`auto`, `cpu`, `cuda`) |
| `deterministic` | true: train deterministically where the library allows it |
| `slice` | `slice.csv`: key, repo, pr, split, label, created_at, total_churn. `spec.slice_rows()` reads it |
| `inputs` | the cell's inputs: `name`, `builder`, `dir` (the build folder). `spec.input()` gives the only one |
| `export` | the export folder, if the model needs more than its inputs |
| `out` | the run folder |

**Rules:**

- Fit on the slice's `train` PRs only. Choose anything else, such as early stopping or hyperparameters, on
  `val`. Never on `test`.
- Write `predictions.csv` (key, split, label, score) for every `val` and `test` PR of the slice. Train rows
  are optional. Use `mskit.outputs.write_predictions`.
- Write `run.json` with `"status": "finished"`. Use `mskit.outputs.write_run`, and pass the packages that
  matter so their versions are recorded.
- If the model reads code, also write `predictions_code_zeroed.csv`: the same PRs scored with the code
  input zeroed, for the code-input check ([protocol.md](protocol.md)).

**Checks.** The harness checks that every validation and test PR has a score and that the splits and labels
match the slice. It refuses the run otherwise. It records a fingerprint of the model's code, params, seed,
inputs and slice. A finished run with the same fingerprint is skipped. A finished run with a different one
is refused until `--force`, so old and new results are never mixed.

**Tables.** `mskit.tables.load_tables(spec)` joins every table input on the key. `matrix(rows, values)`
gives the rows in the slice's order.

## A tool

A tool reads builds and runs but makes neither. It lives in `tools/<name>/`, and its `[tool]` table names the
command, `run = ["python", "view.py"]`. The harness command that uses it writes the spec. There are two:

- [graph-viewer](../tools/graph-viewer/README.md): `python -m modelstudy view` gives it an experiment's builds in
  build order, the export and PR_Risk_Main, and it writes one HTML page per PR.
- [fix-replay](../tools/fix-replay/README.md): `python -m modelstudy replay` gives it one cell's graphs and trained
  runs, the buggy PRs they were scored on, the export, the clone and the table of later fixes. It puts the fixes onto
  the PRs, scores them again and writes `results/fix-replay/<experiment>.<cell>/`.

## An experiment

See [experiments/_template.toml](../experiments/_template.toml). The tables:

| Table | Holds |
|---|---|
| top | `description`, `dataset`, `phase` (`selection` or `test`), `seeds`, `device`, `feature_spec` (filled into every component that reads one) |
| `[filter]` | `change = "resolved"`; `covered_by = [representations]`; `repos = ["owner/name"]` |
| `[split]` | `train` and `val`, shares of the training PRs, cut again in time order. The rest is held out and scored, and the dataset's validation and test PRs are left out ([protocol.md](protocol.md#inside-the-training-prs)). With `test` too, only that share is scored and the newest PRs are left out as well |
| `[[representations]]` | `name`, `builder`, `params`; `"@name"` in a param is another representation of the experiment |
| `[[cells]]` | `name`, `model`, `inputs`, `params`, `role` (`reference` or `candidate`), `seeds`, `note` |
| `[[imports]]` | `name`, `runs` (a run folder pattern with `{seed}`), `seeds`, `role`, `note`: runs made elsewhere, such as PR_Risk_Main's |
| `[rule]` | `metric`, `min_gain`, `reps`, `bootstrap_seed`, `tolerance` |
| `[expect]` | known test ROC-AUCs per cell, checked by `score` |

`--limit N` on `train`, `run`, `score` and `status` gives a smoke slice of N PRs per split, in its own runs
folder (`runs/<experiment>-limit<N>/`).
