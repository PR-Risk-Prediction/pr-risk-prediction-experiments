# Setting up a model or a method

This guide takes a new defect model or CF method from an empty folder to a pair that runs. It covers
the three TOML files, building the component's environment (with its own Python, PyTorch and Java),
and the checks before a study run. [contract.md](contract.md) says what the code must do, and
[environments.md](environments.md) explains the environment managers in more depth.

Every command below runs from `cf-study/` with the tooling environment's Python (`../.venv/Scripts/python`
on Windows, `../.venv/bin/python` on Linux), shortened here to `python`.

## The three TOML files

| File | Where | Committed | Written by | Says |
|---|---|---|---|---|
| `local.toml` | repository root | no | each person, once per machine | where things are on this machine: interpreters, JDKs, PR_Risk_Main |
| `component.toml` | each component's folder | yes | whoever adds the component | what it needs (manager, Python, packages, Java) and what it offers (views, entry, coupling) |
| `experiments/<name>.toml` | `cf-study/experiments/` | yes | whoever runs a comparison | which model, method and dataset slice to run, with which settings |

When a pair runs they combine in this order:

1. The **experiment** names the model, its trained run, the method, its settings and the dataset slice.
2. Each **component.toml** says which manager builds its environment and which versions it needs.
3. **local.toml** says where those versions live on this machine. It can also change a component's
   manager on this machine only, for example `conda` on the laptop but `venv` on the server.

So nothing in a committed file depends on one person's folders, and the same experiment runs on any
machine whose `local.toml` is filled in.

## TOML in five minutes

TOML is a settings format made of keys, values and tables.

```toml
# A comment runs to the end of the line.
description = "a string, in double quotes"
limit = 50                          # a number
only_flagged = false                # true or false
entry = ["python", "explain.py"]    # an array

[env]                               # a table: every key below belongs to it, until the next header
manager = "venv"
python = "3.8"

[components."models/pr-hetero-gnn"] # a named table inside "components". Quote a name with a slash
python = "../PR_Risk_Main/.venv/Scripts/python.exe"

[[pairs]]                           # an array of tables: each [[pairs]] header starts a new entry
model = "_template"
params = { max_edits = 3, seed = 1 } # an inline table: a small table on one line

[[pairs]]
model = "pr-hetero-gnn"
```

Four mistakes cause most errors:

- **Backslashes.** In double quotes a backslash starts an escape, so `"C:\new"` holds a newline. Use
  forward slashes (`"C:/Python38/python.exe"`), which work on Windows too, or single quotes, which
  keep backslashes as they are (`'C:\Python38\python.exe'`).
- **Unquoted names.** `[components.models/pr-hetero-gnn]` is an error, because the slash needs quotes.
- **Multi-line inline tables.** `{ ... }` must stay on one line. Use a normal `[table]` for anything
  longer.
- **Repeated keys.** Defining the same key twice in one table is an error.

`python -m cfstudy check` reports a syntax error with its file and line, and checks every
`component.toml` and experiment file against what the harness expects.

## Adding a model

The example is made up. Say a model's repository asks for Python 3.8 and PyTorch 1.13 with CUDA 11.7,
and its preprocessing runs a Java 11 tool.

### 1. Make the folder

```bash
cp -r models/_template models/example-jit
```

Rename the model in `component.toml` (`description`) and in `api.py` (`info()` returns its name).

### 2. Bring in the model's code

- **Clone it into `upstream/`** (ignored by git) at a fixed commit, and write that commit in the
  README:

  ```bash
  git clone <repository URL> models/example-jit/upstream
  git -C models/example-jit/upstream checkout <commit>
  ```

- **Or commit a copy in `vendor/`**, with its LICENSE file, if the licence allows it and the code is
  small. Code without a licence must not be committed.

Keep our own changes outside that folder (in `api.py`, `train.py` or small patch files), so it is
clear what came from the authors.

### 3. Choose the manager

| Use | When |
|---|---|
| `venv` | the model needs only pip packages. Java, if needed, comes from a JDK you name in `local.toml` |
| `conda` | it needs non-Python packages from conda-forge (a JDK, a CUDA runtime), or a Python version that is not installed on the machine, because conda installs the interpreter too |
| `external` | its environment exists already elsewhere, like our model's (PR_Risk_Main's `.venv`) |
| `current` | it needs only the standard library |

### 4. Write the environment files

For `venv`, pin every version in `env/requirements.txt`. Older PyTorch wheels come from the PyTorch
index:

```
--extra-index-url https://download.pytorch.org/whl/cu117
torch==1.13.1+cu117
numpy==1.24.4
scikit-learn==1.3.2
```

For `conda`, write `env/environment.yml`. It can hold the interpreter and the JDK as well:

```yaml
name: cf-example-jit
channels:
  - conda-forge
dependencies:
  - python=3.8
  - openjdk=11
  - pip
  - pip:
      - -r requirements.txt
```

### 5. Fill in component.toml

```toml
description = "Example JIT model: commit-level, code tokens and metrics"

[env]
manager = "venv"                        # or "conda"
python = "3.8"                          # venv: the interpreter version
requirements = "env/requirements.txt"   # venv
# file = "env/environment.yml"          # conda
java = "11"                             # the JDK it needs

[model]
api = "api.py"
views = ["features"]                    # the views api.py offers (contract.md, Views)
```

### 6. Tell your machine where things are

With `venv`, name the interpreter and the JDK in `local.toml` at the repository root:

```toml
[python]
"3.8" = "C:/Users/<you>/AppData/Local/Programs/Python/Python38/python.exe"

[java]
"11" = "C:/Users/<you>/.sdkman/candidates/java/11.0.25-tem"
```

On Windows, `py -0p` lists the installed interpreters. SDKMAN keeps several JDKs side by side
(`sdk install java <version>`). With `conda`, none of this is needed, because the environment holds its
own interpreter and JDK.

### 7. Build and check the environment

```bash
python -m cfstudy env create models/example-jit --dry-run     # shows the commands
python -m cfstudy env create models/example-jit
python -m cfstudy env show models/example-jit                 # interpreter, JAVA_HOME, PYTHONPATH
python -m cfstudy exec models/example-jit -- python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -m cfstudy exec models/example-jit -- java -version
```

`exec` runs a command inside the component's environment, from the component's folder. So paths
inside the command are read from that folder, while a shell redirect (`>`) is read from where you typed
the command. To rebuild an environment, delete its folder (`.envs/model-example-jit/`) and create it
again.

When it works, save the exact versions next to the specification:

```bash
python -m cfstudy exec models/example-jit -- python -m pip freeze > models/example-jit/env/frozen-laptop.txt
```

### 8. Train

Write `train.py`, or the commands to run the authors' training, so the output lands in
`runs/models/example-jit/<run name>/`:

```bash
python -m cfstudy exec models/example-jit -- python train.py --out ../../runs/models/example-jit/apachejit-1
```

None of the candidate models ships trained weights, so every model is trained here. Write down the
dataset, the split and any setting you changed.

### 9. Write the adapter

`api.py` reads a run folder and the dataset's `instances.jsonl`, and answers `info`, `keys`,
`instance`, `predict` and, if edits can be mapped to code lines, `locate`
([contract.md](contract.md), The model side). Start from the template's `api.py`.

### 10. Check it

```bash
python -m cfstudy check
python -m cfstudy probe models/example-jit --dataset <dataset> --run runs/models/example-jit/apachejit-1
```

`probe` starts the model the way a method would reach it and scores a few instances. Compare those
scores with the model's own evaluation output before any method uses it. Our model has a `check.py`
that does this for a whole split ([pr-hetero-gnn](../models/pr-hetero-gnn/)).

## Adding a method

Steps 1 to 7 are the same, starting from `explainers/_template`. Then:

### Choose the coupling

| Coupling | The method runs in | Use it when |
|---|---|---|
| `protocol` | its own environment. The model runs as a server in the model's environment | the method needs only scores: search, mutation, rewriting. Any model with the right view works |
| `in-process` | the model's environment, with the model loaded in the same process | the method needs the model itself: gradients, or a mask trained through the model |

An `in-process` method's packages must also be installed in the model's environment. For a model
whose environment cfstudy built (`venv` or `conda`), install them into it:

```bash
python -m cfstudy exec models/<model> -- python -m pip install -r ../../explainers/<method>/env/requirements.txt
```

Our model uses PR_Risk_Main's own `.venv`. Do not install a method's packages there, because that
changes the main project's environment. When the first in-process method for our model is
shortlisted, give that pair a separate environment instead.

### Fill in component.toml

```toml
description = "Example search over edge removals"

[env]
manager = "venv"
python = "3.11"
requirements = "env/requirements.txt"

[explainer]
entry = ["python", "explain.py"]    # started with --spec <spec.json> added
view = "graph"                      # the one view it edits. The model must offer it
coupling = "protocol"
```

### Write explain_one

In `explain.py`, `explain_one(model, key, ctx)` returns `found`, `edits` and `final_score`
([contract.md](contract.md), The method side). Send candidates to `model.predict` in batches, take
every setting from `ctx.params`, and take the seed from `ctx.params["seed"]` when the method is random.

## Running a pair: the experiment file

```toml
name = "first-try"                  # outputs go to runs/experiments/first-try/
dataset = "prism-kafka"

[select]
split = "test"                      # train, val or test
limit = 20                          # the first 20 of them. Or keys = ["apache/kafka#4455"]

[[pairs]]
name = "gnn-edges"                  # default: <model>__<method>
model = "pr-hetero-gnn"
run = "{pr_risk_main}/study/outputs/gnn/S9/D/seed42"   # {name} is a [paths] entry of local.toml
explainer = "example-search"
params = { budget = 200, seed = 1 } # passed to the method as ctx.params
options = { device = "cpu" }        # passed to the model's load()
# coupling = "in-process"           # overrides the method's coupling for this pair
```

`run` is the trained model's folder, relative to `cf-study/` (usually `runs/models/<model>/<run>`).
A run outside the repository is written with a placeholder such as `{pr_risk_main}`, which each
machine's `local.toml` fills in, so the committed file never holds one person's folders.

```bash
python -m cfstudy run experiments/first-try.toml --dry-run   # the commands, without running
python -m cfstudy run experiments/first-try.toml
python -m cfstudy summary runs/experiments/first-try
```

A stopped run continues where it stopped. `--pair <name>` runs one pair, and `--force` deletes a pair's
records and starts it again. Each pair's folder holds `spec.json`, `explanations.jsonl`,
`explainer.log` (everything the method and the model printed) and `run.json`.

## When something goes wrong

| Message | What to do |
|---|---|
| the environment of X does not exist yet | `python -m cfstudy env create X` |
| no Python 3.8 is configured | add it under `[python]` in `local.toml`, or use `conda` |
| X needs Java 11 | add a JDK under `[java]` in `local.toml`, or `openjdk=11` in `environment.yml` |
| X runs in an environment that already exists | name its interpreter under `[components."X"]` in `local.toml` |
| ... exists already. Delete that folder | delete the environment's folder in `.envs/` to rebuild it |
| X edits the 'graph' view, which Y does not offer | pair the method with a model that offers that view |
| the model process stopped | read the pair's `explainer.log`, where the model's own error is |
| pip cannot find an old PyTorch version | add the PyTorch index line for its CUDA version, as in step 4 |
| a TOML error with a line number | see "TOML in five minutes" above |

## Before a component is used in a study run

- Its README says where the code came from (repository, commit, licence) and what we changed.
- Its environment files pin every version, and a frozen list from a working environment is saved.
- `python -m cfstudy check` passes.
- A model's scores through `probe` match its own evaluation. A method finishes a small pair on
  `_toy` or a slice of a real dataset.
