# Environments

Each model and each method gets its own environment, because their requirements clash. Older JIT
models were released with PyTorch 1.x and old Python versions, newer ones with PyTorch 2.x. Our GNN needs
CUDA PyTorch with PyTorch Geometric. Graph builders such as Joern need a particular JDK. One shared
environment cannot hold all of them, and an upgrade made for one component would quietly change
another.

The harness ([cfstudy/envs.py](../cfstudy/envs.py)) builds the environments and starts every process
with the right interpreter, `PATH`, `JAVA_HOME` and `PYTHONPATH`. Nothing has to be activated by hand,
and the same commands work on Windows and Linux. [setup.md](setup.md) is the step-by-step version.

## Managers

A component chooses its manager in the `[env]` table of its `component.toml`. On one machine,
`local.toml` can override that choice for a component.

| Manager | Builds | Use it when |
|---|---|---|
| `venv` | `python -m venv` with the interpreter of the component's `python` version, then `pip install -r requirements` | the component needs only Python packages. The default |
| `conda` | `conda env create` (or mamba, or micromamba) from `environment.yml` | it needs a JDK, a particular CUDA runtime or other non-Python packages from conda-forge |
| `external` | nothing: uses an interpreter named in `local.toml` | the environment exists elsewhere already, like PR_Risk_Main's `.venv` for our model |
| `current` | nothing: uses the interpreter running cfstudy | the component needs only the standard library, like the dataset scripts |

```bash
python -m cfstudy env create models/<name>      # build it (prints each step)
python -m cfstudy env create models/<name> --dry-run
python -m cfstudy env show models/<name>        # interpreter, prefix, JAVA_HOME, PYTHONPATH
python -m cfstudy exec models/<name> -- python train.py --help
```

Environments are created under `.envs/<kind>-<name>/` at the repository root, or wherever
`[paths] envs` in `local.toml` points. To rebuild one, delete its folder and create it again.

## Machine settings: local.toml

`local.toml` (copied from `local.example.toml`, ignored by git) says where things are on this machine:

- `[paths]` holds the PR_Risk_Main checkout and the environments folder.
- `[python]` lists interpreters by version, for `venv` components whose version differs from the one
  running cfstudy. On Windows, `py -0p` lists the installed ones.
- `[java]` lists JDK folders by major version.
- `[tools]` names the conda executable.
- `[env_vars]` adds variables for every component, such as a model cache on a bigger drive.
- `[components."models/<name>"]` holds one component's settings: its interpreter for `external`, a
  `manager` override, and its own `env_vars`.

Secrets such as API keys and database URIs stay in the shell's environment. Components inherit them,
and they never land in a file.

## Java

A component that needs a JDK sets `java = "<major version>"` in `[env]`. The JDK comes from one of two
places:

1. **The conda environment.** Add `openjdk=<version>` to `environment.yml`. The harness finds the JDK
   inside the environment and sets `JAVA_HOME` to it.
2. **A JDK folder named in local.toml**, under `[java]`, for `venv` and `external` components. SDKMAN
   (`sdk install java <version>`) keeps several JDKs side by side, and on Linux an unpacked Temurin
   archive in the home folder works too.

The harness then puts `$JAVA_HOME/bin` first on `PATH`, so `java` is the right one for that component
only.

## PyTorch and CUDA

Pin exact versions in `requirements.txt`, with the wheel index for the CUDA build:

```
--extra-index-url https://download.pytorch.org/whl/cu118
torch==2.0.1+cu118
```

Old PyTorch builds may not support our GPUs. After creating an environment, check
`torch.cuda.get_arch_list()` and run a small forward pass on the GPU. If a model only runs with a newer
PyTorch than its authors used, write the change in the component's README, because it is a deviation
from the original.

After an environment works, save its exact versions next to its specification, so a run can be traced
back:

```bash
python -m cfstudy exec models/<name> -- python -m pip freeze > models/<name>/env/frozen-<machine>.txt
```

## Machines

| | Laptop (Windows) | Department server (Linux, shared) |
|---|---|---|
| Python | several versions installed | system Python 3.12 only |
| conda | Anaconda is installed | none |
| Docker | Docker Desktop | installed, but our account cannot use it |
| Java | SDKMAN JDKs | none checked yet |
| GPU | 4 GB, small runs only | 16 GB, often busy: run `nvidia-smi` first |
| limits | 8 GB of RAM and little free disk. Close other programs before training | disk nearly full, shared with other groups |

What this means:

- `venv` with Python 3.12 works on both machines. Any other Python version on the server needs a
  user-space interpreter first (for example `uv` or micromamba installed in the home folder). Nothing
  like that is set up yet, so ask before installing anything on the shared server.
- `conda` components run on the laptop now, and on the server only after a user-space conda exists
  there.
- Docker is not part of the harness. A component may keep an `env/Dockerfile` for its own use, but the
  runner cannot start it. If a component can only run in Docker, add a `docker` manager to
  `cfstudy/envs.py` then.
- Large environments (CUDA PyTorch takes several GB) should go on a drive with space
  (`[paths] envs`). Run `python -m pip cache purge` afterwards to get the download space back.
