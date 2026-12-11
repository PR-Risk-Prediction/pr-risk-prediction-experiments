# _template (model)

A working toy model to copy when adding a defect model. It is a logistic regression on five change
metrics of the `_toy` dataset, so it runs anywhere with the standard library.

## Files

| File | Role |
|---|---|
| `component.toml` | the environment and what the model offers (`api`, `views`) |
| `env/requirements.txt`, `env/environment.yml` | the packages, for the venv or the conda manager |
| `api.py` | the adapter the harness serves: `load()` and the handler's five methods |
| `train.py` | trains the model and writes a run folder to `runs/models/_template/<run>/` |

## Try it (from `cf-study/`)

```bash
python -m cfstudy env create models/_template
python -m cfstudy env create explainers/_template
python -m cfstudy exec models/_template -- python train.py
python -m cfstudy probe models/_template --dataset _toy --run runs/models/_template/toy
python -m cfstudy run experiments/smoke.toml
python -m cfstudy summary runs/experiments/smoke
```

## Adding a real model

[docs/setup.md](../../docs/setup.md) walks through every step with examples. In short:

1. Copy this folder to `models/<name>/`. Use a short lower-case name with hyphens.
2. Pin its environment in `env/`: the Python version, PyTorch and CUDA wheels, and `java` if it needs
   a JDK. Old code often needs an old PyTorch. Check that the version supports our GPUs, and write
   down every version you had to change.
3. Put the model's own code in the folder, or point to it, with its licence and the commit you used.
4. Write `train.py` (or the commands to train it) so its output lands in `runs/models/<name>/<run>/`.
5. Write `api.py`: `load()` reads a run folder and `instances.jsonl`, and the handler answers `info`,
   `keys`, `instance`, `predict` and, if edits can be mapped to code, `locate`.
6. Run `python -m cfstudy check`, then `probe`, and compare its scores with the model's own
   evaluation output before any explainer uses it.
7. Write the README: where the code came from, how to train, what each view means, and known gaps.
