# _template (explainer)

A working toy method to copy when adding a counterfactual method. It searches greedily over the
`features` view: each round it tries every single-feature change, keeps the best, and stops when the
prediction flips.

## Files

| File | Role |
|---|---|
| `component.toml` | the environment, the command (`entry`), the view it edits and the coupling |
| `env/requirements.txt` | the method's packages |
| `explain.py` | `explain_one(model, key, ctx)`, handed to `run_explainer` |

## Adding a real method

[docs/setup.md](../../docs/setup.md) walks through every step with examples. In short:

1. Copy this folder to `explainers/<name>/`.
2. Decide the coupling.
   - `protocol` (the default) if the method needs only scores. The model runs as a server in its
     own environment, so any model with the right view works, whatever its Python, PyTorch or Java.
   - `in-process` if the method needs the model itself, such as gradients or masks learned through
     the model. The method then runs inside the model's environment, so its packages must be
     installed there too. It reaches the model's own objects through `model.handler`. Such a method
     needs a small adapter for each model it supports.
3. Set `view` to the one view the method edits (docs/contract.md, Views).
4. Write `explain_one`. It returns `found`, `edits` and `final_score`. Use `ctx.params` for settings,
   including a `seed` when the method is random. Send candidates to `model.predict` in batches,
   because each call has a fixed cost when the model runs as a server.
5. Add the method to an experiment file and run it on `_toy` or a small slice of a real dataset first.
6. Write the README: the paper, where the code came from, what you changed, and the settings used.
