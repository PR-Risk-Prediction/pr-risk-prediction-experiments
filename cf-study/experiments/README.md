# Experiments

An experiment file names a dataset slice and the model and method pairs to run on it:

```toml
name = "smoke"                    # the output folder: runs/experiments/<name>/
dataset = "_toy"

[select]                          # optional: split, keys, where or limit
split = "test"
limit = 50
# where = { project = "kafka" }   # only instances with these fields, for a dataset of several projects

[[pairs]]
name = "toy-greedy"               # default: <model>__<explainer>
model = "_template"
run = "runs/models/_template/toy" # the trained model, relative to cf-study/, or "{pr_risk_main}/..."
explainer = "_template"
params = { max_edits = 3, seed = 1 }      # for the method
options = {}                      # for the model
# where = { project = "kafka" }   # this pair takes only these of the selected instances
# coupling = "in-process"         # overrides the method's own coupling
```

```bash
python -m cfstudy run experiments/<file>.toml --dry-run       # what would run
python -m cfstudy run experiments/<file>.toml                 # run every pair
python -m cfstudy run experiments/<file>.toml --pair <name>   # one pair
python -m cfstudy summary runs/experiments/<name>
```

A `{name}` in `run` is filled from `[paths]` in `local.toml`, for runs kept outside this repository.
A pair that is interrupted continues where it stopped. `--force` deletes a pair's records and starts
it again.

| File | What it runs |
|---|---|
| [smoke.toml](smoke.toml) | the toy model with the toy method, in both couplings |
| [kg-commit-smoke.toml](kg-commit-smoke.toml) | OFS/OBS, KernelSHAP, LIME and the token edits on 30 Kafka commits of KG-Commit |
| [kg-commit-real-fix.toml](kg-commit-real-fix.toml) | the real-fix test on KG-Commit, one pair per project ([given-edits](../explainers/given-edits/)) |
| [kg-commit-ofs-obs.toml](kg-commit-ofs-obs.toml) | OFS and OBS on KG-Commit's 1,470 flagged commits with a known fix, five runs as in the paper |
| [kg-commit-mlm.toml](kg-commit-mlm.toml) | the token edits on the same commits, one pair per project. The long one |
| [kg-commit-attribution.toml](kg-commit-attribution.toml) | KernelSHAP and LIME on the same commits |
| [jitgnn-smoke.toml](jitgnn-smoke.toml) | the real-fix test, OFS/OBS, CF², CFExplainer, KernelSHAP, LIME and the token edits on six Kafka commits of JITGNN |
| [jitgnn-real-fix.toml](jitgnn-real-fix.toml) | the real-fix test on JITGNN, on the 763 commits with a known fix that it has not seen in training |
| [jitgnn-cf2-tune.toml](jitgnn-cf2-tune.toml) | CF² with seven lambdas on 70 validation commits of JITGNN |
| [jitgnn-ofs-obs.toml](jitgnn-ofs-obs.toml), [jitgnn-edge-masks.toml](jitgnn-edge-masks.toml), [jitgnn-attribution.toml](jitgnn-attribution.toml), [jitgnn-mlm.toml](jitgnn-mlm.toml) | OFS/OBS (five runs), CF² and CFExplainer, KernelSHAP and LIME, and the token edits on the 486 of them that JITGNN flags |
| [prrisk-smoke.toml](prrisk-smoke.toml) | every tested method on 30 test PRs of the six-repository model (config E, seed 42), on the server |
| [ofs-obs-prrisk.toml](ofs-obs-prrisk.toml), [cf2-prrisk.toml](cf2-prrisk.toml), [cfexplainer-prrisk.toml](cfexplainer-prrisk.toml), [mlm-prrisk.toml](mlm-prrisk.toml), [attribution-prrisk.toml](attribution-prrisk.toml) | the same methods on every test PR of that model, with the Kafka development settings |
