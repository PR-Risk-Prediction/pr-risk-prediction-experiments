# Comparing factual graph attributions

[KernelSHAP](../kernel-shap/) and [LIME](../lime/) answer which inputs influence the model's
defect probability. Neither searches for a prediction flip. They use the same players and
score batches through the graph protocol. They require no model imports, weights or gradients.

## Graph contract

- The model declares `relations` through `info()` and provides `nodes`, `feature_units` and
  `edge_lists` through `instance(key, "graph", detail="full")`. It must support `mask_feature`
  and `drop_edge` in combination and return one probability per edit set.
- A player named `node_type.unit` covers all nodes of that type. The adapter supplies its
  `kind` and `group` and defines the mask value. Each embedding counts as one input.
- A player named `src,relation,dst` covers a whole declared family (kind `graph`, group
  `relations`). The adapter removes reverse edges. We use original main-store indices and
  send only one direction of each mirrored pair. Unlisted stores and other inputs stay fixed.
- The adapter should list the same units and families for every PR, including empty ones.
  A zero in a sampled row applies all of that player's edits. A one leaves it alone.
  A combination that is drawn again is not scored again, because its score does not change.
  We sample only columns with edits, in name order, so empty players cannot pick up noise.
  They retain a zero in the complete output schema and count in the averages. A PR with no
  editable players needs no fit and records zero samples. An editable player that happens to
  have no effect still goes through the library. We keep any estimation error visible.

## Kafka preparation

Run commands from `cf-study/` with the tooling Python. Follow [setup](../../docs/setup.md)
and the [adapter guide](../../models/pr-hetero-gnn/README.md) for `local.toml`. Set
`[paths] pr_risk_main`, the external model Python under `[components."models/pr-hetero-gnn"]`
and, if tooling uses a different version, the Python 3.13 interpreter under `[python]`.

```bash
python -m cfstudy env create explainers/kernel-shap
python -m cfstudy env create explainers/lime
python -m cfstudy check
python -m cfstudy exec datasets/prism-kafka -- python prepare.py
```

Obtain the trained folder `study/outputs/gnn/E_kafka/full/seed42` and its graphs
`study/graphs/kafka_E` from the model owner. Replace the placeholder with an absolute path.

```bash
python -m cfstudy exec models/pr-hetero-gnn -- python check.py --run "<absolute run folder>" --limit 20
```

Check that the adapter prints the correct graph folder, threshold 0.5804 and all PASS.
When a copied checkpoint's graph path is unavailable, the adapter can fall back to `kafka_S9`.
In that case pass `--graph-dir "<absolute kafka_E folder>"` to the check and set
`options = { graph_dir = "<absolute kafka_E folder>" }` under **both** pairs in local copies of
the experiments. Only `run` expands the `{pr_risk_main}` placeholder. Keep machine paths out of git.

## Smoke and reporting

```bash
python -m cfstudy run experiments/attribution-kafka-smoke.toml
python -m explainers._attribution.aggregate runs/experiments/attribution-kafka-smoke
```

The smoke selects the first 30 test rows. Both pairs set `only_flagged = false`. For each
successful PR, `explanations.jsonl` records the original score as `full_value` and `final_score`,
the all-absent score as `base_value`, the full `players` metadata, ordered `active_players`,
signed `attributions`, `samples`, `seed`, `batch_size`, and harness costs (`calls`, `scored`,
`seconds`). The seed restarts for each key so a resumed run follows the same sampling procedure.
`found=false` and `edits=[]` keep the harness contract. Ignore counterfactual summary metrics.

The report command accepts an experiment, a pair folder or an `explanations.jsonl` file.
It writes `attributions.csv` and `attributions.md` beside the records or under `--out DIR`.
It keeps pairs separate. Within each pair it reports all successful PRs, flagged PRs
(original score at or above the record threshold), and unflagged PRs. Empty strata have no rows.
The CSV gives each player's mean absolute and signed attribution, sample count, overall rank
and ranks within its kind and group for that stratum. Rank 1 has the largest mean absolute
value, with names breaking ties. The Markdown table shows the top five per stratum and counts
excluded errors and skips. Inspect failures and compare covered keys before comparing methods.

Check SHAP additivity per PR and inspect LIME fit scores. The empty PR similarity relation
should be zero. With the two-layer PR-only readout, file-to-file links should have no influence.
Earlier experiments suggest small file embedding effects and high ranks for PR text and author
history. Record disagreements, including sampling noise. A single-input ablation and an average
over many combinations can give different results.

## Before scaling up

Use a fresh smoke run. Divide each pair's `run.json` wall time by its completed PR count, then
multiply by the planned number of PRs and sum both estimates. Report these times before starting
a longer run. The [test configuration](../../experiments/attribution-kafka.toml) selects all
880 test rows by default. The adapter documents 879 evaluated Kafka test graphs. Verify key
coverage once the graphs arrive and report any unavailable PRs. Set a smaller `limit` under
`[select]` if the timing warrants it. The study operator starts the long run.

## Tests

From the repository root run
`python -m pytest cf-study/tests/test_attribution.py cf-study/tests/test_attribution_runner.py`.
The first file needs only the tooling environment. The second uses the component environments
when present and a separate mock classifier. It checks known contributions and resuming with
the same seed without any trained model.
