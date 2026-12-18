# From a winning structure to cf-study

The point of this area is a model we can explain. When a structure wins under the rule
([protocol.md](protocol.md)), it goes to [cf-study](../../cf-study/) as a model there, and the
counterfactual (CF) methods run on it.

## What cf-study needs from a model

A cf-study model is a folder in `cf-study/models/` with an `api.py`
([cf-study/docs/contract.md](../../cf-study/docs/contract.md)). The adapter:

1. loads a trained run;
2. lists the PRs (`keys`) and describes one (`instance`) in the views the model offers. A view is what a CF
   method may edit: `graph` (edges), `code` (the changed files), `text` (title and description), or new
   ones;
3. scores a PR after a list of edits (`predict`). This is where the model's representation is rebuilt from
   the edited input;
4. says where an edit lands in the code (`locate`), so explanations can be scored against the damaged lines.

[models/pr-hetero-gnn](../../cf-study/models/pr-hetero-gnn/) is the worked example. Its `code` view
re-diffs and re-embeds an edited file.

## Why this area keeps that possible

| cf-study needs | model-study already has |
|---|---|
| the trained model | the run folder: weights, `run.json` with the params and seed |
| its inputs for any PR | the export (every PR's files in both versions) and the builder that made the representation |
| the same PRs and labels | the slice, keyed like cf-study's instances (`owner/repo#n`) |
| the decision threshold | chosen on validation by best MCC, written to `scores/summary.json` |

The one rule that matters for CF: the builder must be callable on a single edited PR. Write the core of a
builder as a function from one PR's files (bytes) to its structure, as PR_Risk_Main's `code_nodes_for_file`
is. Then the corpus build and the cf-study adapter call the same function, and they cannot drift apart.

## Steps when a structure wins

1. Freeze it. Run the test phase once and record the numbers.
2. Add `cf-study/models/<name>/` with an `api.py` that loads the run, and a `check.py` that reloads it and
   matches the stored predictions (as `pr-hetero-gnn/check.py` does).
3. Prepare the cf-study dataset for the same PRs. The keys are already the same.
4. Choose the CF methods that fit its views. Graph methods need typed edges. Code-edit methods need a code
   view, and a model that reads code (the code-input check).
