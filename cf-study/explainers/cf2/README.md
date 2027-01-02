# cf2: counterfactual and factual edge masks

CF² of Tan, Geng, Fu, Ge, Xu, Li and Zhang, "Learning and Evaluating Graph Neural Network Explanations
based on Counterfactual and Factual Reasoning" (WWW 2022), on our PR model. For one PR it learns a mask
over the graph's edges. The explanation is the set of edges that are, together:
- **sufficient:** the factual condition. The edges alone keep the prediction.
- **necessary:** the counterfactual condition. Removing them changes the prediction.
- **small.**

The counterfactual is the PR's graph without those edges.

| Component | Masks | State |
|---|---|---|
| `explainers/cf2` | every edge of the declared relations | the faithful version, compared with the other methods as "CF²" |
| `explainers/cf2-features` | edges, and each input of each node | our extension (Eq. 12 with the feature mask), reported separately: [its README](../cf2-features/README.md) |

Both run the same code in this folder. The version comes from the component's entry, so an experiment
cannot switch it by a parameter. Both need a model whose adapter offers `soft_forward`
([pr-hetero-gnn](../../models/pr-hetero-gnn/) does), and run in its process (`coupling = "in-process"`).

## Source

- **Paper:** `CF-Papers/CF2-2202.08816v3.pdf` (arXiv 2202.08816v3). Sections 4 and 5 give the objective, and
  section 6 gives PN, PS and FNS.
- **Code:** github.com/chrisjtan/gnn_cff, commit `9020e7485fc2ff579529b9f3abc3f580d5b06e00`
  (30 April 2022). It has **no licence**, so it was read as a reference and nothing was copied: this is our
  implementation.
  - The parts followed are the whole-graph explainer, `GraphExplainerEdge` and `ExplainModelGraph` in
    `models/explainer_models.py`.
  - Its settings are `arg_parse_exp_graph_mutag_0` in `utils/argument.py`.
  - Its relaxation is `utils/preprocessing/mutag_preprocessing_0.py` with the replaced DGL `graphconv.py`.
- **The paper against the code.**
  - The paper's objective has an edge mask and a feature mask (Eq. 12).
  - Its whole-graph experiments (Mutag0, NCI1) and the released whole-graph code use edge masks only.
  - Feature masks were run only on CiteSeer, a node-classification task, apart from edges.
  - So this faithful version masks edges only, and `cf2-features` adds the paper's feature mask.

## How it works

- **Masks.**
  - Each logical edge of the relations the model declares editable gets one mask value. This is the
    same edge set as [ofs-obs](../ofs-obs/): `info()["relations"]`.
  - As in the code, there is one parameter per stored direction (the code keeps one per ordered node
    pair). They start at normal(1, √2·√(2/2N)), where N counts every node of the PR's graph.
  - An edge's mask is the mean of its two directions' sigmoids, the code's (m + mᵀ)/2, and it weighs both
    directions.
- **Two passes per step,** through the adapter's `soft_forward`. The factual pass weighs every edge by its
  mask (A ⊙ M). The counterfactual pass weighs it by one minus its mask (A − A ⊙ M).
- **Loss:** size + λ·(α·relu(γ + t − p_factual) + (1 − α)·relu(γ + p_counterfactual − t)).
  - The size term sums the mask over every stored direction, as the code sums its symmetric masked
    adjacency.
  - t is the run's decision threshold.
- **Optimisation:** Adam (learning rate 0.05, no weight decay) for 500 steps. Only the masks learn; the
  model's weights take no gradient.
- **Explanation:** the edges whose mask ends above 0.5. They are then scored through the model's real
  edits, in one predict call:
  - **found (PN for this PR):** removing them (`drop_edge`) brings the score below t;
  - **ps (PS for this PR):** keeping only them, by dropping every other declared edge, keeps the score at
    or above t.

  An empty explanation is not found.

## Settings

Per pair in the experiment file (`params = { ... }`). Unknown parameters fail.

| Parameter | The code (whole-graph) | Here | Meaning |
|---|---|---|---|
| `lam` | 1000 | 20000, chosen on validation PRs (below) | weight of the two losses against the size term |
| `alp` | 0.6 | 0.6 | sufficiency (factual) against necessity (counterfactual) |
| `gam` | 0.5 | 0.5 | the margin of both losses |
| `lr` | 0.05 | 0.05 | Adam's learning rate |
| `epochs` | 500 | 500 | optimisation steps per PR |
| `mask_thresh` | 0.5 | 0.5 | a mask above it puts its edge in the explanation |
| `seed` | none (torch's global state) | 0 | with the PR's key, the starting masks, so a resumed run repeats them |

## Fidelity

| What differs from the code | Why | Version |
|---|---|---|
| Masks are over the typed logical edges the adapter declares, with each edge's two directions tied, not over every node pair of one homogeneous graph | our model is heterogeneous, with no single adjacency matrix. RACE's CF2-hetero baseline masks the typed graph per relation as well | both |
| Soft edits go through `soft_forward`, whose mean divides by the kept weight, not through edge weights on a complete graph | the code's base model normalises by a degree that is the same for every node, so a weight of 0 is a removed edge. Our model averages its messages, and dividing by the kept weight keeps "0 is removed" exact at every 0/1 mask (decision D2, checked against `drop_edge` in the adapter's `check.py`). PyG's own mask would not | both |
| The decision boundary in both losses is the run's threshold, not 0.5 | our model's label flips at its tuned threshold (0.5804 for `E_kafka` seed 42) | both |
| For a PR that is not flagged, both losses turn round | the code explains positive predictions only. The harness explains flagged PRs unless `only_flagged = false` | both |
| Every flagged PR is explained, not only those predicted and labelled positive, and with no cap of 200 | the same PRs as the other methods. Labels are joined when scoring, so a true-positive subset can be reported | both |
| λ is chosen on validation PRs, by FNS over {20, 100, 500, 1000, 5000} | the paper set λ per dataset by hand (20 to 1000), with no rule that can be repeated (decision D3) | both |
| PN and PS are checked by the model's real edits through `predict`, not by a masked forward pass | the harness's edits are the reference for every method. The two agree at 0/1 masks | both |

## Environment

None of its own: an in-process method runs in the model's environment (PR_Risk_Main's, through
`local.toml`), which has PyTorch and PyG. The model runs on the CPU, the adapter's default, because on
these small graphs the CPU is faster than the laptop's GPU (about 24 ms against 43 ms per step).

## Run

From `cf-study/`:

```bash
python -m cfstudy exec models/pr-hetero-gnn -- python ../../explainers/cf2/check.py   # the toy checks
python -m cfstudy run experiments/cf2-kafka-smoke.toml                              # the first 30 test PRs
python -m cfstudy summary runs/experiments/cf2-kafka-smoke
```

`check.py` runs the method on a toy graph and checks:
- the loss against hand values and the code's formula;
- that the deciding edge is the explanation;
- seeds;
- the faithful version's fixed outputs.

## Records

Besides the harness's fields (`key`, `original_score`, `found`, `edits`, `final_score`, `calls`,
`scored`, `seconds`, `locations`):

| Field | Meaning |
|---|---|
| `version` | `faithful`, or `features` for cf2-features |
| `found` | PN for this PR: removing the explanation brings the score below the threshold |
| `edits`, `final_score` | the explanation's removal (one `drop_edge` per logical edge) and the score after it |
| `ps`, `ps_score` | PS for this PR: keeping only the explanation keeps the score at or above the threshold |
| `size`, `size_edges`, `empty` | edits in the explanation, logical edges among them, and whether none was kept |
| `edge_masks`, `families` | the kept edges' final mask values, and how many per relation |
| `domain_edges` | logical edges the masks covered |
| `loss` | the last step's size term, both losses, the total, and the factual and counterfactual probabilities |
| `forward_passes`, `optimise_seconds` | two soft passes per step. `calls` and `scored` count only the final check |
| `settings`, `instance_seed`, `relaxation` | as run |

**PN, PS and FNS** over a run, as in the paper (section 6): PN is the share of explained PRs found, PS
the share with `ps`, and FNS their harmonic mean. `cf2_domain.measures(records)` computes them over the
explained records. PN equals the harness's validity.

## Choosing λ

Decision D3. Each λ was tried on the first 150 validation PRs of the Kafka development model, 69 of them
flagged (`experiments/cf2-kafka-tune.toml`, 14 December 2026). The λ with the highest FNS is kept, and a
tie goes to the smaller median explanation. The best of the first grid was at its top, 5000, so the grid
was extended once, with 20000 and 100000, as the plan says.

| λ | PN | PS | FNS | median edges | median share of the PR's edges | empty |
|---|---|---|---|---|---|---|
| 20 | 0.01 | 0.68 | 0.03 | 0 | 0 | 67 of 69 |
| 100 | 0.16 | 0.88 | 0.27 | 1 | | 17 |
| 500 | 0.23 | 0.99 | 0.38 | 2 | 0.03 | 0 |
| 1000 | 0.25 | 1.0 | 0.40 | 3 | 0.04 | 0 |
| 5000 | 0.30 | 1.0 | 0.47 | 8 | 0.10 | 0 |
| **20000** | **0.33** | **1.0** | **0.50** | **13** | **0.20** | 0 |
| 100000 | 0.33 | 1.0 | 0.50 | 17 | 0.27 | 0 |

**λ 20000 is kept.** It ties with 100000 on FNS and has the smaller explanation.
- **Why FNS climbs with λ.** FNS has no size term. With PS at 1.0, PN grows as the explanation does, so
  a larger λ buys more flips with larger explanations, until it levels off at 0.50.
- **What gets added.** The added edges are mostly more commit links and author-to-commit links.
- **The paper is similar.** Its whole-graph explanations were large too, about half of a molecule's
  edges (its Table 5).

For [jitgnn](../../models/jitgnn/) the same rule also gave 20000, on 70 flagged validation commits.

## On the Kafka development model

Test run, 14 December 2026 (`experiments/cf2-kafka-dev.toml`): every Kafka test PR, 313 of them flagged,
λ 20000.
- **Measures:** PN 0.32 (101 of 313), PS 1.0, FNS 0.49. One error: `apache/kafka#13247` has no graph.
- **Explanation size:** a median 11 edges, 26% of a PR's edges (8 for those that flip). Removing them
  lowers the score by a median 0.041.
- **Which edges:**
  - the PR's author link, in 309 of the 313 explanations;
  - the rest: author-to-commit links (2,719 over the run), commit links (1,977), and file-to-commit links
    46 times.
- **Time:** about 16.5 s per flagged PR, 90 minutes in all.
- **Against OBS/OFS** on the same PRs (k 5, eta 2000):
  - OBS/OFS flips 79 PRs, cf2 101, and both flip 76;
  - where both flip, OBS/OFS needs a median 1 edit against cf2's 7, and is smaller on all 76.

Smoke run, 14 December 2026: `E_kafka/full/seed42`, the first 30 test PRs, of which 10 are flagged, λ 1000.
- **Measures:** PN 0.6 (6 of 10 flipped), PS 1.0, FNS 0.75. No errors.
- **Explanation size:** 2 or 3 logical edges, out of 11 to 119.
- **What the explanations remove:**
  - every time, the PR's link to its author and its link to one commit (two commits once);
  - in 6 of the 10, also an author's link to a commit.
- **Margins:** the score falls by 0.016 to 0.13. Keeping only those edges keeps the score where it was.
- **Masks:** the kept edges' masks end between 0.97 and 0.999, well clear of the 0.5 cut.
- **Time:** about 17 s per flagged PR on the laptop CPU, so all 313 flagged test PRs take about
  90 minutes.

These are relationships a PR author cannot change, and none lands on code lines: the model leans on its
PR, author and commit nodes rather than on the files (the adapter's README).
