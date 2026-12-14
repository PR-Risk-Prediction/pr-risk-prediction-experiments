# cf2-features: CF² with the paper's feature mask (our extension)

The edge masks of [cf2](../cf2/), plus the feature mask F of the paper's Eq. 12, learned together in one
objective. This is our extension, reported apart from CF². "CF²" in the comparison with other methods
means the faithful [cf2](../cf2/).

- **Why.**
  - The paper's objective has a feature mask, but its whole-graph code and experiments use edges only.
  - Our model reads its PR, author and commit inputs more than its files (the adapter's README). Masks
    over the inputs show what drives a prediction.
- **The same code.** The entry is `../cf2/explain.py --features`, so the version comes from the
  component. The settings, the environment, the run commands and the edge part of the records are as
  in [cf2's README](../cf2/README.md).

## What it adds

- **Units.** One mask per input unit of each node, as the adapter's `feature_units` lists them:
  - each numeric column, such as the author's `prior_bug_rate` or the PR's `total_churn`;
  - each whole embedding: the PR's text, a commit's message, a file's code.
- **Groups are labels only.** Each unit carries its feature group and a process or code label. These are
  used only for reporting, and never tie masks together (decision D4).
- **Masks.** A sigmoid of a parameter, initialised normal(1, √2·√(2/(N + U))), as the code's feature
  explainer does. N counts the PR graph's nodes, and U the units of that node type.
- **The two passes.**
  - The factual pass multiplies each input by its mask (X ⊙ F).
  - The counterfactual pass multiplies it by one minus its mask (X − X ⊙ F, Eq. 3 and 4).
  - A masked input goes to 0 in the model's input space. That is the training mean of a numeric
    column, which is z-scored, and the encoding of empty text for an embedding.
- **Size term.** ‖M‖₁ + ‖F‖₁ (Eq. 12): the edge mask as in cf2, plus every input mask.
- **Explanation.** The edges and the inputs whose mask ends above 0.5. They are checked by the model's
  real edits, `drop_edge` and `mask_feature`:
  - **found (PN):** removing them flips the PR;
  - **ps (PS):** keeping only them does not flip it. Every other declared edge is dropped and every
    other input set to its mean.

## Fidelity

The edge rows of [cf2's fidelity table](../cf2/README.md#fidelity) hold here too. The extension adds:

| What differs | Why |
|---|---|
| Edges and inputs in one objective, as in Eq. 12 | the paper ran feature explanations only for node classification, and apart from edges |
| One mask per named input. An embedding (768 values) is one unit, not one per dimension | a single embedding dimension means nothing to a reader, and 768 masks per node would swamp the size term (decision D1) |
| The size term is the L1 norm of the mask, as in the paper | the code's feature explainer, written for node classification, uses the L2 norm of the masked features instead |
| A masked input is 0 in the model's input space: the training mean, or empty text | the paper's X − X ⊙ F, with X as the model reads it |
| Every input of every node can be masked, process inputs included | true to what the model reads (decision D4). Each unit's group allows splitting the results |

## Records

Besides cf2's fields:

| Field | Meaning |
|---|---|
| `size` | edges and inputs in the explanation (`size_edges` + `size_features`) |
| `edits` | the removal: `drop_edge` per logical edge and `mask_feature` per input |
| `size_features`, `inputs` | inputs in the explanation, each with its node type, node, unit, group, kind and final mask |
| `kinds` | inputs per kind (process or code) |
| `domain_inputs` | input masks learned (nodes times units) |

## Choosing λ

As for cf2 (decision D3), on the same 69 flagged validation PRs (`experiments/cf2-kafka-tune.toml`):

| λ | PN | PS | FNS | median size (edges + inputs) |
|---|---|---|---|---|
| 20 | 0.32 | 0.23 | 0.27 | 1 (0 + 1) |
| 100 | 1.0 | 0.96 | 0.98 | 4 (1 + 3) |
| **500** | **1.0** | **1.0** | **1.0** | **11 (2 + 9)** |
| 1000 | 1.0 | 1.0 | 1.0 | 15 (3 + 12) |
| 5000 | 1.0 | 1.0 | 1.0 | 29 (7 + 22) |

**λ 500 is kept.** It ties with 1000 and 5000 on FNS, and has the smallest explanation of the three.
The best was not at the top of the grid, so the grid was not extended for this version.

## On the Kafka development model

Test run, 14 December 2026 (`experiments/cf2-kafka-dev.toml`): every Kafka test PR, 313 of them flagged,
λ 500.
- **Measures:** PN 1.0 (313 of 313), PS 1.0, FNS 1.0. One error: `apache/kafka#13247` has no graph.
- **Explanation size:** a median 2 edges and 8 inputs. Removing them lowers the score by a median 0.168.
- **Which edges:** the author link in 305 explanations, a commit link in 252.
- **Which inputs:**
  - by kind: 1,603 process inputs against 1,138 code inputs;
  - by node: 2,045 on PR nodes, 692 on author nodes, 4 on commit nodes, and none on file nodes.
- **Kept most often:** the PR text embedding (in all 313), `test_inclusion` (307), `bug_fix` (186),
  `total_churn` (176), `test_churn` (168) and the author's `prior_bug_rate` (164).
- **Time:** about 18.5 s per flagged PR, 101 minutes in all.

Smoke run, 14 December 2026: the same 10 flagged PRs as cf2's smoke, λ 1000 (untuned).
- **Measures:** PN 1.0 (all 10 flipped), PS 1.0, FNS 1.0. No errors. About 18 s per PR.
- **Explanation size:** 2 or 3 edges (cf2's own), and 8 to 17 inputs out of 77 to 374. The score falls
  by 0.12 to 0.19.
- **Where the kept inputs sit:** 63 on PR nodes, 57 on author nodes, 4 on commit nodes, and none on file
  nodes.
- **By group:**
  - process: author history 50, assembly timing 12, PR text measures 9, bug-fix intent 6, and the PR text
    embedding 10 (in every PR);
  - code: tests 19, size 17, change shape 1.

  That makes 87 process inputs against 37 code inputs.
- **Kept most often:** the author's `is_first_pr` and `prior_bug_rate`, and the PR's `test_inclusion` and
  text embedding.

So the flips come mostly from process inputs, the author's history and the PR's text, which the
supervisors' concern anticipated. No file input is ever kept.
