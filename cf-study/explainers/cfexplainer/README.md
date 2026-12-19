# cfexplainer: counterfactual edge masks for GNN defect models

CFExplainer of Chu, Wan, Li, Wu, Zhang, Sui, Xu and Jin, "Graph Neural Networks for Vulnerability
Detection: A Counterfactual Explanation" (ACM SIGSOFT ISSTA 2024, arXiv:2404.15687), adapted to our
heterogeneous PR risk model.

For one PR, it freezes the GNN and learns a continuous edge mask weight in `(0, 1)` for every logical
edge of the model's declared editable relations (`info()["relations"]`), then drops the lowest-weight
edges to flip the prediction across the decision threshold.

Requires a model adapter that offers `soft_forward` and `graph_data` (such as
[pr-hetero-gnn](../../models/pr-hetero-gnn/)), and runs inside the model's process
(`coupling = "in-process"`).

## Source

- **Paper:** Zhaoyang Chu et al., *Graph Neural Networks for Vulnerability Detection: A Counterfactual
  Explanation*, ISSTA 2024, DOI `10.1145/3650212.3652136` (arXiv:2404.15687). Sections 3.1–3.3 give
  the edge mask relaxation, loss function (Eq. 12–14), and explanation extraction; Section 4.3.2 gives
  the optimisation defaults.
- **Reference code:** `https://github.com/Zhaoyang-Chu/counterfactual-vulnerability-detection`
  (Apache-2.0). Read as a reference only; this is our own clean implementation for `cf-study`'s typed
  graph contract and `soft_forward` interface.

## How it works and what was adapted

- **Typed logical edges:** Each logical relationship declared in `info()["relations"]` gets one shared
  learnable parameter, applied to both its forward and reverse (or mirrored) stored directions in
  `soft_forward`. This matches the exact edge domain used by [cf2](../cf2/) and [ofs-obs](../ofs-obs/).
- **Objective (Eq. 12–14):**
  - `L_pred = P(risky | masked graph)` for a flagged PR (or `1 - P(risky)` if unflagged).
  - `L_dist = BCE(sigmoid(m), 1)`, penalising dropped edges.
  - `L = alpha * L_pred + (1 - alpha) * L_dist`.
- **Optimisation:** Adam (`lr = 0.05`, `epochs = 800` by default). Only the edge mask parameters receive
  gradients; the GNN weights remain frozen.
- **Discrete extraction (adaptation from Sec. 3.3):** Chu et al. take a fixed top `K_M = 8` lowest-mask
  edges. Here we rank edges from lowest mask weight to highest, score prefixes `k = 1..max_edits` in one
  batched `model.predict()` call, and return the **smallest** prefix `k` that flips the prediction across
  the run's threshold. This keeps explanations minimal while respecting CFExplainer's mask ranking.

## Settings

Per pair in the experiment file (`params = { ... }`). Unknown parameters fail.

| Parameter | Default | Meaning |
|---|---|---|
| `alpha` | `0.5` | Balance between prediction loss (`alpha`) and distance loss (`1 - alpha`), in `[0, 1]` |
| `lr` | `0.05` | Adam learning rate (Chu et al., Sec. 4.3.2) |
| `epochs` | `800` | Number of Adam optimisation steps per PR (Chu et al., Sec. 4.3.2) |
| `max_edits` | `8` | Maximum prefix length `K_M` tested after ranking edges (Chu et al., Sec. 4.3.2) |
| `seed` | `0` | Base seed (combined with each PR's key for deterministic per-PR initialisation) |
