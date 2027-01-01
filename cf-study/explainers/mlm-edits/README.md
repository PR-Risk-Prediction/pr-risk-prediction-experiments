# mlm-edits: masked language model token edits

The counterfactual method of Cito, Dillig, Murali and Chandra, "Counterfactual Explanations for Models of
Code" (ICSE SEIP 2022), adapted to our PR model. A masked language model proposes natural replacements for
a few tokens of what the model reads, and the smallest set of replacements that flips the prediction is
the explanation. They published no code, so this is our implementation of their Algorithms 1 and 2.

| Component | Edits | View |
|---|---|---|
| `explainers/mlm-edits` | the code of the PR's changed files, as the model reads it | `code` |
| `explainers/mlm-edits-text` | the PR's title and description | `text` |

Both run the same `explain.py`. The model must offer the view:
[pr-hetero-gnn](../../models/pr-hetero-gnn/) does for its code-embedding runs (E, E_kafka).

## How it works

- **Proposals (Algorithm 2).** For a set of tokens, the tokens are masked in the window the model's encoder
  reads, and `microsoft/codebert-base-mlm` scores every subword at each mask. The joint replacements with
  the highest summed log-probability are kept, `k` per set. CodeBERT's masked language model shares its
  pre-training and tokenizer with the encoder the model uses, as Cito et al.'s did (decision D5).
- **What a replacement may be.** One subword for one subword (decision D7). Not the token itself, not a
  special token, white space or a line break, and with the same leading space as the token, so an edit
  changes that token's characters and nothing around them. In the code view only tokens on added and
  context lines are editable (decision D6).
- **Search (Algorithm 1).** The first round tries every editable token alone. Each later round chooses the
  set whose best replacement lowered the score most, and grows it by one more token. The search ends at
  the first round that flips, and keeps every flip of that round, best first.
- **Plausibility.** In the code view a flip counts only if every edited Java file has no more syntax errors
  than the PR's own version (tree-sitter-java, through the model's `parses` op). The paper has no such check. So a
  refused flip is counted and kept (`refused_*` below), and the flips of the paper's own method are the two together.
  As in the paper, a set of tokens that flips is not grown any further, refused or not.

Adapted from the paper, because a PR window holds up to thousands of editable tokens where their snippets
held tens:

- **A budget** of edit sets scored per instance. The first round takes single tokens in a random order
  (`seed`) until its share of the budget is spent, so a large PR is sampled rather than cut at its start.
  The record says how many tokens were tried.
- **A shortlist.** A later round grows the chosen set only with the tokens that moved the score most on
  their own.
- **A probability.** A replacement flips when the score falls below the run's decision threshold.

## Parameters

Set per pair in the experiment file (`params = { ... }`).

| Parameter | Default | Meaning |
|---|---|---|
| `k` | 10 | joint replacements proposed per set of tokens |
| `max_size` | 5 | the most tokens an explanation may change |
| `budget` | 3000 | edit sets scored per instance |
| `first_round_share` | 0.6 | of the budget, for single tokens |
| `shortlist` | 25 | tokens a later round grows the chosen set with |
| `batch` | 256 | edit sets per predict request |
| `seed` | 42 | the order the first round tries tokens in |
| `mlm_device` | the GPU when there is one | where the masked language model runs |

## Environment

The component's own environment is a venv with PyTorch and transformers. On Windows pip installs a CPU
PyTorch, which makes the proposals about ten times slower. On a machine with PR_Risk_Main, point both
components at its CUDA environment in `local.toml` (see `local.example.toml`):

```toml
[components."explainers/mlm-edits"]
manager = "external"
python = "../PR_Risk_Main/.venv/Scripts/python.exe"
```

The masked language model (about 500 MB) downloads into the Hugging Face cache on first use.

## Run

From `cf-study/`:

```bash
python -m cfstudy run experiments/mlm-kafka-smoke.toml     # the first 30 Kafka test PRs
python -m cfstudy run experiments/mlm-kafka-dev.toml       # every Kafka test PR
python -m cfstudy summary runs/experiments/mlm-kafka-dev
```

## Records

Besides the harness's fields (`found`, `edits`, `final_score`, `calls`, `scored`, `seconds`, `locations`):

| Field | Meaning |
|---|---|
| `edits` | the explanation: each edit in the view's form, with the replaced token (`old`) and the new subword (`new_piece`) |
| `size` | tokens changed |
| `flips_of_size`, `alternatives` | how many sets of that size flipped, and up to five others |
| `parses` | code view: whether the edited Java files parse as well as the PR's own |
| `files`, `lines` | code view: files the edits touch, and the lines they span within a file |
| `best_score`, `best_size`, `best_edits` | the lowest score the search reached, flipped or not |
| `positions`, `tried_single` | editable tokens, and how many the first round tried alone |
| `rounds`, `search_scored`, `rejected_unparsable`, `search_seconds` | the search's own cost, and how many flips were refused |
| `refused_size`, `refused_score`, `refused_edits` | code view: the smallest refused flip, which removes the flag but leaves code that does not parse |

## What to expect on the Kafka development model

That model barely uses the code (see the adapter's README): code edits move its score by less than 0.0001,
so the code view is expected to find no counterfactuals, a result to report in itself. The PR text weighs
more: removing it entirely flips 133 of the 313 flagged test PRs, though a few words matter far less than
the whole text.
