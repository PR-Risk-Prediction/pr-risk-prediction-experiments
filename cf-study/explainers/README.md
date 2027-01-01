# Explainers

One folder per method. Each holds its environment and an entry command that explains
the instances of a run spec ([docs/contract.md](../docs/contract.md)).

| Method | View | Coupling | State |
|---|---|---|---|
| [_template](_template/) | `features` | protocol | a working example to copy |
| [ofs-obs](ofs-obs/) | `graph` | protocol | Abrate and Bonchi 2021, OFS then OBS over the declared edge domain. Implemented from the paper's pseudocode |
| [mlm-edits](mlm-edits/) | `code` | protocol | Cito et al. 2022, masked language model token edits. Our implementation (no code published) |
| [mlm-edits-text](mlm-edits-text/) | `text` | protocol | the same method on the PR's title and description |
| [cf2](cf2/) | `graph` | in-process | Tan et al. 2022, CF²: learned edge masks with factual and counterfactual losses, the faithful version. Reimplemented (the authors' code has no licence) |
| [cf2-features](cf2-features/) | `graph` | in-process | our extension of CF²: the same edge masks and the paper's feature mask over each input of each node. Reported apart from CF² |
| [cfexplainer](cfexplainer/) | `graph` | in-process | Chu et al. 2024, CFExplainer: learned counterfactual edge masks over declared relations, smallest flipping prefix up to `max_edits` |

## Factual attribution baselines

| Method | View | Coupling | Output |
|---|---|---|---|
| [kernel-shap](kernel-shap/) | `graph` | protocol | Lundberg and Lee 2017, contributions to the score difference from the all-absent graph |
| [lime](lime/) | `graph` | protocol | Ribeiro et al. 2016, local linear weights for the same graph players |

Both use [shared graph masking and reporting](_attribution/). Use their attribution report for
comparisons. Counterfactual validity and edit counts do not apply.

## Checking a model first

| Component | View | Coupling | Output |
|---|---|---|---|
| [given-edits](given-edits/) | `code` | protocol | the model's scores for given edits: the known fix of a bug, beside random edits, ordinary commits and the change undone. Says whether the model reacts to real fixes |

## Adding a method

The candidate methods are described in the [methods report](../docs/methods-report/) and the team's
sheet ("CF methods" tab). Which ones are implemented comes from the shortlist.

To add one, follow [docs/setup.md](../docs/setup.md). Every method README says which paper it
follows, where the code came from (repository, commit, licence), what was changed to fit the contract,
and the settings used in the study.
