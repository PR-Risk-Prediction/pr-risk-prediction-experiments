# _template model

Ranks PRs by one column of its input table (`params.column`, default `total_churn`), with no training. Copy
the folder to start a model; [docs/components.md](../../docs/components.md) has the contract. It is a real
baseline too: a model that cannot beat "the bigger PR is riskier" has learned nothing useful.
