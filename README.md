# PR risk prediction: experiments

This repository holds the work we do outside the main implementation (the PR_Risk_Main repository):
studies, comparisons and side experiments that need their own code, data and software versions.

## Areas

| Folder | What it holds | State |
|---|---|---|
| [cf-study/](cf-study/) | Stage 3. Defect prediction models paired with counterfactual (CF) explanation methods, scored on how actionable the explanations are and whether they land on code | structure, harness and our model's adapter ready. Other models and methods come after the shortlist |
| [model-study/](model-study/) | Data models and structures for PR risk: other code graphs (PDG, DFG), other PR graphs, non-graph models and feature sets, trained on one corpus export, scored one way and judged by Stage 2's rule. The winner goes to cf-study | harness, Kafka export, references and Stage 1 reproduction ready. New structures come next |
| [active-learning/](active-learning/) | active learning experiments | to be moved in from a teammate's repository |
| [topic-modeling/](topic-modeling/) | topic modeling experiments | to be moved in from a teammate's repository |

Each area stands on its own: its own README, environments, data folder and outputs. An area never
imports code from another area, so one can be changed or removed without breaking the others.

[tools/report_kit/](tools/report_kit/) is shared: it builds PDF reports in the project's house style
(a copy of PR_Risk_Main's kit). Claude Code finds it through the `pdf-report` skill in `.claude/skills/`.

## Rules for the whole repository

- **One environment per component.** Models and methods need different Python, PyTorch and Java
  versions, so nothing shares one big environment. See
  [cf-study/docs/environments.md](cf-study/docs/environments.md).
- **Machine settings stay local.** Paths to interpreters, JDKs and the PR_Risk_Main checkout go in
  `local.toml` (copy [local.example.toml](local.example.toml)), which git ignores. Secrets such as API
  keys and database URIs stay in environment variables, never in a file in the repository.
- **Data and outputs are not committed.** Each area's `data/` and `runs/` folders are ignored, except
  for their README.
- **Papers stay out.** Paper PDFs live in the team's papers folder. A figure reproduced from a paper is
  credited where it is used.

## Tooling environment

The checks and the cf-study and model-study command lines run in one small environment, with Python 3.11 or later
(the command line reads TOML with the standard library).

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements-dev.txt     # Windows (Git Bash)
.venv/bin/python -m pip install -r requirements-dev.txt         # Linux
```

From the repository root, with that environment's Python:

```bash
python -m ruff check .
python -m pytest
```

## History

The first layout of this repository was a general scaffold for active learning, baseline models and a
labelling app. It was replaced on 11 December 2026 and stays in the history at commit `2f60c45`.
