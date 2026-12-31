# KG-Commit

A commit-level defect model that keeps a project's history in a knowledge graph
([paper](https://arxiv.org/abs/2609.06272), [code](https://github.com/Knowledge4Software/kg-commit)).

**State on 1 January 2027:** the authors' code is in `vendor/`. Nothing here runs in the harness yet. This page says
how the model works, what it needs, what we checked and what comes next.

## The code

`vendor/` holds the authors' code, unchanged: 102 files from commit `56e39436121a8db8a79322b952a393000eccd10b`
(22 September 2026). The licence is MIT, so a copy may be committed as long as its LICENSE file stays with it. Do not
edit files in there. Our own files go next to it, so it stays clear who wrote what. Graphs, clones and results stay
outside git.

## How the model works

Each commit is linked to the things it shares with earlier commits. Its risk comes from what happened to those
earlier commits. Three parts are added up by a small logistic regression:

| Part | Name in the paper | What it reads | Can a code edit change it? |
|---|---|---|---|
| Links to earlier commits | F (RN + PPR) | the files touched | no |
| | | the author | no |
| | | the kinds of code change, for example "added an if" | yes |
| | | the 20 most typical words of the commit message and the changed lines | only the words from the code |
| Text | G | words of the message and the changed lines, the message's intent, the hour and the weekday | partly |
| Project context | T | the past bugs and changes of the touched files, of the files linked to them by imports and of their package | no |

It is not a neural network. It needs no GPU.

## How it learns

There is no separate training and test set. The model reads a project's commits in time order:

1. It learns from the first 5% of the commits.
2. It scores the next 200 commits.
3. It sees their labels, learns again, and goes on to the next 200.

So there is no single trained model. Every commit is scored by the model as it stood at that moment, and a
counterfactual has to use that same state.

The settings are fixed for all projects in `inference/protocol.py`: first part 5%, blocks of 200 commits, labels
known after 50 commits. Do not tune them.

## What it needs

| Item | Where | Note |
|---|---|---|
| Labels and 12 change metrics | [ApacheJIT](https://doi.org/10.5281/zenodo.5907002), `apachejit_total.csv` (16.5 MB) | one file for all projects. The code wants one file per project, so split it |
| Diff text per commit | made by us with `git show` | the code asks for `apache_<project>_diff.csv`, which no download contains |
| The project's git history | a normal clone | our Kafka clone has all 2,384 labelled commits |
| Ready-made graphs | [Zenodo](https://zenodo.org/records/22348686), one per project | Kafka 399 MB, Zookeeper 305 MB, all eleven 11.2 GB |
| Neo4j Community **2026.07 or newer**, with Java 21 | `dist.neo4j.org` (262 MB) | the code's README says 5.x, but 5.x cannot open the ready-made graphs |
| Fix links | ApacheJIT's replication package, `commit_links_<PROJECT>.csv` | which later commit fixed which buggy commit. All 1,115 buggy Kafka commits have one |

Neo4j holds one project at a time. Docker is not needed to load a graph
(`neo4j-admin database load --from-path=<folder> neo4j --overwrite-destination=true`, after renaming the file to
`neo4j.dump`), but the authors' `snapshot_neo4j.py` and `reset_neo4j.py` do call Docker.

First configuration: copy `config/projects.template.yaml` to `config/projects.yaml`, fill in the paths, the Neo4j
address and a password, set `KGC_PROJECT=kafka`, and run `python config/project_config.py` to check the paths. The
code writes its results next to its own folder, so run it from a copy in the run folder, not from `vendor/`.

The authors used Python 3.13, scikit-learn 1.7.2, NumPy 2.2.6, SciPy 1.16.2, pandas 2.3.2, networkx 3.5, javalang
0.13.0 and a laptop with 16 GB of memory.

## Scores to reproduce

Macro-F1 / G-Mean / AUC, from Tables 7 and 11 of the paper:

| Step | Kafka | Zookeeper | Ours |
|---|---|---|---|
| Logistic regression on the 12 metrics | .679 / .677 / .812 | .384 / .352 / .613 | the same on both |
| Links, files and authors only | .619 / .618 / .686 | .543 / .551 / .637 | the same on Kafka |
| Links, with the kinds of code change | .602 / .585 / .712 | .511 / .499 / .521 | to do |
| Links, with the words too | .723 / .724 / .809 | .651 / .661 / .683 | to do |
| Full model | .789 / .791 / .869 | .707 / .714 / .802 | to do |

Macro-F1 is the mean of the F1 of buggy and of clean commits. Do not compare it with a normal F1.

## What we checked

All of this ran on a laptop with the authors' own functions, without Neo4j.

- **Labels:** the number of commits and buggy commits equals the paper's Table 4 for 8 of the 11 projects. HBase,
  Flink and Camel have 3, 232 and 5 commits more in ApacheJIT than in the paper.
- **Protocol:** the paper's logistic regression row comes out within 0.002 on nine projects. This needs the raw
  metrics, scoring that starts after the first 5% plus a short extra window (50 to 300 commits), and a decision
  threshold whose labels wait 50 commits.
- **Links:** the score with files and authors only comes out exactly on Kafka, from git alone in 14 seconds. So the
  database is needed to read the ready-made graphs, not to score a commit.
- **Later commits in the graph:** the code builds its links over the whole history. With only the past in the
  graph, this part's AUC changes by 0.003 on Kafka, so this does not matter there.

## Problems in the published package

1. **Import links.** The full model needs to know which file imports which. No published script creates these
   links. The ready-made graphs have them (Spark's has 579), so use those graphs and not a fresh build.
2. **The final step is not one script.** The paper uses RN + PPR for every project and adds the text part after 200
   commits. `run_final_config.py` uses each project's own best mix and has no such switch, and
   `run_switch_experiment.py` reads a folder that no script fills.
3. **Labels arrive too early.** The paper says a label is known 50 commits later. In the code only the last step
   waits. The links and the file history use labels at once. On Kafka, with files and authors only, waiting lowers
   Macro-F1 from 0.617 to 0.564. Adding the file history gains 0.074 without the wait and 0.045 with it.
4. **Fewer commits scored.** The final script applies the start-up part twice, so it skips more of the hard early
   commits than the baselines do. The later start alone lifts logistic regression by 0.012 Macro-F1 on average over
   nine projects.
5. **A weak baseline.** The paper says the 12 metrics are log-scaled, but its scores come from raw metrics. With log
   scaling, logistic regression goes from 0.579 to 0.660 mean Macro-F1 over the 11 projects. KG-Commit has 0.704.

Points 3 to 5 are quick checks, most of them on one project. They are reasons to report the published score and a
stricter one side by side, not proof that the paper is wrong.

## Counterfactuals on this model

- **What may change:** the kinds of code change and the words from changed lines. Files, author, message, time and
  file history stay as they are. If no code change flips a commit, the answer is "none found", with the
  non-code reasons shown as information.
- **Methods that fit:** those that only need scores, so OFS/OBS, LIME, KernelSHAP and code edits (by a masked
  language model or an LLM). CF2 and CFExplainer need a neural network, so they do not fit without rewriting the
  scoring in PyTorch.
- **Expect most changes to land on words.** In the paper, the kinds of code change add nothing on Kafka (0.619 to
  0.602) and the words add the most (0.723).
- **The same doubt as with our own models:** the model sees that an `if` was added, not whether it repairs anything.
  So the real-fix test comes first. ApacheJIT's fix links make it possible.

## Plan

1. Load Kafka's ready-made graph on the server and reproduce the table above, step by step.
2. Save each commit's links to a small file and check that the scores stay the same, so nothing after this needs
   Neo4j.
3. Write `train.py` and `api.py`, so our methods can ask for the score of a changed commit.
4. Run the real-fix test, then the counterfactual methods.
