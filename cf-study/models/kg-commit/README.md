# KG-Commit

A commit-level defect model that keeps a project's history in a knowledge graph
([paper](https://arxiv.org/abs/2609.06272), [code](https://github.com/Knowledge4Software/kg-commit)).

**State on 1 January 2027:** the full model runs on all eleven projects of the paper, from git alone. The adapter for
the harness (`api.py`) comes next.

## Files

| File | What |
|---|---|
| `vendor/` | the authors' code, unchanged: 102 files from commit `56e39436121a8db8a79322b952a393000eccd10b` (22 September 2026), MIT licence. Do not edit it |
| `train.py` | runs the model: `links`, `score`, `table` |
| `changes.py` | the kinds of code change in a commit, for example "added an if" |
| `words.py` | the words of a commit, and the features of the text part |
| `imports.py` | which file imports which |
| `paper.json` | the paper's numbers, for the comparison |
| `env/requirements.txt` | the package versions the paper names |

Graphs, clones and results stay outside git.

## How the model works

Each commit is linked to the things it shares with earlier commits. Its risk comes from what happened to those
earlier commits. Three parts are added up by a small logistic regression:

| Part | Name in the paper | What it reads | Can a code edit change it? |
|---|---|---|---|
| Links to earlier commits | F (RN + PPR) | the files touched | no |
| | | the author | no |
| | | the kinds of code change | yes |
| | | the 20 most typical words of the commit message and the changed lines | only the words from the code |
| Text | G | words of the message and the changed lines, the message's intent, the hour and the weekday | partly |
| Project context | T | the past bugs and changes of the touched files, of the files linked to them by imports and of their package | no |

It is not a neural network. It needs no GPU.

There is no separate training and test set either. The model reads a project's commits in time order: it learns from
the first 5%, scores the next 200, sees their labels, learns again and goes on. So there is no single trained model.
Every commit is scored by the model as it stood at that moment, and a counterfactual has to use that same state. The
settings are the same for all projects (`vendor/inference/protocol.py`). Do not tune them.

## Run it

The work folder `W` needs the label files and a clone of each project:

```
W/data/apachejit/projects/apache_<project>.csv     from datasets/apachejit
W/repos/apache/<project>                           git clone --bare https://github.com/apache/<project>.git
```

Then, with Python 3.11 or newer and `env/requirements.txt` installed:

```bash
python train.py links --work W --jobs 18                     # all projects, or add --projects kafka zookeeper
python train.py score --work W --jobs 2 --threads 4
python train.py table --work W
```

Each step skips what is done, so a stopped run can be started again. Per project, `W/outputs/<project>/` gets
`scores.csv` (every scored commit with its score and decision), `results.json` and the logs.

On the department server everything is in `~/HDD_G2/cf-study/kg-commit/`: `repo` (a clone of this repository), `venv`,
`work` (the work folder), `graphs` and `neo4j`. All eleven projects took about an hour and a half there
from git, on 18 processor threads.

### From the authors' graphs instead

The authors publish a ready-made graph per project on [Zenodo](https://zenodo.org/records/22348686) (11.2 GB
together). They need Neo4j Community 2026.07 or newer with Java 21. The code's README says 5.x, but 5.x cannot open
them. No Docker is needed:

```bash
python train.py links --work W2 --graphs <folder with the .dump files> --neo4j <unpacked Neo4j> --java <Java 21>
```

The text part still reads the commits from the clones, because the graphs do not hold their diffs.

## Results

Macro-F1 / G-Mean / AUC, from git, run on 1 January 2027 (`python train.py table`):

| Project | Links, ours | paper | Full model, ours | paper |
|---|---|---|---|---|
| zookeeper | 0.647 / 0.657 / 0.684 | 0.651 / 0.661 / 0.683 | 0.746 / 0.757 / 0.789 | 0.707 / 0.714 / 0.802 |
| zeppelin | 0.525 / 0.490 / 0.654 | 0.525 / 0.491 / 0.654 | 0.659 / 0.661 / 0.744 | 0.648 / 0.650 / 0.755 |
| spark | 0.569 / 0.554 / 0.667 | 0.574 / 0.566 / 0.666 | 0.592 / 0.588 / 0.723 | 0.624 / 0.621 / 0.721 |
| kafka | 0.726 / 0.727 / 0.809 | 0.723 / 0.724 / 0.809 | 0.806 / 0.807 / 0.873 | 0.789 / 0.791 / 0.869 |
| activemq | 0.642 / 0.705 / 0.777 | 0.642 / 0.706 / 0.778 | 0.703 / 0.737 / 0.815 | 0.712 / 0.730 / 0.816 |
| hive | 0.642 / 0.579 / 0.768 | 0.638 / 0.573 / 0.769 | 0.675 / 0.618 / 0.815 | 0.666 / 0.603 / 0.818 |
| groovy | 0.658 / 0.731 / 0.804 | 0.656 / 0.729 / 0.801 | 0.698 / 0.735 / 0.821 | 0.700 / 0.736 / 0.820 |
| cassandra | 0.653 / 0.668 / 0.747 | 0.644 / 0.658 / 0.749 | 0.713 / 0.720 / 0.792 | 0.713 / 0.724 / 0.799 |
| hbase | 0.681 / 0.682 / 0.793 | 0.679 / 0.680 / 0.793 | 0.728 / 0.729 / 0.813 | 0.743 / 0.743 / 0.815 |
| flink | 0.681 / 0.731 / 0.820 | 0.685 / 0.731 / 0.818 | 0.749 / 0.753 / 0.842 | 0.758 / 0.754 / 0.852 |
| camel | 0.639 / 0.731 / 0.792 | 0.637 / 0.730 / 0.792 | 0.685 / 0.724 / 0.827 | 0.685 / 0.698 / 0.832 |
| **Mean** | 0.642 / 0.659 / 0.756 | 0.641 / 0.659 / 0.756 | 0.705 / 0.712 / 0.805 | 0.704 / 0.706 / 0.809 |

Macro-F1 is the mean of the F1 of buggy and of clean commits. Do not compare it with a normal F1.

- **The steps before the last one match.** Links and text together have a mean Macro-F1 of 0.676, the same as in the
  paper. No link score of a project is more than 0.012 away.
- **The full model cannot match exactly,** because the paper's last step is not in the published code (below). We use
  the rule the paper describes: links only for the first 200 scored commits, then everything. Two small projects differ
  most in Macro-F1, Zookeeper (+0.039) and Spark (-0.032). From ActiveMQ upwards it is 0.015 at most.
- **From the authors' graphs** the link scores equal the paper's Table 11 up to rounding for all six kinds of graph, on
  the six projects loaded so far (0.0015 off on Groovy, 0.0005 at most on the others).
- **In plain numbers,** the full model scores 73,429 commits and flags 27,551. Of the flagged ones 59% are buggy, and
  they hold 74% of all buggy commits. Every flagged buggy commit has a known fix, and 5,150 have exactly one.

ApacheJIT has 3, 232 and 5 more commits of HBase, Flink and Camel than the paper used. We keep them.

What we do differently from the authors' code, and why:

- `changes.py` runs their differ inside one process. They start a new Python for every file. The counts are equal on
  24 of 24 file changes that we compared.
- `words.py` does not keep every pair of words in memory. Theirs needs 5.7 GB for Kafka and 8.5 GB for Zookeeper. The
  features are equal up to rounding.
- `imports.py` is our own, because theirs is not published. Its rule was read off two of their graphs. It finds 96% of
  Zookeeper's links and 90% of Spark's.

## Problems in the published package

1. **Import links.** The full model needs to know which file imports which, and no published script creates these
   links. The ready-made graphs have them.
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
  file history stay as they are. If no code change flips a commit, the answer is "none found", with the non-code
  reasons shown as information.
- **Scoring an edited commit is possible now.** `changes.py` and `words.py` compute its new links from the edited files,
  without a database.
- **Methods that fit:** those that only need scores, so OFS/OBS, LIME, KernelSHAP and code edits (by a masked
  language model or an LLM). CF2 and CFExplainer need a neural network, so they do not fit without rewriting the
  scoring in PyTorch.
- **Expect most changes to land on words.** In the paper, the kinds of code change add nothing on Kafka (0.619 to
  0.602) and the words add the most (0.723).
- **The same doubt as with our own models:** the model sees that an `if` was added, not whether it repairs anything.
  So the real-fix test comes first. ApacheJIT's fix links (`datasets/apachejit`) make it possible.

## Next

1. `api.py`, so our methods can ask for the score of a changed commit.
2. The real-fix test, then the counterfactual methods.
