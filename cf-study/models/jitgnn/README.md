# jitgnn

JITGNN (Keshavarz and Rodríguez-Pérez, *JITGNN: A Deep Graph Neural Network Framework for Just-In-Time Bug Prediction*,
Journal of Systems and Software 210, 2024) predicts whether a commit brings a bug. It reads the changed parts of the
syntax trees before and after the commit, and 12 change metrics.

It is the only graph neural network among the published models of this study, so CF² and CFExplainer have a model to run
on. And it is trained on ApacheJIT, where our real-fix edits are.

**State on 2 January 2027:** trained, and close to the paper: AUC 0.799 (paper 0.809) and F1 0.51 (paper 0.50). The
adapter is ready. No counterfactual method has run on it yet.

| | |
|---|---|
| Code | https://github.com/uw-swag/jit-bugpred, commit `170e3ad` (July 2023) |
| Licence | none stated, so the code is not committed. `fetch_upstream.py` puts what we need in `upstream/` |
| Data | [apachejit](../../datasets/apachejit/): the authors' balanced training set (44,834 commits up to 2016) and small test set (7,526 commits from 2017 on) |
| To reproduce | AUC 0.809, and F1 0.50, precision 0.37, recall 0.78 when a commit is flagged from 0.5 on (their `revision.ipynb`, 7,515 test commits) |

## How it works

1. GumTree compares each changed Java file before and after the commit. A node of the syntax tree without a partner in
   the other version is **changed**.
2. Kept are the changed nodes, their children, their parents and their parents' other children, in both versions.
3. Each node has the words of its label ("SimpleName: offset") and a mark for changed. The vocabulary has the 100,000
   most frequent words.
4. Each version goes through its own four graph convolution layers. Attention makes one vector of it, a further layer
   compares the two, and the last one adds the metrics and gives the score.

## Results

On ApacheJIT's small test set, commits from 2017 on. A commit is flagged from a score of 0.5 on:

| | Commits | AUC | F1 | Precision | Recall |
|---|---|---|---|---|---|
| Paper | 7,515 | 0.809 | 0.50 | 0.37 | 0.78 |
| Ours, scored as in the paper (dropout on, mean of three times) | 7,501 | 0.799 | 0.51 | 0.38 | 0.76 |
| Ours without dropout, as the adapter scores | 7,501 | 0.799 | 0.51 | 0.39 | 0.74 |

- **What a flag means:** without dropout the model flags 2,736 of these commits. 39% of them are buggy, and they are 74%
  of all buggy ones.
- **Beside the authors' own scores:** their notebook shows the scores of 80 of our test commits. The two rank them alike
  (rank correlation 0.77).
- **Time:** the graphs of 52,360 commits took three and a half hours with 12 threads, and the 15 epochs an hour on one
  graphics card. The best epoch was the eleventh.

## Files

| File | Role |
|---|---|
| `fetch_upstream.py` | fetches the authors' model and data code, their GumTree 3.0.0 (55 MB) and one notebook, checked by hash |
| `AstDiff.java` | the graphs of many files in one Java process |
| `graphs.py` | reads the commits from git clones and writes their graphs to `data/jitgnn/` |
| `inputs.py` | the graphs as numbers, in the authors' way |
| `trees.py` | a commit's two trees as a graph that a method can edit |
| `jitgnn.py` | the authors' model around those numbers, and a trained run that scores commits and edits |
| `train.py` | the authors' training and test |
| `api.py` | the adapter |
| `check.py` | compares graphs, inputs and scores with the authors' own |

## Setup

`graphs.py` needs Java 11 or newer and git clones of the 13 projects from `https://github.com/apache/<name>.git` (bare
ones are enough): activemq, camel, cassandra, flink, groovy, hadoop, hbase, hive, ignite, kafka, spark, zeppelin and
zookeeper. Clone `hadoop-hdfs` and `hadoop-mapreduce` too: 624 commits of the two sets are in these old repositories
only. In `local.toml` (see `local.example.toml`):

```toml
[java]
"21" = "/usr/lib/jvm/java-21-openjdk-amd64"

[components."models/jitgnn"]
env_vars = { JITGNN_CLONES = "/data/clones/apache" }
```

From `cf-study/`:

```bash
python -m cfstudy env create models/jitgnn
python -m cfstudy exec models/jitgnn -- python fetch_upstream.py
python -m cfstudy exec datasets/apachejit -- python prepare.py
```

## Graphs, training and checks

```bash
python -m cfstudy exec models/jitgnn -- python graphs.py --threads 12
python -m cfstudy exec models/jitgnn -- python check.py stored
python -m cfstudy exec models/jitgnn -- python train.py
```

`check.py stored` builds a few commits of every part again and compares them. That takes about ten minutes, and a training
on wrong graphs an hour.

Both go on where they stopped when they are started again. The two sets have about 291,000 Java files, and GumTree needs
about a quarter of a second for each, so more threads help. A few generated files of several MB take minutes.

Smoke run first, with Kafka only, and the checks:

```bash
python -m cfstudy exec models/jitgnn -- python graphs.py --projects kafka --limit 30 --out /tmp/jitgnn-smoke
python -m cfstudy exec models/jitgnn -- python train.py --projects kafka --limit 30 --epochs 2 --graphs /tmp/jitgnn-smoke --out /tmp/jitgnn-run
python -m cfstudy exec models/jitgnn -- python check.py graphs
python -m cfstudy exec models/jitgnn -- python check.py inputs --graphs /tmp/jitgnn-smoke
python -m cfstudy exec models/jitgnn -- python check.py adapter --run /tmp/jitgnn-run
python -m cfstudy exec models/jitgnn -- python check.py links --run /tmp/jitgnn-run
```

What the checks gave on Kafka: the same graphs for all 61 files compared with the authors' own way, and word and link
tables without any difference. The adapter gives an unedited commit its score from training, and dropping links by weight
or for real gives the same score (2e-6 at most). After training, `check.py scores` compares our scores with the authors'
own, which their notebook shows for about 1,000 test commits.

## What to know

- **The authors' dropout never goes off.** Their code calls `F.dropout` without saying whether the model is training, so
  a fifth of the numbers is dropped at random while it scores, and a commit gets a new score at every call. We train and
  test that way to compare with the paper, and report the scores without dropout beside it. The adapter switches it off.
- **Counterfactuals on unseen commits.** 1,868 of our 2,631 commits with a known fix are in the training set. The other
  763 are from 2017 or later. `keys()` leaves the training commits out.
- **A new name is not a change.** GumTree pairs a renamed variable or another operator with the old one, and only nodes
  without a partner count as changed. Such an edit reaches the model only through the words of nodes that are kept anyway.
- **Broken code.** GumTree's parser leaves a method with a syntax error out of the tree and goes on. So breaking the code
  changes the score, often downwards. `parses` therefore counts the compiler's syntax errors, and the token edits refuse
  an edit that adds one.
- **GumTree and threads.** GumTree makes an object for each type of node when it first meets it. Two threads can make the
  same one twice, and then equal code looks changed. This spoiled the first files after a start, and in the adapter a
  score by up to 0.27. `AstDiff.java` now makes all the types before its threads start.
- **Two equally good graphs.** About one file in 6,000 can be compared in two equally good ways, and GumTree takes one by
  chance. `AstDiff.java` numbers the nodes, so that it always takes the same. The stored graphs are from before that, so
  a few of them are the other one. They are not wrong, but the adapter then gives such a commit a slightly other score
  than the training run.
- **The results are from the second training.** In the first build the thread problem spoiled one or two commits at the
  start of most projects, and most files of Zeppelin (787 of the 52,360 commits). These graphs were built again. The
  model trained before that scored about the same (AUC 0.801), and the two agree on 87% of the test commits.
- **Large commits.** Above 29,000 nodes, or 19,000 in one version, the authors skip a commit, and so do we in training
  and test. The adapter scores them.
- **Labels are cut at 30 characters**, because GumTree prints them that way. Long names lose their end.

## Changes from the original

- The graphs come from `AstDiff.java` instead of one GumTree start per file. They also keep each node's place in the
  file, which the authors drop, so that a change can be traced to a line.
- The word tables stay sparse. The numbers are the same, and a commit needs megabytes instead of gigabytes.
- The authors do not say how they split off the validation commits. An older notebook of theirs draws 5,000 at random, so
  we do too (seed 42).
- PyTorch 2.10 instead of 1.7.

## The adapter

`api.py` describes its views, edits and options. Scores are at 0.5 or above for a flagged commit.

| View | An edit | Methods |
|---|---|---|
| `graph` | drops or adds a link of the syntax trees, or leaves out a part of the input (`feature_units`) | OFS/OBS, CF², CFExplainer, KernelSHAP, LIME |
| `code` | replaces tokens of a changed file, or the whole file. The graphs are then built again | token edits, the real-fix test |

- **`edit = "all"`** offers the links of both trees, as the methods' papers have it. The default, `"after"`, leaves the
  tree before the commit alone, because a developer cannot change it any more.
- **CF² and CFExplainer** run in this model's process and learn a weight for every link (`soft_forward`). A node takes the
  mean of itself and its neighbours, and the soft version divides by the kept weight, so a weight of 0 is exactly a
  dropped link.
- **The token windows** of the code view are the ones of [kg-commit](../kg-commit/), so both models are asked about the
  same tokens of a commit. Every try runs GumTree again on the edited file, so set `threads`.
- **KernelSHAP and LIME** see ten parts: the links, the words and the change marks of each tree, and four groups of
  metrics (size, spread, history, experience).

[jitgnn-smoke.toml](../../experiments/jitgnn-smoke.toml) runs them all on six commits:

```bash
python -m cfstudy run experiments/jitgnn-smoke.toml
```
