# jitgnn

JITGNN (Keshavarz and Rodríguez-Pérez, *JITGNN: A Deep Graph Neural Network Framework for Just-In-Time Bug Prediction*,
Journal of Systems and Software 210, 2024) predicts whether a commit brings a bug. It reads the changed parts of the
syntax trees before and after the commit, and 12 change metrics.

It is the only graph neural network among the published models of this study, so CF² and CFExplainer have a model to run
on. And it is trained on ApacheJIT, where our real-fix edits are.

**State:** the graphs can be rebuilt, and training and a first adapter are ready. The model is not trained yet.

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

## Files

| File | Role |
|---|---|
| `fetch_upstream.py` | fetches the authors' model and data code, their GumTree 3.0.0 (55 MB) and one notebook, checked by hash |
| `AstDiff.java` | the graphs of many files in one Java process |
| `graphs.py` | reads the commits from git clones and writes their graphs to `data/jitgnn/` |
| `inputs.py` | the graphs as numbers, in the authors' way |
| `jitgnn.py` | the authors' model around those numbers, and a trained run that scores commits |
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
python -m cfstudy exec models/jitgnn -- python train.py
```

Both go on where they stopped when they are started again. The two sets have about 291,000 Java files, and GumTree needs
about a quarter of a second for each, so more threads help. A few generated files of several MB take minutes.

Smoke run first, with Kafka only, and the checks:

```bash
python -m cfstudy exec models/jitgnn -- python graphs.py --projects kafka --limit 30 --out /tmp/jitgnn-smoke
python -m cfstudy exec models/jitgnn -- python train.py --projects kafka --limit 30 --epochs 2 --graphs /tmp/jitgnn-smoke --out /tmp/jitgnn-run
python -m cfstudy exec models/jitgnn -- python check.py graphs
python -m cfstudy exec models/jitgnn -- python check.py inputs --graphs /tmp/jitgnn-smoke
python -m cfstudy exec models/jitgnn -- python check.py adapter --run /tmp/jitgnn-run
```

What the checks gave on Kafka: the same graphs for all 61 files compared with the authors' own way, and word and link
tables without any difference. After training, `check.py scores` compares our scores with the authors' own, which their
notebook shows for about 1,000 test commits.

## What to know

- **The authors' dropout never goes off.** Their code calls `F.dropout` without saying whether the model is training, so
  a fifth of the numbers is dropped at random while it scores, and a commit gets a new score at every call. We train and
  test that way to compare with the paper, and report the scores without dropout beside it. The adapter switches it off.
- **Counterfactuals on unseen commits.** 1,868 of our 2,631 commits with a known fix are in the training set. The other
  763 are from 2017 or later. `keys()` leaves the training commits out.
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

One view so far, `code`: an edit changes the commit's final files, and the graphs are built again from them. The real-fix
test needs nothing more. Still to come:

| Method | Needs |
|---|---|
| Token edits | the token windows of the `code` view, as in [kg-commit](../kg-commit/) |
| OFS/OBS | a `graph` view with the links of the syntax trees |
| CF², CFExplainer | that view, and `soft_forward` with a weight for every link |
