# ApacheJIT

106,674 commits of 15 Apache Java projects from 2003 to 2019. Each has a label (did it introduce a bug?), 12 change
metrics and, if it is bug-inducing, the later commits that fixed it.

- Paper: Keshavarz and Nagappan, *ApacheJIT: A Large Dataset for Just-In-Time Defect Prediction*, MSR 2022.
- Data: [Zenodo 5907002](https://doi.org/10.5281/zenodo.5907002), licence CC BY 4.0. Nothing of it is committed here.

It serves every model in the study that is trained on ApacheJIT: KG-Commit uses eleven of the projects.

## Prepare it

From `cf-study/`, with the tooling Python:

```bash
python -m cfstudy exec datasets/apachejit -- python prepare.py
```

This downloads the authors' package (95 MB), checks it and writes to `data/apachejit/`:

| File | What |
|---|---|
| `instances.jsonl` | one line per commit, for the harness |
| `sets/balanced_train.txt`, `sets/small_test.txt` | the authors' two smaller sets, in their order. JITGNN uses them |
| `projects/apache_<project>.csv` | one project's labels and metrics, oldest commit first |
| `projects/apache_<project>_diff.csv` | the same rows and each commit's text. Only on request, see below |

If Zenodo is slow or refuses, download `apachejit_dataset_replication.zip` in a browser and add
`--package <the file>`.

Some models need the text of each commit (its message and diff), which ApacheJIT does not contain. The script takes it
from normal clones of the projects:

```bash
git clone --bare https://github.com/apache/zookeeper.git <folder>/zookeeper
python -m cfstudy exec datasets/apachejit -- python prepare.py --clones <folder> --projects zookeeper
```

The text is what `git show` prints. For Kafka's 2,384 commits it is 77 MB.

## What the fields mean

- **`split`**: ApacheJIT's own split by time. Commits of 2017 to 2019 are `test` (30,111 commits, exactly the authors'
  large test set), earlier ones are `train`. The authors also publish two smaller sets: a balanced training set of
  44,834 commits, all of them inside our `train`, and a small test set of 7,526 commits, all inside our `test`.
- **`fixed_by`**: the fixes that ApacheJIT traced back to this commit, oldest first. All 28,239 bug-inducing commits
  have at least one, and 11,681 have exactly one. This is what the real-fix test needs. A fix may also change other
  things.

## The projects

| Project | Commits | Bug-inducing | In KG-Commit's paper |
|---|---|---|---|
| zookeeper | 839 | 342 | yes |
| hadoop-mapreduce | 1,321 | 838 | |
| zeppelin | 1,451 | 622 | yes |
| spark | 1,465 | 632 | yes |
| kafka | 2,384 | 1,115 | yes |
| hadoop-hdfs | 2,907 | 2,222 | |
| activemq | 6,126 | 1,404 | yes |
| hive | 6,842 | 4,223 | yes |
| groovy | 8,059 | 1,614 | yes |
| cassandra | 8,159 | 3,117 | yes |
| hbase | 8,730 | 3,782 | yes |
| flink | 11,691 | 2,811 | yes |
| hadoop | 11,964 | 0 | |
| ignite | 12,036 | 2,439 | |
| camel | 22,700 | 3,078 | yes |

`hadoop` has no bug-inducing commit at all, so leave it out when you train on single projects.
