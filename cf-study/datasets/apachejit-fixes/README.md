# ApacheJIT fixes: known bug fixes, put onto the commits that needed them

A counterfactual says "change this code and the risk falls". It only helps if the model's score falls when the code is
really fixed. This dataset holds the edits for that test, so that every model is asked about the same ones.
[given-edits](../../explainers/given-edits/) asks a model and applies the rule.

## What is in it

Every bug-inducing commit of [ApacheJIT](../apachejit/) with **exactly one known fix**, if the fix can be put onto it.
After that fix the commit has no known bug left. Each commit has these versions of its files:

| Kind | What it is |
|---|---|
| `real` | the fix's changes, put onto the commit's files by git's three-way merge, as `git cherry-pick` does |
| `random` | up to five edits of the same files that put in and take out as many lines, at random places: whole statements and members taken out, copies of others put in |
| `ordinary` | up to five later commits to the same files that fixed no bug and are about as big |
| `undo` | the commit's own change taken back where the fix touches it. This should lower the score |

The rules are those of the model study's fix replay (`model-study/tools/fix-replay`), applied to commits. "As many
lines" counts the lines put in, the commit's own lines taken out and older lines taken out, each within one line or 10%.

In the eleven projects of KG-Commit, 9,427 commits have exactly one known fix and **2,631 of them can take it**: 628 in
Camel, 470 in Cassandra, 376 in Hive, 335 in HBase, 286 in Flink, 180 in Groovy, 137 in ActiveMQ, 80 in Kafka, 74 in
Zeppelin, 35 in Spark and 30 in Zookeeper. Most of these fixes are small: 6 lines put in and 2 taken out is the middle.
1,531 of the commits also have an ordinary commit to compare with. The others:

| Why a commit is left out | Commits |
|---|---|
| the fix conflicts with the commit's version | 3,548 |
| the fix changes none of its source files, for example because a file was renamed in between | 2,179 |
| the commit leaves no Java source file behind, only tests or deleted files | 817 |
| no random edit of the fix's size fits in the file | 173 |
| the fix removes or adds the file | 61 |
| the commit's version has the fix already, or the fixed file does not parse | 18 |

## Prepare it

It needs a prepared [apachejit](../apachejit/), a git clone of each project, and tree-sitter (`env/requirements.txt`):

```bash
python -m cfstudy env create datasets/apachejit-fixes
python -m cfstudy exec datasets/apachejit-fixes -- python prepare.py --clones <folder with the clones> --workers 16
```

All eleven projects of KG-Commit take about seven minutes with 18 processes on the department server. `--limit 20` tries
it on 20 commits per project, into a folder of your own with `--out`.

It writes to `data/apachejit-fixes/`:

| File | What it holds |
|---|---|
| `instances.jsonl` | the commits that have edits, for `dataset = "apachejit-fixes"` in an experiment |
| `edits/<project>.jsonl.xz` | per commit: the files as the commit leaves them, and each version as the stretches of lines it replaces |
| `cohort.csv` | every commit with one known fix, and why some could not take it |

## What it cannot show

- Most fixes do not fit any more, because the code moved on before the bug was fixed. The ones that fit are the smaller
  and earlier ones.
- Changes of a fix to files that the commit does not touch are left out, and so are its tests (`other_files` in the
  cohort counts the source files).
- ApacheJIT finds fixes by the lines they change (SZZ). Some of those commits also change other things.
- "Fixed no bug" means that ApacheJIT does not know the commit as a fix and that its title does not say so.
