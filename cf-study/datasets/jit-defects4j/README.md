# jit-defects4j

JIT-Defects4J (Ni et al., ESEC/FSE 2022): commits of 21 open-source Java projects, with the lines of each
bug-inducing commit labelled by hand. [jit-smart](../../models/jit-smart/) trains on it.

| Split | Commits | Bug-inducing |
|---|---|---|
| train | 16,374 | 1,390 |
| val | 5,465 | 467 |
| test | 5,480 | 475 |
| all | 27,319 | 2,332 (8.5%) |

The splits are the published ones.

## Prepare

`prepare.py` reads pandas pickles, so it runs in jit-smart's environment. From `cf-study/`:

```bash
python -m cfstudy exec models/jit-smart -- python ../../datasets/jit-defects4j/prepare.py
```

It downloads the commits and metrics from [JIT-Fine](https://github.com/jacknichao/JIT-Fine) (75 MB) and the
line labels from the [JIT-Smart mirror](https://gitee.com/ecust-dp/jit-smart-backup) (14 MB). Loading a pickle
can run code, so every file is checked against a pinned SHA-256 first. It writes, in `data/jit-defects4j/`:

- `instances.jsonl`: `key` (`<project>@<commit>`), `label`, `split`, `project`, `commit`
- `commits.jsonl`: the same, with the 14 metrics, the message, the changed lines and the line labels

Neither source states a licence, so the data is not committed.

## Know before use

- **The lines have no order, file or line number.** `added` and `removed` are published as sets. Only the label
  rows (`lines`, bug-inducing commits only) name the file, and their order is not the file's: defective lines mostly come
  first, so a line's position gives its label away. An explanation can therefore name a
  changed line but not its place in a file. That would need the 21 repositories at each commit.
- **`lines` must not reach a model at test time.** It exists only for bug-inducing commits, so any input built
  from it gives the label away. JIT-Smart's own code does this
  (see [its README](../../models/jit-smart/README.md)).
