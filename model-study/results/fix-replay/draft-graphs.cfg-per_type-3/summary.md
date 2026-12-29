# Real fixes replayed on cfg-per_type-3 of draft-graphs

Written by `python -m modelstudy replay`. The rule is in docs/decisions.md, 45 and 51.

**The model does not react to real fixes.**

| The rule | Limit | Found | Holds |
|---|---|---|---|
| The score falls when the fix goes in | 95% interval above 0 | -0.0012 (-0.0041 to +0.0014) | no |
| It falls more than for a random edit of the same size | p below 0.05, A12 at least 0.56 | +0.0016 (-0.0004 to +0.0038), p 0.427, A12 0.52 | no |
| It falls more than for an ordinary later commit of about that size | p below 0.05, A12 at least 0.56 | +0.0028 (-0.0004 to +0.0064), p 0.101, A12 0.65 | no |

A fall is the score before the edit minus the score after it, so + means "less risky now". The unit is the PR, and the score is the mean of 3 models.

## Every kind of edit

| Edit | PRs | Fixes | Mean fall | 95% interval | PRs whose score falls | Flags that clear |
|---|---|---|---|---|---|---|
| Real fixes | 45 | 64 | -0.0012 | -0.0041 to +0.0014 | 38% | 1% of 41 PRs |
| Random edits of the same size | 45 | 64 | -0.0028 | -0.0059 to -0.0003 | 40% | 0% of 41 PRs |
| Ordinary later commits of about that size | 25 | 34 | -0.0049 | -0.0105 to -0.0009 | 16% | 0% of 23 PRs |
| The PR's own change taken back there | 32 | 43 | +0.0044 | +0.0019 to +0.0075 | 84% | 0% of 29 PRs |

## Real fixes against the other edits

On the fixes that have both kinds of edit.

| Compared with | PRs | Real fixes | The others | Difference | 95% interval | p | A12 | Models that agree |
|---|---|---|---|---|---|---|---|---|
| Random edits of the same size | 45 | -0.0012 | -0.0028 | +0.0016 | -0.0004 to +0.0038 | 0.427 | 0.52 | 2 of 3 |
| Ordinary later commits of about that size | 25 | -0.0021 | -0.0049 | +0.0028 | -0.0004 to +0.0064 | 0.101 | 0.65 | 3 of 3 |
| The PR's own change taken back there | 32 | -0.0028 | +0.0044 | -0.0072 | -0.0113 to -0.0037 | below 0.001 | 0.21 | 0 of 3 |

## Which part of the score moves

The score before the softmax is a sum, so its fall splits exactly.

| Part | Real fixes | Random edits of the same size | Ordinary later commits of about that size | The PR's own change taken back there |
|---|---|---|---|---|
| Numbers that count changed lines, files and statements | -0.005 (-0.013 to +0.002) | -0.004 (-0.012 to +0.001) | -0.001 (-0.005 to +0.004) | +0.008 (+0.005 to +0.012) |
| Numbers that count what the methods contain (ifs, loops, calls) | -0.003 (-0.006 to +0.000) | -0.004 (-0.007 to -0.001) | -0.007 (-0.017 to -0.001) | +0.010 (+0.000 to +0.023) |
| Other numbers (flags, tests) | +0.001 (-0.003 to +0.004) | +0.001 (-0.002 to +0.005) | -0.006 (-0.013 to +0.000) | -0.001 (-0.003 to +0.000) |
| The GNN part, which reads the code's text | +0.002 (-0.006 to +0.012) | -0.005 (-0.013 to +0.000) | -0.006 (-0.022 to +0.004) | +0.003 (+0.000 to +0.006) |
| Sum | -0.005 | -0.012 | -0.020 | +0.019 |

The 8 numbers that move the score most when a real fix goes in:

| Number | Real fixes | Random edits |
|---|---|---|
| `n_updated`, largest among the methods | +0.004 | +0.004 |
| `total_churn` of the PR | -0.004 | -0.004 |
| `additions`, largest among the files | -0.003 | -0.003 |
| `deletions`, largest among the files | -0.002 | -0.002 |
| `n_catch`, largest among the methods | -0.002 | -0.001 |
| `test_to_src_ratio` of the PR | +0.001 | +0.001 |
| `deletions`, largest among the commits | -0.001 | -0.001 |
| `additions`, largest among the commits | -0.001 | -0.001 |

## What was replayed

203 later fixes change source files of 83 of the 202 buggy PRs. 65 could be put on, in 46 PRs.

| Outcome | Fixes |
|---|---|
| conflict | 127 |
| replayed | 65 |
| the fix is not in the clone | 6 |
| no random edit of its size | 3 |
| the fix removes, adds or renames the file | 2 |

Rebuilt without an edit, 45 PRs gave back their stored graph. The largest difference was 3e-06 in an embedding and 1e-04 in a score. 1 PRs did not and are left out.
