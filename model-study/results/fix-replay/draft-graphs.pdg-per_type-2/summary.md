# Real fixes replayed on pdg-per_type-2 of draft-graphs

Written by `python -m modelstudy replay`. The rule is in docs/decisions.md, 45 and 51.

**The model does not react to real fixes.**

| The rule | Limit | Found | Holds |
|---|---|---|---|
| The score falls when the fix goes in | 95% interval above 0 | -0.0020 (-0.0047 to +0.0002) | no |
| It falls more than for a random edit of the same size | p below 0.05, A12 at least 0.56 | +0.0015 (-0.0003 to +0.0034), p 0.189, A12 0.52 | no |
| It falls more than for an ordinary later commit of about that size | p below 0.05, A12 at least 0.56 | +0.0024 (-0.0006 to +0.0060), p 0.090, A12 0.61 | no |

A fall is the score before the edit minus the score after it, so + means "less risky now". The unit is the PR, and the score is the mean of 3 models.

## Every kind of edit

| Edit | PRs | Fixes | Mean fall | 95% interval | PRs whose score falls | Flags that clear |
|---|---|---|---|---|---|---|
| Real fixes | 45 | 64 | -0.0020 | -0.0047 to +0.0002 | 36% | 1% of 44 PRs |
| Random edits of the same size | 45 | 64 | -0.0035 | -0.0065 to -0.0010 | 38% | 0% of 44 PRs |
| Ordinary later commits of about that size | 25 | 34 | -0.0044 | -0.0104 to -0.0005 | 20% | 1% of 24 PRs |
| The PR's own change taken back there | 32 | 43 | +0.0044 | +0.0016 to +0.0077 | 78% | 4% of 31 PRs |

## Real fixes against the other edits

On the fixes that have both kinds of edit.

| Compared with | PRs | Real fixes | The others | Difference | 95% interval | p | A12 | Models that agree |
|---|---|---|---|---|---|---|---|---|
| Random edits of the same size | 45 | -0.0020 | -0.0035 | +0.0015 | -0.0003 to +0.0034 | 0.189 | 0.52 | 3 of 3 |
| Ordinary later commits of about that size | 25 | -0.0020 | -0.0044 | +0.0024 | -0.0006 to +0.0060 | 0.090 | 0.61 | 3 of 3 |
| The PR's own change taken back there | 32 | -0.0031 | +0.0044 | -0.0075 | -0.0120 to -0.0038 | below 0.001 | 0.24 | 0 of 3 |

## Which part of the score moves

The score before the softmax is a sum, so its fall splits exactly.

| Part | Real fixes | Random edits of the same size | Ordinary later commits of about that size | The PR's own change taken back there |
|---|---|---|---|---|
| Numbers that count changed lines, files and statements | -0.005 (-0.014 to +0.002) | -0.004 (-0.013 to +0.002) | -0.001 (-0.006 to +0.005) | +0.008 (+0.005 to +0.012) |
| Numbers that count what the methods contain (ifs, loops, calls) | -0.003 (-0.006 to +0.000) | -0.004 (-0.007 to -0.001) | -0.007 (-0.016 to -0.001) | +0.008 (-0.002 to +0.022) |
| Other numbers (flags, tests) | +0.000 (-0.003 to +0.003) | +0.001 (-0.002 to +0.004) | -0.006 (-0.012 to -0.000) | -0.001 (-0.002 to +0.000) |
| The GNN part, which reads the code's text | -0.001 (-0.008 to +0.007) | -0.007 (-0.015 to -0.002) | -0.005 (-0.023 to +0.006) | +0.003 (+0.000 to +0.007) |
| Sum | -0.008 | -0.015 | -0.018 | +0.019 |

The 8 numbers that move the score most when a real fix goes in:

| Number | Real fixes | Random edits |
|---|---|---|
| `n_updated`, largest among the methods | +0.004 | +0.005 |
| `total_churn` of the PR | -0.004 | -0.004 |
| `additions`, largest among the files | -0.003 | -0.003 |
| `deletions`, largest among the files | -0.002 | -0.002 |
| `n_catch`, largest among the methods | -0.002 | -0.001 |
| `additions`, largest among the commits | -0.001 | -0.002 |
| `deletions`, largest among the commits | -0.001 | -0.001 |
| `n_deleted`, largest among the methods | +0.001 | +0.003 |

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
