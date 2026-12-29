# Real fixes replayed on labels-only of compare-graphs

Written by `python -m modelstudy replay`. The rule is in docs/decisions.md, 45 and 51.

**The model does not react to real fixes.**

| The rule | Limit | Found | Holds |
|---|---|---|---|
| The score falls when the fix goes in | 95% interval above 0 | -0.0001 (-0.0078 to +0.0077) | no |
| It falls more than for a random edit of the same size | p below 0.05, A12 at least 0.56 | +0.0007 (-0.0045 to +0.0062), p 0.480, A12 0.55 | no |
| It falls more than for an ordinary later commit of about that size | p below 0.05, A12 at least 0.56 | +0.0095 (+0.0008 to +0.0196), p 0.003, A12 0.66 | yes |

A fall is the score before the edit minus the score after it, so + means "less risky now". The unit is the PR, and the score is the mean of 5 models.

## Every kind of edit

| Edit | PRs | Fixes | Mean fall | 95% interval | PRs whose score falls | Flags that clear |
|---|---|---|---|---|---|---|
| Real fixes | 72 | 101 | -0.0001 | -0.0078 to +0.0077 | 49% | 1% of 59 PRs |
| Random edits of the same size | 75 | 104 | -0.0016 | -0.0078 to +0.0054 | 37% | 2% of 60 PRs |
| Ordinary later commits of about that size | 43 | 57 | -0.0024 | -0.0091 to +0.0037 | 26% | 1% of 35 PRs |
| The PR's own change taken back there | 52 | 72 | +0.0148 | +0.0069 to +0.0249 | 71% | 2% of 43 PRs |

## Real fixes against the other edits

On the fixes that have both kinds of edit.

| Compared with | PRs | Real fixes | The others | Difference | 95% interval | p | A12 | Models that agree |
|---|---|---|---|---|---|---|---|---|
| Random edits of the same size | 72 | -0.0001 | -0.0008 | +0.0007 | -0.0045 to +0.0062 | 0.480 | 0.55 | 3 of 5 |
| Ordinary later commits of about that size | 42 | +0.0073 | -0.0022 | +0.0095 | +0.0008 to +0.0196 | 0.003 | 0.66 | 5 of 5 |
| The PR's own change taken back there | 52 | +0.0004 | +0.0148 | -0.0144 | -0.0262 to -0.0046 | 0.003 | 0.33 | 0 of 5 |

## Which part of the score moves

The score before the softmax is a sum, so its fall splits exactly.

| Part | Real fixes | Random edits of the same size | Ordinary later commits of about that size | The PR's own change taken back there |
|---|---|---|---|---|
| Numbers that count changed lines, files and statements | -0.015 (-0.024 to -0.008) | -0.010 (-0.020 to -0.000) | -0.006 (-0.009 to -0.003) | +0.019 (+0.005 to +0.039) |
| Numbers that count what the methods contain (ifs, loops, calls) | -0.002 (-0.006 to +0.003) | -0.005 (-0.008 to -0.002) | -0.002 (-0.008 to +0.003) | +0.000 (-0.006 to +0.007) |
| Other numbers (flags, tests) | +0.003 (+0.001 to +0.006) | +0.002 (+0.000 to +0.005) | +0.001 (+0.000 to +0.002) | -0.001 (-0.002 to +0.001) |
| The GNN part, which reads the code's text | +0.009 (-0.023 to +0.043) | +0.003 (-0.023 to +0.031) | -0.008 (-0.038 to +0.019) | +0.053 (+0.016 to +0.103) |
| Sum | -0.005 | -0.010 | -0.015 | +0.071 |

The 8 numbers that move the score most when a real fix goes in:

| Number | Real fixes | Random edits |
|---|---|---|
| `total_churn` of the PR | -0.006 | -0.004 |
| `deletions`, largest among the files | -0.005 | -0.005 |
| `deletions`, largest among the commits | -0.005 | -0.004 |
| `n_ternary`, largest among the methods | +0.003 | +0.002 |
| `n_updated`, largest among the methods | +0.003 | +0.003 |
| `n_catch`, largest among the methods | -0.003 | -0.002 |
| `additions`, largest among the files | -0.002 | -0.001 |
| `n_return`, largest among the methods | -0.002 | -0.003 |

## What was replayed

396 later fixes change source files of 189 of the 363 buggy PRs. 118 could be put on, in 88 PRs.

| Outcome | Fixes |
|---|---|
| conflict | 262 |
| replayed | 118 |
| the fix is not in the clone | 9 |
| the fix removes, adds or renames the file | 4 |
| no random edit of its size | 3 |

Rebuilt without an edit, 75 PRs gave back their stored graph. The largest difference was 2e-06 in an embedding and 8e-04 in a score. 13 PRs did not and are left out.

Edits that could not be rebuilt: real: the edit takes the whole file out of the PR (3).
