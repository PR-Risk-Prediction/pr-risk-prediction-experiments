# Real fixes replayed on methods-per_type-3 of draft-methods

Written by `python -m modelstudy replay`. The rule is in docs/decisions.md, 45 and 51.

**The model does not react to real fixes.**

| The rule | Limit | Found | Holds |
|---|---|---|---|
| The score falls when the fix goes in | 95% interval above 0 | -0.0001 (-0.0051 to +0.0059) | no |
| It falls more than for a random edit of the same size | p below 0.05, A12 at least 0.56 | +0.0042 (+0.0005 to +0.0086), p 0.116, A12 0.53 | no |
| It falls more than for an ordinary later commit of about that size | p below 0.05, A12 at least 0.56 | +0.0070 (+0.0010 to +0.0139), p 0.013, A12 0.64 | yes |

A fall is the score before the edit minus the score after it, so + means "less risky now". The unit is the PR, and the score is the mean of 3 models.

## Every kind of edit

| Edit | PRs | Fixes | Mean fall | 95% interval | PRs whose score falls | Flags that clear |
|---|---|---|---|---|---|---|
| Real fixes | 46 | 65 | -0.0001 | -0.0051 to +0.0059 | 37% | 2% of 41 PRs |
| Random edits of the same size | 46 | 65 | -0.0043 | -0.0090 to -0.0001 | 37% | 1% of 41 PRs |
| Ordinary later commits of about that size | 26 | 35 | -0.0064 | -0.0150 to -0.0005 | 31% | 1% of 24 PRs |
| The PR's own change taken back there | 32 | 43 | +0.0058 | +0.0029 to +0.0091 | 81% | 0% of 28 PRs |

## Real fixes against the other edits

On the fixes that have both kinds of edit.

| Compared with | PRs | Real fixes | The others | Difference | 95% interval | p | A12 | Models that agree |
|---|---|---|---|---|---|---|---|---|
| Random edits of the same size | 46 | -0.0001 | -0.0043 | +0.0042 | +0.0005 to +0.0086 | 0.116 | 0.53 | 3 of 3 |
| Ordinary later commits of about that size | 26 | +0.0006 | -0.0064 | +0.0070 | +0.0010 to +0.0139 | 0.013 | 0.64 | 3 of 3 |
| The PR's own change taken back there | 32 | -0.0041 | +0.0058 | -0.0099 | -0.0160 to -0.0049 | below 0.001 | 0.20 | 0 of 3 |

## Which part of the score moves

The score before the softmax is a sum, so its fall splits exactly.

| Part | Real fixes | Random edits of the same size | Ordinary later commits of about that size | The PR's own change taken back there |
|---|---|---|---|---|
| Numbers that count changed lines, files and statements | -0.003 (-0.013 to +0.006) | -0.005 (-0.015 to +0.003) | -0.001 (-0.006 to +0.005) | +0.009 (+0.005 to +0.014) |
| Numbers that count what the methods contain (ifs, loops, calls) | -0.005 (-0.011 to -0.001) | -0.005 (-0.008 to -0.001) | -0.008 (-0.017 to -0.002) | +0.010 (-0.000 to +0.025) |
| Other numbers (flags, tests) | -0.000 (-0.004 to +0.002) | +0.001 (-0.003 to +0.005) | -0.009 (-0.019 to -0.001) | -0.000 (-0.001 to +0.001) |
| The GNN part, which reads the code's text | +0.008 (-0.010 to +0.033) | -0.010 (-0.023 to -0.000) | -0.009 (-0.037 to +0.009) | +0.007 (+0.000 to +0.014) |
| Sum | -0.001 | -0.019 | -0.027 | +0.026 |

The 8 numbers that move the score most when a real fix goes in:

| Number | Real fixes | Random edits |
|---|---|---|
| `n_updated`, largest among the methods | +0.007 | +0.007 |
| `total_churn` of the PR | -0.004 | -0.004 |
| `additions`, largest among the files | -0.003 | -0.003 |
| `n_catch`, largest among the methods | -0.003 | -0.002 |
| `deletions`, largest among the files | -0.002 | -0.002 |
| `deletions`, mean over the files | +0.002 | +0.002 |
| `additions`, largest among the commits | -0.002 | -0.002 |
| `change_renamed`, largest among the methods | -0.002 | -0.002 |

## What was replayed

203 later fixes change source files of 83 of the 202 buggy PRs. 65 could be put on, in 46 PRs.

| Outcome | Fixes |
|---|---|
| conflict | 127 |
| replayed | 65 |
| the fix is not in the clone | 6 |
| no random edit of its size | 3 |
| the fix removes, adds or renames the file | 2 |

Rebuilt without an edit, 46 PRs gave back their stored graph. The largest difference was 3e-06 in an embedding and 5e-07 in a score. 0 PRs did not and are left out.
