# Real fixes replayed on pdg-per_type-2 of replay-graphs

Written by `python -m modelstudy replay`. The rule is in docs/decisions.md, 45 and 51.

**The model does not react to real fixes.**

| The rule | Limit | Found | Holds |
|---|---|---|---|
| The score falls when the fix goes in | 95% interval above 0 | -0.0112 (-0.0185 to -0.0054) | no |
| It falls more than for a random edit of the same size | p below 0.05, A12 at least 0.56 | +0.0007 (-0.0033 to +0.0047), p 0.761, A12 0.53 | no |
| It falls more than for an ordinary later commit of about that size | p below 0.05, A12 at least 0.56 | +0.0041 (+0.0005 to +0.0081), p 0.210, A12 0.53 | no |

A fall is the score before the edit minus the score after it, so + means "less risky now". The unit is the PR, and the score is the mean of 10 models.

## Every kind of edit

| Edit | PRs | Fixes | Mean fall | 95% interval | PRs whose score falls | Flags that clear |
|---|---|---|---|---|---|---|
| Real fixes | 97 | 122 | -0.0112 | -0.0185 to -0.0054 | 34% | 1% of 70 PRs |
| Random edits of the same size | 97 | 122 | -0.0120 | -0.0182 to -0.0066 | 28% | 2% of 70 PRs |
| Ordinary later commits of about that size | 61 | 67 | -0.0068 | -0.0129 to -0.0024 | 41% | 1% of 48 PRs |
| The PR's own change taken back there | 67 | 78 | +0.0119 | +0.0032 to +0.0234 | 66% | 4% of 49 PRs |

## Real fixes against the other edits

On the fixes that have both kinds of edit.

| Compared with | PRs | Real fixes | The others | Difference | 95% interval | p | A12 | Models that agree |
|---|---|---|---|---|---|---|---|---|
| Random edits of the same size | 97 | -0.0112 | -0.0120 | +0.0007 | -0.0033 to +0.0047 | 0.761 | 0.53 | 6 of 10 |
| Ordinary later commits of about that size | 61 | -0.0028 | -0.0068 | +0.0041 | +0.0005 to +0.0081 | 0.210 | 0.53 | 10 of 10 |
| The PR's own change taken back there | 67 | -0.0113 | +0.0119 | -0.0232 | -0.0390 to -0.0110 | below 0.001 | 0.27 | 0 of 10 |

## Which part of the score moves

The score before the softmax is a sum, so its fall splits exactly.

| Part | Real fixes | Random edits of the same size | Ordinary later commits of about that size | The PR's own change taken back there |
|---|---|---|---|---|
| Numbers that count changed lines, files and statements | -0.026 (-0.037 to -0.016) | -0.021 (-0.033 to -0.012) | -0.004 (-0.011 to +0.001) | +0.013 (+0.006 to +0.021) |
| Numbers that count what the methods contain (ifs, loops, calls) | -0.000 (-0.007 to +0.006) | -0.008 (-0.016 to -0.001) | -0.009 (-0.018 to -0.000) | +0.012 (+0.001 to +0.025) |
| Other numbers (flags, tests) | +0.001 (-0.001 to +0.004) | +0.006 (+0.002 to +0.010) | +0.002 (-0.001 to +0.005) | -0.001 (-0.003 to +0.001) |
| The GNN part, which reads the code's text | -0.025 (-0.045 to -0.008) | -0.028 (-0.048 to -0.010) | -0.018 (-0.032 to -0.007) | +0.028 (-0.001 to +0.065) |
| Sum | -0.049 | -0.052 | -0.028 | +0.052 |

The 8 numbers that move the score most when a real fix goes in:

| Number | Real fixes | Random edits |
|---|---|---|
| `total_churn` of the PR | -0.010 | -0.009 |
| `additions`, largest among the files | -0.008 | -0.008 |
| `deletions`, largest among the files | -0.007 | -0.006 |
| `n_ternary`, largest among the methods | +0.005 | +0.005 |
| `n_moved`, largest among the methods | -0.005 | -0.004 |
| `n_updated`, largest among the methods | +0.005 | +0.006 |
| `deletions`, largest among the commits | -0.005 | -0.005 |
| `change_renamed`, largest among the methods | -0.004 | -0.003 |

## What was replayed

481 later fixes change source files of 211 of the 452 buggy PRs. 128 could be put on, in 102 PRs.

| Outcome | Fixes |
|---|---|
| conflict | 307 |
| replayed | 128 |
| the fix is not in the clone | 22 |
| the fix removes, adds or renames the file | 13 |
| no random edit of its size | 11 |

Rebuilt without an edit, 97 PRs gave back their stored graph. The largest difference was 4e-07 in an embedding and 8e-04 in a score. 5 PRs did not and are left out.
