# Real fixes replayed on weight-0.3 of compare-trial

Written by `python -m modelstudy replay`. The rule is in docs/decisions.md, 45 and 51.

**The model does not react to real fixes.**

| The rule | Limit | Found | Holds |
|---|---|---|---|
| The score falls when the fix goes in | 95% interval above 0 | +0.0024 (-0.0018 to +0.0069) | no |
| It falls more than for a random edit of the same size | p below 0.05, A12 at least 0.56 | +0.0055 (+0.0032 to +0.0080), p below 0.001, A12 0.61 | yes |
| It falls more than for an ordinary later commit of about that size | p below 0.05, A12 at least 0.56 | -0.0010 (-0.0064 to +0.0038), p 0.937, A12 0.50 | no |

A fall is the score before the edit minus the score after it, so + means "less risky now". The unit is the PR, and the score is the mean of 5 models.

## Every kind of edit

| Edit | PRs | Fixes | Mean fall | 95% interval | PRs whose score falls | Flags that clear |
|---|---|---|---|---|---|---|
| Real fixes | 85 | 115 | +0.0024 | -0.0018 to +0.0069 | 60% | 3% of 49 PRs |
| Random edits of the same size | 88 | 118 | -0.0031 | -0.0069 to +0.0003 | 41% | 4% of 49 PRs |
| Ordinary later commits of about that size | 48 | 62 | +0.0043 | +0.0004 to +0.0088 | 60% | 4% of 28 PRs |
| The PR's own change taken back there | 61 | 81 | +0.0004 | -0.0029 to +0.0039 | 52% | 1% of 35 PRs |

## Real fixes against the other edits

On the fixes that have both kinds of edit.

| Compared with | PRs | Real fixes | The others | Difference | 95% interval | p | A12 | Models that agree |
|---|---|---|---|---|---|---|---|---|
| Random edits of the same size | 85 | +0.0024 | -0.0031 | +0.0055 | +0.0032 to +0.0080 | below 0.001 | 0.61 | 5 of 5 |
| Ordinary later commits of about that size | 47 | +0.0022 | +0.0033 | -0.0010 | -0.0064 to +0.0038 | 0.937 | 0.50 | 4 of 5 |
| The PR's own change taken back there | 61 | -0.0017 | +0.0004 | -0.0021 | -0.0081 to +0.0035 | 0.963 | 0.49 | 2 of 5 |

## Which part of the score moves

The score before the softmax is a sum, so its fall splits exactly.

| Part | Real fixes | Random edits of the same size | Ordinary later commits of about that size | The PR's own change taken back there |
|---|---|---|---|---|
| Numbers that count changed lines, files and statements | -0.007 (-0.012 to -0.003) | -0.012 (-0.017 to -0.007) | -0.001 (-0.003 to +0.001) | +0.007 (+0.001 to +0.016) |
| Numbers that count what the methods contain (ifs, loops, calls) | +0.001 (-0.005 to +0.008) | +0.002 (-0.003 to +0.009) | +0.002 (-0.003 to +0.009) | -0.002 (-0.007 to +0.003) |
| Other numbers (flags, tests) | +0.003 (-0.002 to +0.008) | -0.002 (-0.007 to +0.002) | +0.003 (-0.000 to +0.006) | -0.005 (-0.008 to -0.002) |
| The GNN part, which reads the code's text | +0.013 (-0.002 to +0.029) | -0.002 (-0.015 to +0.011) | +0.014 (+0.001 to +0.029) | +0.001 (-0.009 to +0.011) |
| Sum | +0.011 | -0.013 | +0.018 | +0.002 |

The 8 numbers that move the score most when a real fix goes in:

| Number | Real fixes | Random edits |
|---|---|---|
| `test_to_src_ratio` of the PR | +0.006 | +0.005 |
| `n_deleted`, largest among the methods | -0.004 | -0.008 |
| `n_ternary`, largest among the methods | +0.004 | +0.003 |
| `change_deleted`, largest among the methods | -0.004 | -0.007 |
| `n_throw`, largest among the methods | +0.004 | +0.005 |
| `total_churn` of the PR | -0.003 | -0.002 |
| `deletions`, largest among the commits | -0.003 | -0.003 |
| `is_source`, mean over the methods | +0.003 | +0.003 |

## What was replayed

396 later fixes change source files of 189 of the 363 buggy PRs. 118 could be put on, in 88 PRs.

| Outcome | Fixes |
|---|---|
| conflict | 262 |
| replayed | 118 |
| the fix is not in the clone | 9 |
| the fix removes, adds or renames the file | 4 |
| no random edit of its size | 3 |

Rebuilt without an edit, 88 PRs gave back their stored graph. The largest difference was 5e-06 in an embedding and 6e-07 in a score. 0 PRs did not and are left out.

Edits that could not be rebuilt: real: the edit takes the whole file out of the PR (3).
