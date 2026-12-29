# Real fixes replayed on after-10 of compare-trial

Written by `python -m modelstudy replay`. The rule is in docs/decisions.md, 45 and 51.

**The model does not react to real fixes.**

| The rule | Limit | Found | Holds |
|---|---|---|---|
| The score falls when the fix goes in | 95% interval above 0 | +0.0133 (+0.0035 to +0.0234) | yes |
| It falls more than for a random edit of the same size | p below 0.05, A12 at least 0.56 | +0.0347 (+0.0247 to +0.0460), p below 0.001, A12 0.76 | yes |
| It falls more than for an ordinary later commit of about that size | p below 0.05, A12 at least 0.56 | +0.0099 (-0.0008 to +0.0221), p 0.119, A12 0.56 | no |

A fall is the score before the edit minus the score after it, so + means "less risky now". The unit is the PR, and the score is the mean of 5 models.

## Every kind of edit

| Edit | PRs | Fixes | Mean fall | 95% interval | PRs whose score falls | Flags that clear |
|---|---|---|---|---|---|---|
| Real fixes | 85 | 115 | +0.0133 | +0.0035 to +0.0234 | 59% | 4% of 64 PRs |
| Random edits of the same size | 88 | 118 | -0.0210 | -0.0317 to -0.0105 | 20% | 2% of 66 PRs |
| Ordinary later commits of about that size | 48 | 62 | -0.0003 | -0.0091 to +0.0086 | 46% | 3% of 36 PRs |
| The PR's own change taken back there | 61 | 81 | +0.0079 | +0.0003 to +0.0168 | 62% | 3% of 46 PRs |

## Real fixes against the other edits

On the fixes that have both kinds of edit.

| Compared with | PRs | Real fixes | The others | Difference | 95% interval | p | A12 | Models that agree |
|---|---|---|---|---|---|---|---|---|
| Random edits of the same size | 85 | +0.0133 | -0.0214 | +0.0347 | +0.0247 to +0.0460 | below 0.001 | 0.76 | 5 of 5 |
| Ordinary later commits of about that size | 47 | +0.0090 | -0.0009 | +0.0099 | -0.0008 to +0.0221 | 0.119 | 0.56 | 5 of 5 |
| The PR's own change taken back there | 61 | +0.0108 | +0.0079 | +0.0029 | -0.0095 to +0.0162 | 0.603 | 0.47 | 5 of 5 |

## Which part of the score moves

The score before the softmax is a sum, so its fall splits exactly.

| Part | Real fixes | Random edits of the same size | Ordinary later commits of about that size | The PR's own change taken back there |
|---|---|---|---|---|
| Numbers that count changed lines, files and statements | -0.015 (-0.023 to -0.009) | -0.011 (-0.021 to -0.000) | -0.006 (-0.011 to -0.003) | +0.019 (+0.006 to +0.038) |
| Numbers that count what the methods contain (ifs, loops, calls) | -0.015 (-0.024 to -0.007) | -0.017 (-0.025 to -0.010) | -0.006 (-0.010 to -0.001) | +0.007 (+0.002 to +0.014) |
| Other numbers (flags, tests) | +0.004 (+0.001 to +0.007) | +0.002 (-0.000 to +0.005) | +0.001 (-0.000 to +0.003) | -0.000 (-0.002 to +0.001) |
| The GNN part, which reads the code's text | +0.044 (+0.013 to +0.081) | +0.012 (-0.011 to +0.040) | +0.005 (-0.029 to +0.039) | +0.012 (-0.024 to +0.056) |
| The added layer, which reads the code's text of the whole PR | +0.046 (+0.015 to +0.082) | -0.099 (-0.147 to -0.057) | +0.003 (-0.010 to +0.016) | -0.000 (-0.013 to +0.013) |
| Sum | +0.064 | -0.112 | -0.003 | +0.038 |

The 8 numbers that move the score most when a real fix goes in:

| Number | Real fixes | Random edits |
|---|---|---|
| `total_churn` of the PR | -0.007 | -0.005 |
| `deletions`, largest among the files | -0.007 | -0.007 |
| `deletions`, largest among the commits | -0.007 | -0.006 |
| `n_return`, largest among the methods | -0.005 | -0.006 |
| `n_updated`, largest among the methods | +0.005 | +0.004 |
| `n_catch`, largest among the methods | -0.004 | -0.003 |
| `change_renamed`, largest among the methods | -0.004 | -0.006 |
| `n_ternary`, largest among the methods | +0.003 | +0.002 |

## What was replayed

396 later fixes change source files of 189 of the 363 buggy PRs. 118 could be put on, in 88 PRs.

| Outcome | Fixes |
|---|---|
| conflict | 262 |
| replayed | 118 |
| the fix is not in the clone | 9 |
| the fix removes, adds or renames the file | 4 |
| no random edit of its size | 3 |

Rebuilt without an edit, 88 PRs gave back their stored graph. The largest difference was 5e-06 in an embedding and 2e-06 in a score. 0 PRs did not and are left out.

Edits that could not be rebuilt: real: the edit takes the whole file out of the PR (3).
