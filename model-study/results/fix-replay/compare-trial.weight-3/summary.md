# Real fixes replayed on weight-3 of compare-trial

Written by `python -m modelstudy replay`. The rule is in docs/decisions.md, 45 and 51.

**The model does not react to real fixes.**

| The rule | Limit | Found | Holds |
|---|---|---|---|
| The score falls when the fix goes in | 95% interval above 0 | +0.0186 (+0.0087 to +0.0295) | yes |
| It falls more than for a random edit of the same size | p below 0.05, A12 at least 0.56 | +0.0232 (+0.0147 to +0.0329), p below 0.001, A12 0.70 | yes |
| It falls more than for an ordinary later commit of about that size | p below 0.05, A12 at least 0.56 | +0.0064 (-0.0033 to +0.0173), p 0.141, A12 0.52 | no |

A fall is the score before the edit minus the score after it, so + means "less risky now". The unit is the PR, and the score is the mean of 5 models.

## Every kind of edit

| Edit | PRs | Fixes | Mean fall | 95% interval | PRs whose score falls | Flags that clear |
|---|---|---|---|---|---|---|
| Real fixes | 85 | 115 | +0.0186 | +0.0087 to +0.0295 | 71% | 5% of 77 PRs |
| Random edits of the same size | 88 | 118 | -0.0055 | -0.0121 to +0.0020 | 30% | 3% of 80 PRs |
| Ordinary later commits of about that size | 48 | 62 | +0.0039 | -0.0041 to +0.0127 | 58% | 4% of 43 PRs |
| The PR's own change taken back there | 61 | 81 | -0.0091 | -0.0187 to -0.0014 | 38% | 1% of 54 PRs |

## Real fixes against the other edits

On the fixes that have both kinds of edit.

| Compared with | PRs | Real fixes | The others | Difference | 95% interval | p | A12 | Models that agree |
|---|---|---|---|---|---|---|---|---|
| Random edits of the same size | 85 | +0.0186 | -0.0046 | +0.0232 | +0.0147 to +0.0329 | below 0.001 | 0.70 | 5 of 5 |
| Ordinary later commits of about that size | 47 | +0.0119 | +0.0055 | +0.0064 | -0.0033 to +0.0173 | 0.141 | 0.52 | 3 of 5 |
| The PR's own change taken back there | 61 | +0.0084 | -0.0091 | +0.0175 | +0.0057 to +0.0300 | 0.005 | 0.65 | 4 of 5 |

## Which part of the score moves

The score before the softmax is a sum, so its fall splits exactly.

| Part | Real fixes | Random edits of the same size | Ordinary later commits of about that size | The PR's own change taken back there |
|---|---|---|---|---|
| Numbers that count changed lines, files and statements | +0.011 (+0.007 to +0.017) | +0.002 (-0.003 to +0.007) | +0.007 (+0.004 to +0.009) | -0.011 (-0.019 to -0.006) |
| Numbers that count what the methods contain (ifs, loops, calls) | +0.018 (+0.006 to +0.032) | +0.020 (+0.008 to +0.034) | +0.011 (+0.000 to +0.025) | -0.012 (-0.023 to -0.003) |
| Other numbers (flags, tests) | +0.009 (+0.003 to +0.015) | +0.004 (-0.000 to +0.010) | +0.004 (+0.000 to +0.009) | -0.008 (-0.012 to -0.005) |
| The GNN part, which reads the code's text | +0.050 (+0.001 to +0.102) | -0.119 (-0.160 to -0.078) | -0.014 (-0.055 to +0.027) | -0.015 (-0.053 to +0.021) |
| Sum | +0.087 | -0.093 | +0.009 | -0.046 |

The 8 numbers that move the score most when a real fix goes in:

| Number | Real fixes | Random edits |
|---|---|---|
| `test_to_src_ratio` of the PR | +0.008 | +0.007 |
| `n_deleted`, largest among the methods | -0.006 | -0.010 |
| `n_if`, largest among the methods | +0.006 | +0.006 |
| `n_throw`, largest among the methods | +0.005 | +0.006 |
| `change_deleted`, largest among the methods | -0.005 | -0.008 |
| `n_ternary`, largest among the methods | +0.004 | +0.003 |
| `is_source`, mean over the methods | +0.004 | +0.004 |
| `deletions`, largest among the files | +0.004 | +0.004 |

## What was replayed

396 later fixes change source files of 189 of the 363 buggy PRs. 118 could be put on, in 88 PRs.

| Outcome | Fixes |
|---|---|
| conflict | 262 |
| replayed | 118 |
| the fix is not in the clone | 9 |
| the fix removes, adds or renames the file | 4 |
| no random edit of its size | 3 |

Rebuilt without an edit, 88 PRs gave back their stored graph. The largest difference was 5e-06 in an embedding and 1e-06 in a score. 0 PRs did not and are left out.

Edits that could not be rebuilt: real: the edit takes the whole file out of the PR (3).
