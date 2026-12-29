# Real fixes replayed on draft of draft-fix

Written by `python -m modelstudy replay`. The rule is in docs/decisions.md, 45 and 51.

**The model does not react to real fixes.**

| The rule | Limit | Found | Holds |
|---|---|---|---|
| The score falls when the fix goes in | 95% interval above 0 | -0.0122 (-0.0188 to -0.0069) | no |
| It falls more than for a random edit of the same size | p below 0.05, A12 at least 0.56 | +0.0017 (-0.0013 to +0.0047), p 0.644, A12 0.54 | no |
| It falls more than for an ordinary later commit of about that size | p below 0.05, A12 at least 0.56 | +0.0019 (-0.0012 to +0.0052), p 0.811, A12 0.50 | no |

A fall is the score before the edit minus the score after it, so + means "less risky now". The unit is the PR, and the score is the mean of 10 models.

## Every kind of edit

| Edit | PRs | Fixes | Mean fall | 95% interval | PRs whose score falls | Flags that clear |
|---|---|---|---|---|---|---|
| Real fixes | 102 | 128 | -0.0122 | -0.0188 to -0.0069 | 30% | 1% of 65 PRs |
| Random edits of the same size | 102 | 128 | -0.0139 | -0.0199 to -0.0090 | 26% | 1% of 65 PRs |
| Ordinary later commits of about that size | 65 | 72 | -0.0057 | -0.0097 to -0.0024 | 48% | 1% of 46 PRs |
| The PR's own change taken back there | 71 | 83 | +0.0096 | +0.0021 to +0.0196 | 65% | 4% of 47 PRs |

## Real fixes against the other edits

On the fixes that have both kinds of edit.

| Compared with | PRs | Real fixes | The others | Difference | 95% interval | p | A12 | Models that agree |
|---|---|---|---|---|---|---|---|---|
| Random edits of the same size | 102 | -0.0122 | -0.0139 | +0.0017 | -0.0013 to +0.0047 | 0.644 | 0.54 | 8 of 10 |
| Ordinary later commits of about that size | 65 | -0.0039 | -0.0057 | +0.0019 | -0.0012 to +0.0052 | 0.811 | 0.50 | 10 of 10 |
| The PR's own change taken back there | 71 | -0.0117 | +0.0096 | -0.0213 | -0.0335 to -0.0115 | below 0.001 | 0.26 | 0 of 10 |

## Which part of the score moves

The score before the softmax is a sum, so its fall splits exactly.

| Part | Real fixes | Random edits of the same size | Ordinary later commits of about that size | The PR's own change taken back there |
|---|---|---|---|---|
| Numbers that count changed lines, files and statements | -0.029 (-0.042 to -0.017) | -0.025 (-0.037 to -0.014) | -0.005 (-0.012 to -0.000) | +0.015 (+0.007 to +0.023) |
| Numbers that count what the methods contain (ifs, loops, calls) | -0.010 (-0.017 to -0.003) | -0.016 (-0.025 to -0.008) | -0.011 (-0.020 to -0.003) | +0.017 (+0.004 to +0.035) |
| Other numbers (flags, tests) | -0.000 (-0.003 to +0.002) | +0.005 (+0.001 to +0.009) | +0.001 (-0.002 to +0.004) | -0.001 (-0.003 to +0.001) |
| The GNN part, which reads the code's text | -0.015 (-0.031 to -0.002) | -0.026 (-0.043 to -0.011) | -0.009 (-0.017 to -0.002) | +0.012 (-0.012 to +0.040) |
| Sum | -0.054 | -0.062 | -0.024 | +0.042 |

The 8 numbers that move the score most when a real fix goes in:

| Number | Real fixes | Random edits |
|---|---|---|
| `total_churn` of the PR | -0.009 | -0.009 |
| `additions`, largest among the files | -0.007 | -0.007 |
| `n_moved`, largest among the methods | -0.007 | -0.006 |
| `deletions`, largest among the files | -0.007 | -0.007 |
| `change_renamed`, largest among the methods | -0.006 | -0.004 |
| `n_catch`, largest among the methods | -0.006 | -0.008 |
| `deletions`, largest among the commits | -0.005 | -0.005 |
| `n_updated`, largest among the methods | +0.005 | +0.005 |

## What was replayed

481 later fixes change source files of 211 of the 452 buggy PRs. 128 could be put on, in 102 PRs.

| Outcome | Fixes |
|---|---|
| conflict | 307 |
| replayed | 128 |
| the fix is not in the clone | 22 |
| the fix removes, adds or renames the file | 13 |
| no random edit of its size | 11 |

Rebuilt without an edit, 102 PRs gave back their stored graph. The largest difference was 2e-07 in an embedding and 6e-07 in a score. 0 PRs did not and are left out.
