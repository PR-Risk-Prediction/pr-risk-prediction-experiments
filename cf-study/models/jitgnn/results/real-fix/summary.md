# Real fixes put into the commits that needed them: JITGNN

Written by `explainers/given-edits/report.py`, which also holds the rule.

**The model does not react to real fixes.**

| The rule | Limit | Found | Holds |
|---|---|---|---|
| The score falls when the fix goes in | 95% interval above 0 | -0.012 (-0.017 to -0.007) | no |
| It falls more than for random edits of the same size | p below 0.05, A12 at least 0.56 | +0.004 (-0.000 to +0.008), p 0.00049, A12 0.54 | no |
| It falls more than for ordinary later commits of about that size | p below 0.05, A12 at least 0.56 | +0.003 (-0.002 to +0.009), p 0.0018, A12 0.60 | yes |

On 486 flagged commits. A fall is the score before the edit minus the score after it, so + means "less risky now". The model flags a commit from 0.5 on.

## Every kind of edit

| Edit | Commits | Mean fall | 95% interval | Commits whose score falls | Flags that go |
|---|---|---|---|---|---|
| The real fix | 486 | -0.012 | -0.017 to -0.007 | 16% | 2% |
| Random edits of the same size | 486 | -0.016 | -0.020 to -0.011 | 18% | 1% |
| Ordinary later commits of about that size | 251 | -0.009 | -0.012 to -0.006 | 6% | 0% |
| The commit's own change undone there | 290 | +0.040 | +0.030 to +0.051 | 97% | 10% |

## By the size of the edit

Mean falls by how many more lines an edit puts in than it takes out, and the number of edits.

| Edit | more lines out than in | as many in as out | 1 to 5 more in | over 5 more in |
|---|---|---|---|---|
| The real fix | +0.007 (87) | -0.002 (115) | -0.008 (132) | -0.033 (152) |
| Random edits of the same size | -0.005 (415) | -0.004 (562) | -0.008 (661) | -0.038 (751) |
| Ordinary later commits of about that size | -0.009 (59) | -0.001 (243) | -0.012 (268) | -0.011 (120) |
| The commit's own change undone there | +0.052 (211) | +0.008 (55) | +0.003 (17) | +0.036 (7) |

## Every project

| Project | Flagged commits | Real fix | Random edits | Ordinary commits | Change undone | Flags that go with the real fix | with random edits | with ordinary commits |
|---|---|---|---|---|---|---|---|---|
| activemq | 2 | -0.006 | -0.000 | -0.013 | +0.003 | 0% | 0% | 0% |
| camel | 61 | -0.007 | -0.011 | -0.003 | +0.026 | 2% | 2% | 0% |
| cassandra | 24 | -0.006 | -0.017 | -0.008 | +0.023 | 4% | 2% | 0% |
| flink | 126 | -0.005 | -0.006 | -0.008 | +0.033 | 1% | 2% | 0% |
| groovy | 7 | -0.022 | -0.047 | -0.002 | +0.122 | 0% | 0% | 0% |
| hbase | 79 | -0.014 | -0.017 | -0.009 | +0.012 | 0% | 0% | 0% |
| hive | 99 | -0.023 | -0.022 | -0.006 | +0.067 | 2% | 2% | 0% |
| kafka | 41 | -0.022 | -0.034 | -0.015 | +0.054 | 2% | 1% | 0% |
| spark | 10 | +0.027 | -0.001 | -0.012 | +0.175 | 10% | 0% | 0% |
| zeppelin | 29 | -0.007 | -0.016 | -0.010 | +0.031 | 3% | 4% | 0% |
| zookeeper | 8 | -0.022 | -0.018 | -0.037 | +0.021 | 0% | 0% | 0% |

The columns from the real fix to the change undone are mean falls. 277 commits are not flagged and do not count here. Their mean fall with the real fix is -0.088.
