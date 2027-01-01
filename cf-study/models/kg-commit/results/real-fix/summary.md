# Real fixes put into the commits that needed them: KG-Commit

Written by `explainers/given-edits/report.py`, which also holds the rule.

**The model does not react to real fixes.**

| The rule | Limit | Found | Holds |
|---|---|---|---|
| The score falls when the fix goes in | 95% interval above 0 | -0.011 (-0.014 to -0.009) | no |
| It falls more than for random edits of the same size | p below 0.05, A12 at least 0.56 | +0.004 (+0.003 to +0.006), p 9.6e-07, A12 0.53 | no |
| It falls more than for ordinary later commits of about that size | p below 0.05, A12 at least 0.56 | +0.002 (+0.000 to +0.004), p 0.00023, A12 0.54 | no |

On 1,470 flagged commits. A fall is the score before the edit minus the score after it, so + means "less risky now". The model flags a commit from 0.5 on.

## Every kind of edit

| Edit | Commits | Mean fall | 95% interval | Commits whose score falls | Flags that go |
|---|---|---|---|---|---|
| The real fix | 1,470 | -0.011 | -0.014 to -0.009 | 30% | 1% |
| Random edits of the same size | 1,470 | -0.016 | -0.018 to -0.014 | 29% | 1% |
| Ordinary later commits of about that size | 840 | -0.011 | -0.013 to -0.009 | 29% | 0% |
| The commit's own change undone there | 918 | +0.026 | +0.022 to +0.029 | 78% | 8% |

## By the size of the edit

Mean falls by how many more lines an edit puts in than it takes out, and the number of edits.

| Edit | more lines out than in | as many in as out | 1 to 5 more in | over 5 more in |
|---|---|---|---|---|
| The real fix | -0.004 (242) | -0.002 (359) | -0.009 (404) | -0.025 (465) |
| Random edits of the same size | -0.008 (1,151) | -0.005 (1,701) | -0.013 (2,076) | -0.032 (2,309) |
| Ordinary later commits of about that size | -0.006 (214) | -0.006 (963) | -0.012 (993) | -0.023 (416) |
| The commit's own change undone there | +0.032 (637) | +0.012 (198) | +0.008 (56) | +0.022 (27) |

## Every project

| Project | Flagged commits | Real fix | Random edits | Ordinary commits | Change undone | Flags that go with the real fix | with random edits | with ordinary commits |
|---|---|---|---|---|---|---|---|---|
| activemq | 72 | -0.015 | -0.019 | -0.011 | +0.016 | 1% | 0% | 0% |
| camel | 328 | -0.014 | -0.017 | -0.007 | +0.026 | 0% | 0% | 0% |
| cassandra | 248 | -0.014 | -0.017 | -0.013 | +0.017 | 0% | 1% | 0% |
| flink | 132 | -0.004 | -0.005 | -0.006 | +0.003 | 0% | 0% | 0% |
| groovy | 107 | -0.017 | -0.019 | -0.017 | +0.063 | 0% | 3% | 0% |
| hbase | 157 | -0.002 | -0.009 | -0.014 | +0.029 | 3% | 3% | 1% |
| hive | 302 | -0.014 | -0.024 | -0.014 | +0.035 | 1% | 1% | 1% |
| kafka | 44 | -0.012 | -0.013 | -0.008 | +0.017 | 0% | 2% | 0% |
| spark | 25 | -0.001 | -0.004 | +0.005 | +0.027 | 0% | 0% | 0% |
| zeppelin | 36 | -0.001 | -0.003 | -0.001 | +0.001 | 0% | 0% | 0% |
| zookeeper | 19 | -0.002 | -0.007 | -0.017 | +0.009 | 0% | 0% | 0% |

The columns from the real fix to the change undone are mean falls. 1,145 commits are not flagged and do not count here. Their mean fall with the real fix is -0.048.

Not asked about: not served by the model (15); the model's parser cannot read the fixed file (1).
