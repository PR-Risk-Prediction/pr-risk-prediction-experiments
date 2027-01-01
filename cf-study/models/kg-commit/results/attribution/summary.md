# LIME and KernelSHAP on KG-Commit

1,470 flagged commits. A share is the part of everything that raises the score, as the mean over the commits. Top: how often this input raises the score most.

| Input | LIME: share | LIME: top | KernelSHAP: share | KernelSHAP: top |
|---|---|---|---|---|
| Kinds of code change, such as an added if | 30.8% | 29.9% | 30.6% | 41.1% |
| Words of the changed code, as text | 37.1% | 52.2% | 30.4% | 40.6% |
| Words, as links to earlier commits | 5.0% | 1.4% | 6.5% | 2.0% |
| Past bugs and changes of the files | 17.5% | 16.1% | 15.1% | 15.0% |
| Files, as links to earlier commits | 5.3% | 0.3% | 10.6% | 1.1% |
| Author | 1.6% | 0.0% | 4.4% | 0.2% |
| Commit message | 1.8% | 0.0% | 1.7% | 0.0% |
| Hour and weekday | 1.0% | 0.0% | 0.7% | 0.0% |

| Kind | LIME: share | LIME: top | KernelSHAP: share | KernelSHAP: top |
|---|---|---|---|---|
| Code | 73.0% | 83.5% | 67.5% | 83.7% |
| Files and their history | 22.7% | 16.5% | 25.7% | 16.1% |
| Author | 1.6% | 0.0% | 4.4% | 0.2% |
| Commit message | 1.8% | 0.0% | 1.7% | 0.0% |
| Time | 1.0% | 0.0% | 0.7% | 0.0% |

Median score: 72%, and 9% with every input hidden. The two methods name the same top input in 86% of the commits. KernelSHAP is exact here, because it scored all combinations of the eight inputs. LIME's straight line fits with a median R2 of 0.83.
