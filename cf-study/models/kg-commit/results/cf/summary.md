# OFS and OBS on KG-Commit

1,470 flagged commits with a known fix, 5 runs that differ in the seed only.

| Run | Flags removed | Share | 95% range | Links changed (median) | Seconds | Graphs scored |
|---|---|---|---|---|---|---|
| seed0 | 467 | 31.8% | 29.4 to 34.2% | 3 | 1.9 | 30 |
| seed1 | 421 | 28.6% | 26.4 to 31.0% | 3 | 1.9 | 31 |
| seed2 | 459 | 31.2% | 28.9 to 33.6% | 3 | 1.9 | 30 |
| seed3 | 447 | 30.4% | 28.1 to 32.8% | 3 | 1.9 | 33 |
| seed4 | 430 | 29.3% | 27.0 to 31.6% | 3.5 | 2.0 | 32 |
| mean | 444.8 | 30.3% | | | | |
| in at least one run | 617 | 42.0% | | | | |
| in every run | 283 | 19.3% | | | | |

| Project | Flagged | Removed per run | Share |
|---|---|---|---|
| camel | 328 | 173.8 | 53.0% |
| hive | 302 | 35.0 | 11.6% |
| cassandra | 248 | 61.4 | 24.8% |
| hbase | 157 | 44.8 | 28.5% |
| flink | 132 | 39.6 | 30.0% |
| groovy | 107 | 37.6 | 35.1% |
| activemq | 72 | 12.8 | 17.8% |
| kafka | 44 | 23.6 | 53.6% |
| zeppelin | 36 | 6.6 | 18.3% |
| spark | 25 | 1.4 | 5.6% |
| zookeeper | 19 | 8.2 | 43.2% |

What the changes touch, in the 2,224 removed flags of all runs:

| Link | Can a code edit do it? | Removed flags that change it | Share | Links |
|---|---|---|---|---|
| A kind of code change, taken away | yes | 1,354 | 60.9% | 5,925 |
| A kind of code change, added | yes | 482 | 21.7% | 744 |
| A word that only the code says | yes | 1,806 | 81.2% | 4,697 |
| A word of the commit message | no | 982 | 44.2% | 1,455 |
| A file | no | 175 | 7.9% | 249 |
| The author | no | 9 | 0.4% | 9 |
| Only links that a code edit can change | yes | 1,172 | 52.7% | |

In 2,001 of them a changed link stands for lines of code that the commit added, and for half of these that is at least 83% of the code it added. 91.5% point at a file that the real fix changes and 72.3% at a line that it changes. As many lines of code, drawn at random from those it added, would do so in 74.2%. The difference is -1.9 points (95% range -4.1 to +0.2, from drawing commits). Of the lines pointed at, 13.6% are lines of the fix; of all the code it added, 13.0%.

Median score before: 62% for flags removed in some run, 80% for flags never removed. After a removal: 49.6%. Two runs that remove the same flag share 37% of their changed links.

# Token edits on KG-Commit

474 of these commits, drawn at random, up to 50 per project.

| | As in the paper | Only if the code still parses |
|---|---|---|
| Flags removed | 147 (31.0%, 95% range 27.0 to 35.3%) | 46 (9.7%, 95% range 7.4 to 12.7%) |
| Tokens changed (median) | 1 | 1 |
| Score drop (median) | 0.228 | 0.054 |
| In a file that the real fix changes | 71.9% | 82.9% |
| On a line that the real fix changes | 11.1% | 26.8% |
| As many random lines of code from the diff | 13.9% | 25.2% |
| Change a line that the commit wrote | 44.9% | 54.3% |

| Project | Tried | As in the paper | Code still parses |
|---|---|---|---|
| activemq | 50 | 16 | 6 |
| camel | 50 | 16 | 3 |
| cassandra | 50 | 19 | 7 |
| flink | 50 | 3 | 1 |
| groovy | 50 | 31 | 13 |
| hbase | 50 | 16 | 5 |
| hive | 50 | 19 | 4 |
| kafka | 44 | 16 | 5 |
| zeppelin | 36 | 4 | 1 |
| spark | 25 | 0 | 0 |
| zookeeper | 19 | 7 | 1 |

Median per commit: 85 seconds and 3,000 scored edits.

# Of 100 flagged commits, how many get an explanation that a developer could use?

Each line keeps only what passed the lines above. The last one is a comparison.

| Check | OFS and OBS | token edits |
|---|---|---|
| the flag goes | 30.3 | 31.0 |
| only the code changes | 15.9 | 31.0 |
| the code still parses | cannot be checked | 9.7 |
| at most 5 changes | 12.6 | 9.7 |
| on a line of the real fix | 7.6 | 2.3 |
| as many random lines | 8.2 | 2.2 |
