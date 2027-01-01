# KG-Commit

A commit-level defect model that keeps a project's history in a knowledge graph
([paper](https://arxiv.org/abs/2609.06272), [code](https://github.com/Knowledge4Software/kg-commit)).

**State on 2 January 2027:** the full model runs on all eleven projects of the paper, from git alone. The adapter is
ready: our methods can change a commit and get the score that the model would have given it. The real-fix test is done,
and the model does not react to real fixes. All the methods that fit are run and scored: [OFS and OBS](#ofs-and-obs),
[token edits](#token-edits), and [LIME and KernelSHAP](#lime-and-kernelshap).

## Files

| File | What |
|---|---|
| `vendor/` | the authors' code, unchanged: 102 files from commit `56e39436121a8db8a79322b952a393000eccd10b` (22 September 2026), MIT licence. Do not edit it |
| `train.py` | runs the model: `links`, `score`, `table` |
| `changes.py` | the kinds of code change in a commit, for example "added an if" |
| `words.py` | the words of a commit, and the features of the text part |
| `imports.py` | which file imports which |
| `api.py` | the adapter for the harness: what a method sees of a commit, and what it may change |
| `moment.py` | scores any version of a commit with the model as it stood at that commit |
| `content.py` | reads a commit from git, and works out what an edit changes in its links and words |
| `surroundings.py` | the project context of a commit that leaves some of its files alone |
| `check.py` | checks the adapter against a scored run |
| `sample.py` | draws flagged commits at random, for the slow methods |
| `score_cf.py` | scores the runs: `links`, `tokens` and `tables` for the counterfactuals, `attribution` for LIME and KernelSHAP |
| `paper.json` | the paper's numbers, for the comparison |
| `env/requirements.txt` | the package versions the paper names |

Graphs, clones and results stay outside git.

## How the model works

Each commit is linked to the things it shares with earlier commits. Its risk comes from what happened to those
earlier commits. Three parts are added up by a small logistic regression:

| Part | Name in the paper | What it reads | Can a code edit change it? |
|---|---|---|---|
| Links to earlier commits | F (RN + PPR) | the files touched | only by putting a whole file back |
| | | the author | no |
| | | the kinds of code change | yes |
| | | the 20 most typical words of the commit message and the changed lines | only the words from the code |
| Text | G | words of the message and the changed lines, the message's intent, the hour and the weekday | partly |
| Project context | T | the past bugs and changes of the touched files, of the files linked to them by imports and of their package | only by putting a whole file back |

It is not a neural network. It needs no GPU.

There is no separate training and test set either. The model reads a project's commits in time order: it learns from
the first 5%, scores the next 200, sees their labels, learns again and goes on. So there is no single trained model.
Every commit is scored by the model as it stood at that moment, and a counterfactual has to use that same state. The
settings are the same for all projects (`vendor/inference/protocol.py`). Do not tune them.

## Run it

The work folder `W` needs the label files and a clone of each project:

```
W/data/apachejit/projects/apache_<project>.csv     from datasets/apachejit
W/repos/apache/<project>                           git clone --bare https://github.com/apache/<project>.git
```

Then, with Python 3.11 or newer and `env/requirements.txt` installed:

```bash
python train.py links --work W --jobs 18                     # all projects, or add --projects kafka zookeeper
python train.py score --work W --jobs 2 --threads 4
python train.py table --work W
```

Each step skips what is done, so a stopped run can be started again. Per project, `W/outputs/<project>/` gets
`scores.csv` (every scored commit with its score and decision), `results.json` and the logs.

On the department server everything is in `~/HDD_G2/cf-study/kg-commit/`: `repo` (a clone of this repository), `venv`,
`work` (the work folder), `graphs` and `neo4j`. All eleven projects took about an hour and a half there
from git, on 18 processor threads.

### From the authors' graphs instead

The authors publish a ready-made graph per project on [Zenodo](https://zenodo.org/records/22348686) (11.2 GB
together). They need Neo4j Community 2026.07 or newer with Java 21. The code's README says 5.x, but 5.x cannot open
them. No Docker is needed:

```bash
python train.py links --work W2 --graphs <folder with the .dump files> --neo4j <unpacked Neo4j> --java <Java 21>
```

The text part still reads the commits from the clones, because the graphs do not hold their diffs.

## Results

Macro-F1 / G-Mean / AUC, from git, run on 1 January 2027 (`python train.py table`):

| Project | Links, ours | paper | Full model, ours | paper |
|---|---|---|---|---|
| zookeeper | 0.647 / 0.657 / 0.684 | 0.651 / 0.661 / 0.683 | 0.746 / 0.757 / 0.789 | 0.707 / 0.714 / 0.802 |
| zeppelin | 0.525 / 0.490 / 0.654 | 0.525 / 0.491 / 0.654 | 0.655 / 0.657 / 0.744 | 0.648 / 0.650 / 0.755 |
| spark | 0.569 / 0.554 / 0.667 | 0.574 / 0.566 / 0.666 | 0.592 / 0.588 / 0.723 | 0.624 / 0.621 / 0.721 |
| kafka | 0.726 / 0.727 / 0.809 | 0.723 / 0.724 / 0.809 | 0.806 / 0.807 / 0.873 | 0.789 / 0.791 / 0.869 |
| activemq | 0.642 / 0.705 / 0.777 | 0.642 / 0.706 / 0.778 | 0.703 / 0.737 / 0.815 | 0.712 / 0.730 / 0.816 |
| hive | 0.642 / 0.579 / 0.768 | 0.638 / 0.573 / 0.769 | 0.674 / 0.617 / 0.815 | 0.666 / 0.603 / 0.818 |
| groovy | 0.658 / 0.731 / 0.804 | 0.656 / 0.729 / 0.801 | 0.701 / 0.734 / 0.816 | 0.700 / 0.736 / 0.820 |
| cassandra | 0.653 / 0.668 / 0.747 | 0.644 / 0.658 / 0.749 | 0.713 / 0.720 / 0.792 | 0.713 / 0.724 / 0.799 |
| hbase | 0.681 / 0.682 / 0.793 | 0.679 / 0.680 / 0.793 | 0.728 / 0.729 / 0.813 | 0.743 / 0.743 / 0.815 |
| flink | 0.681 / 0.731 / 0.820 | 0.685 / 0.731 / 0.818 | 0.749 / 0.753 / 0.842 | 0.758 / 0.754 / 0.852 |
| camel | 0.639 / 0.731 / 0.792 | 0.637 / 0.730 / 0.792 | 0.684 / 0.724 / 0.827 | 0.685 / 0.698 / 0.832 |
| **Mean** | 0.642 / 0.659 / 0.756 | 0.641 / 0.659 / 0.756 | 0.705 / 0.711 / 0.804 | 0.704 / 0.706 / 0.809 |

Macro-F1 is the mean of the F1 of buggy and of clean commits. Do not compare it with a normal F1.

- **The steps before the last one match.** Links and text together have a mean Macro-F1 of 0.676, the same as in the
  paper. No link score of a project is more than 0.012 away.
- **The full model cannot match exactly,** because the paper's last step is not in the published code (below). We use
  the rule the paper describes: links only for the first 200 scored commits, then everything. Two small projects differ
  most in Macro-F1, Zookeeper (+0.039) and Spark (-0.032). From ActiveMQ upwards it is 0.015 at most.
- **From the authors' graphs** the link scores equal the paper's Table 11 for all six kinds of graph on all eleven
  projects (0.0015 off at most). The full model on them has a mean of 0.705 / 0.711 / 0.804.
- **In plain numbers,** the full model scores 73,429 commits and flags 27,497. Of the flagged ones 59% are buggy, and
  they hold 74% of all buggy commits. Every flagged buggy commit has a known fix, and 5,154 have exactly one.
- **The same scores every time.** The authors' fits depend on a random seed and on the number of processor threads,
  which changes up to 1% of a project's decisions. We fix both (`moment.steady_models`), so a run can be repeated
  exactly.

ApacheJIT has 3, 232 and 5 more commits of HBase, Flink and Camel than the paper used. We keep them.

What we do differently from the authors' code, and why:

- `changes.py` runs their differ inside one process. They start a new Python for every file. The counts are equal on
  24 of 24 file changes that we compared.
- `words.py` does not keep every pair of words in memory. Theirs needs 5.7 GB for Kafka and 8.5 GB for Zookeeper. The
  features are equal up to rounding.
- `imports.py` is our own, because theirs is not published. Its rule was read off two of their graphs. It finds 96% of
  Zookeeper's links and 90% of Spark's.

## The adapter

A method asks what an edited commit would score, and gets the full model's answer at that commit's own moment: the same
earlier commits, the same known labels, the same fitted parts ([contract](../../docs/contract.md)).

| View | What a method sees | What it may change |
|---|---|---|
| `graph` | what the commit is linked to | take a link away, add a kind of code change, leave out a part of the input (history, message, time, the code's words) |
| `code` | its Java files before and after, with the diff | part of a line, or a whole file. The files are then read again like any other commit |
| `text` | the commit message | its words |

- **Only code by default.** With `edit = "code"` the graph view offers the kinds of code change and the words that only
  the code says. `edit = "all"` adds the files, the author and the message's words, to show what a score comes from.
- **The threshold** moves from commit to commit. Scores are shifted so that 0.5 is always the commit's own threshold.
  Each instance also gives the model's own score and threshold.
- **A file that is put back** is no longer touched by the commit, so its link and the project context change too.

`api.py` lists all options. In an experiment file, name the work folder as the pair's `run`
([kg-commit-smoke.toml](../../experiments/kg-commit-smoke.toml)). The methods run anywhere, `workers` needs Linux.

### How we know that the scores are right

```bash
python check.py --work W --projects kafka --limit 60         # run it once for every new work folder
```

- **Commits as they are:** on 60 commits of each project, every score equals the run's (to 14 decimals) and every
  decision is the same.
- **Edited commits:** we wrote 12 edits into Kafka's history and ran the whole model again for each. The adapter was
  0.0008 off at most. The rest comes from how rare each word and kind of change is, which the adapter leaves as it was.
- `tests/test_kg_commit_adapter.py` repeats both on a small made-up project.

### First runs of our methods

30 Kafka commits, 18 of them flagged:

| Method | Result |
|---|---|
| OFS/OBS on the links that code makes | 3 of 18 lose their flag, after 5, 20 and 38 changed links. It picks links at random, and it also adds kinds of change |
| Token edits by a masked language model | none of 18 within 600 tries each |
| KernelSHAP and LIME | the kinds of code change and the code's words weigh most, then the history of the files. The author and the files themselves weigh little |

### How far a change of code can reach

The share of flagged commits that lose their flag, on 240 commits per project, spread evenly over its history:

| Project | Flagged commits looked at | The model cannot see the code | It cannot see the files' history | Half of the commit's files left out | Every added statement taken out |
|---|---|---|---|---|---|
| zookeeper | 121 | 87% | 7% | 23% | 3% |
| zeppelin | 146 | 18% | 58% | 20% | 3% |
| spark | 168 | 41% | 1% | 12% | 5% |
| kafka | 108 | 92% | 0% | 15% | 9% |
| activemq | 88 | 69% | 33% | 18% | 13% |
| hive | 206 | 52% | 0% | 8% | 5% |
| groovy | 73 | 93% | 38% | 33% | 19% |
| cassandra | 113 | 88% | 9% | 30% | 14% |
| hbase | 122 | 95% | 4% | 31% | 15% |
| flink | 67 | 60% | 94% | 19% | 4% |
| camel | 55 | 85% | 42% | 42% | 25% |
| **All** | 1,267 | 66% | 20% | 21% | 9% |

- **It depends on the project.** On Kafka and five others, 85% or more of the flags need the code. On Zeppelin only 18%
  do, so a code counterfactual often cannot exist there. A flag can need both: on Flink 94% need the files' history.
- **Small edits hardly matter.** Even without every statement that the commit added, only 9% lose their flag. With only
  one of its files left, 58% do. So expect few counterfactuals from edits of a few lines.

## Problems in the published package

1. **Import links.** The full model needs to know which file imports which, and no published script creates these
   links. The ready-made graphs have them.
2. **The final step is not one script.** The paper uses RN + PPR for every project and adds the text part after 200
   commits. `run_final_config.py` uses each project's own best mix and has no such switch, and
   `run_switch_experiment.py` reads a folder that no script fills.
3. **Labels arrive too early.** The paper says a label is known 50 commits later. In the code only the last step
   waits. The links and the file history use labels at once. On Kafka, with files and authors only, waiting lowers
   Macro-F1 from 0.617 to 0.564. Adding the file history gains 0.074 without the wait and 0.045 with it.
4. **Fewer commits scored.** The final script applies the start-up part twice, so it skips more of the hard early
   commits than the baselines do. The later start alone lifts logistic regression by 0.012 Macro-F1 on average over
   nine projects.
5. **A weak baseline.** The paper says the 12 metrics are log-scaled, but its scores come from raw metrics. With log
   scaling, logistic regression goes from 0.579 to 0.660 mean Macro-F1 over the 11 projects. KG-Commit has 0.704.

Points 3 to 5 are quick checks, most of them on one project. They are reasons to report the published score and a
stricter one side by side, not proof that the paper is wrong.

## Which counterfactual methods can be tested here

A method fits when it only asks the model for scores. A method that needs gradients does not fit, because there is no
neural network to take them from: KG-Commit counts links, walks over them and fits logistic regressions.

| Method | Fits? | Why, and what is ready |
|---|---|---|
| Token edits by a masked language model (Cito et al.) | yes | [mlm-edits](../../explainers/mlm-edits/) on the `code` view, ready and tried |
| Rewrites by an LLM | yes | the `code` view takes whole files. The method itself is still to be written |
| Random code edits | yes, as a control | in [apachejit-fixes](../../datasets/apachejit-fixes/), ready |
| OFS and OBS (Abrate and Bonchi) | yes | [ofs-obs](../../explainers/ofs-obs/) on the `graph` view, ready and tried. Its edits are links, so they still have to be turned into code |
| Other searches over links that only read scores, such as LBS or random search | yes | the `graph` view is enough, but none is written |
| KernelSHAP and LIME | only to explain a score | [ready and tried](../../explainers/_attribution/). They say which input weighs how much, and give no counterfactual |
| Token edits of the message | it runs, but do not count it | [mlm-edits-text](../../explainers/mlm-edits-text/) changes the commit message, which repairs nothing |
| CF², CF² with features, CFExplainer, CF-GNNExplainer | no | they learn a mask over the links from a graph neural network's gradients |
| CLEAR, RSGG-CE, D4Explainer, GIST, MEG | no | they learn to generate whole graphs from many separate ones. Here all commits share one graph that keeps growing |
| RACE, CF-HGExplainer | no | made for typed graph neural networks |

Writing the scoring again in PyTorch would give gradients, but then the methods would explain our copy and not
KG-Commit.

- **What may change:** the code, and with it the kinds of code change and the words from changed lines. Author, message
  and time stay as they are. If no code change removes a flag, the answer is "none found", with the non-code reasons
  shown as information.
- **Most of the code's weight is on the kinds of change,** not on single words. Without them 46% of the flags go,
  without the code's words among the links 6%. They also say how big a commit is, so a smaller commit can score lower
  without being a better one.

## The real-fix test

**KG-Commit does not react to real fixes.** We put the known fix into 1,470 flagged commits that needed it, and compared
it with other edits of the same files ([all numbers](results/real-fix/summary.md),
[the rule](../../explainers/given-edits/), [the edits](../../datasets/apachejit-fixes/)):

| Edit | The score changes by | Flags that go |
|---|---|---|
| The real fix | +0.011 | 1% |
| Random edits of the same size | +0.016 | 1% |
| Ordinary later commits of about that size | +0.011 | 0% |
| The commit's own change undone where the fix touches it | -0.026 | 8% |

- **It is the same everywhere.** In none of the eleven projects does the mean score fall with the real fix.
- **The score follows how much is changed, not what it does.** A fix that puts in over five lines more than it takes out
  raises the score by 0.025, a smaller one by 0.002 to 0.009. Random edits behave the same way.
- **The test itself works:** undoing a part of the commit lowers the score in 78% of the commits.
- **What this means for counterfactuals:** an edit that removes the flag is not a repair, and the lines it changes are
  not shown to be the bug. Methods can still be compared with each other here, on how often they remove the flag, how
  much they change and how close they come to the lines of the real fix.

## The counterfactual methods

On the 1,470 flagged commits whose real fix is known (`datasets/apachejit-fixes`), from all eleven projects. Every method
runs as its paper describes it, without our own extensions:

| Experiment | Method | Settings |
|---|---|---|
| [kg-commit-ofs-obs](../../experiments/kg-commit-ofs-obs.toml) | OFS, then OBS | every link may change, k = 5, eta = 2000 per phase, five runs, as in the paper |
| [kg-commit-mlm](../../experiments/kg-commit-mlm.toml) | token edits in the code | 3,000 scored edits per commit, at most five tokens, as on our own model. Slow, so on a random sample of 474 of these commits |
| [kg-commit-attribution](../../experiments/kg-commit-attribution.toml) | KernelSHAP and LIME | the whole input, as on our own model. They only explain a score |

Two things to know when reading the token edits. A file that no longer parses has no kinds of change, so breaking the
code lowers the score. Such flips are refused, but counted and kept (`refused_*`), because the paper has no such check.
And in a set of repeated samples each distinct one is scored once, so the calls of LIME count distinct samples.

### OFS and OBS

**They remove 30% of the flags, but the links they change do not show where the bug is**
([all numbers](results/cf/summary.md)):

| Question | Answer |
|---|---|
| Flags removed in a run | 30.3% (28.6 to 31.8% over the five runs) |
| In at least one of the five runs, in all five | 42.0%, 19.3% |
| Links changed for a removal | 3 (median) |
| Removals that a code edit alone could make | 53%, which is 16% of all flags |
| Removals that also change a word of the commit message | 44% |
| Removals whose links stand for a line that the real fix changes | 72.3%. As many random lines of the commit's new code: 74.2% |

- **The last row is the important one.** One link stands for every line with that word or kind of change. For half of the
  removals that is at least 83% of the code the commit added, so they hit the fix often, but not more often than chance
  (-1.9 points, 95% range -4.1 to +0.2).
- **The flags that go were close to the limit already.** Their median score was 62%, against 80% for the flags that never
  go. After a removal the median score is 49.6%, just under the limit of 50%.
- **The links differ from run to run.** Two runs that remove the same flag share 37% of the links they change.
- **It depends on the project:** more than half of the flags go in Camel and Kafka, 12% in Hive and 6% in Spark.

### Token edits

**Two in three of them only break the code, and the others do not show where the bug is either**
([all numbers](results/cf/summary.md)). On 474 of these commits, drawn at random:

| Question | As in the paper | Only if the code still parses |
|---|---|---|
| Flags removed | 31.0% (95% range 27.0 to 35.3%) | 9.7% (7.4 to 12.7%) |
| Tokens changed (median) | 1 | 1 |
| On a line that the real fix changes | 11.1% | 26.8% |
| As many random lines of code from the diff | 13.9% | 25.2% |
| On a line that the commit itself wrote | 44.9% | 54.3% |

- **Code that parses may still not compile.** One edit turns `import org.codehaus.groovy.GroovyBugError` into
  `import gr.codehaus.groovy.GroovyBugError`. The flag goes, and the line is even one that the real fix changed.
- **The method may also edit the unchanged lines** that the diff shows around a change, so the random lines come from
  there too.

### Of 100 flagged commits

How many get an explanation that a developer could use? Each line keeps only what passed the lines above:

| Check | OFS and OBS | Token edits |
|---|---|---|
| The flag goes | 30.3 | 31.0 |
| Only the code changes | 15.9 | 31.0 |
| The code still parses | cannot be checked, a link is no edit | 9.7 |
| At most 5 changes | 12.6 | 9.7 |
| On a line of the real fix | 7.6 | 2.3 |
| To compare: as many random lines | 8.2 | 2.2 |

To repeat the scoring, with W as above and the records in `runs/experiments`:

```
python -m cfstudy exec models/kg-commit -- python score_cf.py links --work W      about 6 minutes
python -m cfstudy exec models/kg-commit -- python score_cf.py tokens --work W
python -m cfstudy exec models/kg-commit -- python score_cf.py tables
```

### LIME and KernelSHAP

**About 70% of what raises the score comes from the code.** Both methods say so, on the same 1,470 flagged commits
([all numbers](results/attribution/summary.md)):

| Input | LIME | KernelSHAP |
|---|---|---|
| Code: kinds of change, its words, and words as links | 73.0% | 67.5% |
| The files and their past bugs and changes | 22.7% | 25.7% |
| The author | 1.6% | 4.4% |
| The commit message | 1.8% | 1.7% |
| Hour and weekday | 1.0% | 0.7% |

- **The code is the top input** in 84% of the commits for both methods, and the two name the same top input in 86%.
- **This does not mean that they find the bug.** They say that the flag comes from the code, not which part of it is
  wrong. The real-fix test shows that the score follows how much code changes, not what it does.
- **The numbers are solid.** KernelSHAP scored all 256 combinations of the eight inputs, so its values are exact.
- **The words as links** come from the code and the message. They count as code here (5.0% and 6.5%), because 82% of them
  stand in the code only.

`python -m cfstudy exec models/kg-commit -- python score_cf.py attribution` repeats it.
