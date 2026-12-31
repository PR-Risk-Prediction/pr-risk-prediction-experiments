# Decisions

Choices that shape the model study, with what else was possible, the evidence and how to change them later.
Newest first.

## 29 December 2026: what else could make a model react to a repair

M4 can be taught to tell a real fix from a random edit, but not from an ordinary commit (the next section). These are quick
checks of other ways, made to choose between them. They never use the 923 held-out PRs, and all but point 5 use older training
PRs and commits only. Point 5 comes from the harness. The others were run once, outside it, so they say where to look and
prove nothing yet.

| # | Decision | Chosen | Other options | Why | How to change it |
|---|---|---|---|---|---|
| 54 | CodeBERT taught with other projects' fixes, inside M4 | Not run. The taught model is kept for another use (55) | A trial of 20 to 35 GNNs, as planned the same morning | It tells a fix from an ordinary commit only when it reads the edit itself. M4's nodes hold the code after the edit, and there the taught model sees nothing (table below) | `mskit/embed.py` is where another code model would go |
| 55 | A second model beside M4, a judge of edits | Not ready, not built. The idea: a counterfactual counts only when M4's score falls and the judge, which reads what the edit takes out and puts in, says that it looks like a repair. But the taught model gives an undone fix the same score as the fix (point 1), so it could help to rank candidates and not to accept one | M4's score alone, which falls for edits that repair nothing | On the replay's PRs the taught model puts the real fix above the ordinary commit in 73% of 48 PRs (p 0.002, A12 0.67). No way of teaching M4 passed that part | |
| 56 | Code graphs | They stay in the plan (the user, 29 December). First the replay on them as they are, then the added layer of decision 53, which may read the line nodes after message passing | Leave them out, because G1 to G6 score no better than M4 | An edit changes a graph's lines and links, not only its text | `experiments/compare-graphs.toml`, `tools/fix-replay/line_nodes.py`, `representations/fix-lines` |
| 57 | What Joern reads for an edited PR | All changed Java files of the PR as the edit leaves them, in a batch with other PRs and never with another version of the same PR | Only the edited files; several versions of a PR in one batch | Some of Joern's data links depend on whether it sees the method that a line calls. With the edited files alone up to 8% of a PR's links changed, and with ten versions of a PR in one batch up to 43% | `rounds` and `LineNodes.versions` in `line_nodes.py` |
| 58 | G1's test on the held-out PRs | Run once, on 29 December (point 8 below): G1 does not pass, so M4 stays the model for the counterfactuals. The rule, written before the run: ten G1 models on M4's cut, then the 1,147 edits of M4's test in the same 102 PRs. If a real fix lowers the score more than an ordinary commit does (p below 0.05, A12 at least 0.56), the code graph holds something that M4 lacks, and G1 becomes the model for the counterfactuals. If not, M4 stays, because it needs no Joern | Stop at the older PRs, where 42 have an ordinary commit | M4's hint on validation (A12 0.64) was gone on the held-out PRs (0.50), so G1's hint needs the same test before anything is built on it | `experiments/replay-graphs.toml` |
| 59 | The numbers when a counterfactual is scored | Proposed: hold the direct path of the numbers at the original's value, so that a repair is not punished for the lines that it adds. Size is then reported beside the flag, not explained by an edit | Let every number move with the edit, as the replay does | The numbers raise the score for every kind of edit and tell none of them apart (point 6 below) | |

**1. Can a code model learn what a fix is from other projects?** Yes, when it reads the edit. Each pair is a commit whose Jira
issue is a bug and an ordinary commit of about the same size, whose issue is something else. Java source files only, at most
200 changed lines. The model learns from 10,535 pairs of Hadoop, Camel, HBase, Flink and Beam, made before 19 October 2019,
and never from Kafka. 0.5 is chance.

| What it is | Kafka's commits from 19 October 2019 to 5 June 2020 (151 pairs) | All of Kafka's until then (1,122 pairs) |
|---|---|---|
| Lines added and removed only | 0.557 | 0.513 |
| CodeBERT as it is, taught on Kafka only (971 pairs) | 0.637 (0.575 to 0.698) | |
| CodeBERT as it is, taught on the five others | 0.697 (0.636 to 0.752) | 0.639 (0.617 to 0.661) |
| CodeReviewer as it is, taught on the five others | 0.703 (0.645 to 0.760) | 0.640 (0.618 to 0.661) |
| CodeBERT fine-tuned on the five others, two models averaged | 0.688 (0.631 to 0.746) | 0.649 (0.628 to 0.670) |

The mark named beforehand was 0.65 on Kafka's later commits. Part of the gain over the look at Kafka alone (below: 0.50 to
0.58) comes from better labels: Jira's issue types, not the words of the commit message.

On the edits of the replay, where M4 fails, the fine-tuned model rates the real fix above the ordinary commit in 73% (60% to
85%) of 48 PRs, p 0.002, A12 0.67. It does not just read size: with ordinary commits of nearly the same size it is 85% of 34
PRs, A12 0.81. Above random edits it is only 57% of 88 PRs (p 0.11), the part that M4 can be taught.

What it goes by is the kind of change, not the repair. Of the fifth of Kafka's commits that it scores highest, 63% add an
`if`, of the lowest fifth 30%. But when an edit is undone, with its two sides swapped, the score stays the same. One more
model was then taught with every edit undone as well, where only a fix as it was made counts as a fix. In the last three
columns: the replay's PRs, 48 with an ordinary commit and 88 with random edits.

| The model was taught with | Fix or ordinary commit: later, all Kafka | A fix above its own undoing | An ordinary commit above its own undoing | Real fix above an ordinary commit | Above a random edit | Above its own undoing |
|---|---|---|---|---|---|---|
| fixes and ordinary commits | 0.688, 0.650 | 53% | 49% | 73%, p 0.002, A12 0.67 | 57% | 59%, p 0.067 |
| both, and both undone (one model) | 0.654, 0.621 | 80% | 74% | 58%, p 0.264, A12 0.56 | 43% | 68%, p below 0.001 |
| the two scores added | 0.691, 0.654 | 79% | 73% | 67%, p 0.013, A12 0.62 | 53% | 67%, p below 0.001 |

So the direction can be taught, but most of what is learnt is how any change looks when it is made and not undone (74% for
ordinary commits). ReDef (arXiv 2509.09192) reports the same weakness for CodeBERT, CodeT5+, UniXcoder and Qwen2.5 in defect
prediction: swapping what a change adds and removes hardly moves their results.

**2. Does that carry over to M4?** No. A score of the code itself has to fall when the bug is repaired.

| What reads M4's own node texts | Real fix above a random edit | Real fix above an ordinary commit |
|---|---|---|
| The model of point 1 | 48% to 55% of 85 PRs, not clear | 49% to 61% of 47 PRs, not clear |
| M4's added layer (53) on the embeddings of that model | 81% to 88% | 53% to 64%, A12 at most 0.55. With CodeBERT as it is: 62% to 66% |
| CodeBERT taught that a score of the code falls more for a fix than for an ordinary commit and a random edit, on the same 10,535 pairs | 64% to 69% | On the methods 30% to 32%: ordinary commits lower it more. On the files 50% to 65%, not clear |

The last one stays at chance on the commits themselves as well: 0.51 to 0.61 for the later ones, 0.52 to 0.53 for all. What
kind of change was made can be seen in the edit. In the code that it leaves, these models do not see it.

**3. Can a model learn where the bug was?** A little. Stage 2's table says which lines were repaired later. A linear model
taught with it on M4's own method inputs (30,447 methods of 1,184 PRs) puts a repaired method among its first three in 74% of
238 later buggy PRs. The biggest changes first give 68%, and chance 50%. In first place both have 46%. Among the methods of
one PR its AUC is 0.709 (0.678 to 0.738) against 0.643 for the size of the change. Single lines, read by their text, are
harder: 0.595 (0.570 to 0.620). Such a model does not react to a repair either (46% to 59%).

**4. Does a repair change the structure of the code differently?** A little. In 153 PRs that have both kinds of edit, fixes
change a condition (`&&`, `||`) in 17% and ordinary commits in 9%, and what runs under a check in 35% and 26% (both p 0.02).
The number of ifs, loops and catch blocks changes about as often (29% and 25%). Counted with the Java parser, not with Joern.

**5. Does a code graph react as it is?** No. The replay now makes the line nodes of an edited PR again (57). Of 46 buggy
validation PRs without an edit, 45 come back with their score, 36 with exactly their lines and 31 with exactly their links.
The validation rows have three models each. For the older PRs five models of G1 were trained on compare-trial's cut
([compare-graphs](../experiments/compare-graphs.toml)): ROC-AUC 0.718 there, where M4 has 0.728. In brackets: PRs that also
have an ordinary commit.

| Model | PRs | Fall for a real fix | More than for a random edit | More than for an ordinary commit |
|---|---|---|---|---|
| M4, validation | 46 (26) | -0.0001 (-0.0051 to +0.0059) | +0.0042, p 0.116, A12 0.53 | +0.0070, p 0.013, A12 0.64 |
| G1, PDG with 2 layers, validation | 45 (25) | -0.0020 (-0.0047 to +0.0002) | +0.0015, p 0.189, A12 0.52 | +0.0024, p 0.090, A12 0.61 |
| G2, PDG with 3 layers, validation | 45 (25) | -0.0018 (-0.0039 to -0.0000) | +0.0016, p 0.109, A12 0.54 | +0.0034, p 0.067, A12 0.63 |
| G3, DFG with 2 layers, validation | 45 (25) | -0.0017 (-0.0045 to +0.0006) | +0.0012, p 0.370, A12 0.53 | +0.0019, p 0.200, A12 0.60 |
| G4, DFG with 3 layers, validation | 45 (25) | -0.0018 (-0.0053 to +0.0013) | +0.0023, p 0.200, A12 0.53 | +0.0051, p 0.120, A12 0.66 |
| G5, CFG with 2 layers, validation | 45 (25) | -0.0001 (-0.0040 to +0.0044) | +0.0046, p 0.131, A12 0.57 | +0.0066, p 0.085, A12 0.65 |
| G6, CFG with 3 layers, validation | 45 (25) | -0.0012 (-0.0041 to +0.0014) | +0.0016, p 0.427, A12 0.52 | +0.0028, p 0.101, A12 0.65 |
| M4, older PRs | 85 (47) | +0.0038 (-0.0039 to +0.0121) | +0.0066, p 0.004, A12 0.58 | +0.0085, p 0.080, A12 0.57 |
| G1, older PRs | 72 (42) | -0.0001 (-0.0078 to +0.0077) | +0.0007, p 0.480, A12 0.55 | +0.0095, p 0.003, A12 0.66 |

No score falls when the bug is fixed. On the older PRs G1 does tell a fix from an ordinary commit: the fix is above it in 74%
of 42 PRs. With ordinary commits of about the same size it is 70% of 30 PRs (p 0.047, A12 0.61), so size alone does not
explain it. M4 had such a hint on validation, and on the 923 held-out PRs it was gone (0.50). G1 had to pass there too (58, point 8).

The graph itself does change. Of 233 real fixes, 71% change the number of control links, 86% of data links and 79% of order
links. Without any edit 3%, 51% and 11% of the PRs come back with another number, because Joern reads them beside others.
But G1 hardly uses its links: one PR came back with 43% other links, and its score moved by 0.0001.

**6. Why does the score not fall?** In part because an edit adds lines, and more lines count as more risk. The trainer's
direct path (37) lets a score be split into the numbers and the graph part. On 80 of the older PRs, five models each:

| Model | The edit moves | Real fix | Random edit | Ordinary commit | Fix above a random edit | Fix above an ordinary commit |
|---|---|---|---|---|---|---|
| M4 | the numbers only | -0.0053 (-0.0083 to -0.0027) | -0.0048 | -0.0024 | 60%, p 0.066, A12 0.52 | 63%, p 0.207, A12 0.53 |
| M4 | the graph part only | +0.0076 (+0.0009 to +0.0154) | +0.0025 | +0.0010 | 55%, p 0.049, A12 0.56 | 63%, p 0.141, A12 0.60 |
| G1 | the numbers only | -0.0034 (-0.0053 to -0.0016) | -0.0034 | -0.0017 | 56%, p 0.100, A12 0.53 | 54%, p 0.697, A12 0.50 |
| G1 | the graph part only | +0.0016 (-0.0045 to +0.0079) | +0.0001 | -0.0006 | 48%, p 0.792, A12 0.52 | 65%, p 0.020, A12 0.61 |

The numbers go up for every kind of edit and tell none of them apart. What G1 knows about ordinary commits is in its graph
part. With the numbers held still, M4's score falls for a real fix and passes the first two parts of the rule, the second only
just, and its ROC-AUC stays the same. Ordinary commits stay the part that it fails.

**7. Does the added layer (53) do it on a code graph?** Not all three parts. The layer was fitted again on G1's five models,
frozen, with the trial's comparisons (123, of 104 PRs), and read either the text or the nodes after message passing, where
a line also carries what the lines linked to it say. Strength 30:

| Model | The layer reads | ROC-AUC | Fall for a real fix | Fix above a random edit | Fix above an ordinary commit |
|---|---|---|---|---|---|
| G1 | nothing (no layer) | 0.718 | -0.0018 (-0.0088 to +0.0052) | 55%, p 0.314, A12 0.55 | 72%, p 0.006, A12 0.65 |
| G1 | the text | 0.646 | +0.0143 (+0.0036 to +0.0277) | 86%, p below 0.001, A12 0.75 | 48%, p 0.854, A12 0.50 |
| G1 | the nodes after message passing | 0.716 | -0.0017 (-0.0085 to +0.0052) | 71%, p 0.004, A12 0.60 | 67%, p 0.036, A12 0.63 |
| M4 | the nodes after message passing | 0.727 | +0.0026 (-0.0052 to +0.0110) | 62%, p 0.010, A12 0.57 | 63%, p 0.135, A12 0.56 |

Reading the nodes is the better choice: it costs nothing and keeps what G1 knows. With the numbers held still the fall is
+0.0017 (-0.0042 to +0.0078) for G1 and +0.0077 (+0.0010 to +0.0155) for M4, and ordinary commits stay out of M4's reach.
M4 and G1 averaged do no better. In all, 30 combinations were looked at on the same 80 PRs, and none passes all three
parts. A single p just below 0.05 means little after so many. So the layer is not built into the trainer for code graphs, and the full
`fix-lines` build (58,642 graphs, about 90 minutes) was not made.

**8. Does G1's hint hold on the held-out PRs?** No ([replay-graphs](../experiments/replay-graphs.toml),
[results](../results/fix-replay/replay-graphs.pdg-per_type-2/summary.md)). 97 of the 102 PRs came back with their lines and
their score. ROC-AUC on the 923 held-out PRs is 0.783, M4 has 0.790.

| | G1 | M4 |
|---|---|---|
| Fall for a real fix | -0.0112 (-0.0185 to -0.0054) | -0.0122 (-0.0188 to -0.0069) |
| More than for a random edit | +0.0007, p 0.761, A12 0.53 | +0.0017, p 0.644, A12 0.54 |
| More than for an ordinary commit | +0.0041, p 0.210, A12 0.53 | +0.0019, p 0.811, A12 0.50 |

The score of both rises when the bug is fixed. By the rule of decision 58 the code graphs give the counterfactuals nothing
that M4 lacks, and M4 needs no Joern. These 102 PRs have now judged two models as they are. A model that is taught with
fixes may still use them once (51), and the paper should say how often they were used.

## 29 December 2026: training M4 on code before and after a fix

M4 does not react when a bug is fixed (the next section). Its labels say which PRs were buggy, never where. Here M4 is
also shown the same PR before and after a later fix, and has to score the fixed version lower.

47 to 52 were decided before any model was trained this way. By then only the numbers of usable fixes were known, and the
first look at whether there is something to learn (end of the next section). 53, and the rule for ordinary commits in 49,
came during the trials.

| # | Decision | Chosen | Other options | Why | How to change it |
|---|---|---|---|---|---|
| 47 | How M4 learns from a fix | By comparison. At every training step M4 also scores four buggy training PRs in several versions: as they were, with a later fix put in, with a random edit and with an ordinary commit of about the same size. The fixed version has to score lower than every other version of its PR. It gets no label. Every PR counts the same: one of its fixes is drawn each time | Add the fixed PRs as clean ones | 70% of these PRs needed more than one fix, so a fixed PR is often not clean. Two nearly equal PRs with opposite labels push both scores to the middle. And if every edited PR were clean, "edited means safe" would be an easy shortcut | `--comparisons` of PR_Risk_Main's `train_gnn.py` (`comparisons.py`), `models/hetero-gnn-compared` |
| 48 | The loss of a comparison | For each other version, how much the fixed one misses being 0.5 lower, on the score before the softmax: `max(0, 0.5 - (other - fixed))`. Its mean, times a weight, is added to the loss on the labels. The versions are scored without dropout | A loss on "which of the two is riskier?", which never stops pushing | 0.5 takes a PR at 0.62 down to 0.50. The median flag sits 0.11 above its threshold, so that is about what clearing one takes. Without dropout the edit is the only difference between two versions | `comparison_margin`, `comparison_weight` in a cell |
| 49 | Which fixes may be used | Those that can be put onto the PR (decision 41), when every PR the fix repaired is in the run's training part and the fix was made before the first scored PR opened. An ordinary commit has to be made in time as well. Of those, the ones that take out some of the PR's own lines are used, if there are any | Every fix that can be put on | The replay must not meet an edit that the training has seen, and a model in use knows only the commits made so far. It costs 28% of the fixes: 195 of 272 are left for the held-out test, in 161 PRs. A fix always takes out some of the PR's own lines, so the ordinary commits should too | `models/hetero-gnn-compared/choose.py` |
| 50 | How the setting is chosen | By trials on decision 37's cut: the oldest 1,184 training PRs train, the next 323 choose the epoch and the threshold, and the next 646 are scored and replayed (115 fixes in 85 PRs). The 923 held-out PRs are not touched. Weights 0.3, 1 and 3 of the first way, and the three settings of decision 53, five seeds each. The setting wins whose real fixes fall furthest below the nearer of the two other kinds of edit, among those that lose at most 0.02 ROC-AUC against the same model without comparisons. Other parts of the training may be changed on these PRs too. Every version tried is reported | Choose on the held-out PRs | What is chosen on the held-out PRs cannot be tested on them | `experiments/compare-trial.toml` |
| 51 | The test | Ten models with the chosen setting on the cut of `draft-fix`, scored and replayed once on the 923 held-out PRs. It passes when all of these hold: the ROC-AUC is at most 0.02 below M4's 0.790; real fixes lower the score, with a 95% interval above zero; they lower it more than random edits do, and more than ordinary commits do (each a paired Wilcoxon p below 0.05 and A12 of at least 0.56) | Only the random edits, as in decision 45 | Random edits look unnatural, so telling a fix from them is not enough. From here on the rule of decision 45 asks for both kinds, in every replay | `experiments/compare-fixes.toml`, `tools/fix-replay/report.py` |
| 52 | What follows | If it passes, three final models are trained the same way on all training PRs, and the binary counterfactual search is built on them. If not, one more try: CodeBERT itself is first fine-tuned on Kafka's older bug fixes. If that fails too, a counterfactual on these models shows where the model looks, not what to fix, and the thesis has to say so | | Agreed with the user on 29 December | |
| 53 | A second way of learning, added after the first one had failed | The labels first, the comparisons after. M4 is trained on the labels alone, exactly as before. Then one linear layer is added. It reads the code's text of the whole PR, which is the sum of the embeddings of its files and of its methods, and adds to the "buggy" score. Only this layer is fitted to the comparisons. Two things hold it back: an edit that repairs nothing must not lower a PR's score, and the scores of the training PRs should stay where they were. How strongly they should stay is the setting: 30, 10 or 3 | Other weights of the first way, or more epochs | An edit changes one method. M4 takes the mean over all methods of a PR, which divides the edit away, so in the first way the whole model has to react steeply before two versions differ. That cost up to 0.15 ROC-AUC. A sum shows the edit at its full size, and the labels cannot be forgotten, because the rest of the model is not trained again | `comparison_stage = "after_labels"` and `comparison_keep` in a cell; `Comparisons.fit_text_path` of PR_Risk_Main's `comparisons.py` |

**What can be used.** Of 2,080 later fixes to 853 of the 1,730 buggy training PRs, 499 can be put on, in 381 PRs. Three of
those take a whole file out of the PR and give no graph.

| Cut | Can be put on | Every repaired PR is a training PR | And made in time | Of these PRs, with an ordinary commit made in time |
|---|---|---|---|---|
| Trials: 1,184 PRs train, scored from 19 October 2019 | 198 fixes, 154 PRs | 156 fixes, 126 PRs | 128 fixes, 109 PRs | 35 |
| Test: 1,692 PRs train, scored from 5 June 2020 | 272 fixes, 208 PRs | 226 fixes, 178 PRs | 195 fixes, 161 PRs | 64 |
| Final: 3,076 PRs train, scored from 12 May 2021 | 496 fixes, 378 PRs | 436 fixes, 346 PRs | 349 fixes, 282 PRs | 122 |

**A leak, found during the trials and closed.** At first the date rule of decision 49 held for the fixes only. In the
trials, 85 of the 142 ordinary commits used were made after the first scored PR opened, and the replay later put 23 of the
142 onto a scored PR as well. That could only help the models. Everything below was made again with the rule for both.

### What the trials found

Added after all seven settings had been scored and replayed on the 646 PRs. Each has five models. **M4 can be taught that a
real fix is better than a random edit, but not that it is better than an ordinary commit.** No setting passes the three
parts of decision 51. "Yes" and "no" say whether a part holds. A fall is the score before the edit minus the score after it.

| Setting | ROC-AUC | Change | Fall for a real fix | More than a random edit, by | More than an ordinary commit, by | Flags a fix clears |
|---|---|---|---|---|---|---|
| Labels only, as M4 is now | 0.728 ± 0.011 | | +0.0038 (-0.0039 to +0.0121): no | +0.0066, p 0.004, A12 0.58: yes | +0.0085, p 0.080, A12 0.57: no | 4% |
| Together, weight 0.3 | 0.710 ± 0.017 | -0.017 | +0.0024 (-0.0018 to +0.0069): no | +0.0055, p below 0.001, A12 0.61: yes | -0.0010, p 0.937, A12 0.50: no | 3% |
| Together, weight 1 | 0.656 ± 0.034 | -0.072 | +0.0118 (+0.0064 to +0.0178): yes | +0.0090, p below 0.001, A12 0.64: yes | +0.0005, p 0.220, A12 0.52: no | 8% |
| Together, weight 3 | 0.580 ± 0.036 | -0.148 | +0.0186 (+0.0087 to +0.0295): yes | +0.0232, p below 0.001, A12 0.70: yes | +0.0064, p 0.141, A12 0.52: no | 5% |
| **Labels first, then the layer, 30** | 0.710 ± 0.003 | -0.018 | +0.0098 (+0.0003 to +0.0192): yes | +0.0303, p below 0.001, A12 0.74: yes | +0.0099, p 0.127, A12 0.55: no | 4% |
| Labels first, then the layer, 10 | 0.706 ± 0.002 | -0.021 | +0.0133 (+0.0035 to +0.0234): yes | +0.0347, p below 0.001, A12 0.76: yes | +0.0099, p 0.119, A12 0.56: no | 4% |
| Labels first, then the layer, 3 | 0.700 ± 0.005 | -0.027 | +0.0187 (+0.0084 to +0.0296): yes | +0.0408, p below 0.001, A12 0.78: yes | +0.0097, p 0.043, A12 0.55: no | 7% |

- **Decision 50 picks `after-30`,** the second way with the strongest hold. Only this one and weight 0.3 lose at most 0.02
  ROC-AUC, and with weight 0.3 a fix does no better than an ordinary commit. The scorer's `summary.md` names weight 0.3 as
  selected, because it compares the ROC-AUC alone (0.7104 against 0.7102) and does not know the replay.
- **The first way fails.** A small weight changes little. A larger one costs 0.07 and 0.15 ROC-AUC. The training loss still
  falls, but on the validation PRs it climbs to between 5 and 40 times its start. The model fits the 109 PRs whose versions
  it sees and loses what holds for the others.
- **The second way learns to tell a fix from a random edit.** With `after-30` a fix lowers the score by more in 91% of the
  PRs, against 62% with the labels alone. Most of it is a penalty on random edits: before the softmax the layer raises their
  score by 0.090, and lowers it by 0.032 for a real fix.
- **It adds nothing against ordinary commits.** There a fix does better in 62% of 47 PRs, against 64% without the layer.
  Only 35 of the training PRs have an ordinary commit made in time. Even on those the ordinary commit ends above the fix in
  only 58% to 67% of the cases.
- **A flag stays out of reach.** With `after-30` the median flag of a buggy PR sits 0.097 above the threshold, and a fix moves
  the score by a median of 0.006. So 4% of the flags clear, as many as before.
- **What else was tried.** The second way was designed on these same PRs, so its numbers flatter it a little. Before it went
  into the trainer, 20 settings of it were tried outside. Before those came a linear ranking of the versions, labels and
  comparisons in one linear model, and six times as many ordinary commits. All of them told a fix from a random edit. None
  told it reliably from an ordinary commit: over the 20 settings p lay between 0.04 and 0.41, and A12 between 0.52 and 0.57.
- **The runs with the leak said the same.** There weights 0.3, 1 and 3 cost 0.028, 0.077 and 0.127 ROC-AUC, and none of them
  told a fix from an ordinary commit (p 0.295, 0.854 and 0.249).

**What this means for the plan.** The test of decision 51 has not been run, and its experiment file is not written yet. A
setting that cannot tell a fix from an ordinary commit here has little chance there, and the held-out PRs should judge a
setting that can. How it goes on is in the section above (54 to 57).

### Can the code alone tell a bug fix from an ordinary commit?

A look at Kafka's commits themselves, without PRs and without M4, made because the replay's hardest question is exactly
this one. Each bug fix is paired with an ordinary commit of about the same size (at most 200 changed lines, source files
only). A model reads the removed and added lines and has to say which one is the fix. It learns from commits made before
19 October 2019 and is tested on those made from then to 5 June 2020, so nothing here touches the held-out PRs. 0.5 is
chance.

| Which commits count as fixes | Learnt from | Tested on | Lines added and removed only | CodeBERT as it is | CodeBERT fine-tuned |
|---|---|---|---|---|---|
| The fixes that Stage 2 traced to a PR's lines | 173 pairs | 118 pairs | 0.520 (0.448 to 0.595) | 0.583 (0.511 to 0.658) | 0.555 (0.480 to 0.627) |
| Those, and commits that name a fix in their message | 638 pairs | 175 pairs | 0.536 (0.474 to 0.597) | 0.499 (0.439 to 0.560) | 0.517 (0.457 to 0.577) |

- **From Kafka's commits alone, hardly.** Fine-tuning does not help, and it is what decision 52 would try next. It read
  256 tokens for four epochs, and the labels taken from messages are not always right.
- **With far more commits it can be learnt, at least for Linux.** [PatchNet](https://arxiv.org/abs/1903.02063) was trained on
  82,403 patches of at most 100 lines, with the other patches chosen to be as large as the fixes. From the code alone it
  reached an AUC of 0.741. On the same patches a fine-tuned CodeBERT had an accuracy of 90%
  ([CCBERT](https://arxiv.org/abs/2309.15474), Table V). Neither was tested on later patches only, so both numbers may be
  too kind. Still, they had more than 60 times our commits.

## 29 December 2026: replaying real fixes on M4

A counterfactual says "change this code and the risk falls". That only helps a developer if M4's score falls when the code
is really fixed. This test puts later bug fixes onto the PRs that needed them and scores the PRs again. Stage 2 asked the
same of its own model on 30 November: real fixes lowered the score less than random edits did, so the answer was no.

Decided before any replay was scored. By then only the counts and sizes of the edits were known, and that six PRs rebuilt
without an edit gave back their stored graphs and scores.

| # | Decision | Chosen | Other options | Why | How to change it |
|---|---|---|---|---|---|
| 41 | What a real fix is | A bug-fixing commit from Stage 2's table of damaged lines: it later changed lines that the PR had added. Its changes to all of the PR's Java source files are put onto the PR's version by git's three-way merge, as `git cherry-pick` does. Every one of those files must merge without a conflict and still parse, or the fix is left out and the reason is kept | Stage 2's exact patch, which fitted 84 of 638 fixes; only the files with damaged lines | A quarter of the fixes also change other files of the PR, and without them half a fix would be scored. A fix's changes to files outside the PR cannot be shown to the model | `tools/fix-replay/cases.py` |
| 42 | Which PRs and models | The 452 buggy PRs among the 923 held-out training PRs, with the ten M4 models of `draft-fix`, which never saw them. As a check, the 202 buggy validation PRs with the three final M4 models of `draft-methods` | The test PRs | The held-out PRs give twice as many fixes, and no test PR is read. The final models chose their epoch and threshold on the validation PRs, so those only check the result | the experiment and cell given to `python -m modelstudy replay` |
| 43 | What a real fix is compared with | Up to five random edits of the same files with the same number of lines added, of the PR's own lines removed and of older lines removed (each within one line or 10%), in the same methods where they fit. They remove whole statements and members, and copy others in | Stage 2's random edits, which replaced numbers and texts and removed statements | M4 reads size. A fix adds lines, so against edits that add none it would look risky for its size alone | `edits.random_edit` |
| 44 | How an edited PR is scored | Everything M4 reads from the code is made again by the code that made it: the numbers of the PR, its commits, files and methods, and the 512-token embeddings of the files' and methods' diffs. The last commit that changed a file takes the change in line counts. A PR is left out if its rebuild without an edit is not its stored graph, or if an embedding or a score is off by more than 0.001 | Change the numbers alone | A counterfactual search needs exactly this step, so it is tested here first | `rebuild.py`, `scoring.py` |
| 45 | The rule | The unit is the PR: the mean over the models, then over a fix's comparison edits, then over the PR's fixes. M4 reacts to real fixes when both hold: the score falls on average, with a 95% interval above zero (10,000 resamples of the PRs), and it falls more than for random edits (two-sided paired Wilcoxon p below 0.05 and A12 of at least 0.56, Stage 2's limits) | The share of cleared flags | A flag clears only near the threshold, so it says little about most PRs. It is reported beside the rule | `report.py` |
| 46 | What follows | If M4 reacts, the binary counterfactual search is built on it. If not, M4 is first trained on code before and after fixes, because an edit it accepts would not mean a repair. The validation check does not overrule the main result, but a different answer there is reported | | Agreed with the user on 29 December | |

**Reported beside the rule.** (1) Up to five ordinary later commits to the same files that fixed no bug and are about as
big as the fix, put on the same way. (2) A control where the answer is known: the PR's own change taken back where the
fix touches it, which should lower the score if anything does. (3) The share of flagged PRs whose flag clears. (4) The
change of the score split into the numbers that count size, the numbers that count what the code contains, the other
numbers, and the GNN part that reads the code's text.

**What can be replayed.** Of 481 fixes to 211 of the held-out PRs, 128 can be put on (102 PRs). 307 conflict with the PR's
version, 22 are not in the clone, 13 remove, add or rename a file, and 11 have no random edit of their size. Of 203
fixes to 83 validation PRs, 65 can (46 PRs). Stage 2 kept 84 of 638 fixes (77 PRs).

### What the replay found

Added after both replays were scored. **M4 does not react to real fixes.** Both parts of the rule fail on the held-out
PRs, and the check on validation gives the same answer. So the second half of decision 46 applies: M4 is first trained on
code before and after fixes.

A fall is the score before the edit minus the score after it, so + means "less risky now".

| | Held-out training PRs, ten models | Validation PRs, three final models |
|---|---|---|
| PRs and fixes replayed | 102 and 128 | 46 and 65 |
| Fall for a real fix | -0.0122 (-0.0188 to -0.0069) | -0.0001 (-0.0051 to +0.0059) |
| Fall for random edits of the same size | -0.0139 (-0.0199 to -0.0090) | -0.0043 (-0.0090 to -0.0001) |
| **Real fixes against random edits** | +0.0017 (-0.0013 to +0.0047), p 0.644, A12 0.54 | +0.0042 (+0.0005 to +0.0086), p 0.116, A12 0.53 |
| Real fixes against ordinary later commits | +0.0019 (-0.0012 to +0.0052), p 0.811, A12 0.50 | +0.0070 (+0.0010 to +0.0139), p 0.013, A12 0.64 |
| Fall when the PR's own change is taken back | +0.0096 (+0.0021 to +0.0196) | +0.0058 (+0.0029 to +0.0091) |
| Flags that a real fix clears | 1%, in 65 flagged PRs | 2%, in 41 flagged PRs |

- **After a fix the PR looks a little riskier, as after any edit that adds lines.** On the held-out PRs half of the rise
  comes from the numbers that only count size.
- **The test itself works.** All 148 PRs rebuilt without an edit gave back their stored graphs and scores. When the PR's
  own change is taken back, the score falls in 65% and 81% of the PRs, as it should.
- **One comparison points the other way.** On validation, real fixes lower the score more than ordinary commits do
  (p 0.013, 26 PRs). The held-out PRs do not show it (65 PRs), and a difference of 0.007 is far from clearing a flag.
  The comparison is also not quite fair: every fix takes out some of the PR's own lines, but only one ordinary commit in
  five does. With those alone it is -0.0029 on the held-out PRs (p 0.638, 25 PRs) and +0.0061 on validation (p 0.109,
  7 PRs).
- **An example.** The fix to PR 10652 (KAFKA-14314) adds a missing check: `if (upstreamTopic.equals(topic))` becomes
  `if (upstreamTopic == null || upstreamTopic.equals(topic))`. The score is 0.734 before and after it. The five random
  edits of the same size leave it between 0.731 and 0.735.

The rest was looked at after the results. It helps to understand them and decides nothing.

- **A flag is far out of a fix's reach.** In one model, a flagged PR sits a median of 0.110 above the threshold (0.170 in
  the final models), and a real fix moves its score by a median of 0.002.
- **M4 is shown the fix, but does not use what it is shown.** A real fix moves the embedding of its method's diff by 45%
  (median) of the distance between two different methods. Yet blanking the text of every method moves a PR's score by only
  0.0005 or less on average, in each of the 13 models. Blanking the text of the files moves it by 0.003 to 0.093, but 34%
  of the fixes change no file embedding, because they lie after the 512 tokens that a file's window reads.
- **There may be a trace of a reaction.** Without the size numbers and the flags, real fixes raise the score before the
  softmax less than random edits do: by 0.017 (0.004 to 0.031, p 0.024), and by 0.017 on validation (p 0.093).
- **Other code models have the same problem.** [Risse and Böhme (USENIX Security 2024)](https://arxiv.org/abs/2306.17193)
  tested six vulnerability detectors. None could tell a vulnerable function from its patched version, and on average they
  did worse than guessing. [Nam et al. (ReDef)](https://arxiv.org/abs/2509.09192) fine-tuned code models to predict
  defects from changes. The scores hardly moved when added and deleted code were swapped.

### Is there anything to learn from code before and after a fix?

A first look, made before the training is built. It uses the oldest 2,153 training PRs only (decision 37), so the held-out
PRs stay unused. 371 fixes can be put onto 279 of them. For every edit we took how it changes the embeddings of the PR's
changed methods. A logistic regression then had to tell the fix from the other edits, on PRs it had not seen. 0.5 is chance.

| What the embeddings are made from | Against random edits (244 PRs) | Against ordinary commits (41 PRs) |
|---|---|---|
| The diff without its + and -, as M4 reads it | 0.749 (0.716 to 0.780) | 0.641 (0.534 to 0.746) |
| The diff with its + and - | 0.773 (0.744 to 0.805) | 0.626 (0.523 to 0.708) |
| The method's whole new code | 0.847 (0.821 to 0.870) | 0.529 (0.448 to 0.621) |
| No text, only the three size counts, as a control | 0.504 (0.500 to 0.509) | 0.499 (0.409 to 0.593) |

Only edits that take out some of the PR's own lines are compared, because a fix does so by definition.

- **There is something to learn.** The embeddings M4 already reads tell a fix from a random edit of the same size.
- **Random edits make it look easier than it is.** Code put together at random looks unnatural. Against ordinary commits the
  signal is weak, and 41 PRs cannot say how weak. So the training needs ordinary commits beside the random edits, and
  the replay after it has to ask for both.
- **Keeping the + and - does not clearly help,** so it is no reason to make the embeddings again.

## 28 December 2026: testing the draft feature list

Recorded before any model was trained on the draft. The team fills in "Your decision" in the feature sheet after the
rules below have been tested, so that every rule is one an experiment could have proved wrong.

| # | Decision | Chosen | Other options | Why | How to change it |
|---|---|---|---|---|---|
| 28 | What step 2 keeps | Every input that is recomputed when the code changes. It draws the same line as decision 25: 24 of the 41 | The four process groups, by name (decision 25) | The team's rule. When an explanation or a counterfactual lands on such an input, changing the code changes it, so the finding can be acted on | `PROCESS`, `--keep` and `--drop` of `features/selection.py` |
| 29 | Repeats among the numbers of a method node | Step 3 also runs on the 39 numbers of a method node (79,528 changed methods of the training PRs): 21 stay. The 21 numbers of a line node all stay | Keep all 39 | They all describe the code, but the lines, tokens and complexity of a method repeat its edits, calls, ifs, loops and catches | `selection.py --methods`, `features/specs/draft-1.toml` |
| 30 | What the draft leaves out beside numbers | The author node with its edges, and the embeddings of the PR's title and description and of the commit messages | Mask their numbers only | The model would still read who wrote the change and how it is worded, through the author's links and 768 columns of text | `drop_groups = "author,message_text"` in a cell (PR_Risk_Main, `feature_groups.py`) |
| 31 | How the rules are tested | On M4: the draft, then the draft with one thing changed at a time (`experiments/draft-rules.toml`). The limits are in the table below | Decide by the method alone; keep the inputs that score best | M4 is the best model without line nodes, and trains fast. This relaxes decision 27: the validation PRs now have a say in the list, but only through a change of 0.02. A part that adds nothing gets that far by luck in 2% to 6% of tries | A new list and the runs again |
| 32 | Which models are repeated with the draft | Logistic regression and XGBoost on the inputs, S1 to S4, M1 to M4 and G1 to G6. Only training is repeated, no graph and no embedding | R4 and F1 to F3 too | Those four read raw embeddings, which a GNN does not use (decision 12). Size alone does not read the list | `experiments/draft-*.toml` |
| 33 | What a draft model is compared with | First with the same model on the 41 inputs: that is what the draft costs. For the study's rule, with every reference of the original model, both with the 41 inputs and with the draft | The draft references only | Weaker references would lower the bar | `[[imports]]` of the experiments, `beats` in `workbooks/experiments.toml` |

### The limits, fixed before the first run

All on validation ROC-AUC, means of three seeds, against M4 with the draft.

| Rule | Run | The rule fails if | What happens then |
|---|---|---|---|
| Keep the numbers that are recomputed when the code changes | `code-only`: no numbers at all | it loses less than 0.02 | A model without numbers becomes an option |
| Drop the wording | `wording-back`: 5 numbers and the text embeddings | it gains 0.02 or more | The wording comes back |
| Drop the author and the timing | `author-timing-back`: 8 numbers and the author node | it gains 0.02 or more | They come back |
| Drop the repeats | `repeats-back`: 6 inputs and 18 method numbers | it gains 0.02 or more | They come back |
| Use the draft as a whole | `inputs-41`: M4 as it is, 0.779 | it is 0.02 or more above the draft | The team looks at the parts together |

- **What these runs cannot show.** On 440 validation PRs a change of 0.01 cannot be told from chance, and a part that
  is really worth 0.02 comes back only half the time. If a result lands within 0.01 of its limit, repeat the pair inside
  the training PRs (train on the older ones, score the newer ones), where more PRs can be scored.
- **What is not tested.** The four invalid inputs. Three author counts use bugs found after the PR was opened, and the
  file extension is a place in a list, so they stay out whatever they add. M4's 0.779 still includes them.
- **What follows.** The team fills in its choices and the list is frozen. Then real fixes are replayed on the chosen
  model. If they lower its score, the counterfactual method is built on it, for the yes or no label first. If they do
  not, the model is first trained on code before and after a fix.

### What the runs found

Added after `draft-rules` was scored. Validation ROC-AUC, the mean of three seeds and their standard deviation. The
interval counts two kinds of chance: which PRs are in the split, and the training seeds.

| Rule | Run | ROC-AUC | Change from the draft (95%) | Verdict |
|---|---|---|---|---|
| | `draft` | 0.748 ± 0.018 | | |
| Keep the numbers that are recomputed | `code-only` | 0.743 ± 0.024 | -0.004 (-0.028 to +0.019) | Fails: a model without numbers is an option |
| Drop the wording | `wording-back` | 0.747 ± 0.019 | -0.001 (-0.025 to +0.022) | Holds: it stays out |
| Drop the author and the timing | `author-timing-back` | 0.775 ± 0.008 | +0.027 (-0.008 to +0.061) | Fails, but close: repeated below |
| Drop the repeats | `repeats-back` | 0.738 ± 0.020 | -0.010 (-0.034 to +0.015) | Holds: they stay out |
| Use the draft as a whole | `inputs-41` | 0.779 ± 0.004 | +0.031 (-0.004 to +0.067) | Fails: 0.027 of it is the author and the timing |

The rest was looked at after the results. It helps to understand them and decides nothing.

- **About half of the draft's cost is unsteady training.** When each version's three models are averaged, the author and
  the timing add 0.014 (-0.016 to +0.042) instead of 0.027.
- **Without them, more flags rest on the code.** With the code text blanked out, 54% of the draft's flags go away,
  against 22% when the author and the timing are back.
- **They do not help between PRs of about the same size.** The draft ranks the buggy one higher in 70.5% of such pairs,
  and in 69.5% with them back.
- **The timing describes the review.** 58% of the training PRs have a commit made more than a day after the opening. The
  number of commits made up to an hour after it ranks buggy PRs no better than chance (0.509), the number of later ones
  reaches 0.684. The number of the author's earlier PRs reaches 0.526.

### The close call, repeated

Recorded before `draft-repeat` ran.

| # | Decision | Chosen | Other options | Why | How to change it |
|---|---|---|---|---|---|
| 34 | How the close call is repeated | On training PRs only, in time order: the oldest 55% train, the next 15% choose the epoch, and the newest 30% (923 PRs) are held out and scored. Ten seeds of four versions: the draft, the author back, the timing back, both back (`experiments/draft-repeat.toml`) | More seeds on validation; several folds | The validation PRs also choose the epoch, which flatters a version whose curve is unsteady. 923 PRs are twice as many. With ten seeds, a result should be known to about 0.02 either way instead of 0.035. The halves are apart because simple models cannot tell which one matters (0.002 to 0.003 each) | `[split]` and `seeds` of the experiment |
| 35 | What follows from it | The limit stays 0.02. If both together gain less, both stay out and the draft stands. If they gain it, each half that gains 0.02 alone comes back, or both if neither does. Before the timing comes back, the team decides when the tool scores a PR | Decide by the interval; keep the better half | When a PR opens, its later commits do not exist. A model that has learned from finished reviews could then take every new PR for a safe one. PR_Risk_Main's `NODE_FEATURE_DESIGN.md` (section 6) keeps what is known only after the review for a second score | A new limit, recorded as a change after seeing results |

### What the repeat found

Added after `draft-repeat` was scored. ROC-AUC on the 923 held-out training PRs, the mean of ten seeds and their
standard deviation.

| Version | ROC-AUC | Change from the draft (95%) | Change with the ten models averaged |
|---|---|---|---|
| `draft` | 0.711 ± 0.013 | | |
| `author-back` | 0.713 ± 0.009 | +0.002 (-0.011 to +0.015) | +0.005 |
| `timing-back` | 0.713 ± 0.010 | +0.002 (-0.011 to +0.016) | +0.001 |
| `author-timing-back` | 0.742 ± 0.015 | +0.031 (+0.013 to +0.049) | +0.025 |

- **What decision 35 says.** Both come back: together they gain more than 0.02, and neither half does alone. Before the
  timing does, the team still has to decide when the tool scores a PR.
- **A gap in this design.** `author-timing-back` also reads `commit_count_in_pr`, how many of the PR's commits its author
  made. Neither half has it, and the trained models lean on it the most: switching it off costs 0.016, the three timing
  numbers 0.008, and the author's four nothing.

The rest was looked at after the results. It does not change what decision 35 says, but it changes what the scores mean.

- **All four versions score below size.** On the same 923 PRs the number of changed lines alone (`total_churn`) reaches
  0.766. Logistic regression on the draft's 18 inputs, fitted on the same training PRs, reaches 0.782.
- **The draft's GNN gives its numbers little weight.** The table switches inputs off in the trained models and gives the
  change in ROC-AUC. Only the version with both parts back uses its numbers much.

  | Switched off | `draft`, held out | `author-timing-back`, held out | `draft`, validation | `author-timing-back`, validation |
  |---|---|---|---|---|
  | All numbers | -0.012 | -0.067 | -0.005 | -0.078 |
  | All of the code's text | -0.005 | +0.027 | -0.080 | -0.040 |

- **The gain goes away once the numbers are read.** Each GNN's score was mixed with the logistic regression above, with
  weights learned on the middle 15%. The four versions then reach 0.794 to 0.796, and the author and the timing add 0.001
  (-0.004 to +0.007) instead of 0.031. On validation, with equal weights, the draft reaches 0.774 and the version with
  both back 0.771.
- **The code still adds something** (corrected in "What the two runs found"). With its ten models averaged, the draft adds 0.016 (+0.007 to +0.025) to that
  logistic regression.
- **It is not only the draft.** On validation, an equal mix with logistic regression on the 41 inputs raises every GNN of
  Phases 4 to 6, by 0.003 to 0.023 (the CFG with 2 layers from 0.781 to 0.791). Part of that is what averaging two
  different models often gives: XGBoost gains 0.004.
- **One likely cause** (the main one was found later, see "Every model with the settled list")**.** The counts of the PR node enter on their raw scale, while those of commits and files are put on a
  log scale when the graphs are built. On raw counts, logistic regression falls from 0.782 to 0.742 here, and from 0.739
  to 0.699 on validation. It cannot be the only cause, because the commit and file counts get little weight too.

**What this corrects in "What the runs found".** `code-only` scores the same as the draft because the draft hardly uses its
numbers. It does not show that the numbers are worth nothing. And the share of flags that go away without the code's text
is unsteady: 56% for the draft and 44% with both parts back in this experiment, but anything from 0% to 100% for a single
model. The 54% against 22% above does not show that one version rests on the code more.

**What follows.** The list is not settled yet. The GNN is changed first, so that it reads its numbers, and the comparison
is repeated with the same limits (below). `draft-files`, `draft-methods` and `draft-graphs` wait for it, because their
models have the same gap.

### A trainer that reads the numbers

Recorded before `draft-fix` and `draft-list` ran.

| # | Decision | Chosen | Other options | Why | How to change it |
|---|---|---|---|---|---|
| 36 | How the GNN is made to read its numbers | Two options of the trainer, used together. `log_counts`: the PR's and the author's numbers go on a log scale before they are standardised, as those of commits and files already are. `number_path`: a linear layer beside the GNN's own layers adds to the score. It reads the PR's numbers, and the mean and the largest value of each number over the PR's authors, commits, files, methods and lines | Average the GNN with logistic regression; give it that model's score as an input; fit the linear layer first, then train the rest | It stays one model, to train and to explain. The layer reads only numbers the model already has: what the list leaves out is left out there too, and so is how many commits or files there are. A number's part of the score is its weight times its value, which an explanation can read off | `log_counts` and `number_path` in a cell's `params` (PR_Risk_Main, `graph_training/README.md`) |
| 37 | Where the design was chosen | On the oldest 2,153 training PRs. The 923 PRs that judge it were not used (table below) | Try the variants on the 923 PRs, or on validation | A design picked on the PRs that judge it looks better than it is | |
| 38 | When the new trainer is accepted | On the 923 held-out training PRs, with ten seeds, the draft with both options scores above logistic regression on its 18 inputs (0.782). The old trainer gave 0.711. The table below says what each result means (`experiments/draft-fix.toml`) | A margin of 0.02; decide by the interval | The trainer is a tool, not a candidate of the study, so there is no margin of 0.02. A model that reads the code and the numbers should not lose to one that reads only the numbers | `min_gain` under `[rule]` |
| 39 | What follows from it | The rules of decision 31 are tested once more with the new trainer, on the same 923 PRs, with ten seeds and the same limit of 0.02 (`experiments/draft-list.toml`). That result replaces the verdicts above and what decision 35 said. The timing still waits for when the tool scores a PR. Then `draft-files`, `draft-methods` and `draft-graphs` run with the settled list and the new trainer, and M4 and the CFG with 2 layers are trained with the 41 inputs in it too | Repeat only the author and the timing, and keep the other verdicts | Every rule was tested with a model that gave its numbers little weight, so putting some back could show little. And a draft model in the new trainer cannot be compared with a 41-input model from the old one | A new list, recorded as a change after seeing results |

**What the result of `draft-fix` means.** The runs with one option only show which one does the work.

| The draft with both options | What follows |
|---|---|
| Above logistic regression | The trainer passes, and `draft-list` settles the list |
| Up to 0.01 below it | Close. The model reads its numbers, so `draft-list` still settles the list. But the GNN is no better than logistic regression yet, and we say so |
| Lower | It does not pass. If one option alone passes, `draft-list` is run again with that one. If not, `draft-list` settles nothing and the team decides how to go on |

**How the design was chosen.** On the oldest 2,153 training PRs, cut again in time order: 1,184 train, 323 choose the
epoch and 646 are scored. The model is smaller than M4: file diffs only (S4), with the draft. ROC-AUC, the mean of three
seeds and their standard deviation:

| Version | ROC-AUC | Epoch kept |
|---|---|---|
| Trainer as it was | 0.635 ± 0.059 | 1, 1, 15 |
| `log_counts` | 0.675 ± 0.026 | 10, 25, 23 |
| `log_counts` and `number_path` | 0.724 ± 0.003 | 15, 19, 14 |
| The same, with the linear layer fitted before the rest | 0.723 ± 0.017 | 20, 21, 11 |
| Logistic regression on what `number_path` reads | 0.724 | |
| Logistic regression on the draft's 18 inputs, as in `draft-fix` | 0.734 | |

- The two options together bring the GNN level with logistic regression on the same numbers (0.724), but still 0.010
  below the one that `draft-fix` compares it with (0.734). So it is not certain that `draft-fix` passes.
- They also steady the training. Without `number_path`, the seeds differ by 0.05 to 0.12.
- Fitting the linear layer first is more work and gives the same score, so it was dropped.
- Without the options the trainer gives exactly the predictions it gave before, so earlier results still hold.

**What to keep in mind.** The gap was found on the 923 PRs, so the gain of the new trainer on them may look a little better
than it is. The validation PRs check it again when the models are repeated, and the six repositories after that.

### What the two runs found

Added after `draft-fix` and `draft-list` were scored. ROC-AUC on the 923 held-out training PRs: the mean over ten seeds
(five for the runs with one option) and their standard deviation.

**The trainer (`draft-fix`), compared with logistic regression.**

| Version | ROC-AUC | Change (95%) | Change with the models averaged | Verdict |
|---|---|---|---|---|
| Logistic regression on the draft's 18 inputs | 0.791 | | | |
| M4 with the draft, trainer as it was | 0.711 ± 0.013 | -0.080 | -0.061 | |
| `log_counts` and `number_path` | 0.790 ± 0.009 | -0.001 (-0.022 to +0.020) | +0.010 | Close |
| `log_counts` only | 0.720 ± 0.007 | -0.071 (-0.104 to -0.039) | -0.058 | Does not pass |
| `number_path` only | 0.782 ± 0.009 | -0.009 (-0.034 to +0.017) | 0.000 | Close |

- **By decision 38 it is close.** With both options the draft ends 0.001 below logistic regression. It reads its numbers
  now, so `draft-list` settles the list. But it is no better than a model that reads no code.
- **`number_path` does nearly all of the work.** Alone it lifts the old trainer's 0.711 to 0.782. `log_counts` alone
  reaches 0.720.
- **Logistic regression scores 0.791 here, not the 0.782 quoted above.** That number came from a table of the seniors'
  original graphs (`kafka_A`). Their file lists also hold files that merge commits brought in, and their counts are raw.
  `draft-fix` reads `kafka_E`, the graphs from each PR's real change that every GNN here is built on. On the same PRs,
  the same model scores 0.782 on the first and 0.791 on the second. Against 0.782 the trainer would have passed. The
  experiment's own reference is the fair one, and the stricter one.

**The rules (`draft-list`), compared with the draft.** Each has one part of the inputs put back, or all numbers taken out.

| Rule | Run | ROC-AUC | Change (95%) | Change with the models averaged | Verdict |
|---|---|---|---|---|---|
| | `draft` | 0.790 ± 0.009 | | | |
| Drop the author and the timing | `author-timing-back` | 0.796 ± 0.008 | +0.006 (-0.005 to +0.017) | +0.008 | Holds: they stay out |
| Drop the wording | `wording-back` | 0.793 ± 0.010 | +0.003 (-0.007 to +0.013) | +0.004 | Holds: it stays out |
| Drop the repeats | `repeats-back` | 0.793 ± 0.011 | +0.003 (-0.007 to +0.013) | +0.004 | Holds: they stay out |
| Keep the numbers that are recomputed | `code-only` | 0.705 ± 0.016 | -0.085 (-0.109 to -0.061) | -0.082 | Holds: they are needed |

- **All four rules hold, so the list is settled: it is `draft-1` as it stands.** For the three parts that stay out, even
  the upper end of the interval is below 0.02.
- **The 0.031 of `draft-repeat` is gone.** The author and the timing add 0.006 once the model reads its numbers. This
  replaces what decision 35 said, as decision 39 fixed before the runs.
- **The timing stays out,** so the list no longer waits for when the tool scores a PR.
- **A model without numbers is not an option.** It loses 0.085. In `draft-rules` it lost 0.004, because that model hardly
  read its numbers.

The rest was looked at after the results. It decides nothing.

- **The code's text adds little.** With it blanked out in the trained models, the draft falls from 0.790 to 0.785. With
  the ten models averaged the text adds 0.013 (-0.005 to +0.033), so it may add nothing. It changes 14% of the draft's
  decisions. Without any numbers the text does count: averaged, 0.713 with it and 0.657 without. So most of what it says,
  the numbers say too.
- **This corrects "The code still adds something" above.** To the logistic regression with 0.791, the draft's GNN in the
  old trainer adds 0.006 (-0.006 to +0.017), not 0.016. In the new trainer it adds 0.017 (+0.004 to +0.031), but there
  the GNN also reads the method numbers, which logistic regression does not have.

**What these runs do not show.** They compare parts of the list. What the draft costs as a whole against the 41 inputs, in
the new trainer, is measured below, where M4 and the CFG with 2 layers are trained with both lists. And the 923 PRs
are training PRs that were already looked at when the gap was found. The validation PRs check it again.

### Every model with the settled list

Added after `draft-files`, `draft-methods` and `draft-graphs` were scored. Validation ROC-AUC, the mean of three seeds.
The first column of scores is the same model as Phases 4 to 6 trained it.

| Model | 41 inputs, old trainer | Draft, new trainer |
|---|---|---|
| R2, R3: logistic regression, XGBoost | 0.766, 0.762 | 0.758, 0.748 |
| S1, S2: file diffs at 128 tokens, PR node only and every node type | 0.767, 0.767 | 0.754, 0.782 |
| S3, S4: the same at 512 tokens | 0.772, 0.771 | 0.768, 0.782 |
| M1, M2: method diffs, PR node only, 3 and 4 layers | 0.773, 0.771 | 0.770, 0.770 |
| M3, M4: method diffs, every node type, 2 and 3 layers | 0.768, 0.779 | 0.773, 0.779 |
| G1, G2: program dependence graph, 2 and 3 layers | 0.756, 0.775 | 0.780, 0.773 |
| G3, G4: data flow graph, 2 and 3 layers | 0.768, 0.761 | 0.776, 0.772 |
| G5, G6: control flow graph, 2 and 3 layers | 0.781, 0.779 | 0.774, 0.770 |

- **No model passes.** S2 and S4 come closest, 0.016 above logistic regression on the 41 inputs (S4: -0.014 to +0.047).
- **The draft costs nothing, so it also stands as a whole.** In the new trainer, M4 scores 0.779 with it and 0.758 with
  the 41 inputs (+0.021, -0.005 to +0.046). The control flow graph with 2 layers scores 0.774 and 0.761 (+0.013, -0.013
  to +0.038).
- **Methods and lines add nothing to the file diffs.** The best method model ends 0.003 below S4 (-0.029 to +0.022), and
  so does the best code graph (-0.026 to +0.020). With the 41 inputs, the best of each ended 0.008 and 0.010 above S4,
  which could be chance too.
- **With this list, every node type should be read.** S2 ends 0.027 above S1 (+0.001 to +0.054), S4 0.015 above S3
  (-0.007 to +0.036).

The rest was looked at after the results. In the trained models, one part at a time was blanked out:

| What it adds to ROC-AUC, on average | Draft, new trainer | 41 inputs, old trainer (G1 to G6) |
|---|---|---|
| Text of the file diffs, in the models with methods | 0.018 to 0.030 | 0.045 |
| Text of the method diffs | 0.000 | 0.002 |
| Text of the lines | 0.000 to 0.002 | 0.014 (-0.003 to +0.031) |
| Method nodes as a whole | | 0.000 (-0.005 to +0.006) |
| Line nodes as a whole | 0.000 to 0.002 | 0.019 (-0.005 to +0.039) |

- **The numbers do most of the work.** `number_path` alone scores 0.749 to 0.756 in all 14 GNNs. The GNN's own layers add
  0.021 on average here, on PRs that also chose the epoch. On the 923 held-out training PRs they added 0.003.
- **The training switched node types off.** Each node type enters the GNN through two input layers. When one of them has no
  weight left above 0.001 (they start at up to 0.04 and 0.09), almost nothing gets through: the type is off. The method nodes
  are off in 10 of the 12 runs of M1 to M4, with both layers at zero, and in 3 of the 18 runs of G1 to G6. The line nodes
  are off in 5 of the 18. Of all 42 runs, the PR node is off in 34, the commit node in 37 and the file node in 2. The
  numbers of all of them still reach the output through `number_path`. In Phases 4 and 6 almost every type stayed on. The
  trained models of Phase 5 were not kept, so they could not be checked.
- **The cause is the weight decay.** The trainer uses Adam with an L2 penalty of 5e-4. Adam scales every step, so a
  weight that hardly lowers the loss is pulled to zero about as fast as a useful one is learned. Once both layers are
  zero, the node type cannot come back. The effect is known: [Mehta et al. (CVPR 2019)](https://arxiv.org/abs/1811.12495)
  show it for Adam with this penalty, and [Loshchilov and Hutter (ICLR 2019)](https://arxiv.org/abs/1711.05101) explain
  how the penalty differs from real weight decay.

| # | Decision | Chosen | Other options | Why | How to change it |
|---|---|---|---|---|---|
| 40 | The weight decay of the GNN trainer | It stays at 5e-4 | None, or 1e-5 | Without it every node type stays on, but the score does not rise on the PRs the design is chosen on (decision 37, and the first three rows below) | `weight_decay` in a cell's `params` |

M4 with the draft on the oldest 2,153 training PRs, cut as for decision 37. ROC-AUC on 646 PRs, the mean of three seeds and
their standard deviation. The last two columns come from blanking a part out inside the GNN's own layers.

| Options of decision 36 | Weight decay | ROC-AUC | What the numbers add there | Without the method nodes |
|---|---|---|---|---|
| Both, as in the models above | 5e-4 | 0.735 ± 0.008 | 0.001 | 0.733 |
| Both | 1e-5 | 0.721 ± 0.010 | 0.001 | 0.733 |
| Both | none | 0.714 ± 0.027 | 0.007 | 0.740 |
| Neither: the old trainer | 5e-4 | 0.649 ± 0.016 | 0.003 | 0.584 |
| Neither | none | 0.670 ± 0.017 | 0.040 | 0.659 |
| `log_counts` only | none | 0.660 ± 0.005 | 0.052 | 0.670 |
| Logistic regression on the draft's 18 inputs | | 0.730 | | |

- **Keeping the method nodes on does not help.** With both options and no decay, the model scores higher without them:
  what they learn from the older PRs does not hold for the newer ones.
- **The trial shows no gain, but it does not prove a loss.** With three seeds, a difference of 0.02 can be chance (none
  against 5e-4 with both options: -0.021, -0.063 to +0.021).
- **`number_path` was needed either way.** Without the decay the old trainer does read its numbers, but it still ends far
  below the version with the direct path (0.670 against 0.735).

**What this corrects above.**

- What kept the GNN of `draft-rules` and `draft-repeat` from reading its numbers was mainly the weight decay, not the raw
  scale of the PR's counts: in the trial, `log_counts` adds nothing once the decay is off. In `draft-repeat` the PR node
  was off in 7 of the draft's 10 runs, and in none of the runs with the author and the timing back.
- `wording-back` in `draft-list` reads the wording's text at the PR and commit nodes, which were off in 5 and 4 of its 10
  runs. In the 5 runs with both on it scores 0.797, against the draft's 0.790. That is less than 0.02, so the rule holds.
- Decision 12 has the same cause. In the 12 runs on raw embeddings, the largest weight on CodeBERT's 768 columns of the file
  nodes shrank to between 0.000 and 0.018. In the 12 runs on standardised ones it is 0.047 to 0.067.

**What follows.** On Kafka, with about 3,000 training PRs, a finer graph of the same code does not improve the prediction.
More training PRs (the six repositories), or training on the lines that later fixes changed, still could. The next step is
the one under "The limits, fixed before the first run": the team picks a model, and real fixes are replayed on it.

### What simple models say (training PRs only)

The same parts put back, on one row per PR, five times fitted on older training PRs and scored on newer ones. The models
learn from at least 40% of the training PRs. `features/selection.py` prints this and
`results/draft-rules/simple-models.json` keeps it.

| Put back | Inputs | Logistic regression | Boosted trees |
|---|---|---|---|
| The wording | 23 | +0.005 (-0.002 to +0.012) | +0.005 (-0.002 to +0.013) |
| The author and timing | 26 | +0.006 (-0.001 to +0.013) | +0.003 (-0.006 to +0.012) |
| The repeats | 24 | -0.003 (-0.008 to +0.003) | +0.001 (-0.004 to +0.007) |
| All three | 37 | +0.008 (-0.003 to +0.018) | +0.015 (+0.004 to +0.024) |
| The four invalid inputs too | 41 | +0.009 (-0.003 to +0.021) | +0.019 (+0.009 to +0.031) |

No part is worth 0.02 here, and none is clearly above zero alone. Together they are worth 0.008 to 0.015, so the draft
has to be judged as a whole too. These models read neither the code nor the text embeddings.

### The 21 method numbers

`n_params_before`, `n_params_after`, `n_inserted`, `n_deleted`, `n_updated`, `n_moved`, `n_unchanged`, `is_file_scope`,
`is_source`, `n_if`, `n_loop`, `n_catch`, `n_throw`, `n_return`, `n_call`, `n_ternary`, `n_switch`, `n_sync`,
`change_modified`, `change_deleted`, `change_renamed`.

Two of the 18 dropped have one value on every node (`parse_ok`, `is_config`). The rest repeat another number or are
predicted by the others together: `token_count_after` repeats `n_call` (0.81), and `cyclomatic_after` has a variance
inflation factor of 9.9. Two calls are close over 40 resamples: `cyclomatic_before` stays in 48% of them and
`change_modified` in 52%.

## 27 December 2026: choosing the features

Recorded before any run reads the chosen list (N1 to N3). Steps 1 and 3 are rules. Step 2 is for the team and the
supervisors to decide, so the list below is a draft until they have. Their answers go into the feature sheet, beside the
column "Draft by the method".

| # | Decision | Chosen | Other options | Why | How to change it |
|---|---|---|---|---|---|
| 24 | How the inputs are chosen | In four steps. (1) Valid: an input is known at review, uses no later label, and is a real measurement. (2) Purpose: it describes the change, not its author, its making or its wording. (3) Repeats: of the inputs on a node type that repeat each other, one stays. (4) Freeze: the list is fixed, with a reason for each input | Keep the inputs that score best: importance, recursive elimination, L1 | Picks by score are unstable. Across 14 defect datasets, 94% to 100% of the metrics that common techniques chose differed between the techniques ([Jiarpakdee et al., EMSE 2020](https://ink.library.smu.edu.sg/sis_research/8796)). They also keep whatever predicts, including inputs nobody can act on, such as the author's history | `features/selection.py` |
| 25 | Where step 2 draws the line (draft) | Stage 1's four process groups go: author history, how the PR was put together (its commits and their timing), PR text and intent. Size, tests, file types and the shape of the change stay | Keep some of them, for example how many PRs the author opened before | The model should judge the change. In Stage 2, code and size without process inputs scored 0.757 on Kafka's test PRs, against 0.747 with them, so they did not help. Yet swapping only the author's history changed 14.2% of that second model's verdicts | `--keep` and `--drop` of the script |
| 26 | How repeats are found | AutoSpearman ([Jiarpakdee et al., ICSME 2018](https://arxiv.org/abs/1806.09791)) on the nodes of each type. Of two inputs with a Spearman correlation of 0.7 or more, the one closer to all the others goes. Then the input with the largest variance inflation factor goes, until every factor is below 5. It never sees a label | The same on one row per PR, as the tabular references read the inputs | The GNN reads each node type on its own. One row per PR adds up its commits and files, so everything in it grows with the size of the PR: there the method left 11 inputs and cost 0.020 ROC-AUC, against 0.010 on the nodes | `REPEAT` and `INFLATED` in the script. `--prefer` names the one to keep of two that repeat each other |
| 27 | When the list is fixed | Before N1 is trained, as a spec in `features/specs/`. The scores of N1 to N3 do not change it | Adjust it after seeing the validation scores | The validation PRs would then choose both the inputs and the model, and could no longer compare the models fairly | A new spec, and the runs again |

### The draft, on the 3,076 training PRs that have a graph

| | Inputs | ROC-AUC | Change from the step before | Change from all 41 |
|---|---|---|---|---|
| All inputs | 41 | 0.760 | | |
| After step 1, valid | 37 | 0.754 | -0.006 (-0.012 to -0.000) | -0.006 (-0.012 to -0.000) |
| After step 2, purpose | 24 | 0.751 | -0.003 (-0.011 to +0.005) | -0.009 (-0.018 to +0.000) |
| After step 3, repeats | 18 | 0.750 | -0.001 (-0.006 to +0.004) | -0.010 (-0.021 to -0.001) |

Stage 1's logistic regression on one row per PR, fitted on older training PRs and scored on newer ones, five times. The
95% intervals come from 400 resamples. Validation and test PRs were not read. `features/selection.py` prints all of this.

- **What the list costs.** Size alone (churn, commits and files) scores 0.749, so the 18 inputs score about the same as
  size. Most of what the 41 inputs add to size comes from inputs that steps 1 and 2 remove on purpose. The models of
  Phases 4 to 6 also read the code, which this check does not measure: N1 to N3 do.
- **The 18.** PR: `total_churn`, `test_inclusion`, `test_files_count`, `test_to_src_ratio`, `src_files_count`. Commit:
  `additions`, `deletions`, `files_added`, `files_deleted`, `files_modified`, `files_renamed`. File: `additions`,
  `deletions`, `is_config`, `is_source`, `is_added`, `is_deleted`, `is_renamed`. Author: none.
- **Dropped by step 3.** PR `test_churn` repeats `total_churn` (0.81) and `src_churn` repeats `src_files_count` (0.78).
  Commit `total` repeats `additions` (0.95) and `files` repeats `files_modified` (0.97). File `is_test` repeats
  `is_source` (0.92) and `is_modified` repeats `is_added` (0.84).
- **Close calls.** Over 40 resamples of the training PRs, commit `additions` stays in 72%: it correlates 0.697 with
  `deletions`, just under the limit. PR `src_files_count` stays in 88%, and `src_churn` takes its place in the others. PR
  `total_churn` stays in 90%. Every other call holds in at least 95%.
- **Evidence from the test split.** Decision 25 cites Stage 2's scores on Kafka's test PRs. The line is drawn by purpose
  and not by those scores, but a final test on the same PRs is weaker for it. The six repositories would confirm better.
- **Author nodes.** With no author input left, the author nodes stay in the graph with their numbers masked. Only their
  links remain: who opened the PR and who made each commit. (Decision 30 removes the nodes too.)
- **The 134 stored fields.** By the same steps, 9 fields that no model reads today could be added to the PR node. Four of
  them say what the file nodes already hold (`files_added`, `files_deleted`, `files_renamed`, `has_config_files`), and
  `is_medium_pr` is a threshold of `total_churn`. That leaves the file types: Java, Scala, Python and documentation.
- **Not covered.** The 39 numbers of a method node and the 21 of a line node. They all describe the code, and step 3 has
  not been run on them. (Decision 29 does the method nodes.)

## 23 December 2026: Phase 6, code graphs

Decided before any code-graph cell was trained. Theekshana's first attempt (branch `model-study-phase6`) was set aside at
his request and not reused: Phase 6 was written again from the plan.

| # | Decision | Chosen | Other options | Why | How to change it |
|---|---|---|---|---|---|
| 14 | What G1 to G6 are compared with | R1 to R4, F3, S3 and S4 from `results/code-512/`, and M3 and M4 from `results/code-methods/`, imported. The bar is the best of them plus 0.02: M4's 0.779, so 0.799 | Phase 5's references only (bar 0.792) | Decision 10: a code graph is the method graph with lines added, so it must beat the same graph without lines | `[[imports]]` of `experiments/code-graphs.toml`, `beats` of the G group in `workbooks/experiments.toml` |
| 15 | The lines that Phase 5's method nodes miss | Left as they are: Phase 5 is not built again | Give every file a scope node and rerun M1 to M4 first | About 14% of changed Java lines are in no method node, mostly comments and imports outside methods (decision 13). Fixing it would change the references | `representations/method-diff`, then code-methods and this experiment again |
| 16 | Changed lines on which Joern has no statement node | Not nodes. They are counted by what they look like, and those that look like code are listed for a check by hand | Edge-less nodes for them | Comments, braces, imports and annotations carry no control or data dependence, and the method diff already holds their text | `lines.STATEMENT_LABELS`, `lines.category` |
| 17 | Which version of a file Joern reads | The head version only | Both versions | The plan's choice: the risk is in the new code, and Stage 2's damaged lines are head lines. Deleted code stays in the method diffs | `code-lines` |
| 18 | Which Joern nodes make a line a node | Statement nodes: calls, identifiers, literals, locals, returns, control structures, field names, parameters, jump targets, method and type references. Not Joern's METHOD, METHOD_RETURN and METHOD_PARAMETER_OUT nodes, nor blocks and modifiers | Every node with a line | Joern puts its entry, exit and output nodes on the header line, and almost every line has a data edge to them (seen on a probe class), so a 2-step neighbourhood would hold the whole method | `lines.STATEMENT_LABELS` |
| 19 | How edges reach lines | Each edge between statement nodes on two different lines becomes a line edge. Control flow also passes through the nodes Joern adds without a line, such as the iterator calls of a for-each loop | Only direct edges | Without it a for-each loop loses its back edge and its exit (seen on the probe class) | `lines.file_lines` |
| 20 | The neighbourhood | Every line within 2 steps of a changed line, over CFG, CDG and REACHING_DEF edges in both directions | Forward only; one kind per graph | The plan: the three graphs then share one set of lines and differ only in their edges | `hops` of `code-lines` |
| 21 | What a line node holds | 21 numbers (changed, added, modified as git groups the diff, distance 0, 1 or 2, and 15 statement kinds) and a 64-token CodeBERT embedding of the line's text, standardised in training as the other code embeddings | Numbers only | As Devign and ReVeal, and decision 6 | `lines.COLUMNS`, `max_length` of `code-lines` |
| 22 | How the work is split | `code-lines` runs Joern and CodeBERT once and caches Joern's output beside the export. `code-graph` makes one build per variant from it | One builder per variant | The three variants need the same Joern run and the same embeddings | `experiments/code-graphs.toml` |
| 23 | Where it runs | The department server, in `~/model-study-p6`, with PR_Risk_Main's environment from PyPI (torch 2.10.0 built for CUDA 12.8). The references were trained on laptops with the CUDA 12.6 build | The laptop | Joern and the line embeddings need more memory than a laptop has. The references are imported predictions, so the machine only changes the candidates, by far less than the 0.02 of the rule | `local.toml` on the server |

### What the checks found, before the full run

- **Joern 2.0.329.** `joern-parse` adds the control-flow, control-dependence and data-flow layers. Loading its output with
  `importCpg` runs Joern's type recovery again, which failed on a real batch (a NullPointerException in overflowdb), so
  the export loads it with `enhance = false`.
- **20 PRs (154 Java files).** 60% of the 5,606 changed head lines have a statement node. The rest are blank (584),
  comments (507), punctuation such as braces (430), imports (388), annotations (13), and 295 that look like code. Read by
  hand, those 295 are declarations with nothing to run (class headers, fields without a value, method headers without
  parameters), `catch` and `finally` clauses, and the later lines of a call that spans several lines: Joern dates a call
  to its first line. 29 of the 5,809 kept lines are in no method node.
- **Six methods checked by hand** against their source. Control flow and control dependence are right: loops keep their
  back edge and exit, an `if` controls exactly its branches, a `finally` follows the try body, and lambdas become lines
  of their own. Three habits of Joern are kept as they are: a `throw` is a call, so control flow continues after it; a
  call is assumed to change its arguments and its receiver, so `this` links many lines by data edges; and the hidden
  `this` parameter sits on the method's first line, which may be an annotation.
- **300 PRs (100 per split).** 57,395 lines (191 per PR), built in 3 minutes. All six cells trained (18 to 25 seconds
  each), every reloaded model repeated its scores, and blanking the code text flipped 21 to 43 of 100 validation flags.
- **The full run**, scaled from these: about 1.3 million lines, a build of 1 to 1.5 hours, about 10 minutes per GNN run
  (18 runs), and about 33 GB of disk with the training caches.

### The full run (23 December)

- **The build**, on the department server, took about 40 minutes: Joern and the line embeddings 28 of them. 4,395 PRs
  with 24,077 changed Java files kept 928,161 lines (211 per PR, at most 7,326), with 833,729 control-flow, 207,064
  control-dependence and 1,744,621 data-dependence edges. 9,174 lines (1%) are in no method node.
- **Changed lines.** 55% of the 830,972 changed head lines of Java files have a statement node. The rest are comments
  (13%), blank lines (10%), punctuation such as braces (8%), imports (6%), annotations (0.4%) and lines that look like code
  (6%, listed in `other_lines.csv`).
- **Joern's warnings.** It warned about an invalid control-flow graph in 148 methods, among the 2,932 PRs it read in this
  build.
- **The models.** The 18 runs took 4 to 7 minutes each. No cell passes the rule (`results/code-graphs/summary.md`). The
  best is the CFG with 2 layers, 0.781 on validation, +0.002 over M4 and +0.015 over logistic regression. The graphs read
  the code more than any earlier model: blanking the code text flipped 22% to 28% of the flags on average, against 10% to
  19% for the method and file models with standardised embeddings. With no candidate passing, the test split is not read.

## 21 December 2026: Phase 5, method nodes with diff embeddings

Decided after the `code-512` results (`results/code-512/summary.md`) and before any method cell was trained.

| # | Decision | Chosen | Other options | Why | How to change it |
|---|---|---|---|---|---|
| 13 | The code embeddings and the references of M1 to M4 | M1 to M4 train with standardised file and method embeddings. Their references are R1 to R4, F3, S3 and S4, imported from `results/code-512/` | Raw embeddings; the references the plan listed (R1 to R4 and F3) | In `code-512` the raw models flipped 0 to 2 of 440 flags when the code was blanked out, and the standardised ones 12 to 81, so only standardised embeddings are read. S3 and S4 are the same files with the same readouts as M1 to M4, so the method nodes must beat them to show that methods add something. No `code-512` candidate passed the rule, so none is added as a reference for passing it | `standardize_code_text` of the cells and `[[imports]]` of `experiments/code-methods.toml`, and `beats` of the group in `workbooks/experiments.toml` |

The method diffs come from the real change, as the files' diffs do, so a method edited in several commits has one diff
of the whole PR. About 14.6% of the method texts fill the 512-token window (16,065 of 109,674), and 226 are blank and
get zero embeddings.

**What the method nodes do not cover.** Stage 2's graphs hold only changed methods and, for some files, a
`<file-scope>` node. In 20 PRs, 14% of the changed non-blank lines of Java files (965 of 6,803 in the build's own check,
885 of 5,509 in a second count) are in no node's diff text. Most are comments and imports, and they sit in files where
S9 gave no file scope node. The builder does not add nodes: that would change the node counts and the 39 numbers
against Stage 2. If the team wants them, `representations/method-diff` needs a file scope node for every file with a
changed line outside its methods, and the build is made again (31 minutes).

## 20 December 2026: feature revisit and code representations on Kafka

The task: list every stored feature beside the seniors' inputs so they can be hand-picked; then represent the code
better: a 512-token window, method nodes with diff embeddings, and code graphs other than the AST. Every run must be
repeatable with the revised features.

| # | Decision | Chosen | Other options | Why | How to change it |
|---|---|---|---|---|---|
| 1 | How the feature inventory is delivered | An Excel workbook to upload (`features/inventory.py`) | A Google Sheet built in Drive | The Google connectors were off in that session | Rerun `inventory.py`; upload the file to Drive |
| 2 | Which Kafka corpus the code runs use | Stages 1 and 2's (`prism-kafka`, frozen split, 4,395 PRs with graphs) | Config E's Kafka (`prrisk`, server) | The 128-token E_kafka model, the export and S9's method nodes exist for it, and Stage 1's references are reproduced on it | `dataset` in the experiment files. `prrisk` needs S9 method nodes built first |
| 3 | The window for file diffs | One 512-token CodeBERT window | 512 plus chunking that reads every token | The user's choice: method nodes carry what a file window cuts | `max_length` of `representations/file-diff`. Chunking would be a new param |
| 4 | What a method node holds | A 512-token embedding of the method's own diff, plus S9's 39 method numbers. No AST, no sub-token bags | Embedding only; embedding, numbers and tokens | Keeps the change kind and complexity, with the embedding as the main signal | Params of `representations/method-diff` |
| 5 | Other code graphs | PDG, DFG and CFG, built by Joern on the server | tree-sitter in Python on the laptop | Joern is the standard (Devign, ReVeal, Chu et al.), installed on the server with Java 21 | `edges` of `representations/code-graph` |
| 6 | What a statement node holds | A CodeBERT embedding of its code, plus changed flags, kind and distance to the change | Kind and flags only | As Devign, ReVeal and Chu et al. | Params of `representations/code-graph` |
| 7 | How much of a method the graph keeps | The changed lines and every line within 2 steps of them over all three edge kinds, so all variants share one node set | Whole changed methods | Keeps graphs small and on the change; about 130,000 changed methods in Kafka | `hops` of `representations/code-graph` |
| 8 | How fine a statement node is | **One node per source line.** The user asked to keep this on record in case it changes | Joern's own expression-level nodes (a call, an assignment, a condition; several per line), as Devign and ReVeal | Fewer nodes, close to how developers read code, as Chu et al. built their graphs, and it lines up with Stage 2's damaged-line answer key for CF later | `granularity` of `representations/code-graph`. The Joern cache keeps the expression-level nodes and edges, so switching only reruns the grouping step and the statement stores, not Joern |
| 9 | The judging rule | Stage 2's: choose on validation with 3 seeds, a candidate must beat every reference by 0.02 ROC-AUC, test read once with 5 seeds | Report all on test | Comparable with Stage 2, and no picking on test | [protocol.md](protocol.md) |
| 10 | What the code graphs are compared with | The references, the 512-token file model, and the method-node models with the same readout | The references only | A code graph is a method graph with lines added. If it does not beat the same graph without them, the lines add nothing | `beats` in `workbooks/experiments.toml`, and the references of the experiment file |
| 11 | Where experiments are recorded for the team | A workbook made from the plan and the scored runs (`workbooks/tracker.py`), uploaded to the team's Drive folder | A sheet filled in by hand | The connectors were off, and results that come from the scorer cannot be mistyped. The workbook and the scores (`results/`) are committed, so every machine has them | `workbooks/experiments.toml` |
| 12 | Whether the code embeddings are standardised | Both: today's raw embeddings (R4, F1 to F3) and standardised ones (S1 to S4) | Raw only; standardised only | Raw embeddings are not used by the model, and keeping both shows what standardising changes. Decided before any run of `code-512` | `standardize_code_text` in a GNN cell's params |

### Evidence behind 12: what standardising does, and why

Standardising a column takes its mean away and divides by its standard deviation, both measured on the training PRs.
Every column then varies by about 1. The trainer always did this for the plain numbers, and left CodeBERT's columns as
they were. Across Kafka's file diffs one of those columns varies by 0.0065, about 150 times less than a number, and two
random diffs have a cosine similarity of 0.956. The model hardly sees a difference between two diffs, and with small
weights and early stopping it does not learn to enlarge it. Standardising adds no information and does not change
CodeBERT. It makes the differences that are there large enough to use.

An exploratory probe on config E's design (Kafka, PR node only, validation, `runs/scale-probe`):

| File embeddings | Seeds | ROC-AUC | Decisions that change without the code text |
|---|---|---|---|
| raw | 3 | 0.754 | 0.1% |
| all columns scaled by one number, to the total spread of the file's numbers | 1 | 0.750 | 0.0% |
| each column standardised | 3 | 0.765 | 8.6% |
| logistic regression on the 41 inputs | 1 | 0.766 | |

The raw model ignored the code at kept epochs 1, 4 and 7, so short training is not the reason. The reason was found later:
the weight decay ("Every model with the settled list"). The gain in ROC-AUC is
0.011 with a 95% interval from -0.003 to 0.026, so it is not established. S1 repeats the probe's third row, so its
result is not new evidence on its own.

### Evidence behind 3 and 4

CodeBERT tokens of the cleaned diffs, measured on Kafka:

| Scope | Median tokens | Over 128 | Over 512 | Tokens read at 128 | Tokens read at 512 |
|---|---|---|---|---|---|
| file diffs (400 PRs) | 449 | 89% | 46% | 11% | 33% |
| method diffs (200 PRs) | 168 | | 14% | | 73% |
| file scope, the lines outside methods | 222 | | 18% | | |

### Two feature tags corrected while checking

- `author_account_age_days` is the PR's creation minus the account's creation (`author_created_at`) on all 9,586
  Kafka PRs, so it is known at review. It had been tagged "later". `kit/mskit/columns.py` is fixed. An export made
  before the fix still says "later" in its `columns.json` until it is made again.
- `linked_issue_age_days` is always years more than the issue's age at the PR (5,078 PRs with a linked issue), so it
  was measured later. Its tag was a judgement call and is now settled.
