# jit-smart

JIT-Smart (Chen, Xu, Huang, Zhang and Zheng, FSE 2024) predicts whether a commit is bug-inducing and which of
its lines are defective, and learns both together. CodeBERT reads the message and the changed lines, a second
network (the locator) reads the same lines one by one, and the 14 change metrics join at the end.

**State:** trained in both input modes on the department server (1 January 2027, seed 42). The `paper` run
reproduces the published numbers, but its line-level result comes from the order of the label file alone, see
[Results](#results).

| | |
|---|---|
| Code | https://gitee.com/ecust-dp/jit-smart-backup, commit `06ed8a3` (April 2024). The main repository now asks for a login |
| Licence | none stated, so the code is not committed. `fetch_upstream.py` puts it in `upstream/` |
| Data | [jit-defects4j](../../datasets/jit-defects4j/), the paper's dataset and splits |
| To reproduce | AUC 0.886, F1 0.475, Recall@20%Effort 0.823, Popt 0.942, Top-5 0.539, Top-10 0.396 |

The mirror's newest commit is not the paper's version: in March 2025 it was changed for another dataset, and
its line-level test was commented out.

## Files

| File | Role |
|---|---|
| `fetch_upstream.py` | fetches the five files of the authors' code we use, checked by hash |
| `inputs.py` | the changed lines the model reads, in the two input modes |
| `train.py` | runs the authors' training and test with their settings, and writes the run folder |
| `jitsmart.py` | loads a run and scores commits, without the authors' random states |
| `api.py` | the adapter |
| `check.py` | compares our inputs with the authors', and measures a run with fixed scores |

## The two input modes

The authors build a clean commit's lines from the dataset's sets, which have no order and no repeats. They
build a bug-inducing commit's lines from the label file, in its order and with repeats. So the form of the
input depends on the label, in the test split too: in 173 of its 475 bug-inducing commits the added lines
themselves differ from the dataset's. A model can learn that form instead of the defect.

The label file also lists defective lines first. In the test split the first line is defective in all 475
commits, and in 398 of the 469 commits that have both kinds, every defective line comes before every clean one.
A line's position therefore gives its label away.

| Mode | Input | Use it for |
|---|---|---|
| `paper` | the authors' | comparing with the published numbers |
| `label-blind` | every commit built the same way from the sets: sorted, no repeats | the CF study |

`check.py --mode label-blind` on a `paper` run shows how much of its result came from the form of the input.

## Results

Test split, 5,480 commits, one seed per run, from the authors' own test:

| Metric | Published | `paper` | `label-blind` |
|---|---|---|---|
| AUC | 0.886 | 0.894 | 0.888 |
| F1 | 0.475 | 0.476 | 0.431 |
| Recall@20%Effort | 0.823 | 0.838 | 0.811 |
| Popt | 0.942 | 0.949 | 0.941 |
| Top-5 (lines) | 0.539 | 0.530 | 0.214 |
| Top-10 (lines) | 0.396 | 0.388 | 0.211 |

**Commits: a small effect.** The `paper` model scored on `label-blind` inputs falls from F1 0.476 to 0.456 and
from AUC 0.894 to 0.889. Trained without the leak, F1 is 0.431 and AUC 0.888. With one seed per run, part of
these gaps may be chance.

**Lines: the locator ranks by position, not by content.** It gives the first line, the second line and so on the
same scores in every commit (0.273, 0.221, 0.193 in `paper`, equal to three decimals in the commits we looked at, 24 per
run). Its ranking is the order of the input. The authors' test ranks the added lines of the commits predicted
bug-inducing. On those, taking the lines in input order, with no model, gives the locator's own numbers:

| Top-5 / Top-10 | The locator | Input order, no model | Random order, expected |
|---|---|---|---|
| `paper` (196 commits) | 0.530 / 0.388 | 0.530 / 0.388 | 0.204 |
| `label-blind` (159 commits) | 0.214 / 0.211 | 0.214 / 0.211 | 0.209 |

So `paper` does well only because the label file lists defective lines first. Do not use the locator of either run to
point at defective lines. We have not seen the authors' own trained model, only our reproduction of it.

**Random states do not matter.** Against fixed zero states, no commit's score moved by more than 0.0002. One
decision of 5,480 changed in `label-blind` (F1 0.429 with fixed scores) and none in `paper`.

## Setup, training and checks

From `cf-study/`:

```bash
python -m cfstudy env create models/jit-smart
python -m cfstudy exec models/jit-smart -- python fetch_upstream.py
python -m cfstudy exec models/jit-smart -- python ../../datasets/jit-defects4j/prepare.py
```

Smoke run, then the two full runs. Check `nvidia-smi` and `df -h` on the server first:

```bash
python -m cfstudy exec models/jit-smart -- python train.py --mode paper --limit 200 --epochs 1 --out ../../runs/models/jit-smart/smoke
CUDA_VISIBLE_DEVICES=0 nohup python -m cfstudy exec models/jit-smart -- python train.py --mode paper > runs/jit-smart-paper.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 nohup python -m cfstudy exec models/jit-smart -- python train.py --mode label-blind > runs/jit-smart-label-blind.log 2>&1 &
```

Start the second full run when the first has ended. A stopped run cannot be resumed, because the authors'
loop has no resume. Then, for each run:

```bash
python -m cfstudy exec models/jit-smart -- python check.py --run ../../runs/models/jit-smart/paper-seed42
python -m cfstudy probe models/jit-smart --dataset jit-defects4j --run runs/models/jit-smart/paper-seed42 --view code
```

The settings are the authors' `train_jitsmart.sh`: at most 50 epochs, batch 8, learning rate 1e-5, seed 42,
loss weights 0.3 (commit) and 0.7 (lines), and the weights with the best validation F1.

## Views

| View | Shows | Edits |
|---|---|---|
| `code` | the cleaned changed lines, as the tokens in the encoder's 512-token window. `line` counts the commit's lines from 1 | `replace` on added lines |
| `text` | the commit message's tokens in the window (at most 64) | `replace`, field `message` |
| `features` | 13 metrics, unscaled. `fix` is left out, because the model reads it as a constant | `set` |

Code edits apply to the cleaned line, which is what the model reads: brackets and most punctuation are gone, and
strings and numbers are `<STR>` and `<NUM>`. These two cannot be edited, because the real text behind them is not
shown. An edited line is cleaned again, so a bracket or a number that a method puts in reaches the model as it would
from real code. An edited line may not be valid Java. An edit does not
change the metrics, so replacing code leaves `la` as it was.

The `code` view lists only the encoder's window. In a commit longer than that, the locator also reads lines that the
view does not show. `[ADD]` and `[DEL]` are listed as `<unk>`, because only this model's tokenizer knows them.

There is no `locate`, because the dataset has no file or line numbers for its lines.

## Changes from the original

- **Newer versions.** PyTorch 2.5.1 and transformers 4.46.3, not 1.9.0 and 4.9.1, which need an older Python than
  the server's 3.12. The tokenizer is told to drop the spaces around `[ADD]` and `[DEL]`, as 4.9.1 did. The embeddings of these
  two tokens start near the mean embedding, where 4.9.1 drew them at random.
- **Fixed scores.** The authors start the locator's LSTMs from random states at every call, so a commit's score
  changes from call to call. Training and the authors' test keep that. The adapter and `check.py` use zero
  states, and `check.py` reports how far the two differ.
- **A fixed line order.** A set's order changes with every Python process. In `paper` mode clean commits get a
  shuffle seeded by the commit hash.

Kept as they are, because they are part of the published model:

- The metric `fix` is constant. The data holds the texts `"True"` and `"False"`, and the authors' `bool()` turns both
  into true. The model uses 13 metrics.
- Each split's metrics are scaled by that split's own mean and deviation.
- In `paper` mode the line-level test can pair a line's score with another line's label, because lines that are empty
  after cleaning are dropped from the model's input but not from the labels.
