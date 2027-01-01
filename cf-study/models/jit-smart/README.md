# jit-smart

JIT-Smart (Chen, Xu, Huang, Zhang and Zheng, FSE 2024) predicts whether a commit is bug-inducing and which of
its lines are defective, and learns both together. CodeBERT reads the message and the changed lines, a second
network (the locator) reads the same lines one by one, and the 14 change metrics join at the end.

**State:** wired into the harness. The two full training runs are still to be done, on the department server.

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
build a bug-inducing commit's lines from the label file, in file order and with repeats. So the form of the
input depends on the label, in the test split too: in 173 of its 475 bug-inducing commits the added lines
themselves differ from the dataset's. A model can learn that form instead of the defect.

| Mode | Input | Use it for |
|---|---|---|
| `paper` | the authors' | comparing with the published numbers |
| `label-blind` | every commit built the same way from the sets: sorted, no repeats | the CF study |

`check.py --mode label-blind` on a `paper` run shows how much of its result came from the form of the input.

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
| `features` | the 14 metrics, unscaled | `set`, except `fix` |

Code edits apply to the cleaned line, which is what the model reads: brackets and most punctuation are gone, and
strings and numbers are `<STR>` and `<NUM>`. An edited line may therefore not be valid Java. An edit does not
change the metrics, so replacing code leaves `la` as it was.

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
