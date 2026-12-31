# DeepJIT — original Qt/OpenStack replication

This is the commit-level CNN defect predictor by Hoang et al. (MSR 2019,
DOI `10.1109/MSR.2019.00016`), specifically the MIT-licensed ISSTA 2021
replication referenced in the Defect models spreadsheet:
https://github.com/ZZR0/ISSTA21-JIT-DP, commit
`5fbf45bb8391e551d879a55fe80a5047c54351c5`.

`vendor/` contains the official DeepJIT Python implementation and its LICENSE,
unchanged except the final newline where necessary. `train.py` uses its
`model.DeepJIT` and `padding.padding_data` without modifying the CNN. The custom
launcher preserves the published RQ1 Table 2 Qt/OpenStack five-fold splits,
raw and processed variants, 25 epochs, 64 balanced samples per batch, BCE loss,
and Adam's actual upstream learning rate of `1e-5`. It pads each batch rather
than materializing the entire dataset and all sampled batches in RAM, fixes a
seed for repeatability, and reports predictions/metrics at the final epoch.
This is the code/message-only model; it does not add expert metrics or PR features.

The dataset is the authors' exact preprocessed archive (see
`../../datasets/issta21-jit-dp/README.md`), not PRismBench. Original five-fold
experiments use both Qt and OpenStack; the broader six-project RQ2 benchmark is
not included in this first run. Model-specific CF adapters are not yet included.

## Department server: setup and run

From the checked-out repository on the department server:

```bash
cd ~/FYP_PR_Risk/pr-risk-prediction-experiments
python3.11 -m venv .venv-deepjit
source .venv-deepjit/bin/activate
pip install -r cf-study/models/DeepJIT/requirements.txt
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
df -h ~/HDD_G2
python cf-study/datasets/issta21-jit-dp/download.py
```

If the server lacks internet, download `datasets.tar.gz` using the official
Google Drive link, upload it to the HDD, and use `download.py --archive /path/to/datasets.tar.gz`.
If the checkout has insufficient space for extracted data, use `--data-dir
~/HDD_G2/cf-study/datasets/issta21-jit-dp/data` with both download and training.

Run a one-fold smoke training first (not a paper result):

```bash
CUDA_VISIBLE_DEVICES=0 python cf-study/models/DeepJIT/train.py \
  --project qt --fold 0 --variant processed --epochs 1 --run-name smoke
```

Run the full paper-compatible RQ1 replication (20 separate models = 2 projects
× 5 folds × 2 variants):

```bash
mkdir -p ~/HDD_G2/cf-study/DeepJIT/logs
nohup env CUDA_VISIBLE_DEVICES=0 python -u cf-study/models/DeepJIT/train.py \
  --run-name rq1-table2-seed42 \
  > ~/HDD_G2/cf-study/DeepJIT/logs/rq1-table2-seed42.log 2>&1 &
tail -f ~/HDD_G2/cf-study/DeepJIT/logs/rq1-table2-seed42.log
```

Use an available GPU index agreed with the other server users. Change
`--batch-size` only if GPU memory requires it; that changes the paper's batch
size and training steps. PyTorch 2.5.1/CUDA 12.4 replaces the authors' legacy
PyTorch 1.5 environment for modern server GPUs. Thus the experiment is an
implementation-level reproduction, not a bit-for-bit reproduction of their
numbers. A full run can take many hours; the upstream README estimates hours
to a day depending on the experiment.

## Results

Default output is `~/HDD_G2/cf-study/DeepJIT/<run-name>/` (override using
`--output-root`). Each project/fold/variant has:

- `config.json`: source revision, dataset paths, split sizes, seed, parameters
- `history.json`: epoch loss history
- `epoch_25.pt`: trained weights (final epoch; `--keep-all-checkpoints` saves all)
- `predictions.csv`: commit IDs, labels, defect probabilities and predictions
- `metrics.json`: ROC-AUC, average precision, F1, precision, recall and accuracy
- `summary.json` at run root: per-fold results and unweighted mean across folds

No metrics are reported until training and testing actually complete. To run
one project or fold, pass `--project qt` or `--fold 0`; repeat these flags to
select multiple values. `--dry-run` lists planned cases and missing inputs.
Completed cases are skipped on a repeat invocation; an interrupted case is not
silently overwritten. Use a distinct run name if changing hyperparameters.
