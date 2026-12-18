# xgboost

Stage 1's XGBoost (`study/s2_tabular.py`): 1,000 trees at most, learning rate 0.05, depth 4, row and column
subsampling 0.8, early stopping after 50 rounds without a better validation log loss. The seed is XGBoost's
`random_state`, so five seeds give five models. Columns are used raw. Any setting can be changed in the
cell's `params`. `run.json` keeps the best iteration and each column's total gain.

It runs in PR_Risk_Main's environment by default; `env/requirements.txt` builds a separate one.
