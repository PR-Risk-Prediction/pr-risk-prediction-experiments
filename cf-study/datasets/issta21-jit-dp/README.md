# DeepJIT data: ISSTA 2021 replication, RQ1 (Table 2)

Source: Zeng et al., *Deep Just-in-Time Defect Prediction: How Far Are We?*,
ISSTA 2021, DOI `10.1145/3460319.3464819`. The official replication includes
the Qt and OpenStack data and five-fold evaluation from the original DeepJIT
paper (MSR 2019, DOI `10.1109/MSR.2019.00016`).

- Code and instructions: https://github.com/ZZR0/ISSTA21-JIT-DP
- Official preprocessed data: https://drive.google.com/file/d/1XvrxRjWAYo3qQY4x75nbT4PoYqlTISLJ/view

Download/extract using the model environment (see `../../models/DeepJIT/README.md`):

```bash
python cf-study/datasets/issta21-jit-dp/download.py
```

The full archive is stored on `~/HDD_G2/cf-study/datasets/issta21-jit-dp/` by
default, but only the original two projects' 50 DeepJIT RQ1 pickle files are
extracted here into `data/{qt,openstack}/cv{0..4}/deepjit/`. Each fold has the
official train/test, raw train/test and dictionary files. Nothing is resplit,
relabelled or fetched from a substitute dataset. The files are ignored by Git.
Use `--archive /path/to/datasets.tar.gz` for a manually downloaded archive or
`--data-dir /path/to/data` for extraction on a larger disk.

The official archive is large, contains other models and experiments, and is
not bundled with this repo. Only use the pickles from the trusted official source:
Python pickle loading can execute code. The actual download must be run from a
network-enabled machine or the department server.
