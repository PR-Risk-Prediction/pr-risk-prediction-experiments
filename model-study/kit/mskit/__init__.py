"""The model-study kit: what representation builders and model trainers share.

The harness puts this folder on every component's PYTHONPATH. It needs the standard library only and runs
on Python 3.8 or later, because components keep their own interpreters.

    spec      read the job the harness gives a component (--spec spec.json)
    corpus    read a corpus export: PRs, features, file contents and diffs
    outputs   write what the harness checks: index.csv and build.json, predictions.csv and run.json
    code      the changed files, lines and methods of a PR, the start of every code structure
    columns   when each stored feature is known, and its group
    exporter  write a corpus export (runs in an environment with pymongo and PR_Risk_Main)
"""

FORMAT = 1      # the export format version, in every manifest.json
