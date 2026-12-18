# The corpus export

`python -m modelstudy export <dataset>` writes every PR of a dataset's splits once, with everything a
representation could need. After that, no builder reads MongoDB or git. The kit's
[exporter](../kit/mskit/exporter.py) writes the export, and [mskit/corpus.py](../kit/mskit/corpus.py)
reads it.

## Where the parts come from

The exporter reuses PR_Risk_Main's own code, so an export agrees with the graphs built there.

| Part | Source |
|---|---|
| labels, splits, creation times | the split files (`study/splits/...`, `study/splits_prrisk/...`), as every model of Stages 1 to 3 used them |
| features, title, description | the `ML_Features` document |
| commits | `PRs_With_Files`, cleaned by `graph_building/real_change.py` `clean_pr_documents`: a merge commit keeps only its rows for files of the real change |
| the real change: base, head, files | `ast_pipeline/source_provider.py` `PRClone.resolve`. The head comes from the clone's `refs/prrisk/pr/<n>`, and the base is the commit the PR's own commits build on |
| file contents, changed lines, the diff | git, between that base and head |

## Files

```
data/<dataset>/export/
    manifest.json    the sources (databases, collections, split file digests, each clone's HEAD), the
                     PR_Risk_Main commit, the exporter digest, counts and timings
    index.csv        one row per PR: key, repo, pr, split, label, created_at, change_status, files,
                     total_churn, num_commits, stored_files
    prs.jsonl.gz     one record per PR (below)
    columns.json     every stored feature: type, group, known_at, uncertain, process, note
    blobs.sqlite     table blobs: file contents by git blob id, zlib-compressed, each stored once;
                     table patches: each PR's `git diff -M -U3 base head`
```

A PR's key is `<owner>/<repo>#<number>`, for example `apache/kafka#11574`.

## A record

```json
{"key": "apache/kafka#11574", "repo": "apache/kafka", "pr": 11574, "split": "test", "label": 0,
 "created_at": "2021-12-07T13:19:06Z",
 "features": {"total_churn": 36, "stored_files": 2, "num_commits": 3, "...": "..."},
 "text": {"title": "...", "body": "..."},
 "commits": [{"sha": "...", "message": "...", "date": "...", "author_name": "...", "additions": 10,
              "deletions": 2, "total": 12, "merge": false,
              "files": [{"filename": "...", "status": "modified", "additions": 10, "deletions": 2, "changes": 12}]}],
 "change": {"status": "ok", "base": "<sha>", "head": "<sha>", "merges": [], "renames": [], "aliases": {},
            "files": [{"path": "...", "old_path": null, "status": "modified", "additions": 3, "deletions": 1,
                       "language": "java", "binary": false, "hunks_found": true,
                       "changed_base": [[120, 120]], "changed_head": [[120, 122]],
                       "base_blob": "<git blob id>", "head_blob": "<git blob id>",
                       "base_size": 5120, "head_size": 5200, "base_stored": true, "head_stored": true}]}}
```

- **features** holds every `ML_Features` column except the labels (`is_buggy`, `label`), the diff texts
  and the title and description, which are in `text`. It adds `stored_files`, the number of files in the
  stored `PRs_With_Files` list. That is Stage 1's `n_files`, used by its size-only model.
- **commits** keeps the author's name and drops the e-mail address.
- **change.status** is `ok`, or why the change could not be resolved, for example `unresolved: the recorded
  commit list stops at 100`. Such a PR still has its features, text and commits.
- **changed_base** and **changed_head** are 1-based line ranges: the lines the PR removed or replaced in
  the base version, and the lines it added in the head version. They come from git's diff with three lines
  of context, the same diff stored in `patches`. A block of identical lines can be placed a line or two
  differently by other diff settings. That is a known ambiguity of diffs, not an error.
- **base_stored** and **head_stored** say whether the content is in `blobs.sqlite`. Text files up to 1 MB
  are stored (`max_blob_bytes` of the dataset). Bigger files, binary files and submodules are recorded
  without content.

## When each feature is known

The stored features were collected long after the PRs, so some describe the outcome or today's state.
[mskit/columns.py](../kit/mskit/columns.py) tags each column, and the tags are written to `columns.json`.

| known_at | Means | Kafka columns |
|---|---|---|
| `review` | known while the PR is open for review | 90 (86 of them numbers or booleans) |
| `merge` | known only once it is merged or closed: merge and close times, time to merge, lifespan | 8 |
| `later` | today's author profile, the linked issue's later state, or counts built from labels found after the PR (S0) | 27 |

Nine tags are judgement calls (`uncertain: true`), for example `author_is_core_contributor` and
`description_length`. The team confirms the tags before any feature experiment. The `table` builder's
feature sets read only `review` columns unless an experiment asks otherwise. `process` marks the groups
that describe who made the change and how it is presented (author, timing, text, intent, linked issue).

## The code base

[mskit/code.py](../kit/mskit/code.py) gives what every code structure starts from:

- **`changed_files(export, record)`**: each changed Java file with its base and head bytes and its changed
  lines. Other languages, binary files and files without stored content are listed with the reason.
- **`MethodFinder().changed_methods(file)`**: the methods that hold changed lines, with their declarations
  in both versions.
  - It uses S9's Java parser (`ast_pipeline.parse.JavaParser` and `find_methods`).
  - A changed line belongs to the innermost method around it. Lines outside every method belong to
    `<file-scope>`.
  - Methods are paired across the versions by the unchanged lines they share, then by a unique signature,
    so a method whose parameters changed stays one modified method.

**Checked against S9.** On 200 random Kafka PRs it finds 5,836 of the 5,877 method nodes that S9's graphs
hold (99.3%). It also lists 490 methods S9 does not:

| Methods only the line-based finder lists | Count |
|---|---|
| `<file-scope>` changes (imports, fields, comments) | 248 |
| methods where only formatting changed (`Object []` to `Object[]`) | 224 |
| methods where only blank or comment lines changed | 17 |
| a class rename, which gives a different name | 2 |

S9 works on syntax-tree edits, which ignore formatting. The finder works on lines. A structure that should
ignore formatting can drop methods whose changed lines differ only in whitespace.

## The Kafka export (18 December 2026)

| | |
|---|---|
| PRs | 4,399: train 3,079, validation 440, test 880, with 2,340 bug-inducing |
| real change resolved | 4,395. The other 4 have commit lists cut at 100, the same 4 S9's build skipped |
| file versions stored | 45,153 (5 binary, 1 submodule, none too big) |
| size and time | 320 MB, 17 minutes on the laptop |
| checked | on 50 PRs, every stored file version equals `git show`, every changed-line set equals git's diff, and every feature equals MongoDB |
