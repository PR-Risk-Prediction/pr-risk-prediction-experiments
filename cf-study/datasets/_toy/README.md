# _toy dataset

30 made-up changes for the templates and the tests. Each line of `instances.jsonl` has the fields
every dataset has (`key`, `label`, `split`) and the toy model's input (`features`: lines added `la`,
lines deleted `ld`, files `nf`, change spread `entropy`, author experience `exp`).

Labels follow a fixed rule (more lines, more files and more spread raise the risk, experience lowers
it), and every ninth change goes against it. The split is 18 train, 4 validation and 8 test changes.

It is small enough to commit, so it lives here rather than in `data/`.
