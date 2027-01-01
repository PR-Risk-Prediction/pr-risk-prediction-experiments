"""Check the adapter's scores against the scored run.

    python check.py --work W --projects kafka [--limit 300]

For every scored commit it reads the commit from the clone again, scores it unchanged and compares the score and the
decision with the run's scores.csv. Then it takes some commits through an edit that changes nothing and through the
parts that an edit goes through, so that a difference shows before a method uses the adapter.
"""
import argparse
import csv
import random
import sys
import time
from collections import Counter
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work", type=lambda p: Path(p).resolve(), required=True)
    parser.add_argument("--projects", nargs="+", required=True)
    parser.add_argument("--limit", type=int, help="look at this many commits of each project, spread over its history")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    import changes
    import numpy as np
    import train
    import words
    train.authors(args.work, args.projects[0])
    from content import Reader, changed_lines
    from moment import Project
    bad = 0
    for name in args.projects:
        started = time.time()
        project = Project(args.work, name)
        reader = Reader(args.work, project)
        with open(project.out / "scores.csv", encoding="utf-8", newline="") as f:
            saved = list(csv.DictReader(f))
        picked = range(len(saved))
        if args.limit and args.limit < len(saved):
            picked = sorted(random.Random(args.seed).sample(picked, args.limit))
        worst, decisions, words_differ, kinds_differ, lines_differ, context_differs = 0.0, 0, 0, 0, 0, 0
        for n in picked:
            i = project.begin + n
            commit = reader.commit(i)
            score = float(project.score(i, [commit.original])[0])
            worst = max(worst, abs(score - project.saved_score(i)))
            decisions += (score >= project.threshold(i)) != (saved[n]["flagged"] == "1")
            # The commit read again from its text and files must give the links it was scored with.
            vocabulary = project.vocabulary
            best = vocabulary.best(words.weights_of(vocabulary.known(commit.original.said)))
            words_differ += {"S:" + w for w in best} != {h for h in commit.original.links if h.startswith("S:")}
            made = sum((changes.count(file.made_now) for file in commit.files), start=Counter())
            kinds_differ += dict(made) != {k: int(n) for k, n in commit.original.kinds()}
            diffs = dict(commit.sections)
            lines_differ += any(changed_lines(reader.diff(file.before, file.after)) !=
                                changed_lines(diffs.get(file.path, "")) for file in commit.files)
            context = reader.surroundings.row(i, project.files[commit.name])
            context_differs += not np.allclose(context, project.parts["context"][n], rtol=1e-6, atol=1e-6)
        ok = worst < 1e-6 and not decisions
        bad += not ok
        print(f"{name}: {len(picked)} commits in {time.time() - started:.0f} s | largest score difference {worst:.1e}, "
              f"decisions that differ {decisions} | read again: words differ in {words_differ}, kinds of change in "
              f"{kinds_differ}, changed lines in {lines_differ}, project context in {context_differs} | "
              f"{'ok' if ok else 'NOT OK'}", flush=True)
        reader.close()
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
