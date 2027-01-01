"""Train JITGNN on ApacheJIT the way its authors did, and test it on the commits they tested it on.

    python -m cfstudy exec models/jitgnn -- python train.py
    python -m cfstudy exec models/jitgnn -- python train.py --projects kafka --limit 30 --epochs 2 --out <folder>

The second line is a smoke run. Graphs come from graphs.py. The settings are the authors': one commit at a time in the
order of the published list, Adam, 15 epochs, and the epoch with the best validation AUC is kept.

The run folder, by default runs/models/jitgnn/seed<seed>/, holds model.pt, predictions.csv, metrics.json, run.json and
train.log. Run the same command again after a stop: it goes on after the last finished epoch.
"""
import argparse
import csv
import json
import random
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from fetch_upstream import COMMIT
from graphs import SETS, STUDY, read_set
from inputs import WORDS, Graphs, read_metrics, too_large
from jitgnn import authors_model, commit_tensors
from sklearn.metrics import roc_auc_score

VALIDATION = 5_000      # commits. The authors do not say how many. An older notebook of theirs draws this many
SPLIT_SEED = 42         # the same split for every training seed
PUBLISHED = {"auc": 0.809, "f1": 0.50, "precision": 0.37, "recall": 0.78, "commits": 7515}   # their revision.ipynb


def split(names, size=VALIDATION, seed=SPLIT_SEED):
    """(training, validation), both in the order given."""
    chosen = set(random.Random(seed).sample(range(len(names)), min(size, len(names) // 5)))
    return [n for i, n in enumerate(names) if i not in chosen], [n for i, n in enumerate(names) if i in chosen]


def quality(labels, scores):
    """AUC, and precision, recall and F1 when a commit is flagged from 0.5 on."""
    labels, flagged = np.asarray(labels), np.asarray(scores) >= 0.5
    right = int((flagged & (labels == 1)).sum())
    precision, recall = right / max(1, int(flagged.sum())), right / max(1, int((labels == 1).sum()))
    return {"auc": float(roc_auc_score(labels, scores)) if 0 < labels.sum() < len(labels) else None,
            "f1": 2 * precision * recall / (precision + recall) if right else 0.0,
            "precision": precision, "recall": recall, "commits": len(labels), "bug-inducing": int(labels.sum())}


class Commits:
    """The three sets, and the model's inputs for one commit at a time."""

    def __init__(self, args, say):
        sets = {name: [c for c in names if not args.projects or c[0] in args.projects][:args.limit]
                for name, names in args.sets.items()}
        projects = sorted({project for names in sets.values() for project, _ in names})
        self.graphs = Graphs()
        for project in projects:
            self.graphs.load(args.graphs / project)
        self.about = read_metrics(args.data / "projects", projects)
        names = {name: [commit for _, commit in found] for name, found in sets.items()}
        unbuilt = [c for found in names.values() for c in found if c not in self.graphs.where]
        if unbuilt and not args.limit:
            raise SystemExit(f"{len(unbuilt):,} commits have no graph yet. Run graphs.py again, it goes on where it "
                             "stopped.")
        training, validation = split(names["balanced_train"])
        vocabulary = self.graphs.learn_words([*training, *validation])
        self.graphs.use(vocabulary)
        self.words, self.used, self.left_out = len(vocabulary), {}, {}
        for name, found in (("training", training), ("validation", validation), ("test", names["small_test"])):
            state = {c: self._state(c) for c in found}
            self.used[name] = [c for c in found if state[c] == "used"]
            self.left_out[name] = {why: list(state.values()).count(why) for why in ("no graph", "too large")}
            say(f"{name}: {len(self.used[name]):,} commits, left out {self.left_out[name]}")
        say(f"{self.words:,} words, {len(self.graphs.missing):,} commits missing in the clones, "
            f"{self.graphs.unread:,} files that GumTree could not read")

    def _state(self, name):
        graphs = self.graphs.commit(name)
        return "no graph" if graphs is None else "too large" if too_large(*graphs[:2]) else "used"

    def label(self, name):
        return self.about[name][0]

    def inputs(self, name):
        before, after, table = self.graphs.commit(name)
        return commit_tensors(before, after, table, self.about[name][1], self.words)

    def each(self, names, device, ahead=64):
        """Yield (name, inputs on the device), prepared by two threads a little ahead."""
        with ThreadPoolExecutor(2) as pool:
            waiting, names = deque(), iter(names)
            while True:
                while len(waiting) < ahead and (name := next(names, None)) is not None:
                    waiting.append((name, pool.submit(self.inputs, name)))
                if not waiting:
                    return
                name, inputs = waiting.popleft()
                yield name, [x.to(device, non_blocking=True) for x in inputs.result()]


@torch.no_grad()
def scores_of(model, commits, names, device):
    model.eval()
    found = [torch.sigmoid(model(*inputs)[0]) for _, inputs in commits.each(names, device)]
    return torch.cat(found).cpu().tolist() if found else []


def train_epoch(model, optimizer, commits, device):
    """One pass over the training commits, one commit to a step. Returns the mean loss."""
    model.train()
    loss_of, total = torch.nn.BCEWithLogitsLoss(), torch.zeros((), device=device)
    for name, inputs in commits.each(commits.used["training"], device):
        optimizer.zero_grad()
        loss = loss_of(model(*inputs)[0], torch.tensor([float(commits.label(name))], device=device))
        loss.backward()
        optimizer.step()
        total += loss.detach()
    return float(total) / max(1, len(commits.used["training"]))


def save(path, value):
    part = path.with_suffix(".part")
    torch.save(value, part)
    part.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=STUDY / "data" / "apachejit")
    parser.add_argument("--graphs", type=Path, default=STUDY / "data" / "jitgnn")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--projects", nargs="+", help="only these, for a smoke run")
    parser.add_argument("--limit", type=int, help="commits per set, for a smoke run with one project")
    args = parser.parse_args(argv)
    args.out = args.out or STUDY / "runs" / "models" / "jitgnn" / f"seed{args.seed}"
    if (args.out / "metrics.json").exists():
        parser.error(f"{args.out} is finished already. Choose another --out or --seed.")
    args.out.mkdir(parents=True, exist_ok=True)
    args.sets = {name: read_set(args.data / "sets", name) for name in SETS}     # their order mixes the projects

    log = open(args.out / "train.log", "a", encoding="utf-8")

    def say(text):
        line = f"{time.strftime('%d %b %H:%M:%S')}  {text}"
        print(line, flush=True)
        print(line, file=log, flush=True)

    commits = Commits(args, say)
    torch.manual_seed(args.seed)
    model, dropout = authors_model(commits.words)
    model.to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), fused=args.device != "cpu")
    history, best, checkpoint = [], None, args.out / "checkpoint.pt"
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location=args.device, weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["random"].cpu())
        if args.device != "cpu":
            torch.cuda.set_rng_state(saved["random_cuda"].cpu())
        history, best = saved["history"], saved["best"]
        say(f"going on after epoch {len(history)}")
    about = {"model": "jitgnn", "authors_code": COMMIT, "seed": args.seed, "split_seed": SPLIT_SEED,
             "epochs": args.epochs, "words": commits.words, "most_words": WORDS, "projects": args.projects,
             "limit": args.limit, "left_out": commits.left_out,
             "commits": {name: len(found) for name, found in commits.used.items()},
             "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__}}
    (args.out / "run.json").write_text(json.dumps(about, indent=2) + "\n", encoding="utf-8")

    validation = commits.used["validation"]
    labels = [commits.label(c) for c in validation]
    for epoch in range(len(history) + 1, args.epochs + 1):
        began = time.time()
        loss = train_epoch(model, optimizer, commits, args.device)
        found = {"epoch": epoch, "loss": loss, "minutes": (time.time() - began) / 60}
        for name, on in (("as published", True), ("without dropout", False)):
            dropout.on = on
            found[name] = quality(labels, scores_of(model, commits, validation, args.device))["auc"]
        dropout.on = True
        history.append(found)
        better = best is None or (found["as published"] or 0) > (history[best - 1]["as published"] or 0)
        if better:
            best = epoch
            state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            save(args.out / "model.pt", {"model": state, "vocabulary": commits.graphs.vocabulary, "epoch": epoch})
        save(checkpoint, {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "history": history,
                          "best": best, "random": torch.get_rng_state(),
                          "random_cuda": torch.cuda.get_rng_state() if args.device != "cpu" else None})
        say(f"epoch {epoch} of {args.epochs}: loss {loss:.4f}, validation AUC {found['as published'] or 0:.4f} "
            f"(without dropout {found['without dropout'] or 0:.4f}){', the best so far' if better else ''}, "
            f"{found['minutes']:.1f} min")

    model.load_state_dict(torch.load(args.out / "model.pt", map_location=args.device, weights_only=True)["model"])
    results, rows = {"best_epoch": best, "published": PUBLISHED, "history": history}, []
    for name in ("validation", "test"):
        names = commits.used[name]
        labels = [commits.label(c) for c in names]
        dropout.on = True
        passes = [scores_of(model, commits, names, args.device) for _ in range(3)]      # the authors test three times
        dropout.on = False
        quiet = scores_of(model, commits, names, args.device)
        results[name] = {"as published, dropout on, three times": [quality(labels, p) for p in passes],
                         "without dropout": quality(labels, quiet)}
        rows += [(name, c, y, *map("{:.6f}".format, (q, *p))) for c, y, q, *p in
                 zip(names, labels, quiet, *passes, strict=True)]
    with open(args.out / "predictions.csv", "w", encoding="utf-8", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["set", "commit", "label", "score", "dropout_1", "dropout_2", "dropout_3"])
        out.writerows(rows)
    (args.out / "metrics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    checkpoint.unlink()
    for name in ("validation", "test"):
        say(f"{name}: " + ", ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}"
                                    for k, v in results[name]["without dropout"].items()) + " (without dropout)")
    say(f"published for the test commits: {PUBLISHED}")
    log.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
