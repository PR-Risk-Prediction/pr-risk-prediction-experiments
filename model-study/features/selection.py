"""Choose a model's inputs in four steps, looking at training PRs only (docs/decisions.md, 24 to 29).

    ../PR_Risk_Main/.venv/Scripts/python.exe model-study/features/selection.py          (from the repository root)

    1. valid      known at review, free of later labels, and a real measurement     a fixed rule
    2. purpose    recomputed when the code changes: about the change, not its       the team and the supervisors
                  author, its making or its wording
    3. repeats    of the inputs on a node type that repeat each other, one stays     automatic, never sees a label
    4. freeze     the list becomes a feature spec, with a reason per input           before any run reads it

It prints what steps 1 to 3 drop and why, the inputs left, which of these calls were close, and what each step costs.
Step 2 starts from Stage 1's process groups. Once the team has decided, name its decisions, and step 3 runs again on
them:

    selection.py --keep author:prior_prs --drop pr:test_inclusion --prefer pr:total_churn

--prefer names an input to keep when it and another repeat each other.

Step 3 is AutoSpearman (Jiarpakdee, Tantithamthavorn and Treude, ICSME 2018, https://arxiv.org/abs/1806.09791), on
the nodes of each type, because that is what the GNN reads. A call is close when resampling the training PRs often
turns it round. The cost is measured inside the training period: Stage 1's logistic regression on one row per PR, fitted
on older PRs and scored on newer ones, five times.

A second check puts back one part that the draft leaves out at a time: the wording, the author and timing, the repeats.
Every model in it learns from at least 40% of the training PRs, because the real one has them all and an input's worth
grows with them. Boosted trees give a second opinion. --save keeps these numbers for the experiment tracker:

    selection.py --save model-study/results/draft-rules/simple-models.json

--methods runs step 3 on the numbers of a method node too, which all describe the code (two minutes more). The last line
says whether the feature spec draft-1 still holds what the steps give.

The script runs in PR_Risk_Main's environment. It reads the kafka_E and kafka_S9 graphs there, Stage 1's code
(study/s2_tabular.py) for the names of the 41 inputs, their groups and the row per PR, and the graph schema for the
names of the method numbers.
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
import tomllib
from pathlib import Path

import numpy as np

STUDY = Path(__file__).resolve().parents[1]
REPEAT, INFLATED = 0.7, 5.0                       # AutoSpearman's own limits
SIZE = ("total_churn", "num_commits", "files")    # the size-only reference of the experiments
ENOUGH = 0.4                                      # the least share of the training PRs the second check learns from
LATER = "it uses bugs found after the PR was opened"
NOT_VALID = {"author:prior_buggy_prs": LATER, "author:prior_clean_prs": LATER, "author:prior_bug_rate": LATER,
             "file:extension": "it is the extension's place in a list, not a measurement"}
PROCESS = {"author_history": "it describes the author", "assembly_timing": "it describes how the PR was put together",
           "text": "it describes how the PR is written", "intent": "it is a guess at the PR's purpose"}
# What the draft leaves out, in the parts that experiments/draft-rules.toml puts back one at a time.
PARTS = {"wording": ("text", "intent"), "author and timing": ("author_history", "assembly_timing")}
DRAFT = STUDY / "features" / "specs" / "draft-1.toml"


# ----------------------------------------------------------------------------------------------- step 3: AutoSpearman
def ranks(column):
    """Ranks from 1, ties sharing their mean."""
    _, inverse, counts = np.unique(column, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[inverse.ravel()]


def spearman(values):
    """|Spearman| between every two columns. None may be constant."""
    return np.abs(np.atleast_2d(np.corrcoef(np.column_stack([ranks(c) for c in values.T]), rowvar=False)))


def inflation(values):
    """Each column's variance inflation factor: 1 / (1 - R2) of a least-squares fit on the others."""
    z = (values - values.mean(axis=0)) / values.std(axis=0)
    factors = []
    for j in range(z.shape[1]):
        others = np.delete(z, j, axis=1)
        rest = z[:, j] - others @ np.linalg.lstsq(others, z[:, j], rcond=None)[0]
        factors.append(1 / max(float((rest ** 2).mean()), 1e-12))
    return factors


def autospearman(values, names, prefer=()):
    """(the names left, {a dropped name: why}).

    Pairs with |Spearman| of 0.7 or more are taken from the strongest down. Of each pair, the input that correlates
    more with all the others goes, unless only that one is preferred. Then the input with the largest variance
    inflation factor goes, until every factor is below 5."""
    varies = values.max(axis=0) > values.min(axis=0)
    dropped = {n: "it has the same value on every node" for n, v in zip(names, varies, strict=True) if not v}
    names, values = [n for n in names if n not in dropped], values[:, varies]
    if len(names) < 2:
        return names, dropped
    rho = spearman(values)
    left, repeats = set(range(len(names))), {}
    pairs = sorted(((rho[i, j], i, j) for i in left for j in range(i) if rho[i, j] >= REPEAT), reverse=True)
    for _, i, j in pairs:
        if i not in left or j not in left:
            continue
        others = [k for k in range(len(names)) if k not in (i, j)]
        go, stay = (i, j) if others and rho[i, others].mean() > rho[j, others].mean() else (j, i)
        if names[go] in prefer and names[stay] not in prefer:
            go, stay = stay, go
        left.discard(go)
        repeats[go] = stay
    while len(left) > 2:
        order = sorted(left)
        factors = dict(zip(order, inflation(values[:, order]), strict=True))
        high = [k for k in order if factors[k] >= INFLATED]
        if not high:
            break
        worst = max([k for k in high if names[k] not in prefer] or high, key=factors.get)
        left.discard(worst)
        dropped[names[worst]] = f"the others together predict it (variance inflation factor {factors[worst]:.1f})"
    for go, stay in repeats.items():
        why = f"it repeats {names[stay]} ({rho[go, stay]:.2f})"
        nearest = max(left, key=lambda k: rho[go, k])
        if rho[go, nearest] < REPEAT:             # its pair went too, so nothing left stands in for it
            why += f", which is dropped too. The closest one left is {names[nearest]} ({rho[go, nearest]:.2f})"
        dropped[names[go]] = why
    return [names[k] for k in sorted(left)], dropped


# ----------------------------------------------------------------------------------------------- the steps
def select(groups, nodes, keep=(), drop=(), prefer=()):
    """{input: (the step that drops it, why)}, with step 0 for an input that stays.

    groups names every input's Stage 1 group. nodes holds, per node type, its inputs' names and their values on the
    nodes, one row per node."""
    refused = [f"{n}: {NOT_VALID[n]}" for n in [*keep, *prefer] if n in NOT_VALID]
    if refused:
        raise SystemExit("step 1 is a rule, so these cannot be kept:\n  " + "\n  ".join(refused))
    unknown = [n for n in [*keep, *drop, *prefer] if n not in groups]
    if unknown:
        raise SystemExit(f"not among the inputs: {', '.join(unknown)}. Write them as pr:total_churn")
    out = {}
    for name, group in groups.items():
        if name in NOT_VALID:
            out[name] = (1, NOT_VALID[name])
        elif name in drop:
            out[name] = (2, "the team's decision")
        elif group in PROCESS and name not in keep:
            out[name] = (2, PROCESS[group])
        else:
            out[name] = (0, "")
    for names, values in nodes.values():
        left = [n for n in names if out[n][0] == 0]
        _, dropped = autospearman(values[:, [names.index(n) for n in left]], left, prefer)
        out.update({n: (3, why) for n, why in dropped.items()})
    return out


def with_one_part_back(groups, result):
    """{a part: the draft's inputs and that part}. What step 1 refuses never comes back."""
    def back(put):
        return [n for n, (step, _) in result.items() if step == 0 or put(n, step)]

    lists = {part: back(lambda n, step, names=names: step == 2 and groups[n] in names) for part, names in PARTS.items()}
    return {**lists, "repeats": back(lambda n, step: step == 3), "all three": back(lambda n, step: step in (2, 3))}


def steadiness(groups, nodes, sizes, choices, draws=40):
    """{input: the share of resamples of the training PRs in which it stays}. sizes holds, per node type, how many nodes
    each PR has."""
    rng = np.random.default_rng(0)
    first = {t: np.cumsum([0, *counts[:-1]]) for t, counts in sizes.items()}
    stays = dict.fromkeys(groups, 0)
    for _ in range(draws):
        prs = rng.integers(0, len(sizes["pr"]), len(sizes["pr"]))
        sample = {t: (names, values[np.concatenate([np.arange(first[t][p], first[t][p] + sizes[t][p]) for p in prs])])
                  for t, (names, values) in nodes.items()}
        for name, (step, _) in select(groups, sample, **choices).items():
            stays[name] += step == 0
    return {name: count / draws for name, count in stays.items()}


# ----------------------------------------------------------------------------------------------- the cost
def auc(labels, scores):
    buggy = int(labels.sum())
    return (ranks(scores)[labels == 1].sum() - buggy * (buggy + 1) / 2) / (buggy * (len(labels) - buggy))


def later_blocks(n, start=1 / 6, count=5):
    """[(the older rows, the block that follows them)]: equal blocks after the first `start` of the rows."""
    size = int((1 - start) * n / count + 1e-9)
    cuts = [n - size * k for k in range(count, -1, -1)]
    return [(np.arange(a), np.arange(a, b)) for a, b in zip(cuts, cuts[1:], strict=False)]


def cost(tables, labels, model, draws=400, start=1 / 6):
    """{name: (mean ROC-AUC, the resampled means)} of each table of values: five times, a model fitted on the older
    training PRs scores the block that follows them. The rows must be in time order. Draws are shared, so that two
    tables can be compared pair by pair."""
    blocks = later_blocks(len(labels), start)
    rng = np.random.default_rng(0)
    picks = [[rng.integers(0, len(later), len(later)) for _, later in blocks] for _ in range(draws)]
    out = {}
    for name, values in tables.items():
        scores = [model().fit(values[older], labels[older]).predict_proba(values[later])[:, 1]
                  for older, later in blocks]
        truth = [labels[later] for _, later in blocks]
        out[name] = (np.mean([auc(t, s) for t, s in zip(truth, scores, strict=True)]),
                     np.array([np.mean([auc(t[p], s[p]) for t, s, p in zip(truth, scores, pick, strict=True)])
                               for pick in picks]))
    return out


# ----------------------------------------------------------------------------------------------- reading
def read(graphs, export, s2):
    """The training PRs that have a graph, in time order: their index rows, the values on their nodes per node type, how
    many nodes of each type each PR has, and Stage 1's one row per PR."""
    with open(export / "index.csv", newline="", encoding="utf-8") as f:
        train = [r for r in csv.DictReader(f) if r["split"] == "train"]
    train.sort(key=lambda r: (r["created_at"], r["key"]))
    rows, table, values = [], [], {t: [] for t in s2.NAMES}
    for row in train:
        path = graphs / f"PR_{row['pr']}.pkl"
        if not path.is_file():
            continue
        with open(path, "rb") as f:
            graph = pickle.load(f)
        if not graph["file"]["num_nodes"]:
            continue
        for node_type, names in s2.NAMES.items():       # the numbers come first, then the text embedding
            x = np.asarray(graph[node_type]["x"], dtype=float)
            x = x.reshape(-1, x.shape[-1])[:, :len(names)] if x.size else np.zeros((0, len(names)))
            graph[node_type] = {**graph[node_type], "x": x}
            values[node_type].append(x)
        rows.append(row)
        table.append(s2.flatten(graph))
    nodes = {t: ([f"{t}:{n}" for n in s2.NAMES[t]], s2.signed_log(np.concatenate(x))) for t, x in values.items()}
    sizes = {t: [len(one) for one in x] for t, x in values.items()}
    return rows, nodes, sizes, s2.signed_log(np.array(table))


def read_methods(graphs, rows, names, signed_log):
    """The numbers of the changed methods' nodes in the same PRs, and how many each PR has. As the trainer gives them to
    the GNN: the signed log of every count, and rel_churn, a share, as it is. (On a 0/1 column the log changes only the
    scale, which step 3 does not see.)"""
    blocks = []
    for row in rows:
        with open(graphs / f"PR_{row['pr']}.pkl", "rb") as f:
            blocks.append(np.asarray(pickle.load(f)["method"]["x"], dtype=float).reshape(-1, len(names)))
    raw = np.concatenate(blocks)
    values, share = signed_log(raw), names.index("rel_churn")
    values[:, share] = raw[:, share]
    return values, [len(b) for b in blocks]


def spec_difference(path, left):
    """(inputs only in the spec, inputs only in the list). Node types the list does not cover are not compared."""
    with open(path, "rb") as f:
        keep = tomllib.load(f)["keep"]
    types = {n.split(":")[0] for n in left} | {"author"}
    named = {f"{t}:{n}" for t in types for n in keep.get(t, ())}
    return sorted(named - set(left)), sorted(set(left) - named)


def check_spec(left):
    extra, missing = spec_difference(DRAFT, left)
    print(f"\n{DRAFT.name} " + ("holds this list" if not extra and not missing else
                               f"differs: only in the spec {extra or 'none'}, only here {missing or 'none'}"))
    return 0


def show_close(close, left):
    print("\nClose calls in step 3, over 40 resamples of the training PRs:" + ("" if close else " none"))
    for name, share in close.items():
        print(f"  {name:<24} {'stays' if name in left else 'goes'} here, and stays in {share:.0%} of the resamples")


def close_calls(shares):
    return {n: share for n, share in shares.items() if 0.05 < share < 0.95}


def trees():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_depth=3, max_iter=120, learning_rate=0.05, min_samples_leaf=30,
                                          random_state=0)


def write_reasons(path, result, prs):
    """{input: why it goes} for every input that a step drops, in the words of the steps."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "made_by": "features/selection.py --reasons", "training_prs": prs,
        "why": {name: {"step": step, "why": why} for name, (step, why) in result.items() if step}}, indent=1) + "\n",
        encoding="utf-8")
    go = sum(1 for step, _ in result.values() if step)
    print(f"{go} inputs go, {len(result) - go} stay: {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pr-risk-main", type=Path, default=STUDY.parents[1] / "PR_Risk_Main")
    parser.add_argument("--export", type=Path, default=STUDY / "data" / "prism-kafka" / "export")
    for option, text in (("--keep", "keep this input in step 2"), ("--drop", "drop this input in step 2"),
                         ("--prefer", "keep this input in step 3 when another repeats it")):
        parser.add_argument(option, action="append", default=[], metavar="NODE:INPUT", help=text + " (repeatable)")
    parser.add_argument("--save", type=Path, help="write what each part costs to this JSON file, for the tracker")
    parser.add_argument("--methods", action="store_true", help="step 3 on the numbers of a method node too")
    parser.add_argument("--reasons", type=Path, help="only write why each input goes, those of a method node too, to "
                                                     "this JSON file, for the tracker")
    args = parser.parse_args()
    sys.path[:0] = [str(args.pr_risk_main / "study"), str(args.pr_risk_main / "HeterogeneousGraphBuilding")]
    import s2_tabular as s2
    from graph_schema import METHOD_COLUMNS

    inputs = [f"{t}:{s2.NAMES[t][c]}" for t, c, _ in s2.COLUMNS]
    groups = dict(zip(inputs, s2.COLUMN_GROUP, strict=True))
    choices = {"keep": args.keep, "drop": args.drop, "prefer": args.prefer}
    rows, nodes, sizes, table = read(args.pr_risk_main / "study" / "graphs" / "kafka_E", args.export, s2)
    result = select(groups, nodes, **choices)
    if args.reasons:
        values, _ = read_methods(args.pr_risk_main / "study" / "graphs" / "kafka_S9", rows, list(METHOD_COLUMNS),
                                 s2.signed_log)
        methods = [f"method:{n}" for n in METHOD_COLUMNS]
        result |= select(dict.fromkeys(methods, "the code"), {"method": (methods, values)})
        write_reasons(args.reasons, result, len(rows))
        return 0
    print(f"{len(rows):,} training PRs, {rows[0]['created_at'][:10]} to {rows[-1]['created_at'][:10]}. "
          "Validation and test PRs are not read.")
    lists = {"all inputs": inputs}
    for step, title in enumerate(("valid", "purpose", "repeats"), 1):
        before = list(lists.values())[-1]
        lists[f"after step {step}"] = left = [n for n in before if result[n][0] != step]
        print(f"\nStep {step}, {title}: {len(before)} to {len(left)} inputs")
        for name in before:
            if result[name][0] == step:
                print(f"  drops {name:<32} {result[name][1]}")
    print(f"\nLeft: {len(left)} inputs")
    for node_type in s2.NAMES:
        print(f"  {node_type:<7} {', '.join(n.split(':')[1] for n in left if n.startswith(node_type + ':')) or 'none'}")

    show_close(close_calls(steadiness(groups, nodes, sizes, choices)), left)

    def values_of(names):
        return table[:, [inputs.index(n) for n in names]]

    size = np.log1p(np.array([[float(r[c]) for c in SIZE] for r in rows]))
    tables = {"size only": size, **{k: values_of(v) for k, v in lists.items()}}
    labels = np.array([int(r["label"]) for r in rows])
    scores = cost(tables, labels, s2.lr_model)

    def difference(found, a, b):
        low, high = np.percentile(found[a][1] - found[b][1], [2.5, 97.5])
        return {"change": found[a][0] - found[b][0], "low": low, "high": high}

    def change(a, b, found=scores):
        d = difference(found, a, b)
        return f"{d['change']:+.3f} ({d['low']:+.3f} to {d['high']:+.3f})"

    print("\nROC-AUC inside the training period: logistic regression, mean of five later blocks, 95% intervals")
    print(f"  {'':<14}{'inputs':>6}{'ROC-AUC':>9}   {'change from the step before':<30}change from all inputs")
    names = list(tables)
    for i, name in enumerate(names):
        steps = (change(name, names[i - 1]), change(name, "all inputs")) if i > 1 else ("", "")
        print(f"  {name:<14}{tables[name].shape[1]:>6}{scores[name][0]:>9.3f}   {steps[0]:<30}{steps[1]}".rstrip())

    # ------------------------------------------------------------------ the draft with one part put back
    back = {"draft": left, **with_one_part_back(groups, result), "the invalid ones too": inputs}
    found = {title: cost({k: values_of(v) for k, v in back.items()}, labels, model, start=ENOUGH)
             for title, model in (("logistic regression", s2.lr_model), ("boosted trees", trees))}
    print("\nWhat the draft leaves out, put back one part at a time: change from the draft. Every model learns from at "
          f"least {ENOUGH:.0%} of the training PRs")
    print(f"  {'':<21}{'inputs':>6}   " + "".join(f"{title:<30}" for title in found).rstrip())
    for part, names in list(back.items())[1:]:
        gains = "".join(f"{change(part, 'draft', f):<30}" for f in found.values())
        print(f"  {part:<21}{len(names):>6}   {gains}".rstrip())
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(json.dumps({
            "made_by": "features/selection.py", "training_prs": len(rows),
            "check": f"fitted on older training PRs (at least {ENOUGH:.0%} of them) and scored on newer ones, five "
                     "times; 95% intervals from 400 resamples",
            "parts": {part: {"inputs": len(names), **{
                title: {k: round(float(v), 6) for k, v in difference(f, part, "draft").items()}
                for title, f in found.items()}} for part, names in list(back.items())[1:]}}, indent=2) + "\n",
            encoding="utf-8")
        print(f"  written to {args.save}")

    # ------------------------------------------------------------------ step 3 on the method nodes
    if not args.methods:
        return check_spec(left)
    values, counts = read_methods(args.pr_risk_main / "study" / "graphs" / "kafka_S9", rows, list(METHOD_COLUMNS),
                                  s2.signed_log)
    names = [f"method:{n}" for n in METHOD_COLUMNS]
    methods, described = {"method": (names, values)}, dict.fromkeys(names, "the code")
    result = select(described, methods)
    kept = [n for n in names if result[n][0] == 0]
    print(f"\nStep 3 on the {len(names)} numbers of a method node ({len(values):,} methods): {len(kept)} stay")
    for name in names:
        if result[name][0] == 3:
            print(f"  drops {name:<32} {result[name][1]}")
    print("  " + ", ".join(n.split(":")[1] for n in kept))
    show_close(close_calls(steadiness(described, methods, {"pr": [1] * len(rows), "method": counts}, {})), kept)

    return check_spec(left + kept)


if __name__ == "__main__":
    sys.exit(main())
