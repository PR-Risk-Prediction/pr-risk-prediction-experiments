"""Rank factual player attributions per pair and prediction stratum."""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from cfstudy.summary import record_files


def summarize(records, pair):
    """Calculate each mean over all successful PRs in its stratum, including absent players."""
    schema = None
    seen = set()
    excluded = Counter()
    strata = defaultdict(lambda: defaultdict(list))
    for record in records:
        key = record["key"]
        if key in seen:
            raise ValueError(f"{pair} has duplicate records for {key}")
        seen.add(key)
        if "error" in record or "skipped" in record:
            excluded["errors" if "error" in record else "skipped"] += 1
            continue
        identity = (record["model"], record["explainer"], record["players"])
        if schema is None:
            schema = identity
        values = record["attributions"]
        if schema != identity or not values or values.keys() != record["players"].keys():
            raise ValueError(f"{pair} has inconsistent players or methods at {key}")
        flag = "flagged" if record["original_score"] >= record["threshold"] else "unflagged"
        for name, value in values.items():
            if not math.isfinite(value):
                raise ValueError(f"{key} has a non-finite attribution for {name}")
            strata["overall"][name].append(value)
            strata[flag][name].append(value)

    rows = []
    for stratum in ("overall", "flagged", "unflagged"):
        by_player = strata[stratum]
        means = {name: fmean(map(abs, values)) for name, values in by_player.items()}
        kinds, groups = Counter(), Counter()
        for rank, name in enumerate(sorted(means, key=lambda n: (-means[n], n)), 1):
            model, method, players = schema
            kind, group = players[name]["kind"], players[name]["group"]
            kinds[kind] += 1
            groups[group] += 1
            rows.append({
                "pair": pair, "model": model, "explainer": method, "stratum": stratum,
                "n": len(by_player[name]), "player": name, "kind": kind, "group": group,
                "mean_abs": means[name], "mean_signed": fmean(by_player[name]),
                "rank": rank, "kind_rank": kinds[kind], "group_rank": groups[group],
            })
    return rows, excluded


def write_report(source, output):
    files = record_files([source])
    if not files:
        raise ValueError(f"no explanations.jsonl in {source}")
    rows = []
    report = ["# Factual attributions", "",
              "Top five players by mean absolute attribution in each prediction stratum.",
              "The CSV includes every player and ranks within each kind and group.", ""]
    for path in files:
        pair = path.parent.name
        # Stream the records so the LIME sample matrices need not all fit in memory.
        with path.open(encoding="utf-8") as stream:
            ranked, excluded = summarize((json.loads(line) for line in stream if line.strip()), pair)
        rows.extend(ranked)
        report.extend([f"## {pair}", "",
                       f"Excluded {excluded['errors']} errors and {excluded['skipped']} skipped records.", "",
                       "| Stratum | PRs | Rank | Player | Kind | Group | Mean absolute | Mean signed |",
                       "|---|---:|---:|---|---|---|---:|---:|"])
        for r in ranked:
            if r["rank"] <= 5:
                report.append(f"| {r['stratum']} | {r['n']} | {r['rank']} | `{r['player']}` | {r['kind']} | "
                              f"{r['group']} | {r['mean_abs']:.6g} | {r['mean_signed']:+.6g} |")
        report.append("")
    if not rows:
        raise ValueError("no successful attribution records")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "attributions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (output / "attributions.md").write_text("\n".join(report), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="experiment folder, pair folder or explanations.jsonl")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    write_report(args.source, args.out or (args.source if args.source.is_dir() else args.source.parent))
