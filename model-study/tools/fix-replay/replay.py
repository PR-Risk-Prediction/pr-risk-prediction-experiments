"""
Puts later bug fixes onto the PRs that needed them, and asks whether a trained model's score falls.

    python -m modelstudy replay experiments/draft-fix.toml draft              all three stages
    python -m modelstudy replay experiments/draft-fix.toml draft --stage cases      one of them

    cases      makes the edited files: the fixes, and the edits they are compared with (cases.py). Needs the clone,
               unless the experiment has built them for every training PR (representations/fix-cases)
    score      rebuilds the edited PRs and scores them with the cell's models (scoring.py). Needs a GPU and the runs.
               Graphs with line nodes also need Java and Joern (line_nodes.py)
    report     applies the rule and writes the results (report.py)

The harness writes the spec this reads. Each stage reads only what the one before it left in the work folder, so they
can run on different machines. Runs in PR_Risk_Main's environment.
"""

from __future__ import annotations

import argparse
import json
import os

STAGES = ("cases", "score", "report")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spec", required=True, help="the JSON file python -m modelstudy replay writes")
    parser.add_argument("--stage", choices=STAGES, help="one stage only (default: all three)")
    args = parser.parse_args()
    with open(args.spec, encoding="utf-8") as f:
        spec = json.load(f)
    folder, made = spec["folder"], os.path.join(spec["folder"], "cases")
    for stage in [args.stage] if args.stage else STAGES:
        print(f"== {stage}", flush=True)
        if stage == "cases":
            import cases
            info = cases.take(spec["made"], spec["prs"], made) if spec.get("made") else \
                cases.make(spec, made, spec["workers"])
            print(f"{info['status'].get(cases.REPLAYED, 0)} of {info['fixes']} fixes can be put on, in "
                  f"{info['replayed_prs']} PRs. The others: "
                  + ", ".join(f"{why} {n}" for why, n in info["status"].items() if why != cases.REPLAYED), flush=True)
        elif stage == "score":
            if not os.path.isfile(os.path.join(made, "cases.jsonl.xz")):
                raise SystemExit(f"{made} holds no cases. Run --stage cases first, or copy the folder here")
            import line_nodes

            import scoring
            if line_nodes.origin(spec["graphs"]):           # a code graph: its line nodes are made again as well
                line_nodes.into(scoring, spec)
            info = scoring.run(spec, folder, spec["workers"])
            print(f"scored {info['cases']} graphs of {info['prs']} PRs with {info['runs']} models in "
                  f"{info['seconds']:.0f} s. {len(info['prs_left_out'])} PRs left out", flush=True)
        else:
            if not os.path.isfile(os.path.join(folder, "scores.csv")):
                raise SystemExit(f"{folder} holds no scores.csv. Run --stage score first")
            import report
            found = report.write(spec, folder, spec["results"])
            print("The model reacts to real fixes" if found["rule"]["reacts"]
                  else "The model does not react to real fixes", flush=True)


if __name__ == "__main__":
    main()
