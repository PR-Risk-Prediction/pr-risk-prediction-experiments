"""Train our PR GNN with PR_Risk_Main's own study script, into this repository's runs folder.

    python -m cfstudy exec models/pr-hetero-gnn -- python train.py --name kafka --setting D --seeds 42
    python -m cfstudy exec models/pr-hetero-gnn -- python train.py --name kafka --config E_kafka --seeds 42

This runs PR_Risk_Main's study/run_gnn.py with one of its version 6 configurations:
    S9        method and ast nodes (Stage 2), settings A to D
    E_kafka   the seniors' code-embedding model without the new nodes, on Kafka (Stage 3)
    E         the same on the six repositories of the prrisk_* corpus
with train-only normalisation, early stopping and deterministic training, exactly as run_gnn.py runs
them. A run lands in runs/models/pr-hetero-gnn/<name>/<config>/<setting>/seed<N>/, the folder an
experiment names as the pair's run. provenance.json beside it records each command and the PR_Risk_Main
commit.

Training needs memory. On the laptop, close other programs first. The department server is the usual
place (PR_Risk_Main study/README.md, "Running on the department server").
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1] / "runs" / "models" / "pr-hetero-gnn"


def git(root: Path, *args: str) -> str | None:
    done = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
    return done.stdout.strip() if done.returncode == 0 else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True,
                        help="a folder under runs/models/pr-hetero-gnn/ for this group of runs")
    parser.add_argument("--config", choices=["S9", "E_kafka", "E"], default="S9")
    parser.add_argument("--setting", default=None,
                        help="a setting of study/run_gnn.py (default D for S9, full for E and E_kafka)")
    parser.add_argument("--seeds", default="42", help="for example 42, 42,43 or 42-46")
    parser.add_argument("--graph-dir", default=None,
                        help="version 6 graphs (default: the configuration's, in PR_Risk_Main study/graphs)")
    parser.add_argument("--split-root", default=None,
                        help="one split folder per repository (default: the configuration's)")
    parser.add_argument("--epochs", type=int, default=None, help="fewer epochs, for smoke runs only")
    parser.add_argument("--no-cuda", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="print the training commands only")
    args = parser.parse_args()

    root = os.environ.get("PRRISK_MAIN")
    if not root:
        sys.exit("PRRISK_MAIN is not set. Set [paths] pr_risk_main in local.toml.")
    root = Path(root)
    out = RUNS / args.name
    setting = args.setting or ("D" if args.config == "S9" else "full")
    command = [sys.executable, str(root / "study" / "run_gnn.py"), "--config", args.config, "--settings", setting,
               "--seeds", args.seeds, "--out", str(out)]
    if args.graph_dir:
        command += ["--graph-dir", str(Path(args.graph_dir).resolve())]
    if args.split_root:
        command += ["--split-root", str(Path(args.split_root).resolve())]
    if args.epochs is not None:
        command += ["--epochs", str(args.epochs)]
    if args.no_cuda:
        command.append("--no-cuda")
    if args.dry_run:
        command.append("--dry-run")
    print("$ " + " ".join(command), flush=True)
    started = datetime.now(UTC)
    code = subprocess.run(command, cwd=root).returncode
    if args.dry_run:
        return code

    out.mkdir(parents=True, exist_ok=True)
    provenance = out / "provenance.json"
    history = json.loads(provenance.read_text(encoding="utf-8")) if provenance.is_file() else []
    changes = git(root, "status", "--porcelain", "--untracked-files=no")
    history.append({
        "command": command, "exit_code": code,
        "started": started.isoformat(timespec="seconds"),
        "finished": datetime.now(UTC).isoformat(timespec="seconds"),
        "pr_risk_main": {"commit": git(root, "rev-parse", "HEAD"),
                         "uncommitted_changes": None if changes is None else bool(changes)},
    })
    provenance.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"runs in {out / args.config / setting}, provenance in {provenance}")
    return code


if __name__ == "__main__":
    sys.exit(main())
