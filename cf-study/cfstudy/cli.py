"""The cf-study command line. Run it from cf-study/ with the tooling environment's Python:

    python -m cfstudy list                                  components and their environments
    python -m cfstudy check                                 every component.toml and experiment file
    python -m cfstudy env create models/<name>              build a component's environment
    python -m cfstudy env show models/<name>                where it is and what a process gets
    python -m cfstudy exec models/<name> -- python train.py run a command in it, from its folder
    python -m cfstudy probe models/<name> --dataset <name> --run <folder>
                                                            serve a model and score a few instances
    python -m cfstudy run experiments/<file>.toml           run an experiment's pairs
    python -m cfstudy summary runs/experiments/<name>       first numbers, one row per pair
    python -m cfstudy windows scoring/<file>.toml           save the code each flagged PR shows the model
    python -m cfstudy score scoring/<file>.toml             score every method the same way (Phase F)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from cfstudy import envs, runner, score, summary, windows
from cfstudy.config import (
    STUDY,
    ConfigError,
    Local,
    Pair,
    find_components,
    get_component,
    load_experiment,
    load_local,
)
from cfstudy.protocol import ModelClient, ModelError, ProtocolError, child_env


def cmd_list(args, local: Local) -> int:
    rows = [(c.ref, envs.manager_of(c, local) if not c.problems() else "?", envs.status(c, local), c.description)
            for c in find_components()]
    width = max((len(r[0]) for r in rows), default=10)
    for ref, manager, state, description in rows:
        print(f"{ref:<{width}}  {manager:<8}  {state:<12}  {description[:70]}")
    if local.source is None:
        print("\nNo local.toml: copy local.example.toml at the repository root and edit it.")
    return 0


def cmd_check(args, local: Local) -> int:
    problems = []
    for component in find_components():
        problems += [f"{component.ref}: {p}" for p in component.problems()]
    for path in sorted((STUDY / "experiments").glob("*.toml")):
        try:
            problems += [f"{path.name}: {p}" for p in load_experiment(path, local=local).problems()]
        except ConfigError as exc:
            problems.append(f"{path.name}: {exc}")
    for problem in problems:
        print(problem)
    print(f"{len(problems)} problems" if problems else "all component and experiment files are valid")
    return 1 if problems else 0


def cmd_env(args, local: Local) -> int:
    component = get_component(args.component)
    if args.action == "create":
        envs.create(component, local, dry_run=args.dry_run)
        if not args.dry_run:
            print(f"created the environment of {component.ref}")
        return 0
    launch = envs.launch(component, local)
    print(f"component   {component.ref}")
    print(f"manager     {launch.manager}")
    print(f"python      {launch.python}")
    if launch.prefix:
        print(f"prefix      {launch.prefix}")
    for name in ("JAVA_HOME", "PRRISK_MAIN", "PYTHONPATH"):
        if name in launch.env:
            print(f"{name:<11} {launch.env[name]}")
    return 0


def cmd_exec(args, local: Local) -> int:
    component = get_component(args.component)
    argv = args.cmd[1:] if args.cmd[:1] == ["--"] else args.cmd
    if not argv:
        raise ConfigError("give the command after --, for example: exec models/x -- python train.py")
    launch = envs.launch(component, local)
    return subprocess.run(launch.command(argv), cwd=component.dir, env=child_env(launch.env)).returncode


def cmd_probe(args, local: Local) -> int:
    """Start the model as the runner would, then ask for its info, its keys and a few scores."""
    model = get_component(args.model, "model")
    dataset = get_component(args.dataset, "dataset")
    instances = (STUDY / dataset.section["instances"]).resolve()
    if not instances.is_file():
        raise ConfigError(f"{instances} does not exist. Prepare {dataset.ref} first.")
    pair = Pair(name="probe", model=model, explainer=None, run=Path(args.run).resolve() if args.run else None,
                params={}, options=json.loads(args.options), coupling="protocol")
    spec = runner.model_spec(pair, local, instances)
    started = time.time()
    try:
        with ModelClient(spec["command"], cwd=spec["cwd"], env=spec["env"]) as client:
            print(f"ready in {time.time() - started:.1f} s: {client.name}, views {client.views}, "
                  f"can {client.capabilities}")
            print("info:", json.dumps(client.info())[:500])
            keys = client.keys()
            print(f"{len(keys)} instances")
            view = args.view or client.views[0]
            for key in (args.key or keys[: args.limit]):
                t0 = time.time()
                score = client.predict(key, view, [[]])[0]
                print(f"  {key}: {score:.6f}  ({time.time() - t0:.2f} s)")
    except (ModelError, ProtocolError) as exc:
        print(f"the model failed: {exc}", file=sys.stderr)
        return 1
    return 0


def cmd_run(args, local: Local) -> int:
    experiment = load_experiment(Path(args.experiment), local=local)
    failed = runner.run_experiment(experiment, local, only=args.pair, dry_run=args.dry_run, force=args.force)
    return 1 if failed else 0


def cmd_summary(args, local: Local) -> int:
    files = summary.record_files(args.paths)
    if not files:
        raise ConfigError(f"no explanations.jsonl under {args.paths}")
    rows = [summary.summarise(path) for path in files]
    print(summary.table(rows))
    if args.csv:
        summary.write_csv(rows, Path(args.csv))
    return 0


def cmd_windows(args, local: Local) -> int:
    """Serve the scoring file's model, as the runner would, and save the code each flagged PR shows it."""
    spec = score.load_spec(Path(args.spec), local)
    if not spec.model.get("ref") or not spec.model.get("run") or not spec.windows:
        raise ConfigError(f"{spec.path.name} needs a [model] table with ref and run, and windows = ...")
    model = get_component(spec.model["ref"], "model")
    dataset = get_component(spec.dataset, "dataset")
    instances = (STUDY / dataset.section["instances"]).resolve()
    pair = Pair(name="windows", model=model, explainer=None, run=spec.model["run"], params={},
                options=dict(spec.model.get("options", {})), coupling="protocol")
    try:
        windows.write_windows(runner.model_spec(pair, local, instances), score.flagged_keys(spec), spec.windows,
                              view=spec.model.get("view", "code"))
    except (ModelError, ProtocolError) as exc:
        print(f"the model failed: {exc}", file=sys.stderr)
        return 1
    return 0


def cmd_score(args, local: Local) -> int:
    spec = score.load_spec(Path(args.spec), local)
    score.run(spec, Path(args.out) if args.out else STUDY / "runs" / "scores" / spec.name)
    return 0


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m cfstudy", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="the components and their environments")
    sub.add_parser("check", help="check every component.toml and experiment file")
    env = sub.add_parser("env", help="create or show a component's environment")
    actions = env.add_subparsers(dest="action", required=True)
    create = actions.add_parser("create")
    create.add_argument("component")
    create.add_argument("--dry-run", action="store_true", help="print the commands only")
    show = actions.add_parser("show")
    show.add_argument("component")
    run_in = sub.add_parser("exec", help="run a command in a component's environment, from its folder")
    run_in.add_argument("component")
    run_in.add_argument("cmd", nargs=argparse.REMAINDER)
    probe = sub.add_parser("probe", help="serve a model and score a few instances")
    probe.add_argument("model")
    probe.add_argument("--dataset", required=True)
    probe.add_argument("--run", default=None, help="the trained model folder")
    probe.add_argument("--options", default="{}", help="model options as a JSON object")
    probe.add_argument("--view", default=None)
    probe.add_argument("--limit", type=int, default=5)
    probe.add_argument("--key", action="append", help="score this instance (repeatable)")
    run = sub.add_parser("run", help="run an experiment's pairs")
    run.add_argument("experiment")
    run.add_argument("--pair", action="append", help="run only this pair (repeatable)")
    run.add_argument("--dry-run", action="store_true", help="print the commands only")
    run.add_argument("--force", action="store_true", help="delete earlier records of these pairs first")
    report = sub.add_parser("summary", help="first numbers, one row per pair")
    report.add_argument("paths", nargs="+")
    report.add_argument("--csv", default=None, help="also write the table as CSV")
    read = sub.add_parser("windows", help="save the code each flagged PR shows the model, for score")
    read.add_argument("spec")
    scoring = sub.add_parser("score", help="score every method's explanations the same way (Phase F)")
    scoring.add_argument("spec")
    scoring.add_argument("--out", default=None, help="the folder for the tables (default runs/scores/<name>)")
    return parser


COMMANDS = {"list": cmd_list, "check": cmd_check, "env": cmd_env, "exec": cmd_exec, "probe": cmd_probe,
            "run": cmd_run, "summary": cmd_summary, "windows": cmd_windows, "score": cmd_score}


def main(argv: list[str] | None = None) -> int:
    args = make_parser().parse_args(argv)
    try:
        return COMMANDS[args.command](args, load_local())
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
