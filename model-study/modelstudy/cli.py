"""The model-study command line. Run it from model-study/ with the tooling environment's Python:

    python -m modelstudy list                                components and their environments
    python -m modelstudy check [--tools]                     every component.toml and experiment file; with
                                                             --tools, git, Java, Joern and PR_Risk_Main too
    python -m modelstudy env create models/<name>            build a component's environment
    python -m modelstudy env show models/<name>              where it is and what a process gets
    python -m modelstudy exec models/<name> -- python x.py   run a command in it, from its folder
    python -m modelstudy export <dataset> [--limit N]        write the corpus export (MongoDB and the clones)
    python -m modelstudy build experiments/<file>.toml       build its representations that are missing
    python -m modelstudy train experiments/<file>.toml       cut the slice, train its cells, import its runs
    python -m modelstudy run experiments/<file>.toml         build, then train
    python -m modelstudy score experiments/<file>.toml       score every run and apply the rule
    python -m modelstudy status experiments/<file>.toml      what is exported, built, trained and missing
    python -m modelstudy import-run experiments/<file>.toml <cell> --seed N --from <run folder>
    python -m modelstudy view experiments/<file>.toml --pr N    draw a PR's graph in every version (tools/graph-viewer)
    python -m modelstudy replay experiments/<file>.toml <cell>  put later bug fixes onto the PRs that needed them and
                                                             score them again (tools/fix-replay)
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from modelstudy import envs, runner
from modelstudy import score as scoring
from modelstudy.config import (
    STUDY,
    ConfigError,
    Local,
    find_components,
    get_component,
    load_experiment,
    load_local,
)


def cmd_list(args, local: Local) -> int:
    rows = [(c.ref, envs.manager_of(c, local) if not c.problems() else "?", envs.status(c, local), c.description)
            for c in find_components()]
    width = max((len(r[0]) for r in rows), default=10)
    for ref, manager, state, description in rows:
        print(f"{ref:<{width}}  {manager:<8}  {state:<12}  {description[:70]}")
    if local.source is None:
        print("\nNo local.toml: copy local.example.toml at the repository root and edit it.")
    return 0


def tool_report(local: Local) -> list[tuple[str, str]]:
    """What this machine has for code structures: git, the JDKs local.toml names, Joern, PR_Risk_Main."""
    found = []
    git = shutil.which("git")
    found.append(("git", subprocess.run([git, "--version"], capture_output=True, text=True).stdout.strip()
                  if git else "not found"))
    main_repo = local.path("pr_risk_main")
    found.append(("PR_Risk_Main", str(main_repo) if main_repo and main_repo.is_dir() else
                  "not set or missing ([paths] pr_risk_main in local.toml)"))
    jdks = local.data.get("java", {})
    if not jdks:
        found.append(("Java", "no JDK named in local.toml [java]"))
    for version, home in sorted(jdks.items()):
        java = Path(local.resolve(home)) / "bin" / ("java.exe" if envs.WINDOWS else "java")
        if java.is_file():
            done = subprocess.run([str(java), "-version"], capture_output=True, text=True)
            first = (done.stderr or done.stdout).splitlines()[:1]
            found.append((f"Java {version}", first[0] if first else str(java)))
        else:
            found.append((f"Java {version}", f"{java} does not exist"))
    joern = local.tool("joern")
    if not joern:
        found.append(("Joern", "not named in local.toml ([tools] joern = <the joern-cli folder>)"))
    else:
        folder = Path(joern)
        launcher = [folder / n for n in ("joern", "joern.bat", "joern-parse", "joern-parse.bat")]
        ready = any(p.is_file() for p in launcher)
        found.append(("Joern", str(folder) if ready else f"{folder} has no joern launcher"))
    return found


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
    if args.tools:
        print()
        for name, state in tool_report(local):
            print(f"{name:<14} {state}")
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
        raise ConfigError("give the command after --, for example: exec models/x -- python train.py --help")
    launch = envs.launch(component, local)
    return subprocess.run(launch.command(argv), cwd=component.dir, env=envs.child_env(launch.env)).returncode


def cmd_export(args, local: Local) -> int:
    dataset = get_component(args.dataset, "dataset")
    problems = dataset.problems()
    if problems:
        raise ConfigError("; ".join(problems))
    runner.export_dataset(dataset, local, limit=args.limit, repos=args.repo, force=args.force, dry_run=args.dry_run)
    return 0


def experiment_of(args, local: Local):
    experiment = load_experiment(Path(args.experiment), local=local)
    problems = experiment.problems()
    if problems:
        raise ConfigError("\n".join(problems))
    return experiment


def cmd_build(args, local: Local) -> int:
    runner.build(experiment_of(args, local), local, only=args.only, force=args.force, dry_run=args.dry_run)
    return 0


def cmd_train(args, local: Local) -> int:
    failed = runner.train(experiment_of(args, local), local, only=args.only, force=args.force,
                          dry_run=args.dry_run, limit=args.limit)
    if failed:
        print(f"failed: {', '.join(failed)}", file=sys.stderr)
    return 1 if failed else 0


def cmd_run(args, local: Local) -> int:
    experiment = experiment_of(args, local)
    runner.build(experiment, local, dry_run=args.dry_run)
    failed = runner.train(experiment, local, only=args.only, force=args.force, dry_run=args.dry_run, limit=args.limit)
    if failed:
        print(f"failed: {', '.join(failed)}", file=sys.stderr)
    return 1 if failed else 0


def cmd_score(args, local: Local) -> int:
    summary = scoring.score(experiment_of(args, local), local, limit=args.limit, reps=args.reps)
    failed = [n for n, v in (summary.get("expect") or {}).items() if not v["passes"]]
    if failed:
        print(f"expected values not met: {', '.join(failed)}", file=sys.stderr)
    return 1 if failed else 0


def cmd_status(args, local: Local) -> int:
    runner.status(experiment_of(args, local), local, limit=args.limit)
    return 0


def cmd_import_run(args, local: Local) -> int:
    experiment = experiment_of(args, local)
    cell = experiment.cell(args.cell)
    root = runner.runs_dir(experiment, local, args.limit)
    if not (root / "slice.csv").is_file():
        raise ConfigError(f"cut the slice first: python -m modelstudy train {args.experiment}")
    rows = runner.read_csv(root / "slice.csv")
    out = runner.import_run(experiment, cell, args.seed, Path(args.source).resolve(), rows, local, args.limit)
    print(f"imported into {out}")
    return 0


def cmd_view(args, local: Local) -> int:
    experiment = experiment_of(args, local) if args.experiment else None
    if experiment is None and not args.graphs:
        raise ConfigError("give an experiment file, or --graphs with a folder of graphs")
    dataset = experiment.dataset if experiment is not None else get_component(args.dataset, "dataset")
    keys = [runner.pr_key(dataset, value) for value in args.pr]
    out = Path(args.out).resolve() if args.out else \
        local.runs_root / "views" / (experiment.name if experiment is not None else "graphs")
    spec = runner.view_spec(experiment, local, keys, out, [Path(g).resolve() for g in args.graphs], dataset)
    for page in runner.view(spec, local, out):
        print(f"open {page}")
    return 0


def cmd_replay(args, local: Local) -> int:
    experiment = experiment_of(args, local)
    spec = runner.replay_spec(experiment, experiment.cell(args.cell), local, args.workers, args.limit)
    out = runner.replay(spec, local, args.stage)
    if args.stage in (None, "report"):
        print(f"results in {out}")
    else:
        print(f"the {'cases' if args.stage == 'cases' else 'scores'} are in {spec['folder']}")
    return 0


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m modelstudy", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="the components and their environments")
    check = sub.add_parser("check", help="check every component.toml and experiment file")
    check.add_argument("--tools", action="store_true", help="also report git, Java, Joern and PR_Risk_Main")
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
    export = sub.add_parser("export", help="write a dataset's corpus export")
    export.add_argument("dataset")
    export.add_argument("--limit", type=int, default=None, help="evenly spaced PRs per repository, for checks")
    export.add_argument("--repo", action="append", help="only this owner/name repository (repeatable)")
    export.add_argument("--force", action="store_true", help="replace an existing export")
    export.add_argument("--dry-run", action="store_true", help="print the command only")
    for name, text in (("build", "build an experiment's representations"),
                       ("train", "cut the slice, train the cells and import the runs"),
                       ("run", "build, then train"),
                       ("score", "score every run and apply the rule"),
                       ("status", "what is exported, built, trained and missing")):
        p = sub.add_parser(name, help=text)
        p.add_argument("experiment")
        if name in ("build", "train", "run"):
            p.add_argument("--only", action="append", help="only this representation or cell (repeatable)")
            p.add_argument("--force", action="store_true", help="redo it even when a result exists")
            p.add_argument("--dry-run", action="store_true", help="print the commands only")
        if name in ("train", "run", "score", "status"):
            p.add_argument("--limit", type=int, default=None,
                           help="a smoke slice: this many PRs per split, in runs/<experiment>-limit<N>/")
        if name == "score":
            p.add_argument("--reps", type=int, default=None, help="bootstrap resamples (default: the rule's)")
    view = sub.add_parser("view", help="draw PRs' graphs in every version an experiment builds, as HTML pages")
    view.add_argument("experiment", nargs="?", help="an experiment file: its builds are drawn in build order")
    view.add_argument("--pr", action="append", required=True, help="a PR number, or owner/name#number (repeatable)")
    view.add_argument("--graphs", action="append", default=[], help="also draw this folder of graphs (repeatable)")
    view.add_argument("--dataset", default="prism-kafka",
                      help="without an experiment: the dataset whose export holds the code text (default prism-kafka)")
    view.add_argument("--out", default=None, help="folder for the pages (default <runs>/views/<experiment>)")
    again = sub.add_parser("replay", help="put later bug fixes onto the PRs that needed them and score them again")
    again.add_argument("experiment")
    again.add_argument("cell", help="a cell of trained GNNs on graphs down to the methods")
    again.add_argument("--stage", choices=("cases", "score", "report"),
                       help="one stage only: cases needs the clone, score needs the runs and a GPU (default: all)")
    again.add_argument("--workers", type=int, default=4, help="processes that make files and graphs (default 4)")
    again.add_argument("--limit", type=int, default=None, help="a trial on this many evenly spaced PRs")
    imp = sub.add_parser("import-run", help="import one run made elsewhere as a cell's seed")
    imp.add_argument("experiment")
    imp.add_argument("cell")
    imp.add_argument("--seed", type=int, required=True)
    imp.add_argument("--from", dest="source", required=True, help="a run folder or a predictions.csv")
    imp.add_argument("--limit", type=int, default=None)
    return parser


COMMANDS = {"list": cmd_list, "check": cmd_check, "env": cmd_env, "exec": cmd_exec, "export": cmd_export,
            "build": cmd_build, "train": cmd_train, "run": cmd_run, "score": cmd_score, "status": cmd_status,
            "import-run": cmd_import_run, "view": cmd_view, "replay": cmd_replay}


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")        # tables use ±, which a Windows console code page lacks
        except (AttributeError, ValueError):
            pass
    args = make_parser().parse_args(argv)
    try:
        return COMMANDS[args.command](args, load_local())
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
