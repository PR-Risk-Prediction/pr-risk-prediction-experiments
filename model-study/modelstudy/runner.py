"""Export a corpus, build representations, cut the slice every model shares, train cells and import runs.

Folders (local.toml [model-study] data and runs can move both):

    data/<dataset>/export/                     the corpus export (mskit.exporter)
    data/<dataset>/reps/<builder>-<id>/        one representation build; <id> names its builder code, params
                                               and export, so a change makes a new build instead of a stale one
    runs/<experiment>/slice.csv                the PRs every cell trains and is scored on
    runs/<experiment>/<cell>/seed<N>/          one training run or one imported run
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from modelstudy import envs
from modelstudy.config import (
    REPO,
    SPLITS,
    STUDY,
    Cell,
    Component,
    ConfigError,
    Experiment,
    Local,
    dataset_sources,
    fill,
    get_component,
    references,
)

SLICE_FIELDS = ["key", "repo", "pr", "split", "label", "created_at", "total_churn"]


# --------------------------------------------------------------------------- small helpers
def digest_dir(*folders: Path) -> str:
    """A digest of the code in these folders. READMEs and caches are left out, so editing docs rebuilds nothing."""
    h = hashlib.sha256()
    for folder in folders:
        for path in sorted(p for p in Path(folder).rglob("*") if p.is_file()):
            if "__pycache__" in path.parts or path.suffix in (".pyc", ".md") or path.name == "spec.json":
                continue
            h.update(path.relative_to(folder).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return h.hexdigest()[:12]


def digest_code(component: Component) -> str:
    """A digest of a component's code: its folder, and the files of other components that it names under `uses`."""
    own = digest_dir(component.dir)
    if not component.uses:
        return own
    # Line endings are evened out, so that a Windows checkout and a Linux one agree on the same code.
    return digest_text([own, {name: hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                              for name, path in component.uses.items()}])


def digest_text(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()[:12]


def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def repo_version() -> dict:
    def git(*args):
        try:
            done = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, timeout=30)
            return done.stdout.strip() if done.returncode == 0 else None
        except (OSError, subprocess.TimeoutExpired):
            return None
    changes = git("status", "--porcelain")
    return {"commit": git("rev-parse", "HEAD"), "uncommitted_changes": bool(changes) if changes is not None else None}


def run_logged(command: list[str], cwd: Path, env: dict, log: Path, echo=print) -> int:
    """Run a component's command, copying its output to the console and to a log file."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"\n=== {datetime.now(UTC).isoformat(timespec='seconds')} {' '.join(command)}\n")
        proc = subprocess.Popen(command, cwd=cwd, env=envs.child_env(env), stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        for line in proc.stdout:
            f.write(line)
            echo("  " + line.rstrip())
        return proc.wait()


# --------------------------------------------------------------------------- export
def export_dir(local: Local, dataset: Component) -> Path:
    return local.data_root / dataset.name / "export"


def manifest_digest(local: Local, dataset: Component) -> str:
    path = export_dir(local, dataset) / "manifest.json"
    if not path.is_file():
        raise ConfigError(f"{dataset.name} has no export yet. Make it with: python -m modelstudy export {dataset.name}")
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def export_dataset(dataset: Component, local: Local, limit: int | None = None, repos: list[str] | None = None,
                   force: bool = False, dry_run: bool = False, echo=print) -> Path:
    sources = dataset_sources(dataset, local)
    if repos:
        unknown = set(repos) - {s.repo for s in sources}
        if unknown:
            raise ConfigError(f"{dataset.name} has no repositories {sorted(unknown)}")
        sources = [s for s in sources if s.repo in repos]
    out = export_dir(local, dataset)
    if (out / "manifest.json").is_file() and not force and not dry_run:
        raise ConfigError(f"{out} holds an export already. Pass --force to replace it (every build of it is redone).")
    for source in sources:
        for path, what in ((source.splits, "split folder"), (source.clone, "clone")):
            if not path.is_dir():
                raise ConfigError(f"{source.repo}: the {what} {path} does not exist. Set it in local.toml "
                                  f"[model-study.datasets.{dataset.name}].")
    partial = out.with_name("export.partial")
    spec = {"kind": "export", "dataset": dataset.name, "limit": limit,
            "max_blob_bytes": dataset.section.get("max_blob_bytes", 1_000_000),
            "sources": [{"repo": s.repo, "db": s.db, "splits": str(s.splits), "clone": str(s.clone)} for s in sources],
            "out": str(partial)}
    launch = envs.launch(dataset, local)
    command = launch.command(["python", "-m", dataset.section.get("exporter", "mskit.exporter"),
                              "--spec", str(partial / "spec.json")])
    echo(f"{dataset.name}: exporting {', '.join(s.repo for s in sources)}"
         + (f", {limit} PRs per repository" if limit else "") + f" into {out}")
    if dry_run:
        echo("  " + " ".join(command))
        return out
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    (partial / "spec.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    code = run_logged(command, dataset.dir, launch.env, partial / "export.log", echo)
    if code or not (partial / "manifest.json").is_file():
        raise ConfigError(f"the export failed (exit code {code}). Its log is {partial / 'export.log'}")
    if out.exists():
        shutil.rmtree(out)
    partial.rename(out)
    echo(f"export written to {out}")
    return out


# --------------------------------------------------------------------------- representations
def build_job(experiment: Experiment, name: str, local: Local) -> tuple[dict, dict]:
    """
    What identifies a representation's build, and the params its builder gets.

    "@other" in a param is another representation of the experiment: the identity carries that build's folder
    name, so a change upstream makes a new build downstream, and the builder gets the folder. A feature spec
    enters by its content, and only the parts the builder declares, so editing a spec redoes only what reads it.
    """
    rep = experiment.representations[name]
    sources = {ref: build_dir(experiment, ref, local) for ref in references(rep.params)}
    spec = experiment.feature_spec(rep.params)

    def resolve(value, folder):
        if isinstance(value, list):
            return [resolve(v, folder) for v in value]
        if isinstance(value, str) and value.startswith("@"):
            path = sources[value[1:]]
            return str(path) if folder else f"@{path.name}"
        if not folder and isinstance(value, str):
            # A folder of graphs built elsewhere: its own build record, so a rebuild there is noticed here.
            record = Path(value) / "build_config.json"
            if record.is_file():
                return f"{value}#{hashlib.sha256(record.read_bytes()).hexdigest()[:12]}"
        return value

    identity, params = {}, {}
    for key, value in rep.params.items():
        if key == "feature_spec":
            parts = {part: spec[part] for part in rep.builder.section["feature_spec"]}
            identity[key], params[key] = parts, {"name": spec["name"], **parts}
        else:
            identity[key], params[key] = resolve(value, False), resolve(value, True)
    # A builder that reads the clone also reads the table of later fixes, which is the same file on every machine.
    table = {}
    if rep.builder.section.get("reads_clone"):
        fixes = later_fixes(experiment, local)
        if not fixes.is_file():
            raise ConfigError(f"{name}: the table of later fixes {fixes} does not exist. PR_Risk_Main's "
                              "study/s10_damaged_lines.py makes it, or copy it from a machine that has it")
        table["fixes"] = hashlib.sha256(fixes.read_bytes()).hexdigest()[:12]
    return {"builder": rep.builder.name, "params": identity, "code": digest_code(rep.builder),
            "export": manifest_digest(local, experiment.dataset), **table}, params


def later_fixes(experiment: Experiment, local: Local) -> Path:
    """The dataset's table of lines that a PR added and a later bug fix changed."""
    settings = {**experiment.dataset.section, **local.dataset(experiment.dataset.name)}
    if not settings.get("fixes"):
        raise ConfigError(f"{experiment.dataset.name} names no table of later fixes ([dataset] fixes)")
    return local.resolve(fill(settings["fixes"], local))


def clones_for(builder: Component, name: str, folder: Path, experiment: Experiment, local: Local) -> dict:
    """What a builder that reads the clone gets beside its params: each repository's clone, and the table of fixes."""
    if not builder.section.get("reads_clone"):
        return {}
    clones = {source.repo: source.clone for source in dataset_sources(experiment.dataset, local)}
    for repo, clone in clones.items():
        if not clone.is_dir():
            raise ConfigError(f"{name}: {builder.ref} reads the clone of {repo}, and there is none at {clone}. "
                              f"Build it where the clone is (build {experiment.path.name} --only {name}), then copy "
                              f"the folder {folder.name} into {folder.parent}")
    return {"clones": {repo: str(clone) for repo, clone in clones.items()},
            "fixes": str(later_fixes(experiment, local))}


def build_dir(experiment: Experiment, name: str, local: Local) -> Path:
    identity, _ = build_job(experiment, name, local)
    builder = experiment.representations[name].builder
    return local.data_root / experiment.dataset.name / "reps" / f"{builder.name}-{digest_text(identity)}"


def build_folders(experiment: Experiment, local: Local) -> dict[str, Path]:
    """name -> the folder each representation's build has, or will have."""
    return {name: build_dir(experiment, name, local) for name in experiment.representations}


def is_built(folder: Path) -> bool:
    info = read_json(folder / "build.json") or {}
    return info.get("status") == "finished" and "identity" in info and (folder / "index.csv").is_file()


def build(experiment: Experiment, local: Local, only: list[str] | None = None, force: bool = False,
          dry_run: bool = False, echo=print) -> dict[str, Path]:
    """Build the experiment's representations that are missing, sources before the builds that read them. Returns
    name -> build folder."""
    folders = build_folders(experiment, local)
    export = export_dir(local, experiment.dataset)
    for name in experiment.build_order(only):
        rep, folder = experiment.representations[name], folders[name]
        if is_built(folder) and not (force and (not only or name in only)):
            echo(f"{name}: built already ({folder.name})")
            continue
        launch = envs.launch(rep.builder, local)
        command = launch.command(rep.builder.command()) + ["--spec", str(folder / "spec.json")]
        clones = clones_for(rep.builder, name, folder, experiment, local)
        echo(f"{name}: building with {rep.builder.ref} into {folder}")
        if dry_run:
            echo("  " + " ".join(command))
            continue
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True)
        identity, params = build_job(experiment, name, local)
        spec = {"kind": "build", "representation": name, "builder": rep.builder.name, "params": params,
                "dataset": experiment.dataset.name, "export": str(export), "keys": str(export / "index.csv"),
                **clones, "out": str(folder)}
        (folder / "spec.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
        started = time.time()
        code = run_logged(command, rep.builder.dir, launch.env, folder / "build.log", echo)
        info = read_json(folder / "build.json") or {}
        if code or info.get("status") != "finished" or not (folder / "index.csv").is_file():
            raise ConfigError(f"{name}: the build failed (exit code {code}). Its log is {folder / 'build.log'}")
        info.update({"identity": identity, "representation": name, "harness_seconds": round(time.time() - started, 1),
                     "experiments_repo": repo_version()})
        (folder / "build.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        echo(f"{name}: built {info.get('counts')}")
    return folders


def coverage(folder: Path) -> dict[str, str]:
    """key -> status of one build's index.csv."""
    return {row["key"]: row["status"] for row in read_csv(folder / "index.csv")}


# --------------------------------------------------------------------------- the slice
def runs_dir(experiment: Experiment, local: Local, limit: int | None = None) -> Path:
    return local.runs_root / (experiment.name + (f"-limit{limit}" if limit else ""))


def even_sample(rows: list, limit: int) -> list:
    if limit >= len(rows):
        return rows
    step = len(rows) / limit
    return [rows[int(i * step)] for i in range(limit)]


def split_again(rows: list[dict], shares: dict) -> list[dict]:
    """The dataset's training PRs, cut again in time order: the oldest train, the next ones choose the epoch and the
    threshold (val), and the newest are held out and scored (test). Its validation and test PRs are left out. With a
    share for test, that many are scored and the newest PRs after them are left out too."""
    rows = sorted((r for r in rows if r["split"] == "train"), key=lambda r: (r["created_at"], r["key"]))
    first, second = (round(len(rows) * share) for share in (shares["train"], shares["train"] + shares["val"]))
    last = round(len(rows) * (shares["train"] + shares["val"] + shares["test"])) if "test" in shares else len(rows)
    return [{**r, "split": "train" if i < first else "val" if i < second else "test"}
            for i, r in enumerate(rows[:last])]


def scored_split(experiment: Experiment) -> str:
    """The split an experiment's models are compared on: its held-out training PRs if it cuts those again, otherwise
    the validation PRs. In a test-phase experiment the validation PRs are still the first that no model trained on."""
    return "test" if experiment.split else "val"


def make_slice(experiment: Experiment, local: Local, folders: dict[str, Path], limit: int | None = None,
               echo=print) -> tuple[list[dict], dict]:
    """The PRs every cell sees: the export's split, minus the experiment's filter. With a [split] table, only the
    training PRs of it, cut again. Writes slice.csv."""
    rows = read_csv(export_dir(local, experiment.dataset) / "index.csv")
    report = {"export": len(rows)}
    flt = experiment.filter
    if flt.get("repos"):
        rows = [r for r in rows if r["repo"] in flt["repos"]]
        report["after repos"] = len(rows)
    if flt.get("change", "any") == "resolved":
        rows = [r for r in rows if r["change_status"] == "ok"]
        report["after change resolved"] = len(rows)
    for name in flt.get("covered_by", []):
        folder = folders[name]
        if not is_built(folder):
            raise ConfigError(f"{name} is not built yet: python -m modelstudy build {experiment.path.name}")
        ok = {k for k, status in coverage(folder).items() if status == "ok"}
        rows = [r for r in rows if r["key"] in ok]
        report[f"after covered by {name}"] = len(rows)
    if experiment.split:
        rows = split_again(rows, experiment.split)
        report["training PRs, cut again"] = len(rows)
    if limit:
        rows = [r for split in SPLITS for r in even_sample([r for r in rows if r["split"] == split], limit)]
        report[f"limit {limit} per split"] = len(rows)
    report["by split"] = {s: sum(1 for r in rows if r["split"] == s) for s in SPLITS}
    if not all(report["by split"][s] for s in ("val", "test")):
        raise ConfigError(f"the slice has no validation or no test PRs: {report}")
    out = runs_dir(experiment, local, limit)
    write_csv(out / "slice.csv", rows, SLICE_FIELDS)
    (out / "slice.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    echo("slice: " + ", ".join(f"{k} {v}" for k, v in report.items()))
    return rows, report


def slice_digest(rows: list[dict]) -> str:
    return digest_text([(r["key"], r["split"], r["label"]) for r in rows])


# --------------------------------------------------------------------------- checking a run's predictions
def check_predictions(path: Path, rows: list[dict]) -> list[str]:
    """What is wrong with predictions.csv against the slice: missing PRs, wrong splits or labels."""
    if not path.is_file():
        return [f"{path} does not exist"]
    found = {r["key"]: r for r in read_csv(path)}
    problems = []
    for row in rows:
        if row["split"] not in ("val", "test"):
            continue
        got = found.get(row["key"])
        if got is None:
            problems.append(f"{row['key']} ({row['split']}) has no score")
        elif got["split"] != row["split"] or int(got["label"]) != int(row["label"]):
            problems.append(f"{row['key']}: split {got['split']} and label {got['label']}, "
                            f"the slice says {row['split']} and {row['label']}")
        else:
            try:
                float(got["score"])
            except ValueError:
                problems.append(f"{row['key']}: the score {got['score']!r} is not a number")
    return problems


def summarise_problems(problems: list[str], limit: int = 5) -> str:
    more = f" (and {len(problems) - limit} more)" if len(problems) > limit else ""
    return "; ".join(problems[:limit]) + more


# --------------------------------------------------------------------------- imports
def convert_predictions(source: Path, dataset_repos: list[str]) -> list[dict]:
    """PR_Risk_Main's predictions.csv (split, pr_number, label, prob_buggy[, repo]) as key, split, label, score."""
    path = source / "predictions.csv" if source.is_dir() else source
    if not path.is_file():
        raise ConfigError(f"{path} does not exist")
    rows = read_csv(path)
    if rows and "key" in rows[0]:
        return rows
    out = []
    for row in rows:
        repo = row.get("repo")
        if not repo:
            if len(dataset_repos) != 1:
                raise ConfigError(f"{path} has no repo column, and the dataset holds several repositories")
            repo = dataset_repos[0]
        out.append({"key": f"{repo}#{int(row['pr_number'])}", "split": row["split"], "label": row["label"],
                    "score": row["prob_buggy"]})
    return out


def import_run(experiment: Experiment, cell: Cell, seed: int, source: Path, rows: list[dict], local: Local,
               limit: int | None = None) -> Path:
    out = runs_dir(experiment, local, limit) / cell.name / f"seed{seed}"
    converted = convert_predictions(source, experiment.dataset.section["repos"])
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "predictions.csv", converted, ["key", "split", "label", "score"])
    problems = check_predictions(out / "predictions.csv", rows)
    if problems:
        advice = "Beside [split], import only a run made with the same [split] and filter." if experiment.split else \
            "Add a filter so the slice holds only PRs this run scored."
        raise ConfigError(f"{cell.name} seed {seed}, imported from {source}: {summarise_problems(problems)}. {advice}")
    source_info = read_json(source / "run.json") if source.is_dir() else None
    (out / "run.json").write_text(json.dumps({
        "status": "finished", "imported_from": str(source), "seed": seed,
        "source_run": {k: source_info.get(k) for k in ("git_sha", "seed", "best_epoch", "args", "model_config")
                       if k in source_info} if source_info else None,
        "harness": {"fingerprint": digest_text(["import", str(source), slice_digest(rows)]),
                    "imported_at": datetime.now(UTC).isoformat(timespec="seconds")},
    }, indent=2, default=str), encoding="utf-8")
    return out


# --------------------------------------------------------------------------- training
def train_params(cell: Cell, experiment: Experiment) -> tuple[dict, dict]:
    """A cell's params as its fingerprint sees them (a feature spec by its content) and as its trainer gets them."""
    spec = experiment.feature_spec(cell.params)
    if not spec:
        return cell.params, cell.params
    content = {"keep": spec["keep"], "add": spec["add"]}
    return {**cell.params, "feature_spec": content}, {**cell.params, "feature_spec": {
        "name": spec["name"], "path": spec["path"], **content}}


def fingerprint(cell: Cell, seed: int, rows: list[dict], folders: dict[str, Path], experiment: Experiment) -> str:
    return digest_text({"model": cell.model.name, "code": digest_code(cell.model),
                        "params": train_params(cell, experiment)[0],
                        "seed": seed, "inputs": [folders[name].name for name in cell.inputs],
                        "slice": slice_digest(rows), "device": experiment.device})


def run_state(out: Path, wanted: str) -> str:
    info = read_json(out / "run.json") or {}
    if info.get("status") != "finished":
        return "missing"
    return "done" if info.get("harness", {}).get("fingerprint") == wanted else "stale"


def train(experiment: Experiment, local: Local, only: list[str] | None = None, force: bool = False,
          dry_run: bool = False, limit: int | None = None, echo=print) -> list[str]:
    """Train the experiment's cells and import its runs. Returns the runs that failed."""
    folders = build_folders(experiment, local)
    for name, folder in folders.items():
        if not is_built(folder) and not dry_run:
            raise ConfigError(f"{name} is not built yet: python -m modelstudy build {experiment.path.name}")
    if dry_run and not all(is_built(f) for f in folders.values()):
        echo("some representations are not built yet, so the slice cannot be cut. Build first.")
        return []
    rows, _ = make_slice(experiment, local, folders, limit, echo)
    root = runs_dir(experiment, local, limit)
    export = export_dir(local, experiment.dataset)
    failed = []
    for cell in experiment.cells:
        if only and cell.name not in only:
            continue
        for seed in cell.seeds:
            out = root / cell.name / f"seed{seed}"
            if cell.is_import:
                source = Path(cell.imported.format(seed=seed))
                echo(f"{cell.name} seed {seed}: importing {source}")
                if not dry_run:
                    try:
                        import_run(experiment, cell, seed, source, rows, local, limit)
                    except ConfigError as exc:
                        echo(f"  failed: {exc}")
                        failed.append(f"{cell.name}/seed{seed}")
                continue
            wanted = fingerprint(cell, seed, rows, folders, experiment)
            state = run_state(out, wanted)
            if state == "done" and not force:
                echo(f"{cell.name} seed {seed}: done already")
                continue
            if state == "stale" and not force:
                echo(f"{cell.name} seed {seed}: its code, params, inputs or slice changed since it ran. "
                     "Rerun it with --force, or keep the old result by restoring them.")
                failed.append(f"{cell.name}/seed{seed}")
                continue
            launch = envs.launch(cell.model, local)
            command = launch.command(cell.model.command()) + ["--spec", str(out / "spec.json")]
            echo(f"{cell.name} seed {seed}: training {cell.model.ref} on {', '.join(cell.inputs)}")
            if dry_run:
                echo("  " + " ".join(command))
                continue
            if out.exists():
                shutil.rmtree(out)
            out.mkdir(parents=True)
            spec = {"kind": "train", "experiment": experiment.name, "phase": experiment.phase, "cell": cell.name,
                    "model": cell.model.name,
                    "params": train_params(cell, experiment)[1], "seed": seed, "device": experiment.device,
                    "deterministic": True, "scored": scored_split(experiment),
                    "dataset": experiment.dataset.name, "export": str(export), "slice": str(root / "slice.csv"),
                    "inputs": [{"name": n, "builder": experiment.representations[n].builder.name,
                                "dir": str(folders[n])} for n in cell.inputs],
                    "out": str(out)}
            (out / "spec.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
            started = time.time()
            code = run_logged(command, cell.model.dir, launch.env, out / "train.log", echo)
            info = read_json(out / "run.json") or {}
            problems = check_predictions(out / "predictions.csv", rows)
            if code or info.get("status") != "finished" or problems:
                echo(f"  failed (exit code {code}): {summarise_problems(problems) or 'no finished run.json'}. "
                     f"Log: {out / 'train.log'}")
                if info:
                    info["status"] = "failed"
                    (out / "run.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
                failed.append(f"{cell.name}/seed{seed}")
                continue
            info["harness"] = {"fingerprint": wanted, "seconds": round(time.time() - started, 1),
                               "inputs": {n: folders[n].name for n in cell.inputs},
                               "experiments_repo": repo_version(), "python": sys.version.split()[0]}
            (out / "run.json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
            echo(f"  finished in {time.time() - started:.0f} s")
    return failed


# --------------------------------------------------------------------------- status
def status(experiment: Experiment, local: Local, limit: int | None = None, echo=print) -> None:
    export = export_dir(local, experiment.dataset)
    manifest = read_json(export / "manifest.json")
    if manifest:
        counts = manifest.get("counts", {})
        echo(f"export   {export}: {counts.get('prs')} PRs, change {counts.get('by_change_status')}, "
             f"made {manifest.get('created')}")
    else:
        echo(f"export   missing: python -m modelstudy export {experiment.dataset.name}")
        return
    folders = build_folders(experiment, local)
    for name, folder in folders.items():
        if is_built(folder):
            statuses: dict[str, int] = {}
            for value in coverage(folder).values():
                statuses[value] = statuses.get(value, 0) + 1
            echo(f"build    {name}: {folder.name}, {statuses}")
        else:
            echo(f"build    {name}: not built")
    root = runs_dir(experiment, local, limit)
    slice_path = root / "slice.csv"
    rows = read_csv(slice_path) if slice_path.is_file() else None
    if rows is None:
        echo("slice    not cut yet (train cuts it)")
    for cell in experiment.cells:
        states = []
        for seed in cell.seeds:
            out = root / cell.name / f"seed{seed}"
            if cell.is_import or rows is None:
                info = read_json(out / "run.json") or {}
                states.append(f"{seed}:{'done' if info.get('status') == 'finished' else 'missing'}")
            else:
                states.append(f"{seed}:{run_state(out, fingerprint(cell, seed, rows, folders, experiment))}")
        echo(f"{'import' if cell.is_import else 'cell'}     {cell.name} ({cell.role}): {' '.join(states)}")


# --------------------------------------------------------------------------- the graph viewer
VIEWER = "tools/graph-viewer"
REPLAY = "tools/fix-replay"
CASES = "fix-cases"         # the builder that puts the later fixes onto every training PR
LINES = "code-lines"        # the builder of line nodes, which runs Joern


def graph_folder(value) -> Path | None:
    """A param that names a folder of graphs built elsewhere (PR_Risk_Main's study/graphs/<name>), or None."""
    if not isinstance(value, str) or not value or value.startswith("@"):
        return None
    path = Path(value)
    try:
        if path.is_dir() and ((path / "build_config.json").is_file() or next(path.glob("PR_*.pkl"), None)):
            return path
    except OSError:
        return None
    return None


def pr_key(dataset: Component, value: str) -> str:
    """owner/name#number for a PR given by its key, or by its number in a dataset of one repository."""
    value = str(value).strip()
    if "#" in value:
        return value
    repos = dataset.section.get("repos") or []
    if not value.isdigit() or len(repos) != 1:
        raise ConfigError(f"give the PR as owner/name#number: {dataset.name} has {len(repos)} repositories")
    return f"{repos[0]}#{value}"


def view_spec(experiment: Experiment | None, local: Local, keys: list[str], out_dir: Path,
              graphs: list[Path] | None = None, dataset: Component | None = None) -> dict:
    """
    What tools/graph-viewer draws: the experiment's builds in build order, each with its folder on this machine and
    whether it is built, then any other folders of graphs given. A param naming a folder of graphs built elsewhere
    (kafka_S9 for the method nodes) goes with its build as an input, so the page can draw it too.
    """
    versions = []
    if experiment is not None:
        folders = build_folders(experiment, local)
        for name in experiment.build_order():
            rep, folder = experiment.representations[name], folders[name]
            info = read_json(folder / "build.json") or {}
            inputs = {key: str(path) for key, value in rep.params.items() if (path := graph_folder(value)) is not None}
            versions.append({"name": name, "builder": rep.builder.name, "about": rep.builder.description,
                             "params": rep.params, "sources": references(rep.params), "inputs": inputs,
                             "folder": str(folder), "built": is_built(folder), "graphs": info.get("graphs")})
    for path in graphs or []:
        versions.append({"name": path.name, "builder": "", "kind": "input", "about": f"the graphs in {path}",
                         "params": {}, "sources": [], "inputs": {}, "folder": str(path), "built": path.is_dir(),
                         "graphs": str(path)})
    dataset = dataset or (experiment.dataset if experiment is not None else None)
    export = export_dir(local, dataset) if dataset is not None else None
    one_repo = len({key.partition("#")[0] for key in keys}) == 1
    prs = []
    for key in keys:
        repo, _, number = key.partition("#")
        prefix = "" if one_repo else repo.replace("/", "_") + "_"
        prs.append({"key": key, "out": str(out_dir / f"{prefix}PR_{number}.html")})
    pr_risk_main = local.path("pr_risk_main")
    return {"kind": "view", "dataset": dataset.name if dataset is not None else None,
            "experiment": {"name": experiment.name, "description": experiment.description} if experiment else None,
            "export": str(export) if export is not None and (export / "manifest.json").is_file() else None,
            "pr_risk_main": str(pr_risk_main) if pr_risk_main else None, "versions": versions, "prs": prs}


def view(spec: dict, local: Local, out_dir: Path) -> list[Path]:
    """Write the spec beside the pages and run the viewer in its environment. Returns the pages."""
    out_dir.mkdir(parents=True, exist_ok=True)
    spec_path = out_dir / "view-spec.json"
    spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    run_tool(VIEWER, ["--spec", str(spec_path)], local, "the graph viewer")
    return [Path(item["out"]) for item in spec["prs"]]


def run_tool(ref: str, args: list[str], local: Local, what: str) -> None:
    """Run a tool in its environment, from its folder. A failure names the spec to look at."""
    tool = get_component(ref, "tool")
    problems = tool.problems()
    if problems:
        raise ConfigError(f"{ref}: " + "; ".join(problems))
    launch = envs.launch(tool, local)
    code = subprocess.run(launch.command(tool.command()) + args, cwd=tool.dir,
                          env=envs.child_env(launch.env)).returncode
    if code:
        raise ConfigError(f"{what} failed (exit code {code}); its spec is {args[args.index('--spec') + 1]}")


def joerns_java(experiment: Experiment, cell: Cell, local: Local) -> str | None:
    """The JDK the replay needs for Joern when the cell's graphs hold line nodes, or None: then it needs none."""
    names, todo = set(), [cell.inputs[0]]
    while todo:
        name = todo.pop()
        if name not in names:
            names.add(name)
            todo += references(experiment.representations[name].params)
    lines = next((experiment.representations[n].builder for n in names
                  if experiment.representations[n].builder.name == LINES), None)
    if lines is None:
        return None
    wanted = str(lines.env["java"])
    home = local.java_home(wanted)
    if not home:
        raise ConfigError(f"{cell.name} reads line nodes, and an edited file needs new ones from Joern, which runs on "
                          f'Java {wanted}. Name a JDK for it in local.toml:\n  [java]\n  "{wanted}" = "<JDK folder>"')
    return str(home)


def replay_spec(experiment: Experiment, cell: Cell, local: Local, workers: int, limit: int | None = None,
                results: Path = STUDY / "results") -> dict:
    """
    What tools/fix-replay does for a cell: the buggy PRs its models are scored on, and where everything is on this
    machine. The PRs are the validation PRs or, for an experiment that cuts the training PRs again ([split]), the
    held-out ones. Never the dataset's own test PRs. They come from the committed predictions, so that every machine
    replays the same ones.
    """
    split = scored_split(experiment)
    scores = results / experiment.name / "predictions" / cell.name / f"seed{cell.seeds[0]}.csv"
    if not scores.is_file():
        raise ConfigError(f"{scores} does not exist: score the experiment first (python -m modelstudy score)")
    prs = [row["key"] for row in read_csv(scores) if row["split"] == split and int(float(row["label"])) == 1]
    if limit:
        prs = even_sample(prs, limit)
    repos = {key.partition("#")[0] for key in prs}
    source = next((s for s in dataset_sources(experiment.dataset, local) if {s.repo} == repos), None)
    if source is None:
        raise ConfigError(f"a replay needs the buggy PRs of one repository, not of {sorted(repos)}")
    fixes = later_fixes(experiment, local)
    # Held-out training PRs: the experiment may have built every training PR's cases already (fix-cases).
    made = [build_dir(experiment, rep.name, local) for rep in experiment.representations.values()
            if rep.builder.name == CASES] if experiment.split else []
    name = f"{experiment.name}.{cell.name}"
    folder = local.runs_root / "replays" / (f"{name}-limit{limit}" if limit else name)
    pr_risk_main = local.path("pr_risk_main")
    return {"kind": "fix-replay", "experiment": experiment.name, "cell": cell.name, "split": split,
            "prs": prs, "export": str(export_dir(local, experiment.dataset)),
            "clone": str(source.clone), "fixes": str(fixes),
            "made": next((str(folder) for folder in made if is_built(folder)), None),
            "pr_risk_main": str(pr_risk_main) if pr_risk_main else None,
            "graphs": str(build_dir(experiment, cell.inputs[0], local)),
            "runs": [{"seed": seed, "folder": str(runs_dir(experiment, local) / cell.name / f"seed{seed}")}
                     for seed in cell.seeds],
            "workers": workers, "folder": str(folder), "java_home": joerns_java(experiment, cell, local),
            # A trial's results stay beside its work, so they never pass for the study's.
            "results": str(folder / "results" if limit else results / "fix-replay" / name)}


def replay(spec: dict, local: Local, stage: str | None = None) -> Path:
    """Write the spec into the work folder and run the replay, or one stage of it. Returns the results folder."""
    folder = Path(spec["folder"])
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "replay-spec.json"
    path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    run_tool(REPLAY, ["--spec", str(path)] + (["--stage", stage] if stage else []), local, "the fix replay")
    return Path(spec["results"])
