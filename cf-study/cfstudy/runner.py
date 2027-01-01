"""Run the pairs of an experiment file.

For each pair the runner writes a run spec, starts the explainer in its environment and waits. The
explainer starts the model itself, as a server in the model's environment (protocol coupling), or
loads it into its own process (in-process coupling, where the explainer runs in the model's
environment). Outputs go to runs/experiments/<experiment>/<pair>/:

    spec.json            what the explainer was asked to do
    explanations.jsonl   one record per instance (docs/contract.md, Records)
    explainer.log        everything the explainer and the model wrote to the console
    run.json             status, timing, counts and the code version

A pair whose instances are all explained already is skipped, and an interrupted pair continues where
it stopped, because the explainer skips instances that already have a record.
"""

from __future__ import annotations

import json
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

from cfstudy import envs
from cfstudy.config import REPO, STUDY, ConfigError, Experiment, Local, Pair
from cfstudy.protocol import PROTOCOL, child_env, read_records


def instances_path(experiment: Experiment) -> Path:
    path = (STUDY / experiment.dataset.section["instances"]).resolve()
    if not path.is_file():
        raise ConfigError(f"{path} does not exist. Prepare the dataset first, see {experiment.dataset.ref}/README.md")
    return path


def has(row: dict, where: dict) -> bool:
    return all(row.get(name) == value for name, value in where.items())


def select_rows(experiment: Experiment) -> list[dict]:
    path = instances_path(experiment)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if experiment.keys:
        known = {row["key"] for row in rows}
        missing = [key for key in experiment.keys if key not in known]
        if missing:
            raise ConfigError(f"keys not in {path.name}: {missing[:5]}")
        wanted = set(experiment.keys)
        rows = [row for row in rows if row["key"] in wanted]
    else:
        rows = [row for row in rows if (experiment.split is None or row.get("split") == experiment.split)
                and has(row, experiment.where)]
        if experiment.where and not rows:
            raise ConfigError(f"no instance of {path.name} has {experiment.where} in this split")
    return rows[: experiment.limit] if experiment.limit else rows


def select_keys(experiment: Experiment, pair: Pair | None = None) -> list[str]:
    """The instances of an experiment, or the part of them that a pair asks for."""
    rows = select_rows(experiment)
    keys = [row["key"] for row in rows if pair is None or has(row, pair.where)]
    if pair is not None and pair.where and not keys:
        raise ConfigError(f"{pair.name}: no selected instance has {pair.where}")
    return keys


def model_spec(pair: Pair, local: Local, instances: Path) -> dict:
    """How the explainer reaches the model: a server command, or what to load in process."""
    model = pair.model
    section = model.section
    spec = {"name": model.name, "coupling": pair.coupling, "run": str(pair.run) if pair.run else None,
            "instances": str(instances), "options": pair.options}
    if section.get("api"):
        spec["api"] = str(model.file(section["api"]))
    if pair.coupling == "protocol":
        launch = envs.launch(model, local)
        if section.get("api"):
            command = [launch.python, "-m", "cfstudy.protocol", "serve", "--api", spec["api"]]
        else:
            command = launch.command(list(section["serve"]))
        if spec["run"]:
            command += ["--run", spec["run"]]
        command += ["--instances", spec["instances"], "--options", json.dumps(pair.options)]
        spec.update(command=command, cwd=str(model.dir), env=launch.env)
    return spec


def explainer_launch(pair: Pair, local: Local) -> envs.Launch:
    if pair.coupling == "in-process":
        # The method needs the model in its own process, so it runs in the model's environment.
        return envs.launch(pair.model, local, extra_paths=(pair.explainer.dir,))
    return envs.launch(pair.explainer, local)


def repo_version() -> dict:
    def git(*args):
        try:
            done = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, timeout=30)
            return done.stdout.strip() if done.returncode == 0 else None
        except (OSError, subprocess.TimeoutExpired):
            return None
    changes = git("status", "--porcelain")
    return {"commit": git("rev-parse", "HEAD"), "uncommitted_changes": bool(changes) if changes is not None else None}


def run_pair(experiment: Experiment, pair: Pair, keys: list[str], local: Local, runs_root: Path,
             dry_run: bool = False, force: bool = False, echo=print) -> str:
    out = runs_root / experiment.name / pair.name
    records_file = out / "explanations.jsonl"
    if force and records_file.exists() and not dry_run:
        records_file.unlink()
    done = {record.get("key") for record in read_records(records_file)}
    if set(keys) <= done:
        echo(f"{pair.name}: all {len(keys)} instances explained already, skipped")
        return "skipped"
    problems = pair.problems()
    if problems:
        raise ConfigError("\n".join(problems))

    instances = instances_path(experiment)
    spec = {
        "protocol": PROTOCOL, "experiment": experiment.name, "pair": pair.name,
        "explainer": pair.explainer.name, "view": pair.explainer.section["view"],
        "dataset": experiment.dataset.name, "keys": keys, "params": pair.params,
        "output": str(records_file), "model": model_spec(pair, local, instances),
    }
    launch = explainer_launch(pair, local)
    spec_file = out / "spec.json"
    command = launch.command(list(pair.explainer.section["entry"])) + ["--spec", str(spec_file)]
    if dry_run:
        echo(f"{pair.name}: {len(keys) - len(done & set(keys))} instances to explain")
        echo("  explainer: " + " ".join(command))
        if "command" in spec["model"]:
            echo("  model:     " + " ".join(spec["model"]["command"]))
        return "planned"

    out.mkdir(parents=True, exist_ok=True)
    spec_file.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    echo(f"{pair.name}: explaining {len(keys) - len(done & set(keys))} instances, log in {out / 'explainer.log'}")
    started = time.time()
    with open(out / "explainer.log", "a", encoding="utf-8") as log:
        log.write(f"\n=== {datetime.now(UTC).isoformat(timespec='seconds')} {' '.join(command)}\n")
        log.flush()
        code = subprocess.run(command, cwd=pair.explainer.dir, env=child_env(launch.env),
                              stdout=log, stderr=subprocess.STDOUT).returncode
    records = read_records(records_file)
    explained = {record.get("key") for record in records}
    state = "finished" if code == 0 and set(keys) <= explained else "failed"
    summary = {
        "experiment": experiment.name, "pair": pair.name, "status": state, "exit_code": code,
        "keys": len(keys), "records": len(records), "seconds": round(time.time() - started, 1),
        "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "model": {"ref": pair.model.ref, "run": spec["model"]["run"], "options": pair.options,
                  "coupling": pair.coupling, "environment": envs.manager_of(pair.model, local)},
        "explainer": {"ref": pair.explainer.ref, "params": pair.params,
                      "environment": launch.manager, "python": launch.python},
        "repository": repo_version(),
    }
    (out / "run.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    echo(f"{pair.name}: {state} (exit code {code}), {len(records)} records in {summary['seconds']} s")
    return state


def run_experiment(experiment: Experiment, local: Local, only: list[str] | None = None,
                   dry_run: bool = False, force: bool = False, runs_root: Path | None = None,
                   echo=print) -> int:
    """Run the pairs and return how many failed."""
    problems = experiment.problems()
    if problems:
        raise ConfigError(f"{experiment.path}:\n" + "\n".join(problems))
    runs_root = runs_root or STUDY / "runs" / "experiments"
    pairs = [pair for pair in experiment.pairs if not only or pair.name in only]
    if only and len(pairs) != len(set(only)):
        raise ConfigError(f"unknown pair names in {only}. The pairs are {[p.name for p in experiment.pairs]}")
    echo(f"{experiment.name}: {len(pairs)} pairs on {len(select_keys(experiment))} instances of "
         f"{experiment.dataset.name}")
    states = [run_pair(experiment, pair, select_keys(experiment, pair), local, runs_root, dry_run, force, echo)
              for pair in pairs]
    return states.count("failed")
