"""Settings: local.toml (this machine), component.toml (each component) and experiment files.

The machine part and the component part follow cf-study/cfstudy/config.py (commit 5a9e5b5). They are
copied, not imported, so that each area of the repository stands alone. A fix to one copy belongs in the
other too.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

STUDY = Path(__file__).resolve().parents[1]          # model-study/
REPO = STUDY.parent
KIT = STUDY / "kit"                                   # put on every component's PYTHONPATH
FOLDERS = {"dataset": "datasets", "representation": "representations", "model": "models", "tool": "tools"}
KINDS = {folder: kind for kind, folder in FOLDERS.items()}
MANAGERS = ("venv", "conda", "external", "current")
ENV_KEYS = {"manager", "python", "requirements", "file", "java"}
SECTION_KEYS = {
    # fixes: the table of lines that a PR added and a later bug fix changed, for tools/fix-replay.
    "dataset": {"repos", "db", "splits", "clone", "exporter", "max_blob_bytes", "fixes"},
    # feature_spec: the parts of a feature spec a builder reads ("keep", "add"), or true for a model. A component
    # that declares it takes the experiment's feature_spec without naming it in its params.
    # reads_clone: the builder also needs the repositories' clones and the dataset's table of later fixes.
    # uses: files of other components that the script runs, from model-study/. They count as its code.
    "representation": {"build", "reads_export", "reads_clone", "feature_spec", "uses"},
    "model": {"train", "feature_spec", "uses"},
    # A tool reads builds and runs but makes neither, for example the graph viewer (tools/graph-viewer).
    "tool": {"run"},
}
COMMAND_KEYS = {"representation": "build", "model": "train", "tool": "run"}
SPEC_PARTS = ("keep", "add")
SPLITS = ("train", "val", "test")
ROLES = ("reference", "candidate")
PHASES = ("selection", "test")
LOCAL_TABLE = "model-study"                           # this area's table in local.toml


class ConfigError(Exception):
    """A settings file is missing something or asks for something impossible. The message says what to fix."""


def read_toml(path: Path) -> dict:
    try:
        with open(path, "rb") as f:
            return tomllib.load(f)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path}: {exc}") from None


# --------------------------------------------------------------------------- this machine
@dataclass
class Local:
    """local.toml at the repository root. Every setting is optional.

    Shared with cf-study: [paths], [python], [java], [tools] and [env_vars]. This area's own settings sit
    under [model-study]: its data and runs folders, its components and dataset overrides.
    """

    data: dict = field(default_factory=dict)
    root: Path = REPO
    source: Path | None = None

    def resolve(self, value: str) -> Path:
        """An absolute path, with ".." removed but symlinks kept: a Linux venv's python is a symlink to the
        system interpreter, and following it would start Python without the venv's packages."""
        path = Path(value).expanduser()
        return Path(os.path.normpath(path if path.is_absolute() else self.root / path))

    def path(self, name: str) -> Path | None:
        value = self.data.get("paths", {}).get(name)
        return self.resolve(value) if value else None

    @property
    def own(self) -> dict:
        return self.data.get(LOCAL_TABLE, {})

    @property
    def envs_root(self) -> Path:
        return self.path("envs") or self.root / ".envs"

    @property
    def data_root(self) -> Path:
        value = self.own.get("data")
        return self.resolve(value) if value else STUDY / "data"

    @property
    def runs_root(self) -> Path:
        value = self.own.get("runs")
        return self.resolve(value) if value else STUDY / "runs"

    @property
    def conda(self) -> str:
        return self.data.get("tools", {}).get("conda", "conda")

    def tool(self, name: str) -> str | None:
        value = self.data.get("tools", {}).get(name)
        return str(self.resolve(value)) if value else None

    def python(self, version: str) -> str | None:
        value = self.data.get("python", {}).get(str(version))
        return str(self.resolve(value)) if value else None

    def java_home(self, version: str) -> str | None:
        value = self.data.get("java", {}).get(str(version))
        return str(self.resolve(value)) if value else None

    @property
    def env_vars(self) -> dict[str, str]:
        return {name: str(value) for name, value in self.data.get("env_vars", {}).items()}

    def component(self, ref: str) -> dict:
        """[model-study.components."<ref>"], for example [model-study.components."models/hetero-gnn"]."""
        return self.own.get("components", {}).get(ref, {})

    def dataset(self, name: str) -> dict:
        """[model-study.datasets.<name>]: this machine's overrides of a dataset's settings (db, splits, clone)."""
        return self.own.get("datasets", {}).get(name, {})


def load_local(path: Path | None = None) -> Local:
    path = path or REPO / "local.toml"
    if not path.is_file():
        return Local()
    return Local(read_toml(path), root=path.parent.resolve(), source=path)


def fill(value: str, local: Local | None, **extra) -> str:
    """Fill {name} placeholders from local.toml [paths] and the given values, so committed files name no
    person's folders. {pr_risk_main} is the usual one."""
    if "{" not in value:
        return value
    values = {name: str(local.path(name)) for name in (local.data.get("paths", {}) if local else {})}
    values.update({k: str(v) for k, v in extra.items()})
    try:
        return value.format(**values)
    except KeyError as exc:
        raise ConfigError(f"{value!r} uses {{{exc.args[0]}}}, which is not under [paths] in local.toml") from None


def fill_params(params, local: Local | None):
    """Placeholders filled in every string of a params table, recursively."""
    if isinstance(params, str):
        return fill(params, local)
    if isinstance(params, list):
        return [fill_params(v, local) for v in params]
    if isinstance(params, dict):
        return {k: fill_params(v, local) for k, v in params.items()}
    return params


# --------------------------------------------------------------------------- components
@dataclass
class Component:
    kind: str           # dataset, representation, model or tool
    name: str           # the folder name
    dir: Path
    data: dict

    @property
    def ref(self) -> str:
        return f"{FOLDERS[self.kind]}/{self.name}"

    @property
    def env(self) -> dict:
        return self.data.get("env", {})

    @property
    def section(self) -> dict:
        return self.data.get(self.kind, {})

    @property
    def description(self) -> str:
        return self.data.get("description", "")

    @property
    def uses(self) -> dict[str, Path]:
        """The files of other components that this one runs, by their path from the study's folder."""
        listed = self.section.get("uses") or []
        return {name: self.dir.parents[1] / name for name in listed} if isinstance(listed, list) else {}

    def file(self, relative: str) -> Path:
        return (self.dir / relative).resolve()

    def command(self) -> list[str]:
        """The command a representation builds with, a model trains with or a tool runs with."""
        key = COMMAND_KEYS.get(self.kind)
        return list(self.section.get(key, [])) if key else []

    def problems(self) -> list[str]:
        """What is wrong with this component.toml, as messages for a person."""
        found = []
        unknown = set(self.data) - {"description", "env", self.kind}
        if unknown:
            found.append(f"unknown tables or keys {sorted(unknown)} (expected description, [env], [{self.kind}])")
        env = self.env
        if set(env) - ENV_KEYS:
            found.append(f"[env] has unknown keys {sorted(set(env) - ENV_KEYS)}")
        manager = env.get("manager", "venv" if env else "current")
        if manager not in MANAGERS:
            found.append(f"[env] manager must be one of {MANAGERS}, not {manager!r}")
        if manager == "venv" and env.get("requirements") and not self.file(env["requirements"]).is_file():
            found.append(f"[env] requirements file {env['requirements']} does not exist")
        if manager == "conda" and not (env.get("file") and self.file(env["file"]).is_file()):
            found.append("[env] manager conda needs file = <environment.yml> that exists")
        section = self.section
        if not section:
            return found + [f"the [{self.kind}] table is missing"]
        if set(section) - SECTION_KEYS[self.kind]:
            found.append(f"[{self.kind}] has unknown keys {sorted(set(section) - SECTION_KEYS[self.kind])}")
        if self.kind in COMMAND_KEYS:
            command = self.command()
            key = COMMAND_KEYS[self.kind]
            if not (command and all(isinstance(a, str) for a in command)):
                found.append(f'[{self.kind}] {key} must be a command as a list, for example ["python", "{key}.py"]')
            elif command[0] == "python" and len(command) > 1 and command[1].endswith(".py") \
                    and not self.file(command[1]).is_file():
                found.append(f"[{self.kind}] {key} runs {command[1]}, which does not exist")
        declared = section.get("feature_spec")
        if self.kind == "representation" and declared is not None and not (
                isinstance(declared, list) and declared and set(declared) <= set(SPEC_PARTS)):
            found.append(f"[representation] feature_spec must list the parts it reads, some of {SPEC_PARTS}")
        if self.kind == "representation" and section.get("reads_clone") not in (None, True, False):
            found.append("[representation] reads_clone must be true or false")
        if self.kind == "model" and declared not in (None, True, False):
            found.append("[model] feature_spec must be true or false")
        if not isinstance(section.get("uses", []), list):
            found.append(f"[{self.kind}] uses must be a list of files, from the study's folder")
        found += [f"[{self.kind}] uses {name}, which does not exist" for name, path in self.uses.items()
                  if not path.is_file()]
        if self.kind == "dataset":
            repos = section.get("repos")
            if not (isinstance(repos, list) and repos and all(isinstance(r, str) and r.count("/") == 1 for r in repos)):
                found.append('[dataset] repos must list "owner/name" repositories')
            for key in ("db", "splits", "clone"):
                if not isinstance(section.get(key), str):
                    found.append(f"[dataset] {key} must be a path or name pattern (it may use {{owner}} and {{name}})")
        return found


def load_component(directory: Path) -> Component:
    directory = Path(directory).resolve()
    kind = KINDS.get(directory.parent.name)
    if kind is None:
        raise ConfigError(f"{directory} is not inside datasets/, representations/, models/ or tools/")
    toml = directory / "component.toml"
    if not toml.is_file():
        raise ConfigError(f"{directory} has no component.toml")
    return Component(kind, directory.name, directory, read_toml(toml))


def find_components(kind: str | None = None, study: Path | None = None) -> list[Component]:
    study = study or STUDY
    found = []
    for k in [kind] if kind else list(FOLDERS):
        base = study / FOLDERS[k]
        if base.is_dir():
            found += [load_component(d) for d in sorted(base.iterdir()) if (d / "component.toml").is_file()]
    return found


def get_component(ref: str, kind: str | None = None, study: Path | None = None) -> Component:
    """A component by models/<name>, a folder path, or a bare name (unique, or of the given kind)."""
    study = study or STUDY
    for candidate in (Path(ref), study / ref):
        if (candidate / "component.toml").is_file():
            component = load_component(candidate)
            if kind and component.kind != kind:
                raise ConfigError(f"{ref} is a {component.kind}, not a {kind}")
            return component
    matches = [c for c in find_components(kind, study) if c.name == ref]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise ConfigError(f"no {kind or 'component'} called {ref} (python -m modelstudy list shows them)")
    raise ConfigError(f"{ref} is ambiguous: {', '.join(c.ref for c in matches)}. Use the full reference.")


# --------------------------------------------------------------------------- datasets
@dataclass
class RepoSource:
    """Where one repository of a dataset comes from on this machine."""

    repo: str           # owner/name
    db: str             # the MongoDB database
    splits: Path        # the folder with train.csv, val.csv and test.csv
    clone: Path         # a git clone with the PR heads under refs/prrisk/pr/<n>


def dataset_sources(dataset: Component, local: Local) -> list[RepoSource]:
    """The dataset's repositories, with its patterns filled for this machine. local.toml
    [model-study.datasets.<name>] may replace db, splits or clone, and may name one repository's clone
    in clones = {"<name>" = "<path>"}."""
    settings = {**dataset.section, **{k: v for k, v in local.dataset(dataset.name).items() if k != "clones"}}
    clones = local.dataset(dataset.name).get("clones", {})
    sources = []
    for repo in settings["repos"]:
        owner, name = repo.split("/")
        clone = clones.get(name) or settings["clone"]
        sources.append(RepoSource(
            repo=repo,
            db=fill(settings["db"], local, owner=owner, name=name),
            splits=local.resolve(fill(settings["splits"], local, owner=owner, name=name)),
            clone=local.resolve(fill(clone, local, owner=owner, name=name)),
        ))
    return sources


# --------------------------------------------------------------------------- feature specs
def load_feature_spec(name: str, study: Path | None = None) -> dict:
    """
    A feature spec: the inputs a run uses, from features/specs/<name>.toml or a .toml path.

        description = "The seniors' 41 inputs"
        [keep]                                   # node type -> "all" or the column names to keep
        pr = ["total_churn", "num_commits"]      # a node type left out keeps everything
        author = []                              # an empty list removes every number of that node type
        [add]
        pr = ["files_changed"]                   # stored features for the PR node, added by pr-extras

    The same rules as PR_Risk_Main's graph_training/feature_groups.py read_feature_spec, which the GNN trainer
    reads the file with: added PR columns are kept without being named again.
    """
    study = study or STUDY
    path = Path(name) if name.endswith(".toml") else study / "features" / "specs" / f"{name}.toml"
    if not path.is_absolute():
        path = study / path
    if not path.is_file():
        raise ConfigError(f"no feature spec {name}: {path} does not exist")
    data = read_toml(path)
    unknown = sorted(set(data) - {"description", "keep", "add"}) + sorted(set(data.get("add", {})) - {"pr"})
    if unknown:
        raise ConfigError(f"{path.name}: unknown keys {unknown} (description, [keep], [add] pr)")
    added = list(data.get("add", {}).get("pr", []))
    keep = {}
    for node_type, wanted in data.get("keep", {}).items():
        if wanted != "all" and not (isinstance(wanted, list) and all(isinstance(n, str) for n in wanted)):
            raise ConfigError(f'{path.name}: keep.{node_type} must be "all" or a list of column names')
        keep[node_type] = wanted if wanted == "all" else list(wanted)
    if keep.get("pr", "all") != "all":
        keep["pr"] += [n for n in added if n not in keep["pr"]]
    return {"name": path.stem, "path": str(path), "description": data.get("description", ""), "keep": keep,
            "add": {"pr": added}}


# --------------------------------------------------------------------------- experiments
def references(params: dict) -> list[str]:
    """The representations a build's params point at, as "@name" values."""
    found = []
    for value in params.values():
        for item in value if isinstance(value, list) else [value]:
            if isinstance(item, str) and item.startswith("@"):
                found.append(item[1:])
    return found


@dataclass
class Representation:
    name: str
    builder: Component
    params: dict


@dataclass
class Cell:
    name: str
    role: str                   # reference or candidate
    seeds: list[int]
    model: Component | None = None
    inputs: list[str] = field(default_factory=list)
    params: dict = field(default_factory=dict)
    imported: str | None = None     # a folder pattern with {seed}: predictions made elsewhere
    note: str = ""

    @property
    def is_import(self) -> bool:
        return self.imported is not None


@dataclass
class Experiment:
    name: str
    path: Path
    description: str
    dataset: Component
    phase: str
    filter: dict
    representations: dict[str, Representation]
    cells: list[Cell]
    rule: dict
    expect: dict
    device: str = "auto"
    study: Path = STUDY
    split: dict = field(default_factory=dict)       # shares of the training PRs, cut again (docs/protocol.md)

    def build_order(self, names: list[str] | None = None) -> list[str]:
        """The given representations (all by default) and every build they depend on, sources first."""
        order: list[str] = []
        visiting: list[str] = []

        def visit(name: str) -> None:
            if name in order:
                return
            if name in visiting:
                raise ConfigError(f"representations depend on each other in a circle: {' -> '.join(visiting + [name])}")
            if name not in self.representations:
                raise ConfigError(f"{visiting[-1] if visiting else self.name} uses @{name}, which is not one of "
                                  "this experiment's representations")
            visiting.append(name)
            for source in references(self.representations[name].params):
                visit(source)
            visiting.pop()
            order.append(name)

        for name in names or list(self.representations):
            visit(name)
        return order

    def feature_spec(self, params: dict) -> dict | None:
        """The feature spec a component's params name, read."""
        name = params.get("feature_spec")
        return load_feature_spec(name, self.study) if name else None

    def cell(self, name: str) -> Cell:
        for cell in self.cells:
            if cell.name == name:
                return cell
        raise ConfigError(f"{self.name} has no cell called {name}")

    def problems(self) -> list[str]:
        found = []
        names = [c.name for c in self.cells]
        if not self.cells:
            found.append("no [[cells]] and no [[imports]]")
        if len(names) != len(set(names)):
            found.append("two cells or imports have the same name")
        for cell in self.cells:
            if cell.role not in ROLES:
                found.append(f"{cell.name}: role must be one of {ROLES}")
            if not cell.seeds or not all(isinstance(s, int) for s in cell.seeds):
                found.append(f"{cell.name}: seeds must be a list of whole numbers")
            if cell.is_import:
                if "{seed}" not in cell.imported and len(cell.seeds) > 1:
                    found.append(f"{cell.name}: runs must contain {{seed}} when there are several seeds")
                continue
            if not cell.inputs:
                found.append(f"{cell.name}: inputs must name at least one [[representations]] entry")
            for name in cell.inputs:
                if name not in self.representations:
                    found.append(f"{cell.name}: input {name!r} is not one of this experiment's representations")
        try:
            self.build_order()
        except ConfigError as exc:
            found.append(str(exc))
        parts = [(rep.name, rep.builder, rep.params) for rep in self.representations.values()]
        parts += [(cell.name, cell.model, cell.params) for cell in self.cells if not cell.is_import]
        for name, component, params in parts:
            if "feature_spec" not in params:
                continue
            if not component.section.get("feature_spec"):
                found.append(f"{name}: {component.ref} does not read feature specs")
                continue
            try:
                self.feature_spec(params)
            except ConfigError as exc:
                found.append(f"{name}: {exc}")
        for name in self.filter.get("covered_by", []):
            if name not in self.representations:
                found.append(f"filter covered_by names {name!r}, which is not one of this experiment's representations")
        unknown = set(self.filter) - {"change", "covered_by", "repos"}
        if unknown:
            found.append(f"[filter] has unknown keys {sorted(unknown)} (change, covered_by, repos)")
        if self.filter.get("change", "any") not in ("any", "resolved"):
            found.append('[filter] change must be "any" or "resolved"')
        if self.phase not in PHASES:
            found.append(f"phase must be one of {PHASES}")
        if self.split:
            shares = list(self.split.values())
            named = set(self.split) - {"test"} == {"train", "val"}
            if not named or not all(isinstance(s, float) and s > 0 for s in shares) \
                    or not (sum(shares) < 1 or ("test" in self.split and sum(shares) < 1 + 1e-9)):
                found.append("[split] needs train and val, shares of the training PRs that leave some to score, for "
                             "example train = 0.55 and val = 0.15. With test too, the newest PRs after it are left out")
            if self.phase != "selection":
                found.append('[split] scores training PRs only, so phase must be "selection"')
        if not any(c.role == "reference" for c in self.cells):
            found.append("no cell has role = \"reference\": every experiment compares against the references")
        for name in self.expect:
            if name not in names:
                found.append(f"[expect] names {name!r}, which is not a cell")
        return found


DEFAULT_RULE = {"metric": "roc_auc", "min_gain": 0.02, "reps": 1000, "bootstrap_seed": 0}


def load_experiment(path: Path, study: Path | None = None, local: Local | None = None) -> Experiment:
    study = study or STUDY
    path = Path(path).resolve()
    data = read_toml(path)
    known = {"name", "description", "dataset", "phase", "seeds", "filter", "representations", "cells",
             "imports", "rule", "expect", "device", "feature_spec", "split"}
    if set(data) - known:
        raise ConfigError(f"{path.name}: unknown keys {sorted(set(data) - known)}")
    if "dataset" not in data:
        raise ConfigError(f"{path.name}: dataset = <name> is missing")
    dataset = get_component(data["dataset"], "dataset", study)
    default_seeds = list(data.get("seeds", [42]))

    representations = {}
    for table in data.get("representations", []):
        if "name" not in table or "builder" not in table:
            raise ConfigError(f"{path.name}: every [[representations]] entry needs name and builder")
        if table["name"] in representations:
            raise ConfigError(f"{path.name}: two representations are called {table['name']}")
        representations[table["name"]] = Representation(
            name=table["name"], builder=get_component(table["builder"], "representation", study),
            params=fill_params(dict(table.get("params", {})), local))

    cells = []
    for table in data.get("cells", []):
        for key in ("name", "model"):
            if key not in table:
                raise ConfigError(f"{path.name}: a [[cells]] entry has no {key}")
        cells.append(Cell(
            name=table["name"], role=table.get("role", "candidate"),
            seeds=list(table.get("seeds", default_seeds)),
            model=get_component(table["model"], "model", study),
            inputs=list(table.get("inputs", [])), params=fill_params(dict(table.get("params", {})), local),
            note=table.get("note", "")))
    for table in data.get("imports", []):
        for key in ("name", "runs"):
            if key not in table:
                raise ConfigError(f"{path.name}: an [[imports]] entry has no {key}")
        runs = table["runs"]
        cells.append(Cell(
            name=table["name"], role=table.get("role", "reference"),
            seeds=list(table.get("seeds", default_seeds)),
            imported=fill(runs.replace("{seed}", "\0seed\0"), local).replace("\0seed\0", "{seed}"),
            note=table.get("note", "")))

    # One line chooses the features of the whole experiment: every component that reads feature specs gets it.
    spec = data.get("feature_spec")
    if spec:
        for component, params in [(rep.builder, rep.params) for rep in representations.values()] + \
                [(cell.model, cell.params) for cell in cells if not cell.is_import]:
            if component.section.get("feature_spec"):
                params.setdefault("feature_spec", spec)

    return Experiment(
        name=data.get("name") or path.stem, path=path, description=data.get("description", ""),
        dataset=dataset, phase=data.get("phase", "selection"), filter=dict(data.get("filter", {})),
        representations=representations, cells=cells, rule={**DEFAULT_RULE, **data.get("rule", {})},
        expect=dict(data.get("expect", {})), device=data.get("device", "auto"), study=study,
        split=dict(data.get("split", {})))
