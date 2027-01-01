"""Settings: local.toml (this machine), component.toml (each component) and experiment files."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

STUDY = Path(__file__).resolve().parents[1]          # cf-study/
REPO = STUDY.parent
FOLDERS = {"model": "models", "explainer": "explainers", "dataset": "datasets"}
KINDS = {folder: kind for kind, folder in FOLDERS.items()}
MANAGERS = ("venv", "conda", "external", "current")
COUPLINGS = ("protocol", "in-process")
ENV_KEYS = {"manager", "python", "requirements", "file", "java"}
SECTION_KEYS = {
    "model": {"api", "serve", "views"},
    "explainer": {"entry", "view", "coupling"},
    "dataset": {"instances", "prepare"},
}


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
    """local.toml at the repository root. Every setting is optional."""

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
    def envs_root(self) -> Path:
        return self.path("envs") or self.root / ".envs"

    @property
    def conda(self) -> str:
        return self.data.get("tools", {}).get("conda", "conda")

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
        """The [components."<ref>"] table, for example [components."models/pr-hetero-gnn"]."""
        return self.data.get("components", {}).get(ref, {})


def load_local(path: Path | None = None) -> Local:
    path = path or REPO / "local.toml"
    if not path.is_file():
        return Local()
    return Local(read_toml(path), root=path.parent.resolve(), source=path)


# --------------------------------------------------------------------------- components
@dataclass
class Component:
    kind: str           # model, explainer or dataset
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

    def file(self, relative: str) -> Path:
        return (self.dir / relative).resolve()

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
        if self.kind == "model":
            if bool(section.get("api")) == bool(section.get("serve")):
                found.append("[model] needs exactly one of api (an api.py) or serve (a command)")
            elif section.get("api") and not self.file(section["api"]).is_file():
                found.append(f"[model] api file {section['api']} does not exist")
            views = section.get("views")
            if not (isinstance(views, list) and views and all(isinstance(v, str) for v in views)):
                found.append("[model] views must be a non-empty list of view names")
        elif self.kind == "explainer":
            entry = section.get("entry")
            if not (isinstance(entry, list) and entry and all(isinstance(a, str) for a in entry)):
                found.append('[explainer] entry must be a command as a list, for example ["python", "explain.py"]')
            if not isinstance(section.get("view"), str):
                found.append("[explainer] view must name the one view the method edits")
            if section.get("coupling", "protocol") not in COUPLINGS:
                found.append(f"[explainer] coupling must be one of {COUPLINGS}")
        elif self.kind == "dataset" and not isinstance(section.get("instances"), str):
            found.append("[dataset] instances must be the path of instances.jsonl, relative to cf-study/")
        return found


def load_component(directory: Path) -> Component:
    directory = Path(directory).resolve()
    kind = KINDS.get(directory.parent.name)
    if kind is None:
        raise ConfigError(f"{directory} is not inside models/, explainers/ or datasets/")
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
        raise ConfigError(f"no {kind or 'component'} called {ref} (python -m cfstudy list shows them)")
    raise ConfigError(f"{ref} is ambiguous: {', '.join(c.ref for c in matches)}. Use the full reference.")


# --------------------------------------------------------------------------- experiments
@dataclass
class Pair:
    name: str
    model: Component
    explainer: Component
    run: Path | None            # the trained model folder
    params: dict                # for the explainer
    options: dict               # for the model
    coupling: str
    where: dict = field(default_factory=dict)      # only the instances with these fields, as in [select]

    def problems(self) -> list[str]:
        found = []
        view = self.explainer.section.get("view")
        if view not in self.model.section.get("views", []):
            found.append(f"{self.name}: {self.explainer.ref} edits the {view!r} view, which "
                         f"{self.model.ref} does not offer ({self.model.section.get('views', [])})")
        if self.coupling not in COUPLINGS:
            found.append(f"{self.name}: coupling must be one of {COUPLINGS}")
        if self.coupling == "in-process" and not self.model.section.get("api"):
            found.append(f"{self.name}: in-process coupling needs a model with an api.py")
        return found


@dataclass
class Experiment:
    name: str
    path: Path
    dataset: Component
    keys: list[str] | None
    split: str | None
    limit: int | None
    pairs: list[Pair]
    where: dict = field(default_factory=dict)      # fields an instance must have, for example project = "kafka"

    def problems(self) -> list[str]:
        found = [p for pair in self.pairs for p in pair.problems()]
        names = [pair.name for pair in self.pairs]
        if len(names) != len(set(names)):
            found.append("two pairs have the same name. Give one of them name = ...")
        if not self.pairs:
            found.append("no [[pairs]]")
        return found


def expand_paths(value: str, local: Local | None) -> str:
    """Fill {name} placeholders with local.toml [paths] entries, so a committed file names no person's folders."""
    if "{" not in value:
        return value
    paths = {name: str(local.path(name)) for name in (local.data.get("paths", {}) if local else {})}
    try:
        return value.format(**paths)
    except KeyError as exc:
        raise ConfigError(f"{value!r} uses {{{exc.args[0]}}}, which is not under [paths] in local.toml") from None


def load_experiment(path: Path, study: Path | None = None, local: Local | None = None) -> Experiment:
    """An experiment file. Each pair's run is relative to cf-study/, or uses a {name} from local.toml [paths]."""
    study = study or STUDY
    path = Path(path).resolve()
    data = read_toml(path)
    if "dataset" not in data:
        raise ConfigError(f"{path}: dataset = <name> is missing")
    dataset = get_component(data["dataset"], "dataset", study)
    select = data.get("select", {})
    pairs = []
    for table in data.get("pairs", []):
        for key in ("model", "explainer"):
            if key not in table:
                raise ConfigError(f"{path}: a [[pairs]] entry has no {key}")
        model = get_component(table["model"], "model", study)
        explainer = get_component(table["explainer"], "explainer", study)
        pairs.append(Pair(
            name=table.get("name") or f"{model.name}__{explainer.name}",
            model=model,
            explainer=explainer,
            run=(study / expand_paths(table["run"], local)).resolve() if table.get("run") else None,
            params=dict(table.get("params", {})),
            options=dict(table.get("options", {})),
            coupling=table.get("coupling") or explainer.section.get("coupling", "protocol"),
            where=dict(table.get("where", {})),
        ))
    return Experiment(
        name=data.get("name") or path.stem, path=path, dataset=dataset,
        keys=select.get("keys"), split=select.get("split"), limit=select.get("limit"), pairs=pairs,
        where=dict(select.get("where", {})),
    )
