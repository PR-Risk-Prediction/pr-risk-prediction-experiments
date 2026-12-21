"""Component environments: create them, and work out how to start a process inside one.

Copied from cf-study/cfstudy/envs.py (commit 5a9e5b5) so that the two areas stay independent. The
differences: component settings come from [model-study.components] in local.toml, environments are named
ms-<kind>-<name> so they never collide with cf-study's, and a process gets this area's kit on its path.

Managers (cf-study/docs/environments.md explains them):

    venv      python -m venv with the interpreter for the component's Python version, then pip
    conda     conda, mamba or micromamba with the component's environment.yml, which can pin a JDK too
    external  an interpreter that already exists, named in local.toml (for example PR_Risk_Main's .venv)
    current   the interpreter running modelstudy, for components that need only the standard library
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from modelstudy.config import KIT, MANAGERS, STUDY, Component, ConfigError, Local

WINDOWS = os.name == "nt"
# Variables of whatever environment started modelstudy. A component's process must not inherit them.
FOREIGN_VARS = ("VIRTUAL_ENV", "CONDA_PREFIX", "CONDA_DEFAULT_ENV", "CONDA_SHLVL", "PYTHONHOME", "JAVA_HOME")


def child_env(add=None, unset=FOREIGN_VARS) -> dict[str, str]:
    """This process's environment without another environment's variables, plus the given ones."""
    env = dict(os.environ)
    for name in unset:
        env.pop(name, None)
    env.update(add or {})
    return env


@dataclass
class Launch:
    """How to start a process inside a component's environment."""

    manager: str
    python: str
    env: dict[str, str] = field(default_factory=dict)   # PATH and PYTHONPATH are complete values
    prefix: Path | None = None

    def command(self, argv: list[str]) -> list[str]:
        """argv with a leading "python" replaced by this environment's interpreter."""
        return [self.python, *argv[1:]] if argv and argv[0] == "python" else list(argv)


def manager_of(component: Component, local: Local) -> str:
    name = (local.component(component.ref).get("manager") or component.env.get("manager")
            or ("venv" if component.env else "current"))
    if name not in MANAGERS:
        raise ConfigError(f"{component.ref}: manager must be one of {MANAGERS}, not {name!r}")
    return name


def prefix_of(component: Component, local: Local) -> Path:
    return local.envs_root / f"ms-{component.kind}-{component.name}"


def env_python(manager: str, prefix: Path) -> Path:
    if manager == "conda":
        return prefix / "python.exe" if WINDOWS else prefix / "bin" / "python"
    return prefix / "Scripts" / "python.exe" if WINDOWS else prefix / "bin" / "python"


def path_dirs(manager: str, prefix: Path) -> list[Path]:
    """The folders conda or venv activation would put first on PATH."""
    if manager == "conda" and WINDOWS:
        library = prefix / "Library"
        return [prefix, library / "mingw-w64" / "bin", library / "usr" / "bin", library / "bin",
                prefix / "Scripts", prefix / "bin"]
    if manager == "venv" and WINDOWS:
        return [prefix / "Scripts"]
    return [prefix / "bin"]


def conda_java_home(prefix: Path) -> Path | None:
    """The JDK a conda environment holds (conda-forge openjdk), if any."""
    java = "java.exe" if WINDOWS else "java"
    for home in (prefix / "lib" / "jvm", prefix / "Library"):
        if (home / "bin" / java).is_file():
            return home
    return None


def launch(component: Component, local: Local, extra_paths: tuple[Path, ...] = ()) -> Launch:
    """The interpreter and variables for a process in this component's environment."""
    manager = manager_of(component, local)
    prefix = None
    if manager == "current":
        python, dirs = sys.executable, []
    elif manager == "external":
        python = local.component(component.ref).get("python")
        if not python:
            raise ConfigError(
                f"{component.ref} runs in an environment that already exists. Name its interpreter in "
                f'local.toml:\n  [model-study.components."{component.ref}"]\n  python = "<path to python>"')
        python = str(local.resolve(python))
        if not Path(python).is_file():
            raise ConfigError(f"{component.ref}: the interpreter {python} (local.toml) does not exist")
        dirs = [Path(python).parent]
    else:
        prefix = prefix_of(component, local)
        python = str(env_python(manager, prefix))
        if not Path(python).is_file():
            raise ConfigError(f"the environment of {component.ref} does not exist yet. "
                              f"Create it with: python -m modelstudy env create {component.ref}")
        dirs = path_dirs(manager, prefix)

    env = {}
    java_home = conda_java_home(prefix) if manager == "conda" else None
    wanted = component.env.get("java")
    if wanted and java_home is None:
        java_home = local.java_home(str(wanted))
        if not java_home:
            raise ConfigError(f'{component.ref} needs Java {wanted}. Name a JDK for it in local.toml:\n'
                              f'  [java]\n  "{wanted}" = "<JDK folder>"')
    if java_home:
        env["JAVA_HOME"] = str(java_home)
        dirs = [Path(java_home) / "bin", *dirs]
    env["PATH"] = os.pathsep.join([*map(str, dirs), os.environ.get("PATH", "")])
    # Replaces any PYTHONPATH from outside on purpose: a component sees the kit and its own folder only.
    env["PYTHONPATH"] = os.pathsep.join([str(KIT), str(component.dir), *map(str, extra_paths)])
    env["PYTHONNOUSERSITE"] = "1"
    joern = local.tool("joern")
    if joern:
        env["JOERN_HOME"] = joern
    env["MODELSTUDY_ROOT"] = str(STUDY)
    main_repo = local.path("pr_risk_main")
    if main_repo:
        env["PRRISK_MAIN"] = str(main_repo)
    env.update(local.env_vars)
    env.update({name: str(value) for name, value in local.component(component.ref).get("env_vars", {}).items()})
    return Launch(manager, python, env, prefix)


def _interpreter(version: str, local: Local) -> str:
    """The base interpreter for a venv of this Python version."""
    running = ".".join(map(str, sys.version_info[:len(version.split("."))])) if version else ""
    if not version or running == version:
        return sys.executable
    path = local.python(version)
    if not path:
        raise ConfigError(f'no Python {version} is configured. Add it to local.toml:\n'
                          f'  [python]\n  "{version}" = "<path to a Python {version} interpreter>"')
    if not Path(path).is_file():
        raise ConfigError(f"Python {version} in local.toml does not exist: {path}")
    return path


def _has_requirements(path: Path) -> bool:
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    return any(line.strip() and not line.strip().startswith("#") for line in lines)


def create_steps(component: Component, local: Local) -> list[list[str]]:
    """The commands that create this component's environment."""
    manager = manager_of(component, local)
    if manager in ("external", "current"):
        raise ConfigError(f"{component.ref} uses the {manager} manager, so there is nothing to create")
    prefix = prefix_of(component, local)
    if prefix.exists():
        raise ConfigError(f"{prefix} exists already. Delete that folder to build the environment again.")
    if manager == "venv":
        steps = [[_interpreter(str(component.env.get("python", "")), local), "-m", "venv", str(prefix)]]
        requirements = component.env.get("requirements")
        if requirements and _has_requirements(component.file(requirements)):
            python = str(env_python("venv", prefix))
            steps.append([python, "-m", "pip", "install", "--upgrade", "pip"])
            steps.append([python, "-m", "pip", "install", "-r", str(component.file(requirements))])
        return steps
    exe = local.conda
    if shutil.which(exe) is None:
        raise ConfigError(f"{exe} was not found. Install conda, mamba or micromamba, or set [tools] conda "
                          "in local.toml to its full path.")
    spec = str(component.file(component.env["file"]))
    if "micromamba" in Path(exe).name.lower():
        return [[exe, "create", "-y", "-p", str(prefix), "-f", spec]]
    return [[exe, "env", "create", "-p", str(prefix), "-f", spec]]


def create(component: Component, local: Local, dry_run: bool = False, echo=print) -> list[list[str]]:
    steps = create_steps(component, local)
    for step in steps:
        echo("$ " + " ".join(step))
        if dry_run:
            continue
        code = subprocess.run(step, env=child_env()).returncode
        if code:
            raise ConfigError(f"this step failed with exit code {code}: {' '.join(step)}")
    return steps


def status(component: Component, local: Local) -> str:
    """A short state for listings: ready, not created, or what is missing."""
    try:
        launch(component, local)
        return "ready"
    except ConfigError as exc:
        text = str(exc)
        return "not created" if "does not exist yet" in text else text.splitlines()[0]
