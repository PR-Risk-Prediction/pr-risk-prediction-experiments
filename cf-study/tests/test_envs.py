import os
import sys

import pytest

from cfstudy import envs
from cfstudy.config import STUDY, Component, ConfigError, Local


def component(tmp_path, env, kind="model"):
    folder = tmp_path / "models" / "x"
    folder.mkdir(parents=True, exist_ok=True)
    return Component(kind, "x", folder, {"env": env, "model": {"api": "api.py", "views": ["v"]}})


def test_the_manager_comes_from_local_then_component_then_default(tmp_path):
    assert envs.manager_of(component(tmp_path, {}), Local()) == "current"
    assert envs.manager_of(component(tmp_path, {"python": "3.8"}), Local()) == "venv"
    local = Local({"components": {"models/x": {"manager": "external"}}})
    assert envs.manager_of(component(tmp_path, {"manager": "conda"}), local) == "external"


def test_a_current_launch_sees_cfstudy_its_folder_and_the_main_repository(tmp_path):
    c = component(tmp_path, {})
    launch = envs.launch(c, Local({"paths": {"pr_risk_main": str(tmp_path / "main")}, "env_vars": {"A": "1"}}))
    assert launch.python == sys.executable
    assert launch.env["PYTHONPATH"].split(os.pathsep)[:2] == [str(STUDY), str(c.dir)]
    assert launch.env["PRRISK_MAIN"] == str(tmp_path / "main") and launch.env["A"] == "1"
    assert launch.command(["python", "x.py"]) == [sys.executable, "x.py"]
    assert launch.command(["java", "-jar", "x.jar"]) == ["java", "-jar", "x.jar"]


def test_a_venv_launch_uses_the_prefix_and_asks_for_creation_when_missing(tmp_path):
    c = component(tmp_path, {"manager": "venv"})
    local = Local({"paths": {"envs": str(tmp_path / "envs")}})
    with pytest.raises(ConfigError, match="env create models/x"):
        envs.launch(c, local)
    python = envs.env_python("venv", tmp_path / "envs" / "model-x")
    python.parent.mkdir(parents=True)
    python.touch()
    launch = envs.launch(c, local)
    assert launch.python == str(python)
    assert launch.env["PATH"].split(os.pathsep)[0] == str(python.parent)


def test_java_comes_from_the_conda_environment_or_from_local(tmp_path):
    prefix = tmp_path / "envs" / "model-x"
    python = envs.env_python("conda", prefix)
    python.parent.mkdir(parents=True)
    python.touch()
    c = component(tmp_path, {"manager": "conda", "file": "environment.yml", "java": "11"})
    local = Local({"paths": {"envs": str(tmp_path / "envs")}})
    with pytest.raises(ConfigError, match='needs Java 11'):
        envs.launch(c, local)
    local.data["java"] = {"11": str(tmp_path / "jdk11")}
    assert envs.launch(c, local).env["JAVA_HOME"] == str(tmp_path / "jdk11")
    home = prefix / ("Library" if envs.WINDOWS else "lib/jvm")
    (home / "bin").mkdir(parents=True)
    (home / "bin" / ("java.exe" if envs.WINDOWS else "java")).touch()
    launch = envs.launch(c, local)
    assert launch.env["JAVA_HOME"] == str(home)                 # the environment's own JDK wins
    assert launch.env["PATH"].split(os.pathsep)[0] == str(home / "bin")


def test_an_external_environment_must_be_named_in_local(tmp_path):
    c = component(tmp_path, {"manager": "external"})
    with pytest.raises(ConfigError, match='components."models/x"'):
        envs.launch(c, Local())
    assert envs.launch(c, Local({"components": {"models/x": {"python": sys.executable}}})).python == sys.executable


def test_venv_steps_pick_the_interpreter_and_skip_empty_requirements(tmp_path):
    running = f"{sys.version_info.major}.{sys.version_info.minor}"
    c = component(tmp_path, {"manager": "venv", "python": running, "requirements": "req.txt"})
    (c.dir / "req.txt").write_text("# nothing yet\n")
    local = Local({"paths": {"envs": str(tmp_path / "envs")}})
    assert envs.create_steps(c, local) == [[sys.executable, "-m", "venv", str(tmp_path / "envs" / "model-x")]]
    (c.dir / "req.txt").write_text("numpy==1.26.4\n")
    assert envs.create_steps(c, local)[-1][-3:] == ["install", "-r", str(c.dir / "req.txt")]
    c.data["env"]["python"] = "3.6"
    with pytest.raises(ConfigError, match='"3.6" = '):
        envs.create_steps(c, local)


def test_conda_steps_follow_the_tool(tmp_path, monkeypatch):
    monkeypatch.setattr(envs.shutil, "which", lambda exe: exe)
    c = component(tmp_path, {"manager": "conda", "file": "environment.yml"})
    prefix = str(tmp_path / "envs" / "model-x")
    local = Local({"paths": {"envs": str(tmp_path / "envs")}, "tools": {"conda": "micromamba"}})
    assert envs.create_steps(c, local)[0][:4] == ["micromamba", "create", "-y", "-p"]
    local.data["tools"]["conda"] = "mamba"
    assert envs.create_steps(c, local)[0][:5] == ["mamba", "env", "create", "-p", prefix]
