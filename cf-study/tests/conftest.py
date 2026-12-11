import os
import subprocess
import sys
from pathlib import Path

import pytest

from cfstudy.config import STUDY, Local

TEMPLATE_MODEL = STUDY / "models" / "_template"
TOY_INSTANCES = STUDY / "datasets" / "_toy" / "instances.jsonl"


@pytest.fixture(scope="session")
def toy_run(tmp_path_factory) -> Path:
    """The toy model trained into a temporary run folder."""
    out = tmp_path_factory.mktemp("toy-run")
    subprocess.run([sys.executable, "train.py", "--out", str(out)], cwd=TEMPLATE_MODEL, check=True,
                   capture_output=True)
    return out


@pytest.fixture
def current_local() -> Local:
    """Settings that run the templates with the test interpreter, so no environment has to be built."""
    return Local({"components": {
        "models/_template": {"manager": "current"},
        "explainers/_template": {"manager": "current"},
    }})


def serve_command(api: Path, run: Path, instances: Path = TOY_INSTANCES) -> list[str]:
    return [sys.executable, "-m", "cfstudy.protocol", "serve", "--api", str(api), "--run", str(run),
            "--instances", str(instances)]


def protocol_env() -> dict:
    return {"PYTHONPATH": str(STUDY), "PATH": os.environ.get("PATH", "")}
