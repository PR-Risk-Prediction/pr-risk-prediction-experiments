"""Code that runs inside component environments must work on old interpreters."""

import ast
import sys

import pytest

from cfstudy.config import STUDY

OLD_PYTHON = (3, 7)
RUNS_IN_COMPONENTS = [
    STUDY / "cfstudy" / "__init__.py",
    STUDY / "cfstudy" / "protocol.py",
    STUDY / "models" / "_template" / "api.py",
    STUDY / "models" / "_template" / "train.py",
    STUDY / "explainers" / "_template" / "explain.py",
]


@pytest.mark.parametrize("path", RUNS_IN_COMPONENTS, ids=lambda p: p.relative_to(STUDY).as_posix())
def test_parses_as_old_python(path):
    ast.parse(path.read_text(encoding="utf-8"), filename=str(path), feature_version=OLD_PYTHON)


def test_protocol_uses_only_the_standard_library():
    tree = ast.parse((STUDY / "cfstudy" / "protocol.py").read_text(encoding="utf-8"))
    modules = {alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import)
               for alias in node.names}
    modules |= {node.module.split(".")[0] for node in ast.walk(tree)
                if isinstance(node, ast.ImportFrom) and node.module}
    assert modules <= set(sys.stdlib_module_names), modules - set(sys.stdlib_module_names)


def test_package_init_imports_nothing():
    tree = ast.parse((STUDY / "cfstudy" / "__init__.py").read_text(encoding="utf-8"))
    assert not [node for node in ast.walk(tree) if isinstance(node, ast.Import | ast.ImportFrom)]
