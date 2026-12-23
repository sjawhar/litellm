from pathlib import Path
from shutil import copyfile
from subprocess import CompletedProcess, run
from sys import executable
from typing import Final

import pytest

CHECKER: Final = Path("tests/documentation_tests/test_circular_imports.py")
REPO: Final = Path(__file__).resolve().parents[2]


@pytest.fixture
def package_tree(tmp_path: Path) -> Path:
    checker: Final = tmp_path / CHECKER
    checker.parent.mkdir(parents=True)
    copyfile(REPO / CHECKER, checker)
    (tmp_path / "litellm").mkdir()
    return tmp_path


def run_gate(tree: Path, cwd: str) -> CompletedProcess[str]:
    return run((executable, str(tree / CHECKER)), cwd=tree / cwd, capture_output=True, text=True, timeout=10)


@pytest.mark.parametrize("cwd", (".", "litellm"))
def test_annotations_are_diagnostic_only(package_tree: Path, cwd: str) -> None:
    package: Final = package_tree / "litellm"
    (package / "__init__.py").write_text("from .model import ModelResponse\n")
    (package / "model.py").write_text(
        'class ModelResponse:\n    pass\n\ndef keep(value: "litellm.ModelResponse"):\n    return value\n'
    )

    result: Final = run_gate(package_tree, cwd)

    assert result.returncode == 0, result.stderr
    assert "./litellm/model.py:4 - 'litellm.ModelResponse'" in result.stdout


@pytest.mark.parametrize("cwd", (".", "litellm"))
def test_rejects_an_empty_scan(package_tree: Path, cwd: str) -> None:
    result: Final = run_gate(package_tree, cwd)

    assert result.returncode != 0
    assert "No Python files scanned" in result.stderr
