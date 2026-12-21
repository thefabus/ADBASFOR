"""The package without the optional frameworks."""

import subprocess
import sys

import pytest


def python(code: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)


def test_numpy_interface_imports_no_framework():
    result = python("import sys, adbasfor.sites; print(sorted({'torch', 'jax'} & set(sys.modules)))")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


@pytest.mark.parametrize("framework", ["torch", "jax"])
def test_front_end_without_its_framework_names_the_extra(framework):
    # A None entry in sys.modules makes `import <framework>` raise ImportError, as if not installed.
    result = python(f"import sys; sys.modules[{framework!r}] = None; import adbasfor.{framework}")
    assert result.returncode != 0
    assert f'pip install "adbasfor[{framework}]"' in result.stderr
