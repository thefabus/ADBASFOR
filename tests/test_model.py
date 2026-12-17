"""Model output against the original BASFOR, and independence of repeated calls."""

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from adbasfor.general import NOUT

ROOT = Path(__file__).parent.parent


@pytest.fixture(scope="session")
def original_output() -> np.ndarray:
    """Output of the original R example, with BASFOR compiled by gfortran."""
    if not (shutil.which("Rscript") and shutil.which("gfortran")):
        pytest.skip("needs gfortran and R; run this in the dev container")
    subprocess.run([ROOT / "native/build_reference.sh"], check=True, capture_output=True)
    subprocess.run(["Rscript", "native/run_reference.R"], cwd=ROOT, check=True, capture_output=True)
    return np.loadtxt(ROOT / "output_R.csv", delimiter=",")


def test_output_matches_the_original_model(site, original_output):
    np.testing.assert_allclose(site.run(), original_output, rtol=1e-8, atol=1e-10)


def test_repeated_runs_are_independent(site):
    first = site.run()
    site.run(params=site.inputs["params"] * 1.1)
    np.testing.assert_array_equal(site.run(), first)


def test_repeated_gradients_are_independent(site):
    weights = np.full((site.ndays, NOUT), 1e-3)
    first = site.gradient(weights)
    site.gradient(weights * 2)
    second = site.gradient(weights)
    for name in first:
        np.testing.assert_array_equal(second[name], first[name], err_msg=name)
