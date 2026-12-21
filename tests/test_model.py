"""Model output against the original BASFOR, and independence of repeated calls."""

import platform
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from conftest import site_run

import adbasfor
from adbasfor.schema import NOUT
from adbasfor.sites import SETTINGS, SITES

ROOT = Path(__file__).parent.parent


@pytest.fixture(scope="session")
def reference_libraries() -> None:
    """Both variants compiled by gfortran, for the original R scripts."""
    if not (shutil.which("Rscript") and shutil.which("gfortran")):
        pytest.skip("needs gfortran and R; run this in the dev container")
    # Windows runners may have both, but the reference build is a shell script.
    if sys.platform == "win32":
        pytest.skip("the reference build runs on Linux and macOS only")
    subprocess.run([ROOT / "native/build_reference.sh"], check=True, capture_output=True)


def reference_rtol(name: str) -> float:
    """On arm64, flang and gfortran round differently, and the deciduous phenology amplifies that: up
    to 2.3e-4 relative after decades, also without Enzyme. On x86-64 every site agrees to 1e-8."""
    if SETTINGS[name].variant == "deciduous" and platform.machine() in ("aarch64", "arm64"):
        return 1e-3
    return 1e-8


@pytest.mark.parametrize("name", SITES)
def test_output_matches_the_original_model(name, reference_libraries, tmp_path):
    """The original R setup of each site, with BASFOR compiled by gfortran."""
    path = tmp_path / "output.csv"
    command = ["Rscript", "native/run_reference.R", name, path]
    subprocess.run(command, cwd=ROOT, check=True, capture_output=True)
    expected = np.loadtxt(path, delimiter=",")
    np.testing.assert_allclose(site_run(name).run(), expected, rtol=reference_rtol(name), atol=1e-10)


def test_variants_differ():
    """Guards against both variants resolving to the same library or module state."""
    inputs = site_run("DECIDUOUS-1").inputs
    coniferous = adbasfor.run(**inputs, variant="coniferous")
    deciduous = adbasfor.run(**inputs, variant="deciduous")
    assert not np.array_equal(coniferous, deciduous)


def test_unknown_variant_is_rejected(arrays):
    with pytest.raises(ValueError, match="variant"):
        adbasfor.run(**arrays, variant="evergreen")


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


def test_concurrent_runs_are_independent(site):
    """The libraries keep Fortran module state; calls from several threads must not share it."""
    scales = [1.0, 1.05, 0.95, 1.1]

    def run(scale):
        return site.run(params=site.inputs["params"] * scale)

    expected = [run(scale) for scale in scales]
    with ThreadPoolExecutor(len(scales)) as pool:
        for output, reference in zip(pool.map(run, scales), expected, strict=True):
            np.testing.assert_array_equal(output, reference)
