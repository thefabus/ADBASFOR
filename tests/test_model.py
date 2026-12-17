"""Model output against the original BASFOR, and independence of repeated calls."""

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import site_run

from adbasfor import ADBASFOR
from adbasfor.general import NOUT
from adbasfor.sites import SITES

ROOT = Path(__file__).parent.parent


@pytest.fixture(scope="session")
def reference_libraries() -> None:
    """Both variants compiled by gfortran, for the original R scripts."""
    if not (shutil.which("Rscript") and shutil.which("gfortran")):
        pytest.skip("needs gfortran and R; run this in the dev container")
    subprocess.run([ROOT / "native/build_reference.sh"], check=True, capture_output=True)


@pytest.mark.parametrize("name", SITES)
def test_output_matches_the_original_model(name, reference_libraries, tmp_path):
    """The original R setup of each site, with BASFOR compiled by gfortran."""
    path = tmp_path / "output.csv"
    command = ["Rscript", "native/run_reference.R", name, path]
    subprocess.run(command, cwd=ROOT, check=True, capture_output=True)
    np.testing.assert_allclose(site_run(name).run(), np.loadtxt(path, delimiter=","), rtol=1e-8, atol=1e-10)


def test_variants_differ():
    """Guards against both variants resolving to the same library or module state."""
    coniferous = ADBASFOR("coniferous")
    deciduous = ADBASFOR("deciduous")
    site = site_run("DECIDUOUS-1")
    inputs = [torch.tensor(x) for x in site.inputs.values()]
    ndays = torch.tensor(site.ndays)
    assert not torch.equal(coniferous(*inputs, ndays), deciduous(*inputs, ndays))


def test_unknown_variant_is_rejected():
    with pytest.raises(ValueError, match="variant"):
        ADBASFOR("evergreen")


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
