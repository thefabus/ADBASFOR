import os
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import pytest

import adbasfor
from adbasfor import Variant
from adbasfor.sites import Site, load_site

BASFOR = Path(__file__).parent.parent / "basfor"

# One site per variant, for the tests that run per variant rather than per site.
SITE_OF_VARIANT: dict[Variant, str] = {"coniferous": "CONIFEROUS-1", "deciduous": "DECIDUOUS-1"}

SHORT_DAYS = 400  # long enough to cross a year boundary, short enough to run in milliseconds

# JAX makes every array float32 unless x64 is enabled; the tests compare with float64 results. Read
# when jax is first imported, which no test module does before this.
os.environ["JAX_ENABLE_X64"] = "true"


@cache
def cached_site(name: str) -> Site:
    return load_site(name, BASFOR)


@dataclass(frozen=True)
class SiteRun:
    """An example site as float64 arrays, run through the NumPy interface."""

    name: str
    variant: Variant
    inputs: dict[str, np.ndarray]  # params, then the five drivers

    @property
    def ndays(self) -> int:
        return len(self.inputs["weather"])

    def run(self, **changed: np.ndarray) -> np.ndarray:
        return adbasfor.run(**{**self.inputs, **changed}, variant=self.variant)

    def gradient(self, output_weights: np.ndarray) -> dict[str, np.ndarray]:
        """Gradient of sum(output_weights * output) with respect to every input."""
        return adbasfor.vjp(grad_output=output_weights, **self.inputs, variant=self.variant)


@cache
def site_run(name: str) -> SiteRun:
    site = cached_site(name)
    return SiteRun(site.name, site.variant, {"params": site.params, **site.drivers})


@pytest.fixture(scope="session", params=SITE_OF_VARIANT.values(), ids=SITE_OF_VARIANT.keys())
def site(request) -> SiteRun:
    """The site of each variant in turn."""
    return site_run(request.param)


@pytest.fixture
def arrays() -> dict[str, np.ndarray]:
    """Fresh float64 arrays of the first SHORT_DAYS days of CONIFEROUS-1: `adbasfor.run(**arrays, ...)`."""
    inputs = site_run("CONIFEROUS-1").inputs
    return {name: x[:SHORT_DAYS].copy() if name == "weather" else x.copy() for name, x in inputs.items()}


@pytest.fixture
def param_sets(arrays) -> np.ndarray:
    """A batch of three parameter sets of CONIFEROUS-1, shape (3, 59), for the drivers in `arrays`."""
    return np.stack([arrays["params"] * scale for scale in (1.0, 1.05, 0.95)])
