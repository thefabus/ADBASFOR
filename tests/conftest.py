from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import pytest

from adbasfor.call import call_BASFOR_C, call_dBASFOR_C
from adbasfor.general import Variant
from adbasfor.sites import load_site

BASFOR = Path(__file__).parent.parent / "basfor"

# One site per variant, for the tests that run per variant rather than per site.
SITE_OF_VARIANT: dict[Variant, str] = {"coniferous": "CONIFEROUS-1", "deciduous": "DECIDUOUS-1"}


@dataclass(frozen=True)
class SiteRun:
    """An example site, with helpers to run the compiled model of its variant."""

    name: str
    variant: Variant
    inputs: dict[str, np.ndarray]
    ndays: int
    parameter_names: list[str]

    def run(self, **changed: np.ndarray) -> np.ndarray:
        return call_BASFOR_C(**{**self.inputs, **changed}, ndays=self.ndays, variant=self.variant)

    def gradient(self, output_weights: np.ndarray) -> dict[str, np.ndarray]:
        """Gradient of sum(output_weights * output) with respect to every input."""
        gradients = call_dBASFOR_C(**self.inputs, ndays=self.ndays, y=output_weights, variant=self.variant)
        gradients = dict(zip(self.inputs, gradients, strict=True))
        # BASFOR always takes 100 parameters; the unused ones are padding.
        gradients["params"] = gradients["params"][: len(self.parameter_names)]
        return gradients


@cache
def site_run(name: str) -> SiteRun:
    site = load_site(name, BASFOR)
    return SiteRun(site.name, site.variant, site.inputs, site.ndays, site.parameter_names)


@pytest.fixture(scope="session", params=SITE_OF_VARIANT.values(), ids=SITE_OF_VARIANT.keys())
def site(request) -> SiteRun:
    """The site of each variant in turn."""
    return site_run(request.param)
