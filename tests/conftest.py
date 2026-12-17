from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import pytest
import torch

from adbasfor import ADBASFOR, Variant
from adbasfor.sites import Site, load_site

BASFOR = Path(__file__).parent.parent / "basfor"

# One site per variant, for the tests that run per variant rather than per site.
SITE_OF_VARIANT: dict[Variant, str] = {"coniferous": "CONIFEROUS-1", "deciduous": "DECIDUOUS-1"}

SHORT_DAYS = 400  # long enough to cross a year boundary, short enough to run in milliseconds


@cache
def cached_site(name: str) -> Site:
    return load_site(name, BASFOR)


@dataclass(frozen=True)
class SiteRun:
    """An example site as float64 arrays, run through the public interface."""

    name: str
    variant: Variant
    inputs: dict[str, np.ndarray]  # params, then the five drivers

    @property
    def ndays(self) -> int:
        return len(self.inputs["weather"])

    def _run(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        return ADBASFOR(self.variant)(**inputs)

    def run(self, **changed: np.ndarray) -> np.ndarray:
        inputs = {name: torch.from_numpy(x) for name, x in {**self.inputs, **changed}.items()}
        return self._run(inputs).numpy()

    def gradient(self, output_weights: np.ndarray) -> dict[str, np.ndarray]:
        """Gradient of sum(output_weights * output) with respect to every input."""
        inputs = {name: torch.tensor(x, requires_grad=True) for name, x in self.inputs.items()}
        (self._run(inputs) * torch.from_numpy(output_weights)).sum().backward()
        return {name: x.grad.numpy() for name, x in inputs.items()}


@cache
def site_run(name: str) -> SiteRun:
    site = cached_site(name)
    inputs = {"params": site.params, **site.drivers}
    return SiteRun(site.name, site.variant, {name: x.numpy().copy() for name, x in inputs.items()})


@pytest.fixture(scope="session", params=SITE_OF_VARIANT.values(), ids=SITE_OF_VARIANT.keys())
def site(request) -> SiteRun:
    """The site of each variant in turn."""
    return site_run(request.param)


@pytest.fixture
def inputs() -> dict[str, torch.Tensor]:
    """Fresh float64 tensors of the first SHORT_DAYS days of CONIFEROUS-1: `model(**inputs)`."""
    site = cached_site("CONIFEROUS-1")
    drivers = {**site.drivers, "weather": site.drivers["weather"][:SHORT_DAYS]}
    return {name: x.clone() for name, x in {"params": site.params, **drivers}.items()}


@pytest.fixture(scope="session")
def model() -> ADBASFOR:
    return ADBASFOR("coniferous")
