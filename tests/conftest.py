from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from adbasfor.call import call_BASFOR_C, call_dBASFOR_C
from adbasfor.sites import load_coniferous_1

BASFOR = Path(__file__).parent.parent / "basfor"


@dataclass(frozen=True)
class SiteRun:
    """The example site CONIFEROUS-1, with helpers to run the compiled model."""

    inputs: dict[str, np.ndarray]
    ndays: int
    parameter_names: list[str]

    def run(self, **changed: np.ndarray) -> np.ndarray:
        return call_BASFOR_C(**{**self.inputs, **changed}, ndays=self.ndays)

    def gradient(self, output_weights: np.ndarray) -> dict[str, np.ndarray]:
        """Gradient of sum(output_weights * output) with respect to every input."""
        gradients = call_dBASFOR_C(**self.inputs, ndays=self.ndays, y=output_weights)
        gradients = dict(zip(self.inputs, gradients, strict=True))
        # BASFOR always takes 100 parameters; the unused ones are padding.
        gradients["params"] = gradients["params"][: len(self.parameter_names)]
        return gradients


@pytest.fixture(scope="session")
def site() -> SiteRun:
    coniferous_1 = load_coniferous_1(BASFOR)
    return SiteRun(coniferous_1.inputs, coniferous_1.ndays, coniferous_1.parameter_names)
