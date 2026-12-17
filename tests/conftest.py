from dataclasses import dataclass

import numpy as np
import pytest
import site_settings_coniferous_1 as site_settings

from adbasfor.call import call_BASFOR_C, call_dBASFOR_C


@dataclass(frozen=True)
class Site:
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
def site() -> Site:
    return Site(
        inputs={
            "params": site_settings.params.astype(np.float64),
            "matrix_weather": site_settings.matrix_weather,
            "calendar_fert": site_settings.calendar_fert,
            "calendar_ndep": site_settings.calendar_Ndep,
            "calendar_prunt": site_settings.calendar_prunT,
            "calendar_thint": site_settings.calendar_thinT,
        },
        ndays=site_settings.NDAYS,
        parameter_names=list(site_settings.df_params.index),
    )
