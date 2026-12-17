"""Site settings of the BASFOR example CONIFEROUS-1 (basfor/BASFOR_run_CONIFEROUS-1.R).

The data files are not part of the wheel; `load_coniferous_1` reads them from a BASFOR checkout.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .general import NCALENDAR, NMAXDAYS, NWEATHER

START_YEAR = 1900
START_DOY = 1
NDAYS = 40543
PARAMETER_COLUMN = 1  # parameter set of the site, 1-based column of parameters.txt
PER_DAY = 365 * 10000  # nitrogen deposition is given in kg N ha-1 yr-1

# year, doy, value
N_DEPOSITION = [
    (1700, 200, 3.0 / PER_DAY),
    (1900, 200, 3.0 / PER_DAY),
    (1910, 200, 4.7 / PER_DAY),
    (1920, 200, 6.4 / PER_DAY),
    (1930, 200, 8.9 / PER_DAY),
    (1940, 200, 12.4 / PER_DAY),
    (1950, 200, 17.2 / PER_DAY),
    (1960, 200, 23.9 / PER_DAY),
    (1970, 200, 30.9 / PER_DAY),
    (1980, 200, 35.0 / PER_DAY),
    (1990, 200, 32.2 / PER_DAY),
    (2000, 200, 25.1 / PER_DAY),
    (2010, 200, 21.2 / PER_DAY),
    (2100, 200, 21.2 / PER_DAY),
]
# year, doy, fraction of the trees removed
THINNING = [
    (1925, 1, 0.400),
    (1935, 1, 0.250),
    (1945, 1, 0.250),
    (1955, 1, 0.200),
    (1965, 1, 0.150),
    (1975, 1, 0.400),
    (2006, 1, 0.887),
]


@dataclass(frozen=True)
class Site:
    """All inputs of one model run."""

    params: np.ndarray
    parameter_names: list[str]
    matrix_weather: np.ndarray
    calendar_fert: np.ndarray
    calendar_ndep: np.ndarray
    calendar_prunt: np.ndarray
    calendar_thint: np.ndarray
    ndays: int

    @property
    def inputs(self) -> dict[str, np.ndarray]:
        """The array arguments of `adbasfor.call.call_BASFOR_C`."""
        return {
            "params": self.params,
            "matrix_weather": self.matrix_weather,
            "calendar_fert": self.calendar_fert,
            "calendar_ndep": self.calendar_ndep,
            "calendar_prunt": self.calendar_prunt,
            "calendar_thint": self.calendar_thint,
        }


def calendar(rows: list[tuple[float, float, float]]) -> np.ndarray:
    """A management calendar; unused rows are -1."""
    result = np.full((NCALENDAR, 3), -1, dtype=np.float64)
    result[: len(rows)] = np.reshape(rows, (-1, 3))
    return result


def read_weather(path: Path, year: int, doy: int, ndays: int) -> np.ndarray:
    """Weather from `ndays` days starting at the given date, padded with zeros to NMAXDAYS rows.

    Columns: year, doy, GR, T, RAIN, WN, VP.
    """
    weather = pd.read_csv(path, sep=r"\s+", header=0, dtype=np.float64)
    start = 0
    while weather.iloc[start]["year"] < year:
        start += 1
    while weather.iloc[start]["doy"] < doy:
        start += 1
    selected = weather.iloc[start : start + ndays]
    matrix = np.zeros((NMAXDAYS, NWEATHER), dtype=np.float64)
    matrix[:ndays] = selected[["year", "doy", "GR", "T", "RAIN", "WN", "VP"]].to_numpy()
    return matrix


def load_coniferous_1(basfor: Path) -> Site:
    """The site CONIFEROUS-1, with weather and parameters from the BASFOR directory `basfor`."""
    parameters = pd.read_csv(basfor / "parameters/parameters.txt", sep="\t", header=0, index_col=0)
    return Site(
        params=parameters.iloc[:, PARAMETER_COLUMN - 1].to_numpy(dtype=np.float64, copy=True),
        parameter_names=list(parameters.index),
        matrix_weather=read_weather(
            basfor / "weather/weather_CONIFEROUS-1.txt", START_YEAR, START_DOY, NDAYS
        ),
        calendar_fert=calendar([]),
        calendar_ndep=calendar(N_DEPOSITION),
        calendar_prunt=calendar([]),
        calendar_thint=calendar(THINNING),
        ndays=NDAYS,
    )
