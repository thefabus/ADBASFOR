"""Settings of the four BASFOR example sites, from basfor/initialisation/initialise_BASFOR_<site>.R.

The data files are not part of the wheel; `load_site` reads them from a BASFOR checkout.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .general import NCALENDAR, NMAXDAYS, NWEATHER, Variant

PER_DAY = 365 * 10000  # nitrogen deposition is given in kg N ha-1 yr-1, the model takes kg N m-2 d-1


@dataclass(frozen=True)
class SiteSettings:
    """What differs between the example sites; the weather file is weather/weather_<site>.txt."""

    variant: Variant
    start_year: int
    start_doy: int
    ndays: int
    parameter_column: int  # 1-based column of parameters/parameters.txt
    n_deposition: list[tuple[int, int, float]]  # year, doy, kg N ha-1 yr-1
    thinning: list[tuple[int, int, float]]  # year, doy, fraction of the trees removed


SETTINGS: dict[str, SiteSettings] = {
    "CONIFEROUS-1": SiteSettings(
        variant="coniferous", start_year=1900, start_doy=1, ndays=40543, parameter_column=1,
        n_deposition=[
            (1700, 200, 3.0), (1900, 200, 3.0), (1910, 200, 4.7), (1920, 200, 6.4),
            (1930, 200, 8.9), (1940, 200, 12.4), (1950, 200, 17.2), (1960, 200, 23.9),
            (1970, 200, 30.9), (1980, 200, 35.0), (1990, 200, 32.2), (2000, 200, 25.1),
            (2010, 200, 21.2), (2100, 200, 21.2),
        ],
        thinning=[
            (1925, 1, 0.400), (1935, 1, 0.250), (1945, 1, 0.250), (1955, 1, 0.200),
            (1965, 1, 0.150), (1975, 1, 0.400), (2006, 1, 0.887),
        ],
    ),
    "CONIFEROUS-2": SiteSettings(
        variant="coniferous", start_year=1910, start_doy=1, ndays=36890, parameter_column=2,
        n_deposition=[
            (1900, 200, 0.4), (1910, 200, 0.6), (1920, 200, 0.8), (1930, 200, 1.1),
            (1940, 200, 1.5), (1950, 200, 2.1), (1960, 200, 2.9), (1970, 200, 3.7),
            (1980, 200, 4.2), (1990, 200, 3.9), (2000, 200, 3.0), (2010, 200, 2.5),
            (2100, 200, 2.5),
        ],
        thinning=[(1935, 1, 0.400), (1985, 1, 0.222)],
    ),
    "DECIDUOUS-1": SiteSettings(
        variant="deciduous", start_year=1869, start_doy=1, ndays=51865, parameter_column=3,
        n_deposition=[
            (1800, 200, 3.0), (1900, 200, 3.0), (1910, 200, 5.1), (1920, 200, 7.0),
            (1930, 200, 9.7), (1940, 200, 13.6), (1950, 200, 18.8), (1960, 200, 26.1),
            (1970, 200, 33.7), (1980, 200, 38.2), (1990, 200, 35.2), (2000, 200, 27.4),
            (2010, 200, 23.2), (2100, 200, 23.2),
        ],
        thinning=[
            (1894, 1, 0.4), (1904, 1, 0.25), (1914, 1, 0.25), (1924, 1, 0.2), (1934, 1, 0.15),
            (1944, 1, 0.4), (1964, 1, 0.193), (1994, 1, 0.2), (2003, 1, 0.175),
        ],
    ),
    "DECIDUOUS-2": SiteSettings(
        variant="deciduous", start_year=1900, start_doy=1, ndays=40543, parameter_column=4,
        n_deposition=[
            (1700, 200, 2.6), (1900, 200, 2.6), (1910, 200, 3.6), (1920, 200, 5.0),
            (1930, 200, 6.9), (1940, 200, 9.7), (1950, 200, 13.5), (1960, 200, 18.7),
            (1970, 200, 24.2), (1980, 200, 27.4), (1990, 200, 25.2), (2000, 200, 19.6),
            (2010, 200, 16.6), (2100, 200, 16.6),
        ],
        thinning=[
            (1925, 1, 0.360), (1935, 1, 0.225), (1945, 1, 0.225), (1955, 1, 0.180),
            (1965, 1, 0.135), (1975, 1, 0.360), (1995, 1, 0.152), (2007, 1, 0.378),
        ],
    ),
}  # fmt: skip
SITES = tuple(SETTINGS)


@dataclass(frozen=True)
class Site:
    """All inputs of one model run, and the variant to run them with."""

    name: str
    variant: Variant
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


def load_site(name: str, basfor: Path) -> Site:
    """The example site `name` (one of SITES), with weather and parameters from the BASFOR directory."""
    if name not in SETTINGS:
        raise ValueError(f"site must be one of {SITES}, got {name!r}")
    settings = SETTINGS[name]
    parameters = pd.read_csv(basfor / "parameters/parameters.txt", sep="\t", header=0, index_col=0)
    weather = basfor / f"weather/weather_{name}.txt"
    return Site(
        name=name,
        variant=settings.variant,
        params=parameters.iloc[:, settings.parameter_column - 1].to_numpy(dtype=np.float64, copy=True),
        parameter_names=list(parameters.index),
        matrix_weather=read_weather(weather, settings.start_year, settings.start_doy, settings.ndays),
        calendar_fert=calendar([]),
        calendar_ndep=calendar([(year, doy, value / PER_DAY) for year, doy, value in settings.n_deposition]),
        calendar_prunt=calendar([]),
        calendar_thint=calendar(settings.thinning),
        ndays=settings.ndays,
    )
