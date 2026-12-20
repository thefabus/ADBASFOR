"""Settings of the four BASFOR example sites, from basfor/initialisation/initialise_BASFOR_<site>.R.

The data files are not part of the wheel; `load_site` reads them from a BASFOR checkout.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .schema import NEVENT, Drivers, Param, Variant, Weather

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
    """All inputs of one model run, and the variant to run them with: `ADBASFOR(site.variant)(site.params,
    **site.drivers)`."""

    name: str
    variant: Variant
    params: torch.Tensor  # the 59 parameters, in the order of Param
    drivers: Drivers

    @property
    def ndays(self) -> int:
        return len(self.drivers["weather"])


def calendar(rows: list[tuple[float, float, float]]) -> torch.Tensor:
    """A management calendar of shape (events, 3): year, doy, amount."""
    return torch.tensor(rows, dtype=torch.float64).reshape(-1, NEVENT)


def read_weather(path: Path, year: int, doy: int, ndays: int) -> torch.Tensor:
    """Weather of `ndays` days starting at the given date, shape (ndays, 7) with the columns of Weather."""
    with path.open() as file:
        header = file.readline().split()
    columns = [header.index(column.name) for column in Weather]
    weather = np.loadtxt(path, skiprows=1, usecols=columns, dtype=np.float64, ndmin=2)
    starts = np.flatnonzero((weather[:, Weather.year] == year) & (weather[:, Weather.doy] == doy))
    if len(starts) == 0:
        raise ValueError(f"{path} has no day {year}-{doy}")
    selected = weather[starts[0] : starts[0] + ndays]
    if len(selected) < ndays:
        raise ValueError(f"{path} has only {len(selected)} days from {year}-{doy}, the site needs {ndays}")
    return torch.from_numpy(selected)


def read_params(path: Path, column: int) -> torch.Tensor:
    """One column (1-based) of parameters/parameters.txt, after checking its names against Param."""
    names = np.loadtxt(path, skiprows=1, usecols=0, dtype=str, ndmin=1)
    if list(names) != list(Param.__members__):
        raise ValueError(f"the parameters in {path} differ from adbasfor.Param")
    return torch.from_numpy(np.loadtxt(path, skiprows=1, usecols=column, dtype=np.float64, ndmin=1))


def load_site(name: str, basfor: Path) -> Site:
    """The example site `name` (one of SITES), with weather and parameters from the BASFOR directory."""
    if name not in SETTINGS:
        raise ValueError(f"site must be one of {SITES}, got {name!r}")
    settings = SETTINGS[name]
    weather = basfor / f"weather/weather_{name}.txt"
    return Site(
        name=name,
        variant=settings.variant,
        params=read_params(basfor / "parameters/parameters.txt", settings.parameter_column),
        drivers=Drivers(
            weather=read_weather(weather, settings.start_year, settings.start_doy, settings.ndays),
            fertilisation=calendar([]),
            n_deposition=calendar(
                [(year, doy, value / PER_DAY) for year, doy, value in settings.n_deposition]
            ),
            pruning=calendar([]),
            thinning=calendar(settings.thinning),
        ),
    )
