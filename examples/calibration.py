"""The calibration problem of the original BASFOR, in PyTorch.

`Calibration(site)` has the same data, likelihood and prior as the original MCMC calibration in
basfor/BC/BC_BASFOR_MCMC_init_general.R for one site. The data and the prior are
read from basfor/data/data_*_<site>.txt and basfor/parameters/parameters_BC_<site>.txt, which
exist for CONIFEROUS-1 and DECIDUOUS-1.
"""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import polars.selectors as cs
import torch

from adbasfor import Output, Param, Weather
from adbasfor.sites import Site, load_site
from adbasfor.torch import run

ROOT = Path(__file__).parent.parent
BASFOR = ROOT / "basfor"

INTERVAL = 30  # days; daily measurements are compared as 30-day means
YEAR = 365  # days; annual measurements are compared with the mean of the year up to their date
RELATIVE_ERROR = 0.3
MINIMUM_ERROR = 1.0


@dataclass(frozen=True)
class Observations:
    """Measured means of one model output, each over `days` days from a start row."""

    output: Output
    rows: torch.Tensor
    days: int
    mean: torch.Tensor
    error: torch.Tensor

    def simulated(self, output: torch.Tensor) -> torch.Tensor:
        column = output[:, self.output]
        return column.unfold(0, self.days, 1)[self.rows].mean(dim=1)

    def squared_residuals(self, output: torch.Tensor) -> torch.Tensor:
        return ((self.simulated(output) - self.mean) / self.error) ** 2

    def log_likelihood(self, output: torch.Tensor) -> torch.Tensor:
        """Sivia's outlier-robust likelihood, see basfor/BC/fLogL_Sivia.R."""
        squared = self.squared_residuals(output)
        # (1 - exp(-s/2)) / s tends to 1/2 for small s. The inner `where` keeps the gradient finite.
        small = squared < 1e-16
        safe = torch.where(small, 1.0, squared)
        ratio = torch.where(small, 0.5, -torch.expm1(-0.5 * safe) / safe)
        return (ratio.log() - self.error.log() - 0.5 * math.log(2 * math.pi)).sum()


def row_of(site: Site, year, doy) -> np.ndarray:
    """Rows of the dates in the model output of the site."""
    dates = site.drivers["weather"][:, [Weather.year, Weather.doy]].astype(np.int64).tolist()
    row = {tuple(date): i for i, date in enumerate(dates)}
    wanted = np.column_stack([year, doy]).astype(np.int64).tolist()
    try:
        return np.array([row[tuple(date)] for date in wanted])
    except KeyError:
        raise ValueError(f"measurements outside the simulated period of {site.name}") from None


def interval_means(site: Site, table: pl.DataFrame, column: str, output: Output) -> Observations:
    """Means over consecutive intervals, using only full ones without missing values."""
    blocks = (
        table.group_by(pl.int_range(pl.len()) // INTERVAL, maintain_order=True)
        .agg(pl.col(column).count().alias("count"), pl.col(column).mean(), pl.first("year", "doy"))
        .filter(pl.col("count") == INTERVAL)
    )
    mean = blocks[column].to_numpy()
    return Observations(
        output=output,
        rows=torch.tensor(row_of(site, blocks["year"], blocks["doy"])),
        days=INTERVAL,
        mean=torch.tensor(mean),
        error=torch.tensor(np.maximum(RELATIVE_ERROR * np.abs(mean), MINIMUM_ERROR)),
    )


def measurements(site: Site, table: pl.DataFrame, days: int) -> list[Observations]:
    """One set per output of measurements with their own error, each compared with the mean of the
    `days` days up to its date."""
    return [
        Observations(
            output=Output[output],
            rows=torch.tensor(row_of(site, group["year"], group["doy"]) - (days - 1)),
            days=days,
            mean=torch.tensor(group["value"].to_numpy()),
            error=torch.tensor(group["error"].to_numpy()),
        )
        for (output,), group in table.group_by("output", maintain_order=True)
    ]


def read_table(path: Path, names: list[str] | None = None) -> pl.DataFrame | None:
    """A tab-separated file of the original BASFOR, with numbers as float64 and NA as missing."""
    if not path.exists():
        return None
    table = pl.read_csv(
        path, separator="\t", has_header=names is None, new_columns=names, null_values="NA",
        infer_schema_length=None,
    )  # fmt: skip
    return table.with_columns(cs.numeric().cast(pl.Float64))


def load_observations(site: Site) -> list[Observations]:
    """The data sets of the site; those without a file are left out, as in the original."""
    columns = ["output", "year", "doy", "value", "error"]

    def read(kind: str, **options) -> pl.DataFrame | None:
        return read_table(BASFOR / f"data/data_{kind}_{site.name}.txt", **options)

    observations = []
    if (daily := read("daily", names=columns)) is not None:
        observations.append(interval_means(site, daily, "value", Output.WC))
    if (flux := read("EC")) is not None:
        observations += [
            interval_means(site, flux, "NEE_st_fMDS", Output.NEE_gCm2d),
            interval_means(site, flux, "GPP_st_MDS", Output.GPP_gCm2d),
            interval_means(site, flux, "ET", Output.ET_mmd),
        ]
    if (single := read("ancillary", names=columns)) is not None:
        observations += measurements(site, single, days=1)
    if (annual := read("ANNUAL", names=columns)) is not None:
        observations += measurements(site, annual, days=YEAR)
    return observations


class Calibration:
    """The original Bayesian calibration of one site. Parameters are in real units, all 59 in the
    order of `Param`: the `calibrated` ones have a beta prior between their `bounds` (lower, upper),
    the others are fixed at the site's values.

    - `prior_mode`: the 59 parameters with the calibrated ones at their prior mode, where the
      original calibration starts.
    - `variant` and `drivers`: the site's model variant and its drivers as tensors, `run`'s inputs.
    - `log_likelihood(output)`, `log_prior(params)`, and `log_posterior(params)`, their sum for
      the output of `params`.
    """

    def __init__(self, site: str = "CONIFEROUS-1"):
        self.site = load_site(site, BASFOR)
        prior = read_table(
            BASFOR / f"parameters/parameters_BC_{self.site.name}.txt",
            names=["name", "low", "mode", "high", "site"],
        )
        self.calibrated = [Param[name] for name in prior["name"]]
        self.bounds = (torch.tensor(prior["low"].to_numpy()), torch.tensor(prior["high"].to_numpy()))
        mode = torch.tensor(prior["mode"].to_numpy())
        self._positions = torch.tensor(self.calibrated)
        self.prior_mode = torch.from_numpy(self.site.params).index_put((self._positions,), mode)
        observations = load_observations(self.site)
        self.observations = {data.output.name: data for data in observations}
        if len(self.observations) != len(observations):
            raise ValueError(f"two data sets of {self.site.name} have the same output")
        self.variant = self.site.variant
        self.drivers = {name: torch.from_numpy(x) for name, x in self.site.drivers.items()}
        # The prior of each calibrated parameter is a beta distribution on its value scaled to [0, 1]
        # within its bounds, with its mode at the scaled prior mode.
        low, high = self.bounds
        scaled_mode = (mode - low) / (high - low)
        self._beta = torch.distributions.Beta(1 + 4 * scaled_mode, 5 - 4 * scaled_mode)

    def log_likelihood(self, output: torch.Tensor) -> torch.Tensor:
        return sum(data.log_likelihood(output) for data in self.observations.values())

    def log_prior(self, params: torch.Tensor) -> torch.Tensor:
        low, high = self.bounds
        scaled = (params[..., self._positions] - low) / (high - low)
        # Zero density outside the bounds, as R's dbeta; the clamp keeps log_prob in its support.
        inside = (scaled >= 0) & (scaled <= 1)
        return torch.where(inside, self._beta.log_prob(scaled.clamp(0, 1)), -math.inf).sum(dim=-1)

    def log_posterior(self, params: torch.Tensor) -> torch.Tensor:
        output = run(params, variant=self.variant, **self.drivers)
        return self.log_likelihood(output) + self.log_prior(params)
