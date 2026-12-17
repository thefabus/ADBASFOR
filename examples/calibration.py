"""The calibration problem of the original BASFOR, in PyTorch.

`Calibration.log_posterior` uses the same data, likelihood and prior as the original MCMC
calibration in basfor/BC/BC_BASFOR_MCMC_init_general.R for the site CONIFEROUS-1.
"""

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from adbasfor import ADBASFOR
from adbasfor.general import outputNames

ROOT = Path(__file__).parent.parent
BASFOR = ROOT / "basfor"
sys.path.insert(0, str(ROOT / "notebooks"))
import site_settings_coniferous_1 as site  # noqa: E402

INTERVAL = 30  # days; daily measurements are compared as 30-day means
RELATIVE_ERROR = 0.3
MINIMUM_ERROR = 1.0


@dataclass(frozen=True)
class Observations:
    """Measured means of one model output, each over `days` days from a start row."""

    output: str
    rows: torch.Tensor
    days: int
    mean: torch.Tensor
    error: torch.Tensor

    def simulated(self, output: torch.Tensor) -> torch.Tensor:
        column = output[:, outputNames.index(self.output)]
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


def row_of(year, doy) -> np.ndarray:
    """Row of a date in the model output, which starts on 1 January 1900."""
    dates = pd.MultiIndex.from_arrays(site.matrix_weather[: site.NDAYS, :2].astype(int).T)
    return dates.get_indexer(pd.MultiIndex.from_arrays([year, doy]))


def interval_means(table: pd.DataFrame, column: str, output: str) -> Observations:
    """Means over consecutive intervals, using only full ones without missing values."""
    blocks = table.groupby(np.arange(len(table)) // INTERVAL)
    complete = blocks[column].count() == INTERVAL
    mean = blocks[column].mean()[complete].to_numpy()
    start = blocks[["year", "doy"]].first()[complete]
    return Observations(
        output=output,
        rows=torch.tensor(row_of(start["year"], start["doy"])),
        days=INTERVAL,
        mean=torch.tensor(mean),
        error=torch.tensor(np.maximum(RELATIVE_ERROR * np.abs(mean), MINIMUM_ERROR)),
    )


def load_observations() -> list[Observations]:
    columns = ["output", "year", "doy", "value", "error"]
    data = BASFOR / "data"
    daily = pd.read_csv(data / "data_daily_CONIFEROUS-1.txt", sep=r"\s+", names=columns)
    flux = pd.read_csv(data / "data_EC_CONIFEROUS-1.txt", sep=r"\s+")
    single = pd.read_csv(data / "data_ancillary_CONIFEROUS-1.txt", sep=r"\s+", names=columns)
    return [
        interval_means(daily, "value", "WC"),
        interval_means(flux, "NEE_st_fMDS", "NEE_gCm2d"),
        interval_means(flux, "GPP_st_MDS", "GPP_gCm2d"),
        interval_means(flux, "ET", "ET_mmd"),
        *(
            Observations(
                output=row.output,
                rows=torch.tensor(row_of([row.year], [row.doy])),
                days=1,
                mean=torch.tensor([row.value], dtype=torch.float64),
                error=torch.tensor([row.error], dtype=torch.float64),
            )
            for row in single.itertuples()
        ),
    ]


class Calibration:
    """Log posterior of the calibrated parameters, scaled to [0, 1] within their prior range."""

    def __init__(self):
        prior = pd.read_csv(
            BASFOR / "parameters/parameters_BC_CONIFEROUS-1.txt",
            sep=r"\s+", names=["low", "mode", "high", "site"], index_col=0,
        )  # fmt: skip
        self.names = list(prior.index)
        self.low = torch.tensor(prior["low"].to_numpy())
        self.range = torch.tensor((prior["high"] - prior["low"]).to_numpy())
        self.prior_mode = (torch.tensor(prior["mode"].to_numpy()) - self.low) / self.range
        self.positions = torch.tensor(site.df_params.index.get_indexer(prior.index))
        self.defaults = torch.tensor(site.params, dtype=torch.float64)
        self.observations = {data.output: data for data in load_observations()}
        self.model = ADBASFOR()
        self.inputs = [
            torch.tensor(x)
            for x in (site.matrix_weather, site.calendar_fert, site.calendar_Ndep,
                      site.calendar_prunT, site.calendar_thinT)
        ]  # fmt: skip
        self.beta = torch.distributions.Beta(1 + 4 * self.prior_mode, 5 - 4 * self.prior_mode)

    def run(self, scaled: torch.Tensor) -> torch.Tensor:
        params = self.defaults.index_put((self.positions,), self.low + scaled * self.range)
        return self.model(params, *self.inputs, torch.tensor(site.NDAYS))

    def log_likelihood(self, output: torch.Tensor) -> torch.Tensor:
        return sum(data.log_likelihood(output) for data in self.observations.values())

    def log_prior(self, scaled: torch.Tensor) -> torch.Tensor:
        return self.beta.log_prob(scaled).sum()

    def log_posterior(self, scaled: torch.Tensor) -> torch.Tensor:
        return self.log_likelihood(self.run(scaled)) + self.log_prior(scaled)
