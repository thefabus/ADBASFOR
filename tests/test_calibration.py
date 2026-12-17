"""The calibration example against the original R implementation."""

import pytest
from calibration import Calibration


def test_posterior_matches_the_original_calibration():
    problem = Calibration()
    start = problem.prior_mode
    # logPrior0 and logL0 from basfor/BC/BC_BASFOR_MCMC_init_CONIFEROUS-1.R
    assert problem.log_prior(start).item() == pytest.approx(35.595537, abs=1e-6)
    assert problem.log_likelihood(problem.run(start)).item() == pytest.approx(-132.359381, abs=1e-6)
