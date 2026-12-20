"""The calibration example against the original R implementation."""

import pytest

# The example calibrates through the torch front end.
pytest.importorskip("torch")
from calibration import Calibration  # noqa: E402

# logPrior0 and logL0 of the original calibration, at the prior mode. CONIFEROUS-1: printed by
# basfor/BC/BC_BASFOR_MCMC_init_CONIFEROUS-1.R. DECIDUOUS-1: printed by sourcing
# basfor/BC/BC_BASFOR_MCMC_init_DECIDUOUS-1.R after native/dll_redirect.R in the test image
# (R 4.1, BASFOR_deciduous.so from native/build_reference.sh).
ORIGINAL = {
    "CONIFEROUS-1": (35.595537, -132.359381),
    "DECIDUOUS-1": (36.908017, -336.500368),
}


@pytest.mark.parametrize("site", ORIGINAL)
def test_posterior_matches_the_original_calibration(site):
    log_prior, log_likelihood = ORIGINAL[site]
    problem = Calibration(site)
    start = problem.prior_mode
    assert problem.log_prior(start).item() == pytest.approx(log_prior, abs=1e-6)
    assert problem.log_likelihood(problem.run(start)).item() == pytest.approx(log_likelihood, abs=1e-6)
