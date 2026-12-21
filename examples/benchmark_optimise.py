"""Maximise the log posterior of the original calibration with five optimisers, against wall time.

All start at the prior mode and work on the unconstrained parameters of `BASFOR` with the prior's
bounds: the logits of the calibrated parameters scaled to their bounds. Each method has the same
wall-time budget; a method that finishes earlier (Adam has a fixed number of steps) simply ends.
The trace of every method, best log posterior so far against seconds, goes to results/optimise.json.

  adam-enzyme, lbfgs-enzyme   Enzyme gradients
  adam-fd, lbfgs-fd           forward finite differences (54 runs per gradient)
  nelder-mead                 gradient-free, scipy

Usage: python examples/benchmark_optimise.py [budget_seconds] [method ...]
"""

import json
import math
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from benchmark_gradient import fd_gradient
from calibration import Calibration
from scipy.optimize import minimize

from adbasfor.torch import BASFOR

RESULTS = Path(__file__).parent.parent / "results"
ADAM_STEPS = 400
FD_STEP = 1e-5  # on the unconstrained parameters


class OutOfTime(Exception):
    pass


class Trace:
    """Best log posterior so far after each evaluation of the objective, with its elapsed time."""

    def __init__(self, budget: float):
        self.budget = budget
        self.start = time.perf_counter()
        self.seconds: list[float] = []
        self.best: list[float] = []

    def record(self, value: float) -> None:
        """Note an evaluated log posterior (a NaN does not count); stop once the budget is used."""
        top = max(self.best[-1] if self.best else -math.inf, value if math.isfinite(value) else -math.inf)
        elapsed = time.perf_counter() - self.start
        self.seconds.append(elapsed)
        self.best.append(top)
        if elapsed > self.budget:
            raise OutOfTime

    def as_dict(self) -> dict:
        return {"seconds": self.seconds, "best": self.best}


def start_model(problem: Calibration) -> BASFOR:
    """BASFOR at the prior mode, the calibrated parameters bounded by their prior range."""
    return BASFOR(problem.variant, problem.prior_mode, trainable=problem.calibrated, bounds=problem.bounds)


def unconstrained(model: BASFOR) -> torch.nn.Parameter:
    """What the optimisers work on: the logits of the calibrated parameters scaled to their bounds."""
    return model.parametrizations.trainable.original


def enzyme_objective(problem: Calibration, model: BASFOR, trace: Trace) -> Callable:
    """Sets the Enzyme gradient of -log posterior with respect to the unconstrained parameters at
    the model's current ones, and returns -log posterior."""

    def evaluate() -> torch.Tensor:
        value = problem.log_posterior(model.params)
        (-value).backward()
        trace.record(value.item())
        return -value.detach()

    return evaluate


def fd_objective(problem: Calibration, model: BASFOR, trace: Trace) -> Callable:
    """The same with a forward finite-difference gradient."""
    x = unconstrained(model)

    def loss(point: torch.Tensor) -> float:
        with torch.no_grad():
            x.copy_(point)
            return -problem.log_posterior(model.params).item()

    def evaluate() -> torch.Tensor:
        point = x.detach().clone()
        # A step into saturation (a parameter exactly at its bound) gives a non-finite value; the
        # gradient is then non-finite too and the optimiser has to cope, as it would in practice.
        base = loss(point)
        gradient = fd_gradient(loss, point, FD_STEP, base=base)
        with torch.no_grad():
            x.copy_(point)  # back from the last finite-difference step
        x.grad = gradient
        trace.record(-base)
        return torch.tensor(base)

    return evaluate


def run_adam(model: BASFOR, evaluate: Callable) -> None:
    optimiser = torch.optim.Adam(model.parameters(), lr=0.1)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, ADAM_STEPS)
    for _ in range(ADAM_STEPS):
        optimiser.zero_grad()
        evaluate()
        optimiser.step()
        schedule.step()


def run_lbfgs(model: BASFOR, evaluate: Callable) -> None:
    """L-BFGS with strong-Wolfe line search. Restarting it when it stalls did not help (tried)."""
    optimiser = torch.optim.LBFGS(
        model.parameters(), lr=1.0, max_iter=10_000, max_eval=10_000_000, history_size=20,
        tolerance_grad=0.0, tolerance_change=0.0, line_search_fn="strong_wolfe",
    )  # fmt: skip

    def closure():
        optimiser.zero_grad()
        return evaluate()

    optimiser.step(closure)  # runs until it stalls or the trace stops it


def run_nelder_mead(problem: Calibration, model: BASFOR, trace: Trace) -> None:
    x = unconstrained(model)

    def loss(point: np.ndarray) -> float:
        with torch.no_grad():
            x.copy_(torch.from_numpy(point))
            value = problem.log_posterior(model.params).item()
        trace.record(value)
        return -value if math.isfinite(value) else 1e10

    start = x.detach().numpy().copy()
    minimize(
        loss, start, method="Nelder-Mead", options={"maxfev": 10**9, "maxiter": 10**9, "xatol": 0, "fatol": 0}
    )


def run_method(problem: Calibration, method: str, budget: float) -> dict:
    trace = Trace(budget)
    model = start_model(problem)
    runners = {
        "adam-enzyme": lambda: run_adam(model, enzyme_objective(problem, model, trace)),
        "lbfgs-enzyme": lambda: run_lbfgs(model, enzyme_objective(problem, model, trace)),
        "adam-fd": lambda: run_adam(model, fd_objective(problem, model, trace)),
        "lbfgs-fd": lambda: run_lbfgs(model, fd_objective(problem, model, trace)),
        "nelder-mead": lambda: run_nelder_mead(problem, model, trace),
    }
    try:
        runners[method]()
        finished = True
    except OutOfTime:
        finished = False
    return {**trace.as_dict(), "evaluations": len(trace.best), "finished_before_budget": finished}


def main() -> None:
    budget = float(sys.argv[1]) if len(sys.argv) > 1 else 240.0
    methods = sys.argv[2:] or ["adam-enzyme", "lbfgs-enzyme", "adam-fd", "lbfgs-fd", "nelder-mead"]
    problem = Calibration()
    print(f"start (prior mode): log posterior {problem.log_posterior(problem.prior_mode).item():.3f}")
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / "optimise.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    for method in methods:
        results[method] = run_method(problem, method, budget)
        run = results[method]
        ended = "its steps" if run["finished_before_budget"] else "the budget"
        print(
            f"{method}: best {run['best'][-1]:.3f} after {run['seconds'][-1]:.0f} s, "
            f"{run['evaluations']} evaluations, ended by {ended}"
        )
        path.write_text(json.dumps(results))


if __name__ == "__main__":
    main()
