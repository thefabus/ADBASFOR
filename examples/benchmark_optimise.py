"""Maximise the log posterior of the original calibration with five optimisers, against wall time.

All start at the prior mode and work on the logits of the scaled parameters. Each method has the same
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

RESULTS = Path(__file__).parent.parent / "results"
ADAM_STEPS = 400
FD_STEP = 1e-5  # on the logits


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


def loss_and_gradient(problem: Calibration, trace: Trace) -> Callable:
    """-log posterior and its Enzyme gradient with respect to the logits."""

    def evaluate(logits: torch.Tensor):
        logits = logits.detach().clone().requires_grad_()
        value = problem.log_posterior(torch.sigmoid(logits))
        (-value).backward()
        trace.record(value.item())
        return -value.detach(), logits.grad

    return evaluate


def loss_and_fd_gradient(problem: Calibration, trace: Trace) -> Callable:
    """-log posterior and its forward finite-difference gradient with respect to the logits."""

    def loss(logits: torch.Tensor) -> float:
        with torch.no_grad():
            return -problem.log_posterior(torch.sigmoid(logits)).item()

    def evaluate(logits: torch.Tensor):
        logits = logits.detach()
        # A step into saturation (a parameter exactly at its bound) gives a non-finite value; the
        # gradient is then non-finite too and the optimiser has to cope, as it would in practice.
        base = loss(logits)
        gradient = fd_gradient(loss, logits, FD_STEP, base=base)
        trace.record(-base)
        return torch.tensor(base), gradient

    return evaluate


def run_adam(problem: Calibration, evaluate: Callable) -> None:
    logits = torch.logit(problem.prior_mode).requires_grad_()
    optimiser = torch.optim.Adam([logits], lr=0.1)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, ADAM_STEPS)
    for _ in range(ADAM_STEPS):
        optimiser.zero_grad()
        logits.grad = evaluate(logits)[1]
        optimiser.step()
        schedule.step()


def run_lbfgs(problem: Calibration, evaluate: Callable) -> None:
    """L-BFGS with strong-Wolfe line search. Restarting it when it stalls did not help (tried)."""
    logits = torch.logit(problem.prior_mode).requires_grad_()
    optimiser = torch.optim.LBFGS(
        [logits], lr=1.0, max_iter=10_000, max_eval=10_000_000, history_size=20,
        tolerance_grad=0.0, tolerance_change=0.0, line_search_fn="strong_wolfe",
    )  # fmt: skip

    def closure():
        optimiser.zero_grad()
        loss, logits.grad = evaluate(logits)
        return loss

    optimiser.step(closure)  # runs until it stalls or the trace stops it


def run_nelder_mead(problem: Calibration, trace: Trace) -> None:
    def loss(logits: np.ndarray) -> float:
        with torch.no_grad():
            value = problem.log_posterior(torch.sigmoid(torch.from_numpy(logits))).item()
        trace.record(value)
        return -value if math.isfinite(value) else 1e10

    start = torch.logit(problem.prior_mode).numpy()
    minimize(
        loss, start, method="Nelder-Mead", options={"maxfev": 10**9, "maxiter": 10**9, "xatol": 0, "fatol": 0}
    )


def run_method(problem: Calibration, method: str, budget: float) -> dict:
    trace = Trace(budget)
    runners = {
        "adam-enzyme": lambda: run_adam(problem, loss_and_gradient(problem, trace)),
        "lbfgs-enzyme": lambda: run_lbfgs(problem, loss_and_gradient(problem, trace)),
        "adam-fd": lambda: run_adam(problem, loss_and_fd_gradient(problem, trace)),
        "lbfgs-fd": lambda: run_lbfgs(problem, loss_and_fd_gradient(problem, trace)),
        "nelder-mead": lambda: run_nelder_mead(problem, trace),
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
