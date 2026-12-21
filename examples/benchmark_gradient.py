"""Cost and accuracy of one gradient of the calibration's log posterior (53 scaled parameters).

Enzyme reverse mode against forward (54 runs) and central (107 runs) finite differences, at the prior mode.
Prints a Markdown table and writes results/gradient.json.

Usage: python examples/benchmark_gradient.py [repeats]
"""

import json
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path

import torch
from calibration import Calibration

STEPS = (1e-3, 1e-5, 1e-7)
MINIMUM_SHARE = 1e-3
RESULTS = Path(__file__).parent.parent / "results"


def fd_gradient(
    f: Callable[[torch.Tensor], float],
    x: torch.Tensor,
    step: float,
    central: bool = False,
    base: float | None = None,
):
    """Finite-difference gradient of a scalar function: 1 + n runs forward, 2n central.
    `base` is f(x) if the caller has it already."""
    gradient = torch.empty_like(x)
    if base is None and not central:
        base = f(x)
    for i in range(len(x)):
        up = x.clone()
        up[i] += step
        if central:
            down = x.clone()
            down[i] -= step
            gradient[i] = (f(up) - f(down)) / (2 * step)
        else:
            gradient[i] = (f(up) - base) / step
    return gradient


def relative_errors(estimate: torch.Tensor, reference: torch.Tensor) -> tuple[float, float]:
    """Maximum and median of |estimate - reference| / |reference|, over the parameters whose gradient is
    at least MINIMUM_SHARE of the largest one (the others are nearly or exactly zero)."""
    keep = reference.abs() >= MINIMUM_SHARE * reference.abs().max()
    relative = (estimate - reference).abs()[keep] / reference.abs()[keep]
    return relative.max().item(), relative.median().item()


def median_seconds(f: Callable[[], object], repeats: int) -> float:
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        f()
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def scaled_log_posterior(problem: Calibration, scaled: torch.Tensor) -> torch.Tensor:
    """The log posterior with the calibrated parameters scaled to [0, 1] within their bounds."""
    low, high = problem.bounds
    positions = torch.tensor(problem.calibrated)
    return problem.log_posterior(problem.prior_mode.index_put((positions,), low + scaled * (high - low)))


def enzyme_gradient(problem: Calibration, x: torch.Tensor) -> torch.Tensor:
    x = x.clone().requires_grad_()
    scaled_log_posterior(problem, x).backward()
    return x.grad


def main() -> None:
    repeats = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    problem = Calibration()
    low, high = problem.bounds
    x = (problem.prior_mode[problem.calibrated] - low) / (high - low)

    def value(point: torch.Tensor) -> float:
        with torch.no_grad():
            return scaled_log_posterior(problem, point).item()

    reference = enzyme_gradient(problem, x)
    rows = {
        "model run, no gradient": median_seconds(lambda: value(x), repeats),
        "Enzyme gradient (forward + backward)": median_seconds(lambda: enzyme_gradient(problem, x), repeats),
    }
    accuracy = {}
    for step in STEPS:
        for central in (False, True):
            kind = "central" if central else "forward"
            estimate = fd_gradient(value, x, step, central)
            accuracy[f"{kind} {step:g}"] = relative_errors(estimate, reference)
    for central, runs in ((False, 54), (True, 107)):
        kind = "central" if central else "forward"
        rows[f"finite differences, {kind} ({runs} runs)"] = median_seconds(
            lambda central=central: fd_gradient(value, x, 1e-5, central), max(1, repeats // 2)
        )

    one = rows["model run, no gradient"]
    print(f"Median over {repeats} repeats (finite differences: {max(1, repeats // 2)})\n")
    print("| Gradient | Seconds | Model runs equivalent |\n|---|---|---|")
    for name, seconds in rows.items():
        print(f"| {name} | {seconds:.3f} | {seconds / one:.1f} |")
    kept = int((reference.abs() >= MINIMUM_SHARE * reference.abs().max()).sum())
    print(
        f"\nRelative error over the {kept} of {len(x)} parameters whose gradient is at least "
        f"{MINIMUM_SHARE:g} of the largest.\n"
    )
    print("| Finite-difference step | Max relative error | Median relative error |\n|---|---|---|")
    for name, (largest, median) in accuracy.items():
        print(f"| {name} | {largest:.1e} | {median:.1e} |")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "gradient.json").write_text(
        json.dumps({"seconds": rows, "relative_error": accuracy}, indent=2)
    )


if __name__ == "__main__":
    main()
