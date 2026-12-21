"""Draw docs/benchmark.png from results/optimise.json and results/mcmc_seed*.csv.

Best log posterior so far against wall-clock seconds, one curve per optimiser, one thin line
per MCMC chain.
Usage: python examples/benchmark_plot.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import polars as pl  # noqa: E402

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"

# Okabe-Ito colours; solid lines use Enzyme gradients, dashed ones finite differences.
STYLES = {
    "adam-enzyme": ("Adam, Enzyme gradient", "#0072B2", "-"),
    "lbfgs-enzyme": ("L-BFGS, Enzyme gradient", "#009E73", "-"),
    "adam-fd": ("Adam, finite differences", "#0072B2", "--"),
    "lbfgs-fd": ("L-BFGS, finite differences", "#009E73", "--"),
    "nelder-mead": ("Nelder-Mead (no gradient)", "#E69F00", "-"),
}
MCMC_COLOUR = "#CC79A7"


def main() -> None:
    results = json.loads((RESULTS / "optimise.json").read_text())
    fig, ax = plt.subplots(figsize=(7.5, 5), dpi=150)
    for key, (label, colour, style) in STYLES.items():
        if key in results:
            run = results[key]
            ax.step(run["seconds"], run["best"], where="post", label=label, color=colour, ls=style, lw=1.8)
    for i, path in enumerate(sorted(RESULTS.glob("mcmc_seed*.csv"))):
        chain = pl.read_csv(path)
        label = "Original Metropolis MCMC, 3 seeds" if i == 0 else None
        ax.step(
            chain["seconds"], chain["best"], where="post", label=label, color=MCMC_COLOUR, lw=1.0, alpha=0.8
        )
    ax.set_xscale("log")
    ax.set_xlim(left=0.1)
    ax.set_ylim(-98, -72)
    ax.set_xlabel("Wall-clock time (s, log scale)")
    ax.set_ylabel("Best log posterior so far")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), fontsize=8, ncol=3, frameon=False)
    ax.set_title("CONIFEROUS-1 calibration, 53 parameters, one core each")
    fig.tight_layout()
    fig.savefig(ROOT / "docs/benchmark.png")


if __name__ == "__main__":
    main()
