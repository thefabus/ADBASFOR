#!/usr/bin/env bash
# Reproduces docs/benchmark.png and the numbers in docs/benchmark.md (about 20 minutes): the Enzyme
# gradient against finite differences, and optimisers against the original R MCMC calibration.
# Intermediate results go to results/.
set -euo pipefail
cd "$(dirname "$0")/.."
python examples/benchmark_gradient.py
python examples/benchmark_optimise.py 240
native/build_reference.sh
for seed in 1 2 3; do SEED=$seed Rscript examples/benchmark_mcmc.R; done
python examples/benchmark_plot.py
