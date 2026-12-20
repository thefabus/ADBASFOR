# Benchmark: what the Enzyme gradient buys

The problem is the original calibration of CONIFEROUS-1: 53 parameters scaled to [0, 1] within their prior range, and the log posterior of `basfor/BC` (`examples/calibration.py` matches the R log prior and likelihood at the prior mode to 6 decimals). The start is the prior mode, log posterior -96.764. Two questions: what one gradient costs against finite differences, and how fast optimisers climb with and without it.

## Machine and versions

- Apple M2 Max (`sysctl -n machdep.cpu.brand_string`), 12 cores, 96 GB. Everything ran in the arm64 Linux `test` image under Docker Desktop (12 CPUs, 32 GB, kernel 6.10.14-linuxkit), not natively on macOS.
- Image: Python 3.14.11, PyTorch 2.16.0 (CPU), NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1, R 4.2.2 with MASS 7.3-58.2, gfortran 12.2.0 (reference build, `-O3`), Enzyme 0.0.320.
- The gradient methods use the Enzyme build of the model, the MCMC the plain gfortran build. Each method ran alone, one after another, with PyTorch's default threads (the model itself is single-threaded).

## 1. One gradient

`examples/benchmark_gradient.py`: the gradient of the log posterior with respect to the 53 scaled parameters at the prior mode. Median over 9 repeats (4 for finite differences, 1e-5 step).

| Gradient | Seconds | Model runs equivalent |
|---|---|---|
| Model run, no gradient | 0.018 | 1 |
| Enzyme, forward + backward | 0.095 | 5.2 |
| Finite differences, forward (54 runs) | 0.97 | 53 |
| Finite differences, central (107 runs) | 1.94 | 105 |

One Enzyme gradient costs about 5 model runs for all 53 derivatives, 10 times less than forward differences and 20 times less than central ones. Accuracy of the finite differences against the Enzyme gradient, over the 47 parameters whose gradient is at least 0.1% of the largest (the other 6 are close to or exactly zero, where a relative error is meaningless):

| Step | Forward, max / median | Central, max / median |
|---|---|---|
| 1e-3 | 3.6e-1 / 1.1e-2 | 1.2e-2 / 4.2e-5 |
| 1e-5 | 3.5e-3 / 1.1e-4 | 3.6e-7 / 4.1e-9 |
| 1e-7 | 9.1e-5 / 6.5e-7 | 3.0e-5 / 4.8e-7 |

Finite differences need a tuned step: the error of a forward difference ranges from 36% at the largest step to 1e-4 at the smallest, and central differences are accurate to 4e-7 only at 1e-5 and for twice the cost. The Enzyme gradient has no step and serves as the reference here; its own correctness is tested against finite differences in `tests/test_gradient.py`.

## 2. Optimisers against wall time

`examples/benchmark_optimise.py` and `examples/benchmark_mcmc.R`; the figure is drawn by `examples/benchmark_plot.py`. All optimisers work on the logits of the scaled parameters from the prior mode.

![Best log posterior so far against wall-clock time](benchmark.png)

| Method | Best log posterior | Time to reach -85 / -80 / -76.5 | Ended |
|---|---|---|---|
| Adam, Enzyme gradient | -73.91 | 0.9 s / 2.9 s / 5.5 s | 400 steps, 38 s |
| L-BFGS, Enzyme gradient | -76.42 | 0.4 s / 1.0 s / 1.9 s | stalled at 8 s |
| Adam, finite differences | -73.93 | 9 s / 31 s / 60 s | 240 s budget, 242 of 400 steps |
| L-BFGS, finite differences | -76.42 | 4 s / 10 s / 20 s | stalled at 62 s |
| Nelder-Mead | -88.09 | not reached | 240 s budget, 12,784 runs |
| Original MCMC, seeds 1, 2, 3 | -84.11, -84.02, -83.52 | -85 after 68 s, 150 s, 83 s; the others not reached | 10,000 iterations, 191 s each |

- Adam: learning rate 0.1 with cosine decay over 400 steps. With finite differences the same schedule is cut off by the 240 s budget at step 242, and it still reaches the same value as with Enzyme, about 10 times later (each step costs about 10 times more).
- L-BFGS: `torch.optim.LBFGS`, strong-Wolfe line search, history 20. It climbs fastest but stalls at -76.42, a point both gradient types agree on; restarting it with an empty history did not move it. Adam, with its noisier steps, passes this point and ends higher. I did not investigate why L-BFGS stalls (candidates are kinks of the likelihood and the saturating sigmoid).
- MCMC curve: the best log posterior (prior + likelihood) among the chain's states so far, rebuilt from the chain with a wrapper in `examples/benchmark_mcmc.R`; the final values equal the scripts' own best. The time axis is the timestamp of each model run.
- Method curves record the values at the points the optimiser visits. The perturbed points of a finite-difference gradient are not counted, which can only make those curves look slightly worse.

## Caveats

- One run per deterministic method, one timing per method; they will vary by a few percent. MCMC has 3 seeds. The budget was 240 s for the optimisers; the MCMC chains take 191 s. Curves that end earlier stopped by themselves.
- Finite differences use a step of 1e-5 on the logits, chosen once; other steps would change the dashed curves a little.
- Nelder-Mead is a weak baseline in 53 dimensions: it is the textbook gradient-free choice, no more. A better gradient-free method (CMA-ES, say) would do better than it does here.
- The MCMC answers a different question. It samples the posterior; its best sample is a by-product, and a 10,000-iteration chain is short for 53 parameters. The comparison here is only about how fast each method finds high posterior values. A comparison with gradient-based sampling (HMC, NUTS), which also needs the Enzyme gradient, is the fair one for sampling and is still to do.
- The values -73.9 and -76.4 are different local optima or stalls of the same posterior; no method here is shown to find the global maximum.

## Rerun

Inside the dev container, `just benchmark` runs everything (about 20 minutes) and writes `docs/benchmark.png`; raw results go to the git-ignored `results/`. From the host, after `docker build --target test -t adbasfor-test .`:

```
docker run --rm -v "$PWD:/workspace" -w /workspace adbasfor-test bash -c \
  'python examples/benchmark_gradient.py && python examples/benchmark_optimise.py 240 \
   && native/build_reference.sh && for s in 1 2 3; do SEED=$s Rscript examples/benchmark_mcmc.R; done \
   && python examples/benchmark_plot.py'
```
