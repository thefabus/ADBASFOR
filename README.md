<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/logo-dark.svg"><img src="docs/logo.svg" alt="ADBASFOR logo: a conifer growing out of the partial-derivative sign" width="160"></picture></p>

# ADBASFOR

The Fortran forest model BASFOR, differentiated with [Enzyme](https://github.com/EnzymeAD/Enzyme) and wrapped as a PyTorch operation. Both variants of the model are differentiated: coniferous and deciduous (with phenology). BASFOR selects the variant at compile time, so each is its own library with the same interface.

This is a fork of [BASFOR 1.0](https://github.com/MarcelVanOijen/BASFOR) by Marcel van Oijen and David Cameron (Centre for Ecology & Hydrology, Edinburgh).

## Usage

```python
from pathlib import Path
from adbasfor import ADBASFOR, Output, Param
from adbasfor.sites import load_site

site = load_site("CONIFEROUS-1", Path("basfor"))  # an example site, from a BASFOR checkout
model = ADBASFOR(site.variant)

params = site.params.clone().requires_grad_()  # the 59 parameters, indexed by Param
output = model(params, **site.drivers)  # (days, 36), columns indexed by Output
output[:, Output.GPP_gCm2d].mean().backward()
params.grad[Param.LUEMAX]  # d mean(GPP) / d LUEMAX
```

`model(params, *, weather, fertilisation, n_deposition, pruning, thinning, ndays=None)` takes tensors in their natural shapes: the 59 parameters, weather of shape (days, 7) and four calendars of shape (events, 3) with up to 100 events each (N deposition is interpolated, so its events must span the run); `site.drivers` holds the five drivers of an example site. Any floating dtype works: the model computes in float64, as BASFOR does, returns the dtype of `params`, and each gradient comes back in the shape and dtype of its input, so `params` can come from a network. Wrong shapes and NaN or infinite inputs raise a `ValueError` that names the argument, rather than letting BASFOR turn them into finite, wrong numbers.

Calibrating is then ordinary PyTorch. `examples/calibration.py` holds the original Bayesian calibration problem (53 parameters, data, likelihood and prior); this finds its most probable parameters:

```python
import torch
from calibration import Calibration

problem = Calibration("CONIFEROUS-1")
logits = torch.logit(problem.prior_mode).requires_grad_()  # parameters scaled to their prior range
optimiser = torch.optim.Adam([logits], lr=0.1)
for step in range(200):
    optimiser.zero_grad()
    (-problem.log_posterior(torch.sigmoid(logits))).backward()  # one model run and its gradient
    optimiser.step()
```

`examples/calibration.py` is the original calibration problem in PyTorch, for both sites with calibration data; a test checks it against the R version. [docs/benchmark.md](docs/benchmark.md) benchmarks the Enzyme gradient on that problem: one gradient of all 53 parameters costs about 5 model runs (0.095 s) against 54 for forward finite differences (0.97 s), and Adam with Enzyme gradients reaches a log posterior of -80 in 3 s, against 31 s with finite differences and -84 after about 3 minutes for the best sample of the original 10,000-iteration MCMC (which samples rather than maximises; the benchmark spells out the caveats).

## How it works

CMake compiles the Fortran with flang to LLVM IR, links it with a small C++ entry point (`native/adbasfor.cpp`) that calls `__enzyme_autodiff`, and runs Enzyme on the merged module. The result is one shared library per variant holding the model and its reverse-mode derivative. Python loads it with cffi and registers it as a `torch.library.custom_op`, whose backward calls the derivative. One gradient of the log posterior costs about five model runs (0.095 s against 0.018 s on an M2 Max, see [docs/benchmark.md](docs/benchmark.md)), where finite differences need 54.
## Layout

| Path | Content |
|---|---|
| `basfor/` | The original BASFOR 1.0 with two small edits to the Fortran code |
| `CMakeLists.txt` | The build: Fortran → LLVM IR → Enzyme → one shared library per variant |
| `native/` | C wrapper, state reset, Enzyme entry point and the reference build for the tests |
| `adbasfor/` | Python package, including the settings of the four example sites |
| `examples/` | The calibration problem in PyTorch |

To see every change to the original: `git diff 15f9752 HEAD:basfor`

## Build and test

You need Docker; nothing else has to be installed. The build runs on Debian 12 with LLVM and flang 23 and Enzyme 0.0.320.

- `docker build --target test .` builds the wheel and runs all tests against it.
- `docker build --target wheel --output dist .` does the same and exports the tested wheel to `dist/`, tagged `manylinux_2_31`: its libraries need only libc and libm. `just docker-wheel-test` then installs it into clean Python 3.11 and 3.14 images and runs the tests there, plus a short run after a plain `pip install`.
- CI (`.github/workflows/ci.yml`) runs ruff and builds and tests a wheel for Linux x86-64 and arm64 (both in Docker) and for macOS arm64 (natively, with Homebrew's flang and Enzyme). `just ci` runs the Linux x86-64 jobs locally with [act](https://github.com/nektos/act).

To work on the code, open the VSCode Dev Container and run `just build` or `just test`.

The tests compare the output with the original R and gfortran version of BASFOR on all four example sites, to a relative 1e-8 (1e-3 for the deciduous sites on arm64, where flang and gfortran round differently and the phenology amplifies it), and the gradients with finite differences for every parameter and output, for both variants. Further tests check the Python interface (shapes, dtypes, error messages, a network in front of the model) and the parameter and output names against BASFOR's own files.

## Licence

ADBASFOR is under the [MIT licence](LICENSE). The original BASFOR in `basfor/` is under the MIT licence of its author, Marcel van Oijen ([basfor/LICENSE](basfor/LICENSE)).
