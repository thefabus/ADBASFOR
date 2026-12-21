<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/thefabus/ADBASFOR/master/docs/logo-dark.svg"><img src="https://raw.githubusercontent.com/thefabus/ADBASFOR/master/docs/logo.svg" alt="ADBASFOR logo: a conifer growing out of the partial-derivative sign" width="160"></picture></p>

<p align="center">
<a href="https://pypi.org/project/adbasfor/"><img src="https://img.shields.io/pypi/v/adbasfor" alt="PyPI"></a>
<a href="https://github.com/thefabus/ADBASFOR/actions/workflows/ci.yml"><img src="https://github.com/thefabus/ADBASFOR/actions/workflows/ci.yml/badge.svg?branch=master" alt="CI"></a>
<a href="https://doi.org/10.5281/zenodo.25495385"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.25495385.svg" alt="DOI"></a>
<a href="https://github.com/thefabus/ADBASFOR/blob/master/LICENSE"><img src="https://img.shields.io/pypi/l/adbasfor" alt="License: MIT"></a>
</p>

# ADBASFOR

**AD** (automatically differentiated) **BASFOR** (the BASic FORest model). BASFOR is a process-based model of the carbon, nitrogen and water cycles of a forest stand, written in Fortran by Marcel van Oijen and David Cameron ([BASFOR 1.0](https://github.com/MarcelVanOijen/BASFOR), Centre for Ecology & Hydrology, Edinburgh). ADBASFOR compiles the original Fortran with [Enzyme](https://github.com/EnzymeAD/Enzyme), which adds its exact derivative, and makes both available to NumPy, PyTorch and JAX. The model code is unchanged apart from two small edits, and its output matches the original to a relative 1e-8 on x86-64.

## Installation

```sh
uv add "adbasfor[torch]"            # in a uv project, for PyTorch
uv add "adbasfor[jax]"              # for JAX
uv add "adbasfor[torch,jax]"        # for both
pip install "adbasfor[torch]"       # the same with pip
pip install "adbasfor[jax]"
pip install "adbasfor[torch,jax]"
```

Without an extra, `adbasfor` installs only NumPy and cffi and runs on NumPy arrays. Wheels exist for Linux on x86-64 and arm64, Windows on x86-64 and macOS on Apple silicon (macOS 15 or later), for Python 3.11 and later. Elsewhere pip finds no matching distribution: there is no source package, since building one needs flang and Enzyme; use WSL 2, or build the wheel in Docker from a clone (see Build and test). On Linux the `torch` extra installs PyTorch with CUDA support by default; for the much smaller CPU build, add `--extra-index-url https://download.pytorch.org/whl/cpu` to the pip commands, or see [uv's PyTorch guide](https://docs.astral.sh/uv/guides/integration/pytorch/). The example sites and `examples/` below come from a clone of this repository.

## Usage

```python
from pathlib import Path
import torch
from adbasfor import Output, Param
from adbasfor.sites import load_site
from adbasfor.torch import run

site = load_site("CONIFEROUS-1", Path("basfor"))  # an example site, from a BASFOR checkout
params = torch.from_numpy(site.params).requires_grad_()  # the 59 parameters, indexed by Param
drivers = {name: torch.from_numpy(x) for name, x in site.drivers.items()}
output = run(params, variant=site.variant, **drivers)  # (days, 36), columns indexed by Output
output[:, Output.GPP_gCm2d].mean().backward()
params.grad[Param.LUEMAX]  # d mean(GPP) / d LUEMAX
```

The same with JAX, under `jax.jit`, `jax.grad` and `jax.vmap` alike:

```python
import jax
from adbasfor.jax import run

jax.config.update("jax_enable_x64", True)  # BASFOR computes in float64; JAX defaults to float32


def mean_gpp(params):
    return run(params, variant=site.variant, **site.drivers)[:, Output.GPP_gCm2d].mean()


jax.grad(mean_gpp)(site.params)[Param.LUEMAX]  # d mean(GPP) / d LUEMAX
```

`run(params, *, variant, weather, fertilisation, n_deposition, pruning, thinning, ndays=None)` takes the 59 parameters, daily weather of shape (days, 7) and four event calendars of shape (events, 3); `site.drivers` holds those of an example site as NumPy arrays. Both variants of BASFOR are built, coniferous and deciduous. Gradients flow to every tensor input in any floating dtype, so the parameters can also come from a neural network, and invalid inputs raise a `ValueError` that names the argument. Without a framework, `adbasfor.run` and `adbasfor.vjp` (the vector-Jacobian product) do the same on NumPy arrays, for SciPy's optimisers, for example.

All three take a batch of parameter sets too, `params` of shape (batch, 59), and return (batch, days, 36); the sets share the drivers, and the model runs them one after the other, also under `jax.vmap`. Runs are serial within a process, since BASFOR keeps its state in Fortran module variables; for parallel runs use separate processes (for example `concurrent.futures.ProcessPoolExecutor`), each of which loads its own copy of the model.

With gradients, calibration is ordinary PyTorch. `adbasfor.torch.BASFOR` is a module that holds the parameters, the `trainable` ones as an `nn.Parameter`; bounded parameters are optimised on an unconstrained scale through `torch.nn.utils.parametrize`, while `model.params` reads all 59 in real units. `examples/calibration.py` holds the original Bayesian calibration problem (53 parameters with bounded priors, data and likelihood); run from `examples/`, this finds its most probable parameters:

```python
import torch
from calibration import Calibration
from adbasfor.torch import BASFOR

problem = Calibration("CONIFEROUS-1")
model = BASFOR(problem.variant, problem.prior_mode, trainable=problem.calibrated, bounds=problem.bounds)
optimiser = torch.optim.Adam(model.parameters(), lr=0.1)
for step in range(200):
    optimiser.zero_grad()
    output = model(**problem.drivers)
    loss = -(problem.log_likelihood(output) + problem.log_prior(model.params))
    loss.backward()  # one model run and its gradient
    optimiser.step()
```

## What the gradient buys

![Best log posterior against wall time for optimisers with Enzyme gradients, with finite differences, without gradients, and the original MCMC](https://raw.githubusercontent.com/thefabus/ADBASFOR/master/docs/benchmark.png)

The original calibration problem, solved by optimisers with Enzyme gradients, with finite differences and without gradients, and by the original MCMC. An Enzyme gradient is exact and costs a few model runs for all 53 parameters, where finite differences need one run per parameter. Details in [docs/benchmark.md](https://github.com/thefabus/ADBASFOR/blob/master/docs/benchmark.md); `just docker-benchmark` reproduces the figure.

## How it works

CMake compiles the Fortran with flang to LLVM IR, links it with a small C++ entry point (`native/adbasfor.cpp`) that calls `__enzyme_autodiff`, and runs Enzyme on the merged module. The result is one shared library per variant holding the model and its reverse-mode derivative. Python loads it with cffi; `adbasfor.torch` registers it as a `torch.library.custom_op` whose backward calls the derivative, and `adbasfor.jax` as a `jax.custom_vjp` that calls both through `jax.pure_callback`.

| Path | Content |
|---|---|
| `basfor/` | The original BASFOR 1.0, with two small edits to the Fortran code (`git diff 15f9752 HEAD:basfor`) |
| `CMakeLists.txt` | The build: Fortran → LLVM IR → Enzyme → one shared library per variant |
| `native/` | C wrapper, state reset, Enzyme entry point and the reference build for the tests |
| `adbasfor/` | The Python package: the NumPy core, the PyTorch and JAX front ends, and the settings of the four example sites |
| `examples/` | The calibration problem in PyTorch and the benchmark |

## Build and test

You need Docker; nothing else has to be installed. The build runs on Debian 12 with LLVM and flang 23 and Enzyme 0.0.320.

- `docker build --target test .` builds the wheel and runs all tests against it. They compare the output with the original R and gfortran BASFOR on four sites and both variants (to 1e-8; to 1e-3 for the deciduous sites on arm64, where flang and gfortran round differently and the phenology amplifies it), the gradients with finite differences for every parameter and output, and check the Python interface.
- `docker build --target wheel --output dist .` also exports the tested wheel to `dist/`, tagged `manylinux_2_31`: its libraries need only libc and libm.
- `docker build --target windows-wheel --output dist .` cross-compiles the wheel for Windows x86-64 (see [docs/windows.md](https://github.com/thefabus/ADBASFOR/blob/master/docs/windows.md)); CI tests it on Windows, without the reference tests.
- CI builds and tests wheels for Linux x86-64 and arm64, Windows x86-64 and macOS arm64.

To work on the code, open the VSCode Dev Container and run `just build` or `just test`.

## Licence

ADBASFOR is under the [MIT licence](https://github.com/thefabus/ADBASFOR/blob/master/LICENSE). The original BASFOR in `basfor/` is under the MIT licence of its author, Marcel van Oijen ([basfor/LICENSE](https://github.com/thefabus/ADBASFOR/blob/master/basfor/LICENSE)).
