# ADBASFOR

The Fortran forest model BASFOR, differentiated with [Enzyme](https://github.com/EnzymeAD/Enzyme) and wrapped as a PyTorch operation. Both variants of the model are differentiated: coniferous and deciduous (with phenology). BASFOR selects the variant at compile time, so each is its own library with the same interface.

This is a fork of [BASFOR 1.0](https://github.com/MarcelVanOijen/BASFOR) by Marcel van Oijen and David Cameron (Centre for Ecology & Hydrology, Edinburgh).

## Usage

```python
from pathlib import Path
import torch
from adbasfor import ADBASFOR, OUTPUT_NAMES
from adbasfor.sites import load_site

site = load_site("DECIDUOUS-1", Path("basfor"))  # one of adbasfor.sites.SITES, from a BASFOR checkout
params = torch.tensor(site.params, requires_grad=True)
others = [torch.tensor(x) for x in list(site.inputs.values())[1:]]  # weather and management calendars
output = ADBASFOR(site.variant)(params, *others, torch.tensor(site.ndays))  # days × 36 outputs
output[:, OUTPUT_NAMES.index("GPP_gCm2d")].mean().backward()  # params.grad: gradient of the mean GPP
```

`examples/calibration.py` is the original calibration problem in PyTorch, for both sites with calibration data; a test checks it against the R version.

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

You need Docker; nothing else has to be installed.

- `docker build --target test .` builds the wheel and runs all tests against it.
- `docker build --target wheel --output dist .` does the same and exports the tested wheel to `dist/`. CI (`.github/workflows/ci.yml`) runs this and ruff on every pull request; `just ci` runs the same workflow locally with [act](https://github.com/nektos/act).

To work on the code, open the VSCode Dev Container and run `just build` or `just test`.

The tests compare the output with the original R and gfortran version of BASFOR on all four example sites, and the gradients with finite differences for every parameter and output, for both variants.
