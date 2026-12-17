# ADBASFOR

The Fortran forest model BASFOR, differentiated with [Enzyme](https://github.com/EnzymeAD/Enzyme) and wrapped as a PyTorch operation. Only the coniferous variant is differentiated.

This is a fork of [BASFOR 1.0](https://github.com/MarcelVanOijen/BASFOR) by Marcel van Oijen and David Cameron (Centre for Ecology & Hydrology, Edinburgh).

`examples/calibration.py` is the original calibration problem in PyTorch; a test checks it against the R version.

## Layout

| Path | Content |
|---|---|
| `basfor/` | The original BASFOR 1.0 with two small edits to the Fortran code |
| `CMakeLists.txt` | The build: Fortran → LLVM IR → Enzyme → shared library |
| `native/` | C wrapper, state reset, Enzyme entry point and the reference build for the tests |
| `adbasfor/` | Python package, including the settings of the example site |
| `examples/` | The calibration problem in PyTorch |

To see every change to the original: `git diff 15f9752 HEAD:basfor`

## Build and test

You need Docker; nothing else has to be installed.

- `docker build --target test .` builds the wheel and runs all tests against it.
- `docker build --target wheel --output dist .` does the same and exports the tested wheel to `dist/`. CI (`.github/workflows/ci.yml`) runs this and ruff on every pull request; `just ci` runs the same workflow locally with [act](https://github.com/nektos/act).

To work on the code, open the VSCode Dev Container and run `just build` or `just test`.

The tests compare the output with the original R and gfortran version of BASFOR, and the gradients with finite differences for every parameter and output.
