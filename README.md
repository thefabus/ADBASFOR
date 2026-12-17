# ADBASFOR

The Fortran forest model BASFOR, differentiated with [Enzyme](https://github.com/EnzymeAD/Enzyme) and wrapped as a PyTorch operation. Only the coniferous variant is differentiated.

This is a fork of [BASFOR 1.0](https://github.com/MarcelVanOijen/BASFOR) by Marcel van Oijen and David Cameron (Centre for Ecology & Hydrology, Edinburgh).

## Layout

| Path | Content |
|---|---|
| `basfor/` | The original BASFOR 1.0 with two small edits to the Fortran code |
| `native/` | C wrapper, state reset, Enzyme entry point and build scripts |
| `adbasfor/` | Python package |
| `notebooks/` | Model run and gradient-based parameter fit |

To see every change to the original: `git diff 15f9752 HEAD:basfor`

## Build

1. Open the VSCode Dev Container. The Docker build might take a while.
2. Compile the shared library: `native/build.sh`
3. Open the notebooks in `notebooks/`.

To compare with the original R version, run `native/build_reference.sh` and `Rscript native/run_reference.R`, then `notebooks/run_BASFOR_CONIFEROUS-1.ipynb`.

To build a Python wheel into `dist/`, run `python -m build --wheel`. If it does not install or import in another environment, match the Ubuntu, LLVM and Python versions in `.devcontainer/Dockerfile`.
