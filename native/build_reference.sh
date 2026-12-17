#!/bin/bash
# Builds basfor/BASFOR_conif.so with gfortran, without Enzyme: the reference for the R scripts.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
model="$root/basfor/model"

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
cd "$work"

gfortran -cpp -std=f2008 -fPIC -O3 -c -fdefault-real-8 "$model"/{parameters,environment,management,tree,belowgroundres,soil,set_params,BASFOR}.f90
gfortran -shared -o "$root/basfor/BASFOR_conif.so" {parameters,environment,management,tree,belowgroundres,soil,set_params,BASFOR}.o
