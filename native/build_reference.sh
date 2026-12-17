#!/bin/bash
# Builds basfor/BASFOR_coniferous.so and basfor/BASFOR_deciduous.so with gfortran, without Enzyme:
# the references for the R scripts. The flags follow basfor/compile_BASFOR_gfortran_*.bat.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
model="$root/basfor/model"
units=(parameters environment management tree belowgroundres soil set_params BASFOR)
sources=("${units[@]/#/$model/}")
sources=("${sources[@]/%/.f90}")

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

# build_variant <name> [defines...], each in its own directory, so that the .mod files stay apart.
build_variant() {
  local name="$1"
  shift
  mkdir "$work/$name"
  cd "$work/$name"
  gfortran -cpp "$@" -std=f2008 -fPIC -O3 -c -fdefault-real-8 "${sources[@]}"
  gfortran -shared -o "$root/basfor/BASFOR_$name.so" "${units[@]/%/.o}"
}

build_variant coniferous
build_variant deciduous -Ddeciduous
