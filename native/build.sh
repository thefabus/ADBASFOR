#!/bin/bash
# Builds adbasfor/lib/BASFOR_conif.so: Fortran -> LLVM IR -> Enzyme -> shared library.
set -euo pipefail

: "${LLVM_VERSION:?set LLVM_VERSION, e.g. 16}"
root="$(cd "$(dirname "$0")/.." && pwd)"
enzyme="${ENZYME_PLUGIN:-/opt/Enzyme/enzyme/build/Enzyme/LLVMEnzyme-$LLVM_VERSION.so}"
model="$root/basfor/model"
native="$root/native"

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
cd "$work"

flang-new-$LLVM_VERSION -fPIC -O0 -fdefault-real-8 -cpp -g -S -emit-llvm "$model"/{parameters,environment,management,tree,belowgroundres,soil,set_params}.f90 "$native/reset.f90" "$model/BASFOR.f90" "$native/basfor_c.f90"
clang++-$LLVM_VERSION -S -emit-llvm -o adbasfor.ll "$native/adbasfor.cpp"

python3 "$native/replace_fortran_contiguous.py" BASFOR.ll basfor_c.ll

llvm-link-$LLVM_VERSION {parameters,environment,management,tree,belowgroundres,soil,set_params,BASFOR,basfor_c,adbasfor,reset}.ll -o merged.bc

opt-$LLVM_VERSION -passes="instcombine,dce" merged.bc -o merged_opt.bc
# BASFOR keeps its state in module variables. Without -enzyme-global-activity, Enzyme silently
# drops the derivative of every load from a global it has not created a shadow for yet.
opt-$LLVM_VERSION merged_opt.bc -load="$enzyme" --load-pass-plugin="$enzyme" -passes=enzyme -enzyme-global-activity -o output.ll -S

flang-new-$LLVM_VERSION -shared -std=f2018 -O3 -g -o "$root/adbasfor/lib/BASFOR_conif.so" output.ll -L "/usr/lib/llvm-$LLVM_VERSION/lib"
