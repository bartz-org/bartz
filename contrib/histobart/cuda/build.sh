#!/usr/bin/env bash
# Build libhistobart.so. Needs nvcc and the XLA FFI headers shipped with jax.
# The register cap keeps at least two 256-thread blocks resident per SM.
set -euo pipefail
cd "$(dirname "$0")"
INC=$(${PYTHON:-python} -c "import jax.ffi; print(jax.ffi.include_dir())")
OUT=${1:-../histobart/libhistobart.so}
nvcc -O3 -std=c++17 -Xcompiler -fPIC -maxrregcount=128 \
  -gencode arch=compute_80,code=sm_80 -gencode arch=compute_89,code=sm_89 \
  -gencode arch=compute_100,code=sm_100 -gencode arch=compute_120,code=sm_120 \
  -gencode arch=compute_80,code=compute_80 \
  -c histobart.cu -o histobart.o
g++ -O2 -std=c++17 -fPIC -I"$INC" -c histobart_ffi.cc -o histobart_ffi.o
nvcc -shared histobart.o histobart_ffi.o -o "$OUT"
nvcc -O3 -std=c++17 sweep_bench.cu histobart.o -o sweep_bench
