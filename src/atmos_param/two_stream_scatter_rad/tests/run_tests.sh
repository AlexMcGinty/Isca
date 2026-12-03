#!/bin/bash
# Standalone tests for scatter_rt_solvers (v1.7). Needs only gfortran; no FMS/MPI/netCDF.
#   test_solvers : exact limits of the solver module (energy closure, layer splitting,
#                  Kirchhoff, pure absorption vs 2E3, conservative scattering)
#   drive_column : the real two_stream_scatter_rad.F90 in one column via FMS stubs;
#                  clear sky and a thick cloud deck, each solver vs its own 64x-refined run
set -e
SRC=$(cd "$(dirname "$0")/.." && pwd)
B=$(mktemp -d); cd "$B"
F="-O2 -fdefault-real-8 -fdefault-double-8 -cpp -ffree-line-length-none -fcheck=all -ffpe-trap=invalid,zero,overflow"
gfortran $F -c "$SRC/tests/fms_stubs.f90" "$SRC/scatter_rt_solvers.F90"
gfortran $F -c "$SRC/two_stream_scatter_rad.F90"
gfortran $F "$SRC/tests/test_solvers.f90" scatter_rt_solvers.o -o test_solvers
gfortran $F "$SRC/tests/drive_column.f90" two_stream_scatter_rad.o scatter_rt_solvers.o fms_stubs.o -o drive_column
./test_solvers
./drive_column | grep -E "^===|^   (solver|centred|adding|dda|toon89) "
echo "build dir: $B"
