#!/bin/bash
# Stage A of the two-band SW test: build sw_window_column (real two_stream_scatter_rad + FMS stubs)
# and run the sweep (visible-window kappa x Rayleigh x cloud slab, combined into two bands).
# Needs only gfortran + numpy; a few seconds. Extra arguments go to sw_window_sweep.py, e.g.
#   ./run_sw_window.sh --fvis 0.67 --ptop 1e4 --pbot 2e4 --csv sw_window.csv
set -e
set -o pipefail
SRC=$(cd "$(dirname "$0")/.." && pwd)
B=$(mktemp -d); cd "$B"
F="-O2 -fdefault-real-8 -fdefault-double-8 -cpp -ffree-line-length-none -fcheck=all -ffpe-trap=invalid,zero,overflow"
gfortran $F -c "$SRC/tests/fms_stubs.f90" "$SRC/scatter_rt_solvers.F90" "$SRC/two_stream_scatter_rad.F90"
gfortran $F "$SRC/tests/sw_window_column.f90" *.o -o sw_window_column
python3 "$SRC/tests/sw_window_sweep.py" --exe ./sw_window_column "$@"
echo "build dir: $B"
