#!/bin/bash
# Clear-sky radiative-equilibrium resolution test with the 3D H2O settings (10 bar, hemi kappas):
# each LW solver at L40..L1280 on the Isca uneven-sigma grid, compared with its own L1280.
# Needs only gfortran + numpy; ~10 s. Usage: ./run_re_column.sh [ps_bar] [mu0]
set -e
SRC=$(cd "$(dirname "$0")/.." && pwd); PS=${1:-10}; MU=${2:-0.5}
B=$(mktemp -d); cd "$B"
F="-O2 -fdefault-real-8 -fdefault-double-8 -cpp -ffree-line-length-none"
gfortran $F -c "$SRC/tests/fms_stubs.f90" "$SRC/scatter_rt_solvers.F90" "$SRC/two_stream_scatter_rad.F90"
gfortran $F "$SRC/tests/re_column.f90" *.o -o re_column
for n in 40 60 80 160 320 640 1280; do for s in centred dda toon89; do
  ./re_column $s $n $PS ${s}_${n}.txt $MU | tail -1; done; done
python3 "$SRC/tests/re_column_cmp.py"
echo "build dir: $B"
