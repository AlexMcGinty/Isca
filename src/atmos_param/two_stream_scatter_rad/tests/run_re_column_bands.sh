#!/bin/bash
# Multi-band radiative-equilibrium check: the real module (v1.13 SW bands + v1.14 picket-fence LW,
# dda and toon89) on the Isca uneven-sigma grid at L40..L160, against the exact pure-absorption RE
# for the same bands (the fitting notebook's model) and, optionally, the AGNI profiles it was fitted to.
# Needs gfortran, numpy, scipy (+ netCDF4 for --agni); ~15 s.
# Usage: ./run_re_column_bands.sh [opts.nml] [mu0] [AGNI .nc files...]
set -e
SRC=$(cd "$(dirname "$0")/.." && pwd)
NML=$(realpath "${1:-$SRC/tests/re_column_joint_pf.nml}"); MU=${2:-0.667}; shift $(( $# > 2 ? 2 : $# ))
AG=(); for f in "$@"; do AG+=("$(realpath "$f")"); done
B=$(mktemp -d); cd "$B"
F="-O2 -fdefault-real-8 -fdefault-double-8 -cpp -ffree-line-length-none"
gfortran $F -c "$SRC/tests/fms_stubs.f90" "$SRC/scatter_rt_solvers.F90" "$SRC/two_stream_scatter_rad.F90"
gfortran $F "$SRC/tests/re_column.f90" *.o -o re_column
OUT=()
for ps in 10 1; do for n in 40 60 80 160; do for s in dda toon89; do
  ./re_column $s $n $ps ${s}_${ps}bar_L${n}.txt $MU 1.2477e-3 5.1637e-4 "$NML" | tail -1
  OUT+=(${s}_${ps}bar_L${n}.txt); done; done; done
if [ ${#AG[@]} -gt 0 ]; then
  python3 "$SRC/tests/re_column_bands.py" "$NML" "${OUT[@]}" --mu $MU --agni "${AG[@]}"
else
  python3 "$SRC/tests/re_column_bands.py" "$NML" "${OUT[@]}" --mu $MU
fi
echo "build dir: $B"
