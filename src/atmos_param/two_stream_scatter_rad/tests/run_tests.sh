#!/bin/bash
# Standalone tests for scatter_rt_solvers (v1.7). Needs only gfortran; no FMS/MPI/netCDF.
#   test_solvers : exact limits of the solver module (energy closure, layer splitting,
#                  Kirchhoff, pure absorption vs 2E3, conservative scattering)
#   drive_column : the real two_stream_scatter_rad.F90 in one column via FMS stubs;
#                  clear sky and a thick cloud deck, each solver vs its own 64x-refined run
#   test_cold_trap : v1.9 cld_vapour options ('constant' = v1.8 tau, 'excess', 'cold_trap')
#                    against analytic results in one column; exits 1 on any FAIL
#   test_cld_optics : v1.11 cloud-optics table (cld_optics_file): table = namelist values
#                     bit for bit, and every malformed-table case stops with FATAL
#   test_cld_species : v1.12 condensate-species table (cld_species_file): table = namelist
#                      values bit for bit, Tcond from the table row, FATAL cases
#   test_lw_bands : v1.14 multi-band (picket fence) LW: n_lw_bands = 1 unchanged, identical bands =
#                   one band, two bands = sum of one-band runs with pi B scaled by the share,
#                   isothermal limit, table rows lw1..lw8, FATAL cases (DDA and Toon89)
#   test_lw_beta : v1.15 calibrated picket fence: lw_beta_file (T-dependent Planck shares) and
#                  lw_alpha_band (kappa ~ p**alpha): constant table = lw_band_frac bit for bit, identical
#                  bands = one band, isothermal limit, alpha vs the same column tau, band assignment, FATAL cases
#   test_sw_bands : v1.13 multi-band SW: n_sw_bands = 1 unchanged, identical bands = one band,
#                   different bands = sum of one-band runs, table rows sw1..sw8, per-band energy
#                   closure, FATAL cases
set -e
set -o pipefail       # a FAIL inside './test | grep' stops the script
SRC=$(cd "$(dirname "$0")/.." && pwd)
B=$(mktemp -d); cd "$B"
F="-O2 -fdefault-real-8 -fdefault-double-8 -cpp -ffree-line-length-none -fcheck=all -ffpe-trap=invalid,zero,overflow"
gfortran $F -c "$SRC/tests/fms_stubs.f90" "$SRC/scatter_rt_solvers.F90"
gfortran $F -c "$SRC/two_stream_scatter_rad.F90"
gfortran $F "$SRC/tests/test_solvers.f90" scatter_rt_solvers.o -o test_solvers
gfortran $F "$SRC/tests/drive_column.f90" two_stream_scatter_rad.o scatter_rt_solvers.o fms_stubs.o -o drive_column
gfortran $F "$SRC/tests/test_cold_trap.f90" two_stream_scatter_rad.o scatter_rt_solvers.o fms_stubs.o -o test_cold_trap
gfortran $F "$SRC/tests/test_cld_optics.f90" two_stream_scatter_rad.o scatter_rt_solvers.o fms_stubs.o -o test_cld_optics
gfortran $F "$SRC/tests/test_cld_species.f90" two_stream_scatter_rad.o scatter_rt_solvers.o fms_stubs.o -o test_cld_species
gfortran $F "$SRC/tests/test_sw_bands.f90" two_stream_scatter_rad.o scatter_rt_solvers.o fms_stubs.o -o test_sw_bands
gfortran $F "$SRC/tests/test_lw_bands.f90" two_stream_scatter_rad.o scatter_rt_solvers.o fms_stubs.o -o test_lw_bands
gfortran $F "$SRC/tests/test_lw_beta.f90" two_stream_scatter_rad.o scatter_rt_solvers.o fms_stubs.o -o test_lw_beta
./test_solvers
./drive_column | grep -E "^===|^   (solver|centred|adding|dda|toon89) "
./test_cold_trap | grep -v "two_stream_scatter_rad:"
./test_cld_optics | grep -v "two_stream_scatter_rad:"
for c in missing_r missing_sp missing_band dup badline badband nofile; do
  set +e; out=$(./test_cld_optics $c 2>&1); st=$?; set -e
  if [ $st -eq 2 ]; then echo "PASS  FATAL on $c: $(echo "$out" | grep -m1 -o 'cld_optics_file.*\|cannot open.*')"
  else echo "FAIL  $c: status $st"; echo "$out" | tail -3; exit 1; fi
done
./test_cld_species | grep -v "two_stream_scatter_rad:"
for c in missing_sp dup badline nofile; do
  set +e; out=$(./test_cld_species $c 2>&1); st=$?; set -e
  if [ $st -eq 2 ]; then echo "PASS  FATAL on $c: $(echo "$out" | grep -m1 -o 'cld_species_file.*\|cannot open.*')"
  else echo "FAIL  $c: status $st"; echo "$out" | tail -3; exit 1; fi
done
./test_sw_bands | grep -v "two_stream_scatter_rad:"
for c in sum centred nbands nofrac badband; do
  set +e; out=$(./test_sw_bands $c 2>&1); st=$?; set -e
  if [ $st -eq 2 ]; then echo "PASS  FATAL on $c: $(echo "$out" | grep -m1 -o 'n_sw_bands.*\|sw_band_frac.*\|band must.*')"
  else echo "FAIL  $c: status $st"; echo "$out" | tail -3; exit 1; fi
done
./test_lw_bands | grep -v "two_stream_scatter_rad:"
for c in lwsum lwcentred lwnofrac; do
  set +e; out=$(./test_lw_bands $c 2>&1); st=$?; set -e
  if [ $st -eq 2 ]; then echo "PASS  FATAL on $c: $(echo "$out" | grep -m1 -o 'n_lw_bands.*\|lw_band_frac.*')"
  else echo "FAIL  $c: status $st"; echo "$out" | tail -3; exit 1; fi
done
./test_lw_beta | grep -v "two_stream_scatter_rad:"
for c in betacols betaorder betan1 betasum alphaneg; do
  set +e; out=$(./test_lw_beta $c 2>&1); st=$?; set -e
  if [ $st -eq 2 ]; then echo "PASS  FATAL on $c: $(echo "$out" | grep -m1 -o 'lw_beta_file.*\|lw_alpha_band.*')"
  else echo "FAIL  $c: status $st"; echo "$out" | tail -3; exit 1; fi
done
echo "build dir: $B"
