"""
Holiday grid (Dec 2026): H2O-background TOI-561b runs with equilibrium condensate clouds (cloud wherever
T < Tcond, cld_vapour 'constant', cld_extent 'none'; transport is for the new year) on the
redox-buffered steam condensation curves of cloud_species.txt and the Mie optics of cloud_optics.txt.

Grid, 2 x 2 x 2 x 3 x 2 = 48 runs:
  species    SiO2, MgSiO3       (optics rows of the same name)
  redox      IW-2, IW+2         (rows <species>_steam_IW<m2|p2>_3000K_buf: volatile H:O buffered to the
                                 melt fO2 at the surface; H2/H2O ~ 9.3 at IW-2, ~0.093 at IW+2)
  Ps         1, 10 bar          (1 bar: from h2o_1bar_AD res0091 like the other cloud runs;
                                 10 bar: from the newest restart of the clear h2o_10bar_AD)
  x          1e-4, 1e-3, 1e-2   condensable mole fraction; cld_mh = cld_x_gas = x (cld_mh_coeff = 1)
  r_part     0.2, 1 um
Name: h2o_<Ps>bar_eq_<sio2|mgsio3>_<iwm2|iwp2>_x<1em4|1em3|1em2>_r<02|10>
Everything else is the base cloud run's (h2o_<Ps>bar_cld_rr_AD in H2O_cloud_3d.py: adding/dda, sp2 sponge,
f_cond 0.01), with the curve, rho_part, mu_gas and optics from the tables, as in H2O_cloud_steam_3d.py.

Caveats
  * IW-2 is ~90% H2 at the surface, but the GCM background is still H2O (mu, grey opacities): the IW-2
    runs use the reduced-gas Tcond in a steam GCM, a bracketing case rather than a self-consistent one.
  * Fit ranges (cloud_species.txt): MgSiO3 x reaches 5e-3 (IW-2) and 1.4e-3 (IW+2), so the MgSiO3
    x = 1e-2 runs extrapolate the curve (and need more Mg than this rock vapour holds at rock fraction 0.1).
  * MgSiO3 curves misfit FastChem by up to 35 K (IW-2) and 87 K (IW+2); SiO2 <= 18 K.

Protocol: 1 bar 30 segments (83 days), 10 bar 60 segments (167 days), 4000 min each; steady when the
albedo changes by < 0.005 over the last 10 segments (Check_cloud_3d.py). Rerunning resumes.

Usage
  python H2O_cloud_eqgrid_3d.py --list               # index, name, Tcond at 0.1 bar
  python H2O_cloud_eqgrid_3d.py --dry-run [names]    # tables, start points, namelist changes
  python H2O_cloud_eqgrid_3d.py <name> [<name> ...]  # run (resumes)
  python H2O_cloud_eqgrid_3d.py --index 7            # run grid member 7 (what the SLURM array does)
  sbatch --array=0-47%12 run_h2o_cloud_eqgrid_3d.sh
Needs two_stream_scatter_rad v1.12.1. Do not change or pull the code while runs are going.
"""

import copy
import itertools
import os
import sys

import numpy as np

import H2O_scatter_3d as R
import H2O_scatter_3d_solvers as S
import H2O_cloud_3d as C
import H2O_cloud_ptop_3d as P
import H2O_cloud_steam_3d as ST

EXP_ROOT = 'TOI_561b/scatter_h2o_3d_eqgrid'
SPECIES_FILE, OPTICS_FILE = ST.SPECIES_FILE, ST.OPTICS_FILE
FROM_TABLES = ST.FROM_TABLES

SPECIES = ['SiO2', 'MgSiO3']
REDOX = ['m2', 'p2']
PS = [1, 10]
XS = [1e-4, 1e-3, 1e-2]
RS = [0.2e-6, 1.0e-6]
N_SEG = {1: 30, 10: 60}
BASE_CLOUD = {1: 'h2o_1bar_cld_rr_AD', 10: 'h2o_10bar_cld_rr_AD'}
# fitted x range of each curve (cloud_species.txt), for the extrapolation warning
X_RANGE = {('SiO2', 'm2'): (9.2e-5, 9.0e-2), ('SiO2', 'p2'): (2.0e-5, 1.9e-2),
           ('MgSiO3', 'm2'): (5.2e-6, 5.1e-3), ('MgSiO3', 'p2'): (1.6e-6, 1.4e-3)}


def _xtag(x):
    return f'x1em{-int(round(np.log10(x)))}'


def _rtag(r):
    return f'r{int(round(r * 1e7)):02d}'


# name: (Ps, species row, optics species, r, x, species, redox)
RUNS = {}
for ps, sp, rd, x, r in itertools.product(PS, SPECIES, REDOX, XS, RS):
    name = f'h2o_{ps}bar_eq_{sp.lower()}_iw{rd}_{_xtag(x)}_{_rtag(r)}'
    RUNS[name] = (ps, f'{sp}_steam_IW{rd}_3000K_buf', sp, r, x, sp, rd)
NAMES = list(RUNS)


def exp_name(name):
    return f'{EXP_ROOT}/{name}'


def check_tables(name):
    """Species row (cld_mh_coeff must be 1) and the sw + lw optics rows; returns (A, B, pc, optics)."""
    ps, row, osp, r, x, sp, rd = RUNS[name]
    srows = ST.read_rows(SPECIES_FILE, 7).get(row.upper())
    if not srows or len(srows) != 1:
        sys.exit(f'{name}: need exactly one row {row} in {SPECIES_FILE}')
    A, B, pc, mc = (float(v) for v in srows[0][1:5])
    if mc != 1:
        sys.exit(f'{name}: {row} has cld_mh_coeff = {mc}; cld_mh = x gives the log10 x term only for 1')
    orows = [f for f in ST.read_rows(OPTICS_FILE, 7).get(osp.upper(), [])
             if abs(float(f[1]) - r * 1e6) <= 1e-3 * r * 1e6]
    if sorted(f[2].lower() for f in orows) != ['lw', 'sw']:
        sys.exit(f'{name}: need one sw and one lw row for {osp}, r = {r * 1e6:g} um in {OPTICS_FILE}')
    return A, B, pc, {f[2].lower(): f for f in orows}


def tcond(name, p_bar):
    A, B, pc, _ = check_tables(name)
    x = RUNS[name][4]
    return B / (A - pc * np.log10(p_bar) - np.log10(x))


def build(name):
    ps, row, osp, r, x, sp, rd = RUNS[name]
    rad_mod, nml = C.build(BASE_CLOUD[ps])
    nml = copy.deepcopy(nml)
    sr = nml['two_stream_scatter_rad_nml']
    for k in FROM_TABLES:
        sr.pop(k, None)
    sr.update({
        'cld_extent': 'none', 'cld_vapour': 'constant',
        'cld_species_file': SPECIES_FILE, 'cld_species': row,
        'cld_optics_file': OPTICS_FILE, 'cld_optics_species': osp, 'cld_r_part': float(r),
        'cld_x_gas': float(x), 'cld_mh': float(x),
    })
    return rad_mod, nml


def start_restart(name):
    """(restart archive or None, message). Never a cold start."""
    ps = RUNS[name][0]
    if ps == 1:
        return P.start_restart()
    f, msg = C.start_point(BASE_CLOUD[ps], False)
    return (f, msg) if f else (None, msg + ' (refusing a cold start: spin up h2o_10bar_AD first)')


def done_segments(name):
    return P.last_restart(exp_name(name)) or 0


def run(name, nseg):
    from isca import Experiment, Namelist
    rad_mod, nml = build(name)
    exp = Experiment(exp_name(name), codebase=S.CB)
    exp.clear_rundir()
    exp.diag_table = C.make_diag(rad_mod)
    exp.namelist = Namelist(nml)
    first = done_segments(name) + 1
    if first == 1:
        restart, msg = start_restart(name)
        if restart is None:
            sys.exit(f'{name}: {msg}')
        print(f'{name}: start from {msg}', flush=True)
        exp.run(1, restart_file=restart, num_cores=R.NCORES, overwrite_data=False)
        first = 2
    else:
        print(f'{name}: resuming at segment {first}', flush=True)
    for i in range(first, nseg + 1):
        exp.run(i, num_cores=R.NCORES, overwrite_data=False)
    return f'{name}: segments 1-{nseg} done'


def describe(name):
    ps, row, osp, r, x, sp, rd = RUNS[name]
    lo, hi = X_RANGE[(sp, rd)]
    warn = '' if lo <= x <= hi else f'  [x outside the fitted {lo:.1e}-{hi:.1e}: extrapolated]'
    ts = ', '.join(f'{tcond(name, p):.0f}' for p in (1e-3, 1e-2, 1e-1, 1.0))
    return f'{name:<38s} {row:<26s} Tcond {ts} K at 1e-3/1e-2/0.1/1 bar{warn}'


if __name__ == '__main__':
    argv = sys.argv[1:]
    dry, force, lst = '--dry-run' in argv, '--force' in argv, '--list' in argv
    names = []
    if '--index' in argv:
        i = int(argv[argv.index('--index') + 1])
        if not 0 <= i < len(NAMES):
            sys.exit(f'--index {i}: grid has {len(NAMES)} members (0-{len(NAMES) - 1})')
        names = [NAMES[i]]
        argv = [a for k, a in enumerate(argv) if k not in (argv.index('--index'), argv.index('--index') + 1)]
    names += [a for a in argv if not a.startswith('-')]
    for n in names:
        if n not in RUNS:
            sys.exit(f'unknown run {n}; python H2O_cloud_eqgrid_3d.py --list')

    if lst:
        for i, n in enumerate(NAMES):
            print(f'{i:3d}  {describe(n)}')
        sys.exit(0)

    names = names or NAMES
    _, _, msg = R.get_opacities()
    print('\n'.join(msg))
    print(f'{len(names)} runs under {EXP_ROOT}/; segments of {R.MINUTES_PER_RUN} min: '
          + ', '.join(f'{ps} bar {n}' for ps, n in N_SEG.items()))
    for n in names:
        print('  ' + describe(n))
        ps, row, osp, r, x, sp, rd = RUNS[n]
        opt = check_tables(n)[3]
        print('      optics ' + '; '.join(f'{b}: Q {opt[b][4]}, w0 {opt[b][5]}, g {opt[b][6]}' for b in ('sw', 'lw'))
              + f'  (r = {r * 1e6:g} um)')
        d = done_segments(n)
        print(f'      {d}/{N_SEG[ps]} segments done' if d else f'      start: {start_restart(n)[1]}')

    if dry:
        for ps in PS:
            n = next(m for m in names if RUNS[m][0] == ps) if any(RUNS[m][0] == ps for m in names) else None
            if n is None:
                continue
            _, nml = build(n)
            _, base = C.build(BASE_CLOUD[ps])
            sr, b = nml['two_stream_scatter_rad_nml'], base['two_stream_scatter_rad_nml']
            print(f'  [{n}] set vs {BASE_CLOUD[ps]}: {dict((k, v) for k, v in sr.items() if b.get(k) != v)}')
            print(f'      from the tables instead of the namelist: {[k for k in b if k not in sr]}')
        sys.exit(0)

    from isca import GreyCodeBase, GFDL_BASE
    S.CB = GreyCodeBase.from_directory(GFDL_BASE)
    S.compile_locked(S.CB, force)
    for n in names:
        print(run(n, N_SEG[RUNS[n][0]]), flush=True)
