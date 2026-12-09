"""
Cloud-top sweep for the 1 bar TOI-561b cloudy 3D run (h2o_1bar_cld_rr_AD: pure H2O, fitted grey
opacities, adding / dda, 64 x 32 x 40, R&R MgSiO3 optics with the Mie omega_SW, sp2 sponge).

Question: how much of the cloud effect in h2o_1bar_cld_rr_AD comes from cloud high in the
atmosphere? With cld_extent = 'none' and unlimited vapour (cld_x_gas = 1e-3 everywhere), the
nightside is cloudy up to the model top: 76% of cloudy nightside columns have the cloud top in
the top layer (mean nightside cloud top 0.27 hPa), and the nightside top levels are 140-220 K
colder than clear. The dayside cloud tops are deep (~260 hPa). Against the clear h2o_1bar_AD_sp2,
the run has albedo 0.083, day/night OLR ratio 9.0 vs 7.0, nightside Tb -125 K, thermal
phase-curve amplitude 0.926 vs 0.908. A cap on the cloud top stands in for a vapour supply that
does not reach the upper atmosphere.

Method: cld_extent = 'thick' with cld_thick_ptop = cap. In two_stream_scatter_rad this clears
every cell whose full-level pressure is below the cap and leaves the cells below it exactly as
in 'none' (cloudy only where T < Tcond). Nothing else changes from h2o_1bar_cld_rr_AD.

Runs (saved under TOI_561b/scatter_h2o_3d_SiO2/), cap in hPa:
  h2o_1bar_cld_rr_none    no cap: 'none', control rerun of h2o_1bar_cld_rr_AD with this
                          protocol (15 segments from the same restart) in this directory
  h2o_1bar_cld_rr_pt1     1 hPa     clears the top 5 levels (to 0.87 hPa; the sp2 sponge layer)
  h2o_1bar_cld_rr_pt10    10 hPa    the cap of the column tests (Scatter_cloud_port_col.py)
  h2o_1bar_cld_rr_pt30    30 hPa
  h2o_1bar_cld_rr_pt100   100 hPa   about the clear-gas LW photosphere (g/kappa_th ~ 90 hPa)
  h2o_1bar_cld_rr_pt300   300 hPa   clears 21 levels (to 261 hPa), i.e. down to the dayside
                          cloud tops (~260 hPa): cloud only below the SW photosphere
                          (g/kappa_v ~ 210 hPa at mu = 1)
Expectation: the nightside cooling and the higher day/night ratio shrink as the cap deepens;
the albedo changes little until the cap reaches the dayside cloud tops.

Cloud-mass sweep (added Dec 9): at fixed cloud top, vary the condensed fraction cld_f_cond
(base 0.01) with uniform mixing (cld_vapour 'constant', cld_x_gas = 1e-3). The cloud optical
depth is tau = 3 Q f_cond m_g / (4 r rho) with m_g proportional to cld_x_gas, so this sweep also
stands for the gas abundance, particle size and density (tau ~ f_cond x_gas / (r rho)) at the
same optics. Two cloud tops test whether the response to cloud mass depends on vertical extent:
  1 hPa  (1 mbar, the module default; ~uncapped: kept 92-96% of the cloud effect)
  10 hPa (kept 52-62%; near the cloud top of the f_sed = 1 column cold trap)
  h2o_1bar_cld_rr_pt1_f{1e-3,3e-3,3e-2,1e-1}    cap 1 hPa,  f_cond 0.001, 0.003, 0.03, 0.1
  h2o_1bar_cld_rr_pt10_f{1e-3,3e-3,3e-2,1e-1}   cap 10 hPa, f_cond 0.001, 0.003, 0.03, 0.1
The f_cond = 0.01 points are h2o_1bar_cld_rr_pt1 and h2o_1bar_cld_rr_pt10. Same protocol.

Cold-trap runs (v1.9, added Dec 9): cld_vapour = 'cold_trap' with no cap (cld_extent 'none'): the
total condensible enters the bottom layer at cld_x_gas and is carried up while the condensate
settles at rate cld_f_sed (Ackerman & Marley 2001), so the cloud top and the vertical profile of
cloud mass come out of the temperature field rather than a cap. This is the no-transport limit
(no horizontal vapour transport); the 'constant' runs above are the unlimited-supply limit.
Because f_sed and f_cond trade off in the thermal observables and no single cloud optical depth
predicts them (cap and f_cond sweeps), it is run at two cloud masses:
  h2o_1bar_cld_rr_ct_fs{03,1,3}_f1e-2   f_sed 0.3, 1, 3 at f_cond 0.01 (compare: _none, _pt*)
  h2o_1bar_cld_rr_ct_fs{03,1,3}_f1e-1   f_sed 0.3, 1, 3 at f_cond 0.1  (compare: _pt1_f1e-1, _pt10_f1e-1)
In the column (Scatter_cold_trap_col.py, day column) f_sed 0.3 / 1 / 3 put the cloud top at
2.6 / 23 / 310 hPa and removed the cloud above 10 hPa for f_sed >= 1, so expect f_sed = 1 to sit
between the 10 and 30 hPa caps and f_sed = 3 near the 300 hPa cap at the same f_cond. The cold-trap
runs also write cld_qt_frac and cld_cond_frac to atmos_10period. Same protocol.

Protocol: every run restarts from h2o_1bar_AD res0091 (clear, spun up; scatter_h2o_3d/), the same
start as h2o_1bar_cld_rr_AD, and runs N_SEG = 15 segments (42 days). In h2o_1bar_cld_rr_AD the
TOA observables were steady from segment 1 (albedo 0.081-0.086 over 60 segments) and the heat
storage passed (-2.2e-5 of the insolation over the last 10 segments): compare the means of
segments 6-15. Same diagnostics as H2O_cloud_3d.py (atmos_10period, atmos_movie, atmos_snap3d).

Usage
  python H2O_cloud_ptop_3d.py --dry-run               # caps, namelist differences, start point
  python H2O_cloud_ptop_3d.py h2o_1bar_cld_rr_pt10    # one run, N_SEG segments (resumes)
  python H2O_cloud_ptop_3d.py --segments 5 ...        # stop after 5 segments
  sbatch run_h2o_cloud_ptop_3d.sh                     # the six cap runs as a SLURM array
  sbatch run_h2o_cloud_fcond_3d.sh                    # the eight f_cond runs
  sbatch run_h2o_cloud_ctrap_3d.sh                    # the six cold-trap runs
Checks: Check_cloud_3d.py h2o_1bar_cld_rr_pt10 h2o_1bar_cld_rr_none h2o_1bar_AD_sp2 --nseg 10
Only the compile is serialised (the grey-codebase lock of H2O_scatter_3d_solvers.py). Do not
change or pull the code while runs are going.
"""

import copy
import glob
import os
import re
import sys

import H2O_scatter_3d as R
import H2O_scatter_3d_solvers as S
import H2O_cloud_3d as C

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
EXP_ROOT = 'TOI_561b/scatter_h2o_3d_SiO2'
BASE_CLOUD = 'h2o_1bar_cld_rr_AD'      # H2O_cloud_3d.py run whose namelist is copied
START_RUN = 'h2o_1bar_AD'              # clear run to restart from (in R.EXP_ROOT)
START_RES = 91                         # same restart as h2o_1bar_cld_rr_AD
N_SEG = 15                             # x 4000 min = 42 days

# name: cloud-top cap [Pa] (None = cld_extent 'none')
RUNS = {
    'h2o_1bar_cld_rr_none':  None,
    'h2o_1bar_cld_rr_pt1':   1.0e2,
    'h2o_1bar_cld_rr_pt10':  1.0e3,
    'h2o_1bar_cld_rr_pt30':  3.0e3,
    'h2o_1bar_cld_rr_pt100': 1.0e4,
    'h2o_1bar_cld_rr_pt300': 3.0e4,
}
# cloud-mass sweep: name -> cld_f_cond, at the cap of the base name (base f_cond = 0.01)
F_COND = {}
for _cap_run in ('h2o_1bar_cld_rr_pt1', 'h2o_1bar_cld_rr_pt10'):
    for _tag, _f in (('1e-3', 1e-3), ('3e-3', 3e-3), ('3e-2', 3e-2), ('1e-1', 1e-1)):
        RUNS[f'{_cap_run}_f{_tag}'] = RUNS[_cap_run]
        F_COND[f'{_cap_run}_f{_tag}'] = _f
# cold-trap runs: name -> (cld_f_sed, cld_f_cond), no cap
COLD_TRAP = {}
for _ftag, _f in (('1e-2', 1e-2), ('1e-1', 1e-1)):
    for _stag, _fs in (('03', 0.3), ('1', 1.0), ('3', 3.0)):
        COLD_TRAP[f'h2o_1bar_cld_rr_ct_fs{_stag}_f{_ftag}'] = (_fs, _f)
        RUNS[f'h2o_1bar_cld_rr_ct_fs{_stag}_f{_ftag}'] = None
CT_DIAG = ['cld_qt_frac', 'cld_cond_frac']


def exp_name(name):
    return f'{EXP_ROOT}/{name}'


def build(name):
    rad_mod, nml = C.build(BASE_CLOUD)
    nml = copy.deepcopy(nml)
    sr = nml['two_stream_scatter_rad_nml']
    cap = RUNS[name]
    if cap is None:
        sr['cld_extent'] = 'none'
    else:
        sr['cld_extent'] = 'thick'
        sr['cld_thick_ptop'] = float(cap)
    if name in F_COND:
        sr['cld_f_cond'] = float(F_COND[name])
    if name in COLD_TRAP:
        sr['cld_vapour'] = 'cold_trap'
        sr['cld_f_sed'], sr['cld_f_cond'] = (float(v) for v in COLD_TRAP[name])
    return rad_mod, nml


def last_restart(exp):
    fl = glob.glob(os.path.join(S_DATA(), exp, 'restarts', 'res*.tar.gz'))
    nums = [int(re.search(r'res(\d+)\.tar\.gz', f).group(1)) for f in fl]
    return max(nums) if nums else None


def S_DATA():
    import H2O_scatter_3d_snaps as SN
    return SN.DATA


def start_restart():
    f = os.path.join(S_DATA(), R.exp_name(START_RUN), 'restarts', f'res{START_RES:04d}.tar.gz')
    if not os.path.exists(f):
        return None, f'{f} not found'
    return f, f'{START_RUN} res{START_RES:04d} ({f})'


def done_segments(name):
    return last_restart(exp_name(name)) or 0


def levels_removed(cap, ps_bar=1, nlev=40):
    """Full levels (at ps = Ps) above the cap, i.e. always cloud-free."""
    if cap is None:
        return 0, None
    sh = R.sigma_half(nlev)
    pf = 0.5 * (sh[1:] + sh[:-1]) * ps_bar * 1e5
    n = int((pf < cap).sum())
    return n, (pf[n - 1] if n else None)


def describe(name):
    cap = RUNS[name]
    if name in COLD_TRAP:
        fs, f = COLD_TRAP[name]
        return f'  {name:30s} cold trap, f_sed {fs:g}, f_cond {f:g}, no cap'
    if cap is None:
        return f'  {name:30s} no cap (cld_extent none), f_cond {C.CLOUD["cld_f_cond"]:g}'
    n, p = levels_removed(cap)
    lev = f'{n} levels cloud-free (to {p/100:.3g} hPa)' if n else 'no level above the cap'
    f = F_COND.get(name, C.CLOUD['cld_f_cond'])
    return f'  {name:30s} cap {cap/100:6.3g} hPa, f_cond {f:g}: {lev}'


def run(name, nseg):
    from isca import Experiment, Namelist
    rad_mod, nml = build(name)
    exp = Experiment(exp_name(name), codebase=S.CB)
    exp.clear_rundir()
    exp.diag_table = C.make_diag(rad_mod)
    if name in COLD_TRAP:
        for f in CT_DIAG:
            exp.diag_table.add_field(rad_mod, f, time_avg=True, files=['atmos_10period'])
    exp.namelist = Namelist(nml)
    first = done_segments(name) + 1
    if first == 1:
        restart, msg = start_restart()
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


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('-')]
    dry = '--dry-run' in sys.argv
    force = '--force' in sys.argv
    nseg = N_SEG
    if '--segments' in sys.argv:
        nseg = int(sys.argv[sys.argv.index('--segments') + 1])
        args = [a for a in args if a != str(nseg)]
    names = args or list(RUNS)
    for n in names:
        if n not in RUNS:
            sys.exit(f'unknown run {n}; choose from {list(RUNS)}')

    _, _, msg = R.get_opacities()
    print('\n'.join(msg))
    print(f'{nseg} segments x {R.MINUTES_PER_RUN} min = {nseg * R.MINUTES_PER_RUN / 1440:.0f} days '
          f'from {START_RUN} res{START_RES:04d}, dt = {R.DT_ATMOS} s, {R.NCORES} cores; '
          f'output under {EXP_ROOT}/')
    for n in names:
        print(describe(n))
        d = done_segments(n)
        print(f'      {d} segments done' if d else f'      start: {start_restart()[1]}')

    if dry:
        _, base = C.build(BASE_CLOUD)
        for n in names:
            _, nml = build(n)
            diff = {k: v for k, v in nml['two_stream_scatter_rad_nml'].items()
                    if base['two_stream_scatter_rad_nml'].get(k) != v}
            other = [g for g in nml if g != 'two_stream_scatter_rad_nml' and nml[g] != base[g]]
            print(f'  [{n}] differs from {BASE_CLOUD}: {diff or "nothing"}'
                  + (f'; other groups differ: {other}' if other else ''))
        sys.exit(0)

    from isca import GreyCodeBase, GFDL_BASE
    S.CB = GreyCodeBase.from_directory(GFDL_BASE)
    S.compile_locked(S.CB, force)
    for n in names:
        print(run(n, nseg), flush=True)
