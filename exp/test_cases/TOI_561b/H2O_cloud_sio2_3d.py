"""
1 bar TOI-561b cloudy 3D runs with the cloud's condensible vapour taken from the advected
SiO2 tracer (sio2_tracer_mod, VapoRock bottom boundary), sweeping the condensed fraction f_cond.

Until now the cloud scheme used a constant vapour mole fraction (cld_x_gas = 1e-3 everywhere) or
a column cold trap without transport. Here the vapour is the rock-vapour tracer: set at the
bottom from the VapoRock table x(T_s) (so it is largest under the hot dayside), advected by the
dynamics and mixed by dry convection. two_stream_scatter_rad (v1.10, cld_vapour = 'tracer')
condenses the local excess over saturation, e = max(x/cld_x_gas - r_sat, 0), so the cloud
mass is f_cond (dp/g) max(x - x_sat, 0) mu_g/mu. The saturation mole fraction is
x_sat = cld_x_gas P*(T)/P: cld_x_gas (1e-3) is the abundance the condensation curve (cld_mh 100)
applies to, so vapour above 1e-3 condenses hotter than cld_tcond and vapour below it colder.
The tracer is passive: condensation does not remove vapour (no rain-out), so wherever the tracer
reaches, its full mole fraction is available for cloud. That makes this an upper bound on the
vapour supply set by transport, between the column cold trap (no transport) and the constant
runs (unlimited supply everywhere).

Stages (output under TOI_561b/scatter_h2o_3d_SiO2/):
  1. h2o_1bar_sio2_spin: tracer spin-up, clear sky (no cloud), from h2o_1bar_AD res0091 (the
     tracer is absent from that restart and starts at zero), N_SPIN segments. The radiation is
     clear, so the circulation is h2o_1bar_AD_sp2's while the tracer fills in.
  2. h2o_1bar_cld_rr_sio2_f{1e-3,3e-3,1e-2,3e-2,1e-1}: clouds from the tracer with R&R MgSiO3
     optics (Mie omega_SW), adding/dda, sp2 sponge, cld_extent 'none', cld_f_cond 0.001-0.1,
     restarted from the spin-up's last restart, N_SEG segments each. Compare with the constant
     runs at the same f_cond (h2o_1bar_cld_rr_pt1_f*) and the cold-trap runs.

Usage
  python H2O_cloud_sio2_3d.py --dry-run                       # settings, table, Tcond shifts
  python H2O_cloud_sio2_3d.py h2o_1bar_sio2_spin              # stage 1
  python H2O_cloud_sio2_3d.py h2o_1bar_cld_rr_sio2_f1e-2      # one stage-2 run
  sbatch run_h2o_cloud_sio2_3d.sh                             # see that script for the two stages
  --table PATH  VapoRock table (default: TOI_561b_sio2/tables/sio2_vaporock.txt)
Checks: Check_cloud_3d.py h2o_1bar_cld_rr_sio2_f1e-2 h2o_1bar_cld_rr_pt1 h2o_1bar_AD_sp2
Needs two_stream_scatter_rad v1.10 and the sio2_cloud_vapour switch in idealized_moist_phys
(the code is recompiled by the script; do not run while another batch uses the build).
"""

import copy
import os
import sys

import numpy as np

import H2O_scatter_3d as R
import H2O_scatter_3d_solvers as S
import H2O_cloud_3d as C
import H2O_cloud_ptop_3d as PT

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
EXP_ROOT = PT.EXP_ROOT                 # TOI_561b/scatter_h2o_3d_SiO2
BASE_CLOUD = PT.BASE_CLOUD             # h2o_1bar_cld_rr_AD: R&R optics, adding/dda, sp2
SPIN = 'h2o_1bar_sio2_spin'
N_SPIN = 20                            # x 4000 min = 56 days
N_SEG = 15
F_VALUES = {'1e-3': 1e-3, '3e-3': 3e-3, '1e-2': 1e-2, '3e-2': 3e-2, '1e-1': 1e-1}
RUNS = {SPIN: None, **{f'h2o_1bar_cld_rr_sio2_f{t}': f for t, f in F_VALUES.items()}}

HERE = os.path.dirname(os.path.realpath(__file__))
TABLE_DEFAULT = os.path.join(HERE, '..', 'TOI_561b_sio2', 'tables', 'sio2_vaporock.txt')
SIO2_NML = {                           # as TOI_561b_sio2_tracer_test.py
    'tracer_name': 'sio2',
    'table_file': 'INPUT/sio2_table.txt',
    'interp_log': True,
    'interp_inverse_T': True,
    'extrapolate': False,
    'x_min': 0.0,
    'tau_bottom': 0.0,                 # lowest level set to x(T_s) every step
    'n_bottom_levels': 1,
    'do_conv_mixing': True,
    'tau_conv_mix': 0.0,
}
SIO2_DIAG_3D = [('dynamics', 'sio2')]
SIO2_DIAG_2D = [('sio2_tracer', 'sio2_x_bottom'), ('sio2_tracer', 'sio2_column')]
CLD_EXTRA = ['cld_qt_frac', 'cld_cond_frac']


def exp_name(name):
    return f'{EXP_ROOT}/{name}'


def field_table():
    from isca import GFDL_BASE
    return os.path.join(GFDL_BASE, 'src', 'extra', 'model', 'isca', 'field_table_sio2')


def build(name):
    rad_mod, nml = C.build(BASE_CLOUD)
    nml = copy.deepcopy(nml)
    imp = nml['idealized_moist_phys_nml']
    imp['do_sio2_tracer'] = True
    nml['sio2_tracer_nml'] = dict(SIO2_NML)
    sr = nml['two_stream_scatter_rad_nml']
    if name == SPIN:                    # clear sky while the tracer spins up
        for k in ('do_cld_condensation', 'do_cld_lw_opacity', 'do_cld_sw_opacity'):
            sr[k] = False
        imp['sio2_cloud_vapour'] = False
    else:
        imp['sio2_cloud_vapour'] = True
        sr['cld_vapour'] = 'tracer'
        sr['cld_extent'] = 'none'
        sr['cld_f_cond'] = float(RUNS[name])
    return rad_mod, nml


def make_diag(rad_mod, name):
    diag = C.make_diag(rad_mod)
    for mod, f in SIO2_DIAG_3D + SIO2_DIAG_2D:
        diag.add_field(mod, f, time_avg=True, files=['atmos_10period'])
    if name != SPIN:
        for f in CLD_EXTRA:
            diag.add_field(rad_mod, f, time_avg=True, files=['atmos_10period'])
    return diag


def read_table(path):
    if not os.path.exists(path):
        return None
    a = np.loadtxt(path, comments='#')
    return a[np.argsort(a[:, 0])]


def x_of_ts(tab, ts):
    """Table value as sio2_tracer_mod interpolates it (log x against 1/T, clamped)."""
    T, x = tab[:, 0], np.maximum(tab[:, 1], 1e-300)
    ts = np.clip(ts, T.min(), T.max())
    return 10 ** np.interp(1 / ts, (1 / T)[::-1], np.log10(x)[::-1])


def tcond_eff(p_pa, x):
    """Temperature at which vapour mole fraction x saturates at p (v1.10 x_sat)."""
    c = C.CLOUD
    lr = np.log10(p_pa / 1e5 * x / c['cld_x_gas'])
    return c['cld_B'] / ((c['cld_A'] - c['cld_mh_coeff'] * np.log10(c['cld_mh']) - lr) / c['cld_p_coeff'])


def preflight(table):
    c = C.CLOUD
    print(f"cloud: R&R MgSiO3 optics, cld_x_gas = {c['cld_x_gas']:g} (sets x_sat), "
          f"cld_mh = {c['cld_mh']:g}, cld_extent none, cld_vapour 'tracer'")
    tab = read_table(table)
    if tab is None:
        print(f'WARNING: VapoRock table not found: {table}  (set --table; needed to run)')
        return
    print(f'VapoRock table {table}: {len(tab)} rows, T_s {tab[0, 0]:.0f}-{tab[-1, 0]:.0f} K, '
          f'x {tab[:, 1].min():.2g}-{tab[:, 1].max():.2g}')
    print('  bottom mole fraction and the temperature at which it would saturate (v1.10 x_sat):')
    print(f"  {'T_s [K]':>8s} {'x(T_s)':>10s} {'Tsat 1 bar':>11s} {'Tsat 100 hPa':>13s} "
          f"{'Tsat 10 hPa':>12s}   (cld_tcond at x = cld_x_gas: 1 bar {tcond_eff(1e5, c['cld_x_gas']):.0f} K)")
    for ts in (1500., 2000., 2500., 2800., 3000., 3200.):
        x = x_of_ts(tab, ts)
        print(f'  {ts:8.0f} {x:10.3g} {tcond_eff(1e5, x):11.0f} {tcond_eff(1e4, x):13.0f} '
              f'{tcond_eff(1e3, x):12.0f}')


def start_restart(name):
    if name == SPIN:
        return PT.start_restart()
    n = PT.last_restart(exp_name(SPIN))
    if not n or n < N_SPIN:
        return None, f'tracer spin-up {SPIN} has {n or 0} of {N_SPIN} segments: run stage 1 first'
    f = os.path.join(PT.S_DATA(), exp_name(SPIN), 'restarts', f'res{n:04d}.tar.gz')
    return f, f'{SPIN} res{n:04d} ({f})'


def run(name, nseg, table):
    from isca import Experiment, Namelist
    if read_table(table) is None:
        sys.exit(f'VapoRock table not found: {table} (use --table)')
    rad_mod, nml = build(name)
    exp = Experiment(exp_name(name), codebase=S.CB)
    exp.clear_rundir()
    exp.field_table_file = field_table()
    exp.inputfiles = [table]
    nml['sio2_tracer_nml']['table_file'] = 'INPUT/' + os.path.basename(table)
    exp.diag_table = make_diag(rad_mod, name)
    exp.namelist = Namelist(nml)
    first = (PT.last_restart(exp_name(name)) or 0) + 1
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


if __name__ == '__main__':
    argv = sys.argv[1:]
    table = TABLE_DEFAULT
    if '--table' in argv:
        table = os.path.abspath(argv[argv.index('--table') + 1])
    names = [a for a in argv if not a.startswith('-') and a != table and a not in (table,)]
    names = [n for n in names if n in RUNS] if names else list(RUNS)
    bad = [a for a in argv if not a.startswith('-') and a not in RUNS and os.path.abspath(a) != table]
    if bad:
        sys.exit(f'unknown run(s) {bad}; choose from {list(RUNS)}')
    dry = '--dry-run' in argv
    force = '--force' in argv

    _, _, msg = R.get_opacities()
    print('\n'.join(msg))
    preflight(table)
    for n in names:
        nseg = N_SPIN if n == SPIN else N_SEG
        what = 'tracer spin-up, clear sky' if n == SPIN else f'clouds from the tracer, f_cond {RUNS[n]:g}'
        done = PT.last_restart(exp_name(n)) or 0
        print(f'  {n:30s} {what}, {nseg} segments ({done} done)')
    if dry:
        _, base = C.build(BASE_CLOUD)
        for n in names:
            _, nml = build(n)
            d = {k: v for k, v in nml['two_stream_scatter_rad_nml'].items()
                 if base['two_stream_scatter_rad_nml'].get(k) != v}
            i = {k: v for k, v in nml['idealized_moist_phys_nml'].items()
                 if base['idealized_moist_phys_nml'].get(k) != v}
            print(f'  [{n}] radiation vs {BASE_CLOUD}: {d or "same"}; physics: {i}')
        sys.exit(0)

    from isca import GreyCodeBase, GFDL_BASE
    S.CB = GreyCodeBase.from_directory(GFDL_BASE)
    S.compile_locked(S.CB, force)
    for n in names:
        print(run(n, N_SPIN if n == SPIN else N_SEG, table), flush=True)
