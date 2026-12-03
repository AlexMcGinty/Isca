"""
Solver comparison for optically thick cloud layers: two_stream_scatter_rad v1.7.
TOI-561b dayside-mean column, pure radiative equilibrium, prescribed cloud slab.

Question: how wrong is each solver when the cloud is resolved by only a few, thick
layers, and how does that change radiative-equilibrium T(p), heating and TOA fluxes?

Design
  Solver configs (same gas and cloud optical properties):
    C    centred SW ('eddington' + delta scaling) / centred LW ('hemi')   [v1.6]
    AD   sw_solver = 'adding' / lw_solver = 'dda'
    AT   sw_solver = 'adding' / lw_solver = 'toon89'
  Cloud cases (do_test_cloud: slab between CLD_P_TOP and CLD_P_BOT, total tau
  conserved at every resolution, so the physical problem is identical on every grid):
    thin    tau_sw =   2, tau_lw =  1    control: every solver should be fine
    thick   tau_sw =  20, tau_lw = 10
    vthick  tau_sw = 200, tau_lw = 50    the centred update has x = gamma1 dtau/2 >> 1
  Vertical resolution: LEVELS = 40, 80, 160, 320, 640 (uneven sigma, as Scatter_col).
  Clear-sky controls: each config at 40 levels and at the reference resolution.

  Primary metric: each config against its OWN finest-grid run (self-convergence), so
  closure / stream-number differences between solvers do not enter. The adding/DDA/
  Toon89 layer solutions are exact for any layer tau, so their remaining error is only
  the linear-in-tau Planck source and T interpolation; the centred error grows with
  x = gamma1 dtau / 2 and turns oscillatory for x > 1. The preflight table below
  prints x per case and resolution and flags cases where even the finest grid has
  x > 0.5 (centred reference itself not converged).
  Secondary: the three configs against each other at the finest grid (closure
  differences: hemi two-stream vs delta-Eddington / 4-stream).

Boundary conditions (as Scatter_col): surface held at the clear-sky analytic RE
temperature (turb = False, black surface), so it is the same fixed boundary in
every run and any difference is the radiation scheme's. Gas opacity: thin clear-sky
layers (1 bar, max clear dtau ~ 0.04 at 40 levels), LW opacity in the v1.6 'hemi'
mapping (lw_abs_a = tau_F/2 * g / p_ref). The adding/DDA/Toon89 solvers treat tau as
the true vertical optical depth, so their clear-sky profile differs from C by the
closure (diffusivity 2 vs angular integration); that cancels in the primary metric.

Timestep: chosen per (case, resolution) from a radiative-timescale estimate of the
thinnest-absorbing cloud layer (dt <= DT_SAFETY * tau_rad), identical for all three
configs. Override with --dt.

Usage
  python Scatter_thick_cloud_col.py --dry-run          # preflight table only
  python Scatter_thick_cloud_col.py --list
  python Scatter_thick_cloud_col.py --jobs 8           # everything
  python Scatter_thick_cloud_col.py --only vthick --jobs 4
  python Scatter_thick_cloud_col.py --levels 40 80 160 320 --only thick_C
  python Scatter_thick_cloud_col.py --skip-done --jobs 8   # rerun only missing / failed runs
Only one batch may run at a time: all batches share the build directory and the
experiment run directories, so a second batch recompiles the executable under the
first and empties its run directories. A lock file in $GFDL_DATA enforces this
(--force removes a stale lock left by a batch that was killed).
Analyse with Check_thick_cloud_col.py.

Cloud single-scattering albedo and g are placeholders (MgSiO3-like: strongly
scattering in the SW, moderately in the LW). Replace with Roman & Rauscher (2019) /
Mie values when the cloud scheme is ported (to-do section 6); the numerics test does
not depend on the exact values.
"""

import argparse
import copy
import glob
import multiprocessing as mp
import os
import socket
import numpy as np

try:
    from isca import ColumnCodeBase, DiagTable, Experiment, Namelist, GFDL_BASE
except ImportError:          # lets Check_thick_cloud_col.py / --dry-run import this without isca
    ColumnCodeBase = DiagTable = Experiment = Namelist = GFDL_BASE = None

NCORES = 1

# ----------------------------------------------------------------------------
# Planet / atmosphere (as Scatter_col.py)
# ----------------------------------------------------------------------------
S_STAR  = 4715 * 1361                                   # W/m^2
RADIUS  = 1.4195 * 6.371e6                              # m
GRAV    = 6.67e-11 * 2.24 * 5.972e24 / RADIUS**2        # m/s^2
OMEGA   = 2 * np.pi / (0.44656895 * 86400.)
MU_ATM  = 18.0153
RDGAS   = 8.314 / MU_ATM * 1e3
CP_AIR  = 2842.
KAPPA   = RDGAS / CP_AIR
SIGMA   = 5.670374e-8

PS_BAR   = 1
PS_PA    = PS_BAR * 1e5
PSTD_MKS = PS_PA * 10

TAU_LW0 = 13.8                 # Frierson-style surface LW depth at pstd_mks (1 bar case of Scatter_col)
TAU_SW0 = 2.15
MU0     = 0.5                  # dayside-mean slant path (coszen_fixed)

# ----------------------------------------------------------------------------
# Experiment design
# ----------------------------------------------------------------------------
LEVELS = [40, 80, 160, 320, 640]

CLD_P_TOP = 5.0e3              # Pa
CLD_P_BOT = 1.5e4              # Pa
CLD_SSA_SW = 0.99
CLD_SSA_LW = 0.5
G_ASYM     = 0.5               # cloud asymmetry factor (gas has omega = 0)

CASES = {                      # name: (tau_sw, tau_lw)
    'thin':   (2.0, 1.0),
    'thick':  (20.0, 10.0),
    'vthick': (200.0, 50.0),
}

CONFIGS = {                    # name: (sw_solver, lw_solver)
    'C':  ('centred', 'centred'),
    'AD': ('adding', 'dda'),
    'AT': ('adding', 'toon89'),
}

RUN_DAYS         = 100
DAYS_PER_SEGMENT = 25
DT_MAX           = 10          # s
DT_SAFETY        = 0.25        # dt <= DT_SAFETY * tau_rad (forward step of 2 dt in the leapfrog)
DT_CHOICES       = [10, 8, 6, 5, 4, 3, 2, 1]    # divisors of 86400

SCATTER_FLAG = 'two_stream_scatter'

# ----------------------------------------------------------------------------
# Derived quantities
# ----------------------------------------------------------------------------
F_DAY          = 0.5 * S_STAR
SOLAR_CONSTANT = 4.0 * F_DAY                       # default branch: insolation = S/4 = F_DAY
LW_ABS_A = 0.5 * TAU_LW0 * GRAV / PSTD_MKS         # v1.6 'hemi' mapping (tau_F / 2)
SW_ABS_A = TAU_SW0 * GRAV / PSTD_MKS               # physical SW opacity, mu = MU0
TAU_S_LW = TAU_LW0 * PS_PA / PSTD_MKS              # Frierson-units surface depths
TAU_S_SW = TAU_SW0 * PS_PA / PSTD_MKS
G_EFF    = (TAU_S_SW / TAU_S_LW) / MU0


def t_surf_re():
    """Clear-sky analytic RE surface temperature (grey, beam ratio G_EFF), Scatter_col form."""
    e = np.exp(-G_EFF * TAU_S_LW)
    return ((F_DAY / 2) * (1 + e + (1 - e) / G_EFF) / SIGMA) ** 0.25


TS = float(t_surf_re())


def p_half(num_levels, surf_res=0.05, exponent=3., scale_heights=10.):
    """Isca compute_uneven_sigma (zero top), Pa."""
    k = np.arange(num_levels)
    zeta = 1. - k / num_levels
    b = np.exp(-(surf_res * zeta + (1 - surf_res) * zeta ** exponent) * scale_heights)
    b = np.append(b, 1.0)
    b[0] = 0.0
    return b * PS_PA


def cloud_dtau(num_levels, tau):
    """Per-layer cloud optical depth, exactly as add_test_cloud in the Fortran."""
    ph = p_half(num_levels)
    ov = np.clip(np.minimum(ph[1:], CLD_P_BOT) - np.maximum(ph[:-1], CLD_P_TOP), 0., None)
    return tau * ov / (CLD_P_BOT - CLD_P_TOP)


def centred_x(dtau, ssa, band):
    """x = gamma1 * dtau' / 2 for the centred solver after delta-Eddington scaling
    (SW 'eddington': gamma = 3/4, gamma' = 1, ghat = g'; LW 'hemi': 1, 1, ghat = 1.5 g')."""
    f = G_ASYM ** 2
    dt_s = (1 - ssa * f) * dtau
    w_s = (1 - f) * ssa / (1 - ssa * f)
    g_s = G_ASYM / (1 + G_ASYM)
    if band == 'sw':
        gam, gamp, ghat = 0.75, 1.0, g_s
    else:
        gam, gamp, ghat = 1.0, 1.0, 1.5 * g_s
    gamma1 = gam * (1 - ghat * w_s) + gamp * (1 - w_s)
    return gamma1 * dt_s / 2


def choose_dt(num_levels, tau_lw):
    """Largest dt in DT_CHOICES with dt <= DT_SAFETY * tau_rad, where tau_rad is the
    radiative relaxation time of the most strongly coupled cloud layer for a 2-dz
    (checkerboard) perturbation, which exchanges with neighbours of opposite sign and
    so cools almost as if to space: tau_rad = cp dm / (8 sigma T^3 eps), with
    eps = 1 - 2 E3(dtau_abs) and dm = dp/g. T estimated as 1.2 * T_surf."""
    if tau_lw <= 0:
        return DT_MAX
    ph = p_half(num_levels)
    dtau_abs = (1 - CLD_SSA_LW) * cloud_dtau(num_levels, tau_lw)
    dm = np.diff(ph) / GRAV
    m = dtau_abs > 0
    mu = (np.arange(4000) + 0.5) / 4000                       # midpoint rule on (0, 1)
    e3 = np.array([np.mean(mu * np.exp(-x / mu)) for x in dtau_abs[m]])
    eps = np.maximum(1 - 2 * e3, 1e-12)
    T = 1.2 * TS
    tau_rad = np.min(CP_AIR * dm[m] / (8 * SIGMA * T ** 3 * eps))
    for dt in DT_CHOICES:
        if dt <= min(DT_MAX, DT_SAFETY * tau_rad):
            return dt
    return DT_CHOICES[-1]


def preflight(levels=LEVELS):
    print(f'TOI-561b column: Ps = {PS_BAR} bar, T_surf (held) = {TS:.1f} K, mu0 = {MU0}, '
          f'insolation = {F_DAY:.3e} W/m2')
    print(f'cloud slab {CLD_P_TOP/1e5:.3f}-{CLD_P_BOT/1e5:.3f} bar, ssa sw/lw = {CLD_SSA_SW}/{CLD_SSA_LW}, '
          f'g = {G_ASYM}')
    print(f"{'case':7s} {'L':>4s} {'nlay':>4s} {'dtau_sw':>8s} {'dtau_lw':>8s} "
          f"{'x_sw(C)':>8s} {'x_lw(C)':>8s} {'dt':>3s}  note")
    for case, (tsw, tlw) in CASES.items():
        for L in levels:
            dsw = cloud_dtau(L, tsw).max()
            dlw = cloud_dtau(L, tlw).max()
            xs = centred_x(dsw, CLD_SSA_SW, 'sw')
            xl = centred_x(dlw, CLD_SSA_LW, 'lw')
            note = ''
            if max(xs, xl) > 1:
                note = 'centred oscillatory (x > 1)'
            if L == max(levels) and max(xs, xl) > 0.5:
                note += ('; ' if note else '') + 'C reference not converged (x > 0.5)'
            nlay = int((cloud_dtau(L, 1.0) > 0).sum())
            print(f'{case:7s} {L:4d} {nlay:4d} {dsw:8.2f} {dlw:8.2f} {xs:8.2f} {xl:8.2f} '
                  f'{choose_dt(L, tlw):3d}  {note}')


# ----------------------------------------------------------------------------
# Runs
# ----------------------------------------------------------------------------
def exp_name(case, config, L):
    return f'toi561b_thickcld_{case}_{config}_L{L}'


def all_runs(levels=LEVELS):
    """name -> dict(case, config, L, tau_sw, tau_lw)."""
    runs = {}
    for case, (tsw, tlw) in CASES.items():
        for config in CONFIGS:
            for L in levels:
                runs[exp_name(case, config, L)] = dict(case=case, config=config, L=L,
                                                       tau_sw=tsw, tau_lw=tlw)
    for config in CONFIGS:
        for L in sorted({min(levels), max(levels)}):
            runs[exp_name('clear', config, L)] = dict(case='clear', config=config, L=L,
                                                      tau_sw=0.0, tau_lw=0.0)
    return runs


def make_diag():
    diag = DiagTable()
    diag.add_file('atmos_daily', 1, 'days', time_units='days')
    for f in ['ps', 'temp']:
        diag.add_field('column', f, time_avg=True)
    for f in ['olr', 'swdn_sfc', 'swdn_toa', 'swup_toa', 'lwdn_sfc', 'lwup_sfc', 'net_lw_surf',
              'tdt_rad', 'tdt_solar', 'flux_lw', 'flux_sw', 'flux_rad',
              'flux_lw_up', 'flux_lw_down', 'flux_sw_up', 'flux_sw_down', 'flux_sw_down_direct']:
        diag.add_field(SCATTER_FLAG, f, time_avg=True)
    return diag


def namelist(r, dt):
    sw_solver, lw_solver = CONFIGS[r['config']]
    return {
        'main_nml': {'days': DAYS_PER_SEGMENT, 'hours': 0, 'minutes': 0, 'seconds': 0,
                     'dt_atmos': dt, 'current_date': [1, 1, 1, 0, 0, 0],
                     'calendar': 'thirty_day'},
        'atmosphere_nml': {'idealized_moist_model': True},
        'constants_nml': {
            'omega': OMEGA, 'es0': 1.e-6, 'rdgas': RDGAS, 'kappa': KAPPA,
            'radius': RADIUS, 'grav': GRAV, 'pstd': PS_PA, 'pstd_mks': PSTD_MKS,
        },
        'column_nml': {
            'lon_max': 1, 'lat_max': 1, 'num_levels': r['L'],
            'vert_coord_option': 'uneven_sigma',
            'surf_res': 0.05, 'exponent': 3., 'scale_heights': 10.,
            'reference_sea_level_press': PS_PA,
            'valid_range_t': [1., 10000.],
            'initial_sphum': 0.0,
        },
        'column_init_cond_nml': {'initial_temperature': TS,
                                 'surf_geopotential': 0.0, 'surface_wind': 0.0},
        'idealized_moist_phys_nml': {
            'two_stream_gray': False, SCATTER_FLAG: True,
            'do_rrtm_radiation': False, 'do_socrates_radiation': False,
            'convection_scheme': 'NONE', 'do_damping': False,
            'turb': False, 'mixed_layer_bc': True, 'do_simple': True,
        },
        'dry_convection_nml': {'tau': 3600., 'gamma': 1.0},
        'mixed_layer_nml': {
            'depth': 5., 'albedo_value': 0.0,
            'prescribe_initial_dist': True, 'tconst': TS, 'delta_T': 0.,
            'evaporation': False, 'do_qflux': False, 'load_qflux': False,
        },
        'lscale_cond_nml': {'do_simple': True, 'do_evap': False},
        'sat_vapor_pres_nml': {'do_simple': True, 'tcmin_simple': -273, 'tcmax_simple': 10000},
        'diag_manager_nml': {'mix_snapshot_average_fields': False},
        'fms_nml': {'domains_stack_size': 600000},
        'fms_io_nml': {'threading_write': 'single', 'fileset_write': 'single'},
        'two_stream_scatter_rad_nml': {
            'solar_constant': SOLAR_CONSTANT, 'del_sol': 0.0, 'del_sw': 0.0,
            'do_seasonal': False, 'do_tl': False, 'do_closein': False,
            'coszen_fixed': MU0,
            'sw_optical_depth': 'generic',
            'lw_abs_a': LW_ABS_A, 'lw_abs_b': 0.0, 'lw_abs_c': 0.0,
            'lw_sca_a': 0.0, 'lw_sca_b': 0.0, 'lw_sca_c': 0.0,
            'sw_abs_a': SW_ABS_A, 'sw_abs_b': 0.0,
            'sw_sca_a': 0.0, 'sw_sca_b': 0.0, 'sw_sca_c': 0.0,
            'g_asym': G_ASYM,
            'sw_two_stream_closure': 'eddington', 'lw_two_stream_closure': 'hemi',
            'do_delta_scaling': True,            # centred bands only; new solvers scale themselves
            'sw_solver': sw_solver, 'lw_solver': lw_solver,
            'do_test_cloud': r['tau_sw'] > 0 or r['tau_lw'] > 0,
            'test_cld_p_top': CLD_P_TOP, 'test_cld_p_bot': CLD_P_BOT,
            'test_cld_tau_sw': r['tau_sw'], 'test_cld_tau_lw': r['tau_lw'],
            'test_cld_ssa_sw': CLD_SSA_SW, 'test_cld_ssa_lw': CLD_SSA_LW,
            'carbon_conc': 360.0, 'dt_rad': 0.0,
        },
    }


def is_done(name, days):
    """True if the final segment's output exists in $GFDL_DATA."""
    n_seg = max(1, days // min(DAYS_PER_SEGMENT, days))
    data = os.environ.get('GFDL_DATA', '')
    return os.path.exists(os.path.join(data, name, f'run{n_seg:04d}', 'atmos_daily.nc'))


LOCK = os.path.join(os.environ.get('GFDL_DATA', '.'), 'toi561b_thickcld.lock')


def take_lock(force):
    if force and os.path.exists(LOCK):
        os.remove(LOCK)
    try:
        fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        with open(LOCK) as f:
            owner = f.read().strip()
        raise SystemExit(f'Another batch holds {LOCK} ({owner}). Stop it first, or use --force '
                         f'if it is dead. Two batches share the build and run directories.')
    os.write(fd, f'host {socket.gethostname()} pid {os.getpid()}\n'.encode())
    os.close(fd)


def release_lock():
    try:
        os.remove(LOCK)
    except FileNotFoundError:
        pass


def run_one(item):
    """Run one experiment; a crash (e.g. a centred run going unstable) is reported, not raised,
    so the rest of the batch continues. Check_thick_cloud_col.py lists failed / missing runs."""
    try:
        return _run_one(item)
    except Exception as e:                      # noqa: BLE001
        return f'{item[0]} FAILED: {e}'


def _run_one(item):
    name, r, dt, days = item
    exp = Experiment(name, codebase=cb)
    exp.clear_rundir()
    exp.diag_table = make_diag()
    nml = namelist(r, dt)
    nml['main_nml']['days'] = min(DAYS_PER_SEGMENT, days)
    exp.namelist = Namelist(copy.deepcopy(nml))
    n_seg = max(1, days // nml['main_nml']['days'])
    exp.run(1, use_restart=False, num_cores=NCORES, overwrite_data=True)
    for i in range(2, n_seg + 1):
        exp.run(i, num_cores=NCORES, overwrite_data=True)
    return name


cb = ColumnCodeBase.from_directory(GFDL_BASE) if ColumnCodeBase is not None else None


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--levels', type=int, nargs='+', default=LEVELS)
    ap.add_argument('--only', nargs='+', default=None,
                    help='run names containing any of these substrings (e.g. vthick, _C_, L640)')
    ap.add_argument('--days', type=int, default=RUN_DAYS)
    ap.add_argument('--dt', type=int, default=None, help='override the per-run timestep (s)')
    ap.add_argument('--jobs', type=int, default=1, help='runs in parallel (single-column runs)')
    ap.add_argument('--dry-run', action='store_true', help='print the preflight table and stop')
    ap.add_argument('--list', action='store_true', help='list run names and stop')
    ap.add_argument('--skip-done', action='store_true',
                    help='skip runs whose final segment output already exists in $GFDL_DATA')
    ap.add_argument('--force', action='store_true', help='remove a stale batch lock')
    a = ap.parse_args()

    preflight(sorted(a.levels))
    runs = all_runs(sorted(a.levels))
    if a.only:
        runs = {k: v for k, v in runs.items() if any(s in k for s in a.only)}
    if a.skip_done:
        done = [k for k in runs if is_done(k, a.days)]
        runs = {k: v for k, v in runs.items() if k not in done}
        print(f'skipping {len(done)} completed runs')
    items = []
    for name, r in runs.items():
        dt = a.dt or choose_dt(r['L'], r['tau_lw'])
        assert 86400 % dt == 0, 'dt_atmos must divide 86400'
        items.append((name, r, dt, a.days))
    # longest first (cost ~ steps x (L + 40)), so the slow 640-level / dt = 1 s runs do not start last
    items.sort(key=lambda it: -(86400 / it[2]) * (it[1]['L'] + 40))
    print(f'\n{len(items)} runs, {a.days} days each')
    if a.list or a.dry_run:
        for name, r, dt, _ in items:
            print(f'  {name:36s} dt = {dt:2d} s')
        raise SystemExit

    take_lock(a.force)
    try:
        cb.compile()
        if a.jobs > 1:
            with mp.Pool(a.jobs) as pool:
                for name in pool.imap_unordered(run_one, items):
                    print('done', name, flush=True)
        else:
            for it in items:
                print('done', run_one(it), flush=True)
    finally:
        release_lock()
