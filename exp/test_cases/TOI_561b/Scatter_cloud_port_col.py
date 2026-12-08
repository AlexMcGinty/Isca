"""
Single-column test of the v1.8 condensate clouds in two_stream_scatter_rad: the port of
the two_stream_gray_rad cloud scheme (condensation curve, cld_extent, Roman & Rauscher
2019 optical depth) and the per-layer cloud optics / asymmetry factor.

TOI-561b-like column in pure radiative equilibrium, gas set up exactly as
Scatter_thick_cloud_col.py (1 bar, hemi LW mapping, coszen_fixed = 0.5, black surface
held at the clear-sky analytic RE temperature, turb = False). Cloud parameters are the
TOI_561b_grey_cloud.py values (MgSiO3, cld_mh = 100, cld_x_gas = 1e-3, Q_lw = 0.01,
Q_sw = 2.76, r = 0.2 um, rho = 3200, f_cond = 0.01, cld_extent = 'thick'), except
cld_thick_ptop = 10 hPa: condensation starts only below ~6 hPa in this column, so the
default 1 hPa top would make 'thick' identical to 'none'.

Insolation: the dayside-mean TOI-561b column is too hot to condense MgSiO3 anywhere at
1 bar (clear-sky analytic T = 2470-2850 K vs Tcond <= 2510 K), so this column uses
INSOL_FAC = 0.5 of the dayside mean, where the clear-sky profile condenses over most of
its depth (preflight prints the predicted cloud levels). It is a code test, not a
climate case.

Runs (all at each of --levels, default 40):
  clear_AD        no cloud scheme                                     reference
  flagonly_AD     do_cld_condensation only (no opacity)               must equal clear_AD bit for bit
  abs_AD          absorbing LW-only cloud (cld_ssa = 0, SW opacity off, as the grey-cloud
                  runs), 'thick'. (An absorbing SW cloud with Q_sw = 2.76 would put the
                  whole beam into the top cloud layer and make the cloud top flicker.)
  abs_C           as abs_AD on the centred solvers (allowed: ssa = 0)
  abs_thin_AD     as abs_AD, cld_extent = 'thin' (1 scale height)
  abs_none_AD     as abs_AD, cld_extent = 'none'
  scat_AD         scattering cloud: ssa_sw/lw = 0.99/0.5, cld_g = 0.5, g_asym = 0
                  -> per-layer g path (gsca / sca)
  scat_AT         as scat_AD with lw_solver = 'toon89'
  scat_gsame_AD   as scat_AD with g_asym = 0.5 = cld_g: same physics (the gas does not
                  scatter, so its g is irrelevant) -> should match scat_AD to round-off
                  as long as no cloud flag flips
  scat_C_gsame    centred solvers with g_asym = cld_g = 0.5 (allowed). Expect a large
                  thick-layer error (column tau_sw ~ 10^3), report only
  scat_C_fatal    centred, scattering cloud with cld_g /= g_asym: must stop with FATAL
                  at init (expected failure)
  rr_AD           MgSiO3 optical properties of Roman & Rauscher (2019, Table 2):
                  ssa_sw/lw = 1.00/0.16, g_sw/lw = 0.65/0.03 (Q 2.76/0.01 as above).
                  No cloud SW absorption, so no SW-driven cloud-top thermostat
  rr_AT           as rr_AD with lw_solver = 'toon89'
  rr_w*_AD        omega_SW sensitivity of rr_AD (only cld_ssa_sw changes): 0.99999, 0.9999,
                  0.99957, 0.999, 0.99. R&R's 1.00 is rounded: Mie for 0.2 um grains with
                  their visible index (1.7 + 1e-4 i) gives 1 - omega = 3-5e-4 across the visible,
                  0.99957 averaged over a 5300 K star (rr_w9996_AD). Two-stream estimate of the
                  SW absorbed by a thick cloud: 1.2 / 3.8 / 7.5 / 12 / 32% of the incident flux.
                  Run rr_w9996 and rr_w999 also at L80/L160 (the flicker grows with resolution):
                    --only rr_w --levels 40
                    --only rr_w9996 rr_w999_ --levels 80 160

Check with Check_cloud_port_col.py (exact tests: Tcond formula, flags and extent,
cloud tau formula, flag-only bit identity, per-layer g equivalence, expected FATAL;
then energy closure and a summary table).

Usage
  python Scatter_cloud_port_col.py --dry-run         # preflight only (no isca needed)
  python Scatter_cloud_port_col.py --jobs 6
  python Scatter_cloud_port_col.py --only scat --levels 40 80
Shares the ColumnCodeBase build and $GFDL_DATA with Scatter_thick_cloud_col.py, so it
takes the same lock file: only one of the two batches may run at a time.
"""

import argparse
import copy
import json
import multiprocessing as mp
import os
import socket
import numpy as np

try:
    from isca import ColumnCodeBase, DiagTable, Experiment, Namelist, GFDL_BASE
except ImportError:          # --dry-run and Check_cloud_port_col.py work without isca
    ColumnCodeBase = DiagTable = Experiment = Namelist = GFDL_BASE = None

NCORES = 1

# ----------------------------------------------------------------------------
# Planet / atmosphere (as Scatter_thick_cloud_col.py)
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

TAU_LW0 = 13.8
TAU_SW0 = 2.15
MU0     = 0.5

INSOL_FAC = 0.5                # fraction of the dayside-mean insolation (see docstring)

# ----------------------------------------------------------------------------
# Cloud scheme (TOI_561b_grey_cloud.py values; MgSiO3, Roman & Rauscher 2019)
# ----------------------------------------------------------------------------
CLD = dict(
    cld_species='MgSiO3',
    cld_A=13.43, cld_B=28665.0, cld_mh=100.0, cld_p_coeff=1.0, cld_mh_coeff=1.0,
    cld_thick_ptop=1.0e3, cld_thin_nscale=1.0,
    cld_x_gas=1e-3, cld_mu_gas=100.8,
    cld_Q_lw_eff=0.01, cld_Q_sw_eff=2.76,
    cld_r_part=0.2e-6, cld_rho_part=3.2e3, cld_f_cond=0.01,
)
SCAT = dict(cld_ssa_sw=0.99, cld_ssa_lw=0.5, cld_g_sw=0.5, cld_g_lw=0.5)
RR   = dict(cld_ssa_sw=1.00, cld_ssa_lw=0.16, cld_g_sw=0.65, cld_g_lw=0.03)   # R&R 2019 Table 2, MgSiO3

# omega_SW sensitivity of the R&R case: (run, cld_ssa_sw), ordered from 1.00 down
OMEGA_RUNS = [('rr_AD', 1.0), ('rr_w99999_AD', 0.99999), ('rr_w9999_AD', 0.9999),
              ('rr_w9996_AD', 0.99957), ('rr_w999_AD', 0.999), ('rr_w99_AD', 0.99)]
OMEGA_MIE = 0.99957        # Mie band mean, 0.2 um grains, 1.7 + 1e-4 i, 5300 K star, 0.3-2 um


def cloud_sw_absorbed_estimate(w, g):
    """delta-Eddington two-stream estimate for a semi-infinite cloud: fraction of the incident
    (diffuse) SW absorbed, and the e-folding depth of the absorption in unscaled tau."""
    f = g * g
    wp = (1 - f) * w / (1 - w * f)
    gp = (g - f) / (1 - f)
    g1 = (7 - wp * (4 + 3 * gp)) / 4
    g2 = -(1 - wp * (4 - 3 * gp)) / 4
    k = np.sqrt(max(g1 * g1 - g2 * g2, 0.0))
    if k == 0.0:
        return 0.0, np.inf
    return 1 - abs(g2 / (g1 + k)), (1 / k) / (1 - w * f)
ABS  = dict(cld_ssa_sw=0.0, cld_ssa_lw=0.0, cld_g_sw=0.0, cld_g_lw=0.0, do_cld_sw_opacity=False)

# name: (sw_solver, lw_solver, g_asym, cloud settings or None, expect_fail)
RUNS = {
    'clear_AD':      ('adding',  'dda',     0.0, None, False),
    'flagonly_AD':   ('adding',  'dda',     0.0, dict(do_cld_condensation=True, cld_extent='thick'), False),
    'abs_AD':        ('adding',  'dda',     0.0, dict(extent='thick', **ABS), False),
    'abs_C':         ('centred', 'centred', 0.0, dict(extent='thick', **ABS), False),
    'abs_thin_AD':   ('adding',  'dda',     0.0, dict(extent='thin', **ABS), False),
    'abs_none_AD':   ('adding',  'dda',     0.0, dict(extent='none', **ABS), False),
    'scat_AD':       ('adding',  'dda',     0.0, dict(extent='thick', **SCAT), False),
    'scat_AT':       ('adding',  'toon89',  0.0, dict(extent='thick', **SCAT), False),
    'scat_gsame_AD': ('adding',  'dda',     0.5, dict(extent='thick', **SCAT), False),
    'scat_C_gsame':  ('centred', 'centred', 0.5, dict(extent='thick', **SCAT), False),
    'scat_C_fatal':  ('centred', 'centred', 0.0, dict(extent='thick', **SCAT), True),
    'rr_AD':         ('adding',  'dda',     0.0, dict(extent='thick', **RR), False),
    'rr_AT':         ('adding',  'toon89',  0.0, dict(extent='thick', **RR), False),
}
for _run, _w in OMEGA_RUNS[1:]:
    RUNS[_run] = ('adding', 'dda', 0.0, dict(extent='thick', **dict(RR, cld_ssa_sw=_w)), False)

LEVELS           = [40]
RUN_DAYS         = 60
DAYS_PER_SEGMENT = 20
DT               = 10          # s, as the clear / thin-cloud runs of Scatter_thick_cloud_col.py

SCATTER_FLAG = 'two_stream_scatter'
CLD_FIELDS = ['cld_tcond', 'cld_cond_flag', 'cld_flag', 'cld_p_cbase', 'cld_p_ctop',
              'cld_mgas', 'cld_tau_lw', 'cld_tau_sw']

# ----------------------------------------------------------------------------
# Derived quantities
# ----------------------------------------------------------------------------
F_DAY          = 0.5 * S_STAR * INSOL_FAC
SOLAR_CONSTANT = 4.0 * F_DAY
LW_ABS_A = 0.5 * TAU_LW0 * GRAV / PSTD_MKS         # v1.6 'hemi' mapping (tau_F / 2)
SW_ABS_A = TAU_SW0 * GRAV / PSTD_MKS
TAU_S_LW = TAU_LW0 * PS_PA / PSTD_MKS
TAU_S_SW = TAU_SW0 * PS_PA / PSTD_MKS
G_EFF    = (TAU_S_SW / TAU_S_LW) / MU0


def t_surf_re():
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


def t_clear_analytic(num_levels):
    """Clear-sky grey RE at the layer mid-pressures (Frierson units, beam ratio G_EFF):
    sigma T^4 = (F/2) [1 + (1 - e^{-G tau})/G + G e^{-G tau}]."""
    ph = p_half(num_levels)
    pm = 0.5 * (ph[1:] + ph[:-1])
    tau = TAU_LW0 * pm / PSTD_MKS
    e = np.exp(-G_EFF * tau)
    return pm, ((F_DAY / 2) * (1 + (1 - e) / G_EFF + G_EFF * e) / SIGMA) ** 0.25


def tcond(p_pa, c=CLD):
    """Fortran cld_condensation: Tcond = B / (A - p_coeff log10(P_bar) - mh_coeff log10(mh))."""
    return c['cld_B'] / (c['cld_A'] - c['cld_p_coeff'] * np.log10(p_pa / 1e5)
                         - c['cld_mh_coeff'] * np.log10(c['cld_mh']))


def cloud_flags(pm, cond, extent, c=CLD):
    """Fortran cld_condensation vertical extent: returns (cld_flag, p_base, p_top)."""
    flag = cond.astype(float).copy()
    idx = np.where(cond)[0]
    if idx.size == 0:
        return flag, 0.0, 0.0
    kb = idx.max()
    if extent == 'thick':
        p_lim = c['cld_thick_ptop']
    elif extent == 'thin':
        p_lim = pm[kb] * np.exp(-c['cld_thin_nscale'])
    else:
        p_lim = 0.0
    flag[pm < p_lim] = 0.0
    top = np.where(flag[:kb + 1] > 0.5)[0]
    if top.size == 0:
        return flag, 0.0, 0.0
    return flag, pm[kb], pm[top.min()]


def cloud_tau(ph, flag, q_eff, c=CLD, rdgas=RDGAS):
    """Fortran cld_opacity: tau = 3 m_g Q f / (4 r rho), m_g = dP/g x mu_g/mu_atm, mu_atm = R*/rdgas."""
    mu_atm = 8314.4621 / rdgas
    geom = 3.0 * c['cld_f_cond'] / (4.0 * c['cld_r_part'] * c['cld_rho_part'])
    mgas = np.diff(ph) / GRAV * c['cld_x_gas'] * (c['cld_mu_gas'] / mu_atm) * flag
    return q_eff * geom * mgas


def preflight(levels=LEVELS):
    print(f'TOI-561b cloud-port column: Ps = {PS_BAR} bar, insolation = {INSOL_FAC} x dayside mean '
          f'= {F_DAY:.3e} W/m2, T_surf (held) = {TS:.1f} K, mu0 = {MU0}, dt = {DT} s')
    print('Clear-sky analytic profile vs MgSiO3 Tcond -> predicted cloud (before any cloud feedback):')
    print(f"{'L':>4s} {'extent':>6s} {'ncond':>5s} {'ncld':>4s} {'p_base':>9s} {'p_top':>9s} "
          f"{'tau_lw':>8s} {'tau_sw':>8s} {'max dtau_sw':>11s}")
    for L in levels:
        ph = p_half(L)
        pm, T = t_clear_analytic(L)
        cond = T < tcond(pm)
        for ext in ['thick', 'thin', 'none']:
            flag, pb, pt = cloud_flags(pm, cond, ext)
            tlw = cloud_tau(ph, flag, CLD['cld_Q_lw_eff'])
            tsw = cloud_tau(ph, flag, CLD['cld_Q_sw_eff'])
            print(f'{L:4d} {ext:>6s} {int(cond.sum()):5d} {int(flag.sum()):4d} {pb:9.3g} {pt:9.3g} '
                  f'{tlw.sum():8.3g} {tsw.sum():8.3g} {tsw.max():11.3g}')
        if not cond.any():
            print('  WARNING: no condensation in the clear-sky profile; lower INSOL_FAC')


# ----------------------------------------------------------------------------
# Runs
# ----------------------------------------------------------------------------
def exp_name(run, L):
    return f'toi561b_cldport_{run}_L{L}'


def all_runs(levels=LEVELS):
    return {exp_name(run, L): dict(run=run, L=L) for run in RUNS for L in levels}


def cloud_nml(run):
    """two_stream_scatter_rad_nml cloud entries for this run."""
    cfg = RUNS[run][3]
    if cfg is None:
        return {'do_cld_condensation': False}
    cfg = dict(cfg)
    out = dict(CLD)
    if 'extent' in cfg:                          # cloud with opacity
        out.update(do_cld_condensation=True, cld_extent=cfg.pop('extent'),
                   do_cld_lw_opacity=True, do_cld_sw_opacity=True)   # cfg may switch SW off
    else:                                        # flag-only
        out.update(do_cld_lw_opacity=False, do_cld_sw_opacity=False)
    out.update(cfg)
    return out


def make_diag(run):
    diag = DiagTable()
    diag.add_file('atmos_daily', 1, 'days', time_units='days')
    diag.add_file('atmos_inst', 1, 'days', time_units='days')
    for f in ['ps', 'temp']:
        diag.add_field('column', f, time_avg=True, files=['atmos_daily'])
        diag.add_field('column', f, time_avg=False, files=['atmos_inst'])
    for f in ['olr', 'swdn_sfc', 'swdn_toa', 'swup_toa', 'lwdn_sfc', 'lwup_sfc', 'net_lw_surf',
              'tdt_rad', 'tdt_solar', 'flux_lw', 'flux_sw', 'flux_rad',
              'flux_lw_up', 'flux_lw_down', 'flux_sw_up', 'flux_sw_down', 'flux_sw_down_direct']:
        diag.add_field(SCATTER_FLAG, f, time_avg=True, files=['atmos_daily'])
    diag.add_field(SCATTER_FLAG, 'tdt_rad', time_avg=False, files=['atmos_inst'])
    if cloud_nml(run)['do_cld_condensation']:
        names = CLD_FIELDS if cloud_nml(run).get('do_cld_lw_opacity') else CLD_FIELDS[:5]
        if not cloud_nml(run).get('do_cld_sw_opacity'):
            names = [n for n in names if n != 'cld_tau_sw']
        for f in names:
            diag.add_field(SCATTER_FLAG, f, time_avg=True, files=['atmos_daily'])
            diag.add_field(SCATTER_FLAG, f, time_avg=False, files=['atmos_inst'])
    return diag


def namelist(r):
    sw_solver, lw_solver, g_asym, _, _ = RUNS[r['run']]
    scatter_nml = {
        'solar_constant': SOLAR_CONSTANT, 'del_sol': 0.0, 'del_sw': 0.0,
        'do_seasonal': False, 'do_tl': False, 'do_closein': False,
        'coszen_fixed': MU0,
        'sw_optical_depth': 'generic',
        'lw_abs_a': LW_ABS_A, 'lw_abs_b': 0.0, 'lw_abs_c': 0.0,
        'lw_sca_a': 0.0, 'lw_sca_b': 0.0, 'lw_sca_c': 0.0,
        'sw_abs_a': SW_ABS_A, 'sw_abs_b': 0.0,
        'sw_sca_a': 0.0, 'sw_sca_b': 0.0, 'sw_sca_c': 0.0,
        'g_asym': g_asym,
        'sw_two_stream_closure': 'eddington', 'lw_two_stream_closure': 'hemi',
        'do_delta_scaling': True,
        'sw_solver': sw_solver, 'lw_solver': lw_solver,
        'do_test_cloud': False,
        'carbon_conc': 360.0, 'dt_rad': 0.0,
    }
    scatter_nml.update(cloud_nml(r['run']))
    return {
        'main_nml': {'days': DAYS_PER_SEGMENT, 'hours': 0, 'minutes': 0, 'seconds': 0,
                     'dt_atmos': DT, 'current_date': [1, 1, 1, 0, 0, 0],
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
        'two_stream_scatter_rad_nml': scatter_nml,
    }


DATA = os.environ.get('GFDL_DATA', '.')
LOCK = os.path.join(DATA, 'toi561b_thickcld.lock')          # shared with Scatter_thick_cloud_col.py
STATUS = os.path.join(DATA, 'toi561b_cldport_status.json')   # read by Check_cloud_port_col.py


def take_lock(force):
    if force and os.path.exists(LOCK):
        os.remove(LOCK)
    try:
        fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        with open(LOCK) as f:
            owner = f.read().strip()
        raise SystemExit(f'Another column batch holds {LOCK} ({owner}). Stop it first, or use '
                         f'--force if it is dead. The batches share the build and run directories.')
    os.write(fd, f'host {socket.gethostname()} pid {os.getpid()} (cloud port)\n'.encode())
    os.close(fd)


def release_lock():
    try:
        os.remove(LOCK)
    except FileNotFoundError:
        pass


def run_one(item):
    """Returns (name, 'ok' | 'failed: ...'); a failure is recorded, not raised."""
    try:
        _run_one(item)
        return item[0], 'ok'
    except Exception as e:                      # noqa: BLE001
        return item[0], f'failed: {e}'


def _run_one(item):
    name, r, days = item
    exp = Experiment(name, codebase=cb)
    exp.clear_rundir()
    exp.diag_table = make_diag(r['run'])
    nml = namelist(r)
    nml['main_nml']['days'] = min(DAYS_PER_SEGMENT, days)
    exp.namelist = Namelist(copy.deepcopy(nml))
    n_seg = max(1, days // nml['main_nml']['days'])
    exp.run(1, use_restart=False, num_cores=NCORES, overwrite_data=True)
    for i in range(2, n_seg + 1):
        exp.run(i, num_cores=NCORES, overwrite_data=True)


cb = ColumnCodeBase.from_directory(GFDL_BASE) if ColumnCodeBase is not None else None


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--levels', type=int, nargs='+', default=LEVELS)
    ap.add_argument('--only', nargs='+', default=None,
                    help='run names containing any of these substrings (e.g. scat, _C)')
    ap.add_argument('--days', type=int, default=RUN_DAYS)
    ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--dry-run', action='store_true', help='print the preflight table and stop')
    ap.add_argument('--force', action='store_true', help='remove a stale batch lock')
    a = ap.parse_args()

    preflight(sorted(a.levels))
    runs = all_runs(sorted(a.levels))
    if a.only:
        runs = {k: v for k, v in runs.items() if any(s in k for s in a.only)}
    items = [(name, r, a.days) for name, r in runs.items()]
    print(f'\n{len(items)} runs, {a.days} days each, dt = {DT} s')
    for name, r, _ in items:
        print(f'  {name:40s}' + ('  (expected to stop with FATAL)' if RUNS[r['run']][4] else ''))
    if a.dry_run:
        raise SystemExit

    take_lock(a.force)
    status = {}
    if os.path.exists(STATUS):
        with open(STATUS) as f:
            status = json.load(f)
    try:
        cb.compile()
        if a.jobs > 1:
            with mp.Pool(a.jobs) as pool:
                for name, st in pool.imap_unordered(run_one, items):
                    status[name] = st
                    print(name, st, flush=True)
        else:
            for it in items:
                name, st = run_one(it)
                status[name] = st
                print(name, st, flush=True)
    finally:
        with open(STATUS, 'w') as f:
            json.dump(status, f, indent=1, sort_keys=True)
        release_lock()
