"""
Validation of two_stream_scatter_rad v1.6 in the single-column model (TOI-561b, 1 bar).
Groups A-D repeat the v1.5 suite (all must give the same results: per-band closures
default to inheriting two_stream_closure). Group E tests separate SW and LW closures.

Groups (all black surface, turb = False, surface held fixed):
  A. regression  legacy defaults (custom, half_tau_diffuse = .true.), omega = 1, g = 0,
                 tau = 1, mu = 1                       -> R = 1/3 exactly as in v1.4
  B. hemi g = 0  two_stream_closure = 'hemi', omega = 1, tau x mu sweep
                                                       -> Pierrehumbert Eq. 5.36, gamma = 1
  C. cloud       water-cloud case of Table 5.4: omega = 1, tau = 3, zenith 45 deg, ghat = 0.87
                 for hemi (g_asym = 0.58, ghat_factor 3/2), quadrature and Eddington (g_asym = 0.87)
                                                       -> 0.134, 0.170, 0.203 (Eq. 5.37)
                 the same three with do_delta_scaling (no book value; must stay physical)
  D. clear sky   pure radiative equilibrium, mu = 1, physical SW opacity:
                 legacy (gamma = 1, lw_abs_a = tau_LW0 g/pstd_mks) vs hemi (lw_abs_a halved)
                                                       -> identical temperature profiles
  E. per band    sw_two_stream_closure = 'eddington', lw_two_stream_closure = 'hemi':
                 water cloud, no delta                 -> 0.203 (Eq. 5.37, Eddington)
                 water cloud, delta-Eddington          -> Eq. 5.37 with tau', g' (0.211)
                 clear-sky RE                          -> identical to D_clear_hemi

SW tests (A-C) hold at every radiation call, so they run 10 days. D runs 300 days.
"""

import copy
import numpy as np
from isca import ColumnCodeBase, DiagTable, Experiment, Namelist, GFDL_BASE

NCORES = 1

# ----------------------------------------------------------------------------
# Planet / atmosphere (as the earlier column tests)
# ----------------------------------------------------------------------------
S_STAR  = 4715 * 1361
RADIUS  = 1.4195 * 6.371e6
GRAV    = 6.67e-11 * 2.24 * 5.972e24 / RADIUS**2
OMEGA   = 2 * np.pi / (0.44656895 * 86400.)
MU_ATM  = 18.0153
RDGAS   = 8.314 / MU_ATM * 1e3
CP_AIR  = 2842.
KAPPA   = RDGAS / CP_AIR
SIGMA   = 5.670374e-8

PS_BAR   = 1
PS_PA    = PS_BAR * 1e5
PSTD_MKS = PS_PA * 10

LW_TAU  = {0.1: 1.38, 1: 13.8, 3: 41.4, 5: 69, 10: 138}
SW_TAU  = {0.1: 0.215, 1: 2.15, 3: 6.45, 5: 10.75, 10: 21.5}
TAU_LW0 = LW_TAU[PS_BAR]
TAU_SW0 = SW_TAU[PS_BAR]

LW_ABS_A_LEGACY = TAU_LW0 * GRAV / PSTD_MKS      # v1.4 mapping (diffusivity folded in)
LW_ABS_A_HEMI   = 0.5 * LW_ABS_A_LEGACY           # v1.5 hemi: diffusivity 2 applied explicitly
SW_ABS_A_PHYS   = TAU_SW0 * GRAV / PSTD_MKS

NUM_LEVELS = 40
DT_ATMOS   = 10
F_DAY          = 0.5 * S_STAR
SOLAR_CONSTANT = 4.0 * F_DAY
MU_45 = float(np.cos(np.pi / 4))

SCATTER_FLAG = 'two_stream_scatter'
cb = ColumnCodeBase.from_directory(GFDL_BASE)

# ----------------------------------------------------------------------------
# Analytic clear-sky RE surface temperature for group D (mu = 1, physical SW)
# ----------------------------------------------------------------------------
TAU_S_LW = TAU_LW0 * PS_PA / PSTD_MKS
GAMMA_P  = (TAU_SW0 / TAU_LW0)
_e = np.exp(-GAMMA_P * TAU_S_LW)
T_SURF_RE = float(((F_DAY / 2) * (1 + _e + (1 - _e) / GAMMA_P) / SIGMA) ** 0.25)

# ----------------------------------------------------------------------------
def make_diag():
    diag = DiagTable()
    diag.add_file('atmos_daily', 1, 'days', time_units='days')
    for f in ['ps', 'temp']:
        diag.add_field('column', f, time_avg=True)
    for f in ['swdn_toa', 'swup_toa', 'swdn_sfc', 'olr', 'lwdn_sfc', 'lwup_sfc', 'coszen',
              'tdt_solar', 'tdt_rad', 'flux_sw', 'flux_lw', 'flux_sw_down_direct']:
        diag.add_field('two_stream_scatter', f, time_avg=True)
    return diag


def base_nml(run_days, t_init):
    return {
        'main_nml': {'days': run_days, 'hours': 0, 'minutes': 0, 'seconds': 0,
                     'dt_atmos': DT_ATMOS, 'current_date': [1, 1, 1, 0, 0, 0],
                     'calendar': 'thirty_day'},
        'atmosphere_nml': {'idealized_moist_model': True},
        'constants_nml': {'omega': OMEGA, 'es0': 1.e-6, 'rdgas': RDGAS, 'kappa': KAPPA,
                          'radius': RADIUS, 'grav': GRAV,
                          'pstd': PS_PA, 'pstd_mks': PSTD_MKS},
        'column_nml': {'lon_max': 1, 'lat_max': 1, 'num_levels': NUM_LEVELS,
                       'vert_coord_option': 'uneven_sigma',
                       'surf_res': 0.05, 'exponent': 3., 'scale_heights': 10.,
                       'reference_sea_level_press': PS_PA,
                       'valid_range_t': [1., 10000.], 'initial_sphum': 0.0},
        'column_init_cond_nml': {'initial_temperature': t_init,
                                 'surf_geopotential': 0.0, 'surface_wind': 0.0},
        'idealized_moist_phys_nml': {'two_stream_gray': False, SCATTER_FLAG: True,
                                     'do_rrtm_radiation': False, 'do_socrates_radiation': False,
                                     'convection_scheme': 'NONE', 'do_damping': False,
                                     'turb': False, 'mixed_layer_bc': True, 'do_simple': True},
        'mixed_layer_nml': {'depth': 5., 'albedo_value': 0.0,
                            'prescribe_initial_dist': True, 'tconst': t_init, 'delta_T': 0.,
                            'evaporation': False, 'do_qflux': False, 'load_qflux': False},
        'lscale_cond_nml': {'do_simple': True, 'do_evap': False},
        'sat_vapor_pres_nml': {'do_simple': True, 'tcmin_simple': -273, 'tcmax_simple': 10000},
        'diag_manager_nml': {'mix_snapshot_average_fields': False},
        'fms_nml': {'domains_stack_size': 600000},
        'fms_io_nml': {'threading_write': 'single', 'fileset_write': 'single'},
    }


def scatter_nml(mu, lw_abs_a, sw_abs_a, sw_sca_a, closure='custom', g_asym=0.0,
                delta=False, half_tau=True, sw_closure='', lw_closure=''):
    d = {'solar_constant': SOLAR_CONSTANT, 'del_sol': 0.0, 'del_sw': 0.0,
         'do_seasonal': False, 'do_tl': False, 'do_closein': False,
         'coszen_fixed': mu, 'sw_optical_depth': 'generic',
         'lw_abs_a': lw_abs_a, 'lw_abs_b': 0.0, 'lw_abs_c': 0.0,
         'lw_sca_a': 0.0, 'lw_sca_b': 0.0, 'lw_sca_c': 0.0,
         'sw_abs_a': sw_abs_a, 'sw_abs_b': 0.0,
         'sw_sca_a': sw_sca_a, 'sw_sca_b': 0.0, 'sw_sca_c': 0.0,
         'gamma': 1.0, 'gammaprime': 1.0, 'ghat_factor': 1.5, 'g_asym': g_asym,
         'two_stream_closure': closure, 'half_tau_diffuse': half_tau,
         'sw_two_stream_closure': sw_closure, 'lw_two_stream_closure': lw_closure,
         'do_delta_scaling': delta,
         'carbon_conc': 360.0, 'dt_rad': 0.0}
    return {'two_stream_scatter_rad_nml': d}


def sca(tau):
    """sw_sca_a giving column scattering optical depth tau (normalised by ps)."""
    return tau * GRAV / PS_PA

# ----------------------------------------------------------------------------
# Runs: name -> dict(group, nml, days, t_init, params for the checker)
# ----------------------------------------------------------------------------
runs = {}

# A. regression (v1.4 defaults)
runs['A_legacy_tau1_mu1'] = dict(group='A', days=10, t_init=3000.,
    rad=scatter_nml(1.0, LW_ABS_A_LEGACY, 0.0, sca(1.0)),
    tau=1.0, mu=1.0, gamma=0.5, ghat=0.0)                # v1.4 == book gamma = 1/2

# B. hemi, g = 0, Eq. 5.36 with gamma = 1
for tau in [0.1, 1.0, 10.0]:
    for mu in [0.25, 0.5, 1.0]:
        runs[f'B_hemi_tau{tau:g}_mu{mu:g}'] = dict(group='B', days=10, t_init=3000.,
            rad=scatter_nml(mu, LW_ABS_A_HEMI, 0.0, sca(tau), closure='hemi'),
            tau=tau, mu=mu, gamma=1.0, ghat=0.0)

# C. Table 5.4 water cloud (ghat = 0.87), with and without delta-Eddington
cloud = {'hemi':       (0.58, 1.0),                 # g_asym, book gamma (ghat = 1.5 * 0.58 = 0.87)
         'quadrature': (0.87, float(np.sqrt(3) / 2)),
         'eddington':  (0.87, 0.75)}
for clo, (g, gam) in cloud.items():
    for delta in [False, True]:
        tag = 'ds' if delta else 'nods'
        runs[f'C_cloud_{clo}_{tag}'] = dict(group='C', days=10, t_init=3000.,
            rad=scatter_nml(MU_45, LW_ABS_A_HEMI, 0.0, sca(3.0), closure=clo,
                            g_asym=g, delta=delta),
            tau=3.0, mu=MU_45, gamma=gam, ghat=0.87, delta=delta,
            g_asym=g, ghat_factor=(1.5 if clo == 'hemi' else 1.0))

# D. clear-sky RE: legacy vs hemi with halved LW opacity
runs['D_clear_legacy'] = dict(group='D', days=300, t_init=T_SURF_RE,
    rad=scatter_nml(1.0, LW_ABS_A_LEGACY, SW_ABS_A_PHYS, 0.0))
runs['D_clear_hemi'] = dict(group='D', days=300, t_init=T_SURF_RE,
    rad=scatter_nml(1.0, LW_ABS_A_HEMI, SW_ABS_A_PHYS, 0.0, closure='hemi'))

# E. separate SW / LW closures (SW Eddington, LW hemi)
for delta in [False, True]:
    tag = 'ds' if delta else 'nods'
    runs[f'E_cloud_swedd_lwhemi_{tag}'] = dict(group='E', days=10, t_init=3000.,
        rad=scatter_nml(MU_45, LW_ABS_A_HEMI, 0.0, sca(3.0), g_asym=0.87, delta=delta,
                        sw_closure='eddington', lw_closure='hemi'),
        tau=3.0, mu=MU_45, gamma=0.75, ghat=0.87, ghat_factor=1.0, delta=delta, g_asym=0.87)
runs['E_clear_swedd_lwhemi'] = dict(group='D', days=300, t_init=T_SURF_RE,
    rad=scatter_nml(1.0, LW_ABS_A_HEMI, SW_ABS_A_PHYS, 0.0,
                    sw_closure='eddington', lw_closure='hemi'))

DAYS_PER_SEGMENT = 50


def exp_name(name):
    return f'toi561b_col_v16_{PS_BAR}bar_{name}'


if __name__ == '__main__':
    assert 86400 % DT_ATMOS == 0
    cb.compile()
    for name, r in runs.items():
        exp = Experiment(exp_name(name), codebase=cb)
        exp.clear_rundir()
        exp.diag_table = make_diag()
        seg_days = min(r['days'], DAYS_PER_SEGMENT)
        nml = copy.deepcopy({**base_nml(seg_days, r['t_init']), **r['rad']})
        exp.namelist = Namelist(nml)
        n_seg = max(1, r['days'] // seg_days)
        exp.run(1, use_restart=False, num_cores=NCORES, overwrite_data=True)
        for i in range(2, n_seg + 1):
            exp.run(i, num_cores=NCORES, overwrite_data=True)