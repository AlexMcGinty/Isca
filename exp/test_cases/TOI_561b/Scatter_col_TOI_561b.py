"""
Phase 2, test 2: absorbing SW scattering (0 <= omega <= 1, g = 0, black surface)
in two_stream_scatter_rad v1.4, single column, TOI-561b dayside-mean flux.

omega is set by splitting the column SW EXTINCTION optical depth TAU_EXT:
    sw_sca_a = omega * TAU_EXT * g / ps,   sw_abs_a = (1 - omega) * TAU_EXT * g / ps
(g_asym stays 0: asymmetry is a separate test, after delta-Eddington is added).

Energy must close with atmospheric absorption included:
    reflected (swup_toa) + surface (swdn_sfc) + atmosphere (sum cp/g dp tdt_solar) = incident
and the albedo / transmission / absorption must match the exact solution of the
code's continuous two-stream equations (see check_omega_scatter.py).
omega = 0 (no scattering) and omega = 1 (previous conservative test) bracket the sweep.
Each run is RUN_DAYS = 10 days; the SW budget holds at every call.

Sweep: TAU_EXT x mu (coszen_fixed) x omega.
LW is unchanged (grey absorption, no LW scattering) and plays no role in the test.
"""

import copy
import numpy as np
from isca import ColumnCodeBase, DiagTable, Experiment, Namelist, GFDL_BASE

NCORES = 1

# ----------------------------------------------------------------------------
# Planet / atmosphere (as column_mu_test.py)
# ----------------------------------------------------------------------------
S_STAR  = 4715 * 1361
RADIUS  = 1.4195 * 6.371e6
GRAV    = 6.67e-11 * 2.24 * 5.972e24 / RADIUS**2
OMEGA   = 2 * np.pi / (0.44656895 * 86400.)
MU_ATM  = 18.0153
RDGAS   = 8.314 / MU_ATM * 1e3
CP_AIR  = 2842.
KAPPA   = RDGAS / CP_AIR

PS_BAR   = 1
PS_PA    = PS_BAR * 1e5
PSTD_MKS = PS_PA * 10

LW_TAU  = {0.1: 1.38, 1: 13.8, 3: 41.4, 5: 69, 10: 138}
TAU_LW0 = LW_TAU[PS_BAR]
LW_ABS_A = TAU_LW0 * GRAV / PSTD_MKS

NUM_LEVELS = 40
T_INIT     = 3000.          # K, atmosphere and (fixed) surface; irrelevant to the SW budget
DT_ATMOS   = 10
RUN_DAYS   = 10

F_DAY          = 0.5 * S_STAR
SOLAR_CONSTANT = 4.0 * F_DAY

# Sweep
TAU_EXT_LIST = [0.1, 1.0, 10.0]     # column SW extinction optical depth (vertical)
MU_LIST      = [0.25, 0.5, 1.0]     # coszen_fixed
OMEGA_LIST   = [0.0, 0.5, 0.9, 1.0]  # single-scattering albedo
SCATTER_FLAG = 'two_stream_scatter'

cb = ColumnCodeBase.from_directory(GFDL_BASE)

# ----------------------------------------------------------------------------
def make_diag():
    diag = DiagTable()
    diag.add_file('atmos_daily', 1, 'days', time_units='days')
    for f in ['ps', 'temp']:
        diag.add_field('column', f, time_avg=True)
    for f in ['swdn_toa', 'swup_toa', 'swdn_sfc', 'olr', 'coszen',
              'tdt_solar', 'tdt_rad', 'flux_sw',
              'flux_sw_up', 'flux_sw_down', 'flux_sw_down_direct']:
        diag.add_field('two_stream_scatter', f, time_avg=True)
    return diag


base_nml = {
    'main_nml': {'days': RUN_DAYS, 'hours': 0, 'minutes': 0, 'seconds': 0,
                 'dt_atmos': DT_ATMOS, 'current_date': [1, 1, 1, 0, 0, 0],
                 'calendar': 'thirty_day'},
    'atmosphere_nml': {'idealized_moist_model': True},
    'constants_nml': {
        'omega': OMEGA, 'es0': 1.e-6,
        'rdgas': RDGAS, 'kappa': KAPPA,
        'radius': RADIUS, 'grav': GRAV,
        'pstd': PS_PA, 'pstd_mks': PSTD_MKS,
    },
    'column_nml': {
        'lon_max': 1, 'lat_max': 1,
        'num_levels': NUM_LEVELS,
        'vert_coord_option': 'uneven_sigma',
        'surf_res': 0.05, 'exponent': 3., 'scale_heights': 10.,
        'reference_sea_level_press': PS_PA,
        'valid_range_t': [1., 10000.],
        'initial_sphum': 0.0,
    },
    'column_init_cond_nml': {'initial_temperature': T_INIT,
                             'surf_geopotential': 0.0, 'surface_wind': 0.0},
    'idealized_moist_phys_nml': {
        'two_stream_gray': False,
        SCATTER_FLAG: True,
        'do_rrtm_radiation': False,
        'do_socrates_radiation': False,
        'convection_scheme': 'NONE',
        'do_damping': False,
        'turb': False,
        'mixed_layer_bc': True,
        'do_simple': True,
    },
    'mixed_layer_nml': {
        'depth': 5., 'albedo_value': 0.0,                 # black surface
        'prescribe_initial_dist': True, 'tconst': T_INIT, 'delta_T': 0.,
        'evaporation': False, 'do_qflux': False, 'load_qflux': False,
    },
    'lscale_cond_nml': {'do_simple': True, 'do_evap': False},
    'sat_vapor_pres_nml': {'do_simple': True, 'tcmin_simple': -273, 'tcmax_simple': 10000},
    'diag_manager_nml': {'mix_snapshot_average_fields': False},
    'fms_nml': {'domains_stack_size': 600000},
    'fms_io_nml': {'threading_write': 'single', 'fileset_write': 'single'},
}


def scatter_nml(tau_ext, mu, omega):
    return {'two_stream_scatter_rad_nml': {
        'solar_constant': SOLAR_CONSTANT, 'del_sol': 0.0, 'del_sw': 0.0,
        'do_seasonal': False, 'do_tl': False, 'do_closein': False,
        'coszen_fixed': mu,
        'sw_optical_depth': 'generic',
        # LW: grey absorption only (unchanged)
        'lw_abs_a': LW_ABS_A, 'lw_abs_b': 0.0, 'lw_abs_c': 0.0,
        'lw_sca_a': 0.0, 'lw_sca_b': 0.0, 'lw_sca_c': 0.0,
        # SW: extinction tau_ext split into absorption and scattering by omega
        #     (column tau = coeff * ps / g)
        'sw_abs_a': (1.0 - omega) * tau_ext * GRAV / PS_PA, 'sw_abs_b': 0.0,
        'sw_sca_a': omega * tau_ext * GRAV / PS_PA, 'sw_sca_b': 0.0, 'sw_sca_c': 0.0,
        'gamma': 1.0, 'gammaprime': 1.0, 'g_asym': 0.0,
        'carbon_conc': 360.0,
        'dt_rad': 0.0,
    }}


def run_name(tau_ext, mu, omega):
    return f'tau{tau_ext:g}_mu{mu:g}_om{omega:g}'


def exp_name(tau_ext, mu, omega):
    return f'toi561b_col_omscat_{PS_BAR}bar_{run_name(tau_ext, mu, omega)}'


runs = [(t, m, o) for t in TAU_EXT_LIST for m in MU_LIST for o in OMEGA_LIST]

if __name__ == '__main__':
    assert 86400 % DT_ATMOS == 0
    cb.compile()
    for tau_ext, mu, omega in runs:
        exp = Experiment(exp_name(tau_ext, mu, omega), codebase=cb)
        exp.clear_rundir()
        exp.diag_table = make_diag()
        nml = copy.deepcopy({**base_nml, **scatter_nml(tau_ext, mu, omega)})
        exp.namelist = Namelist(nml)
        exp.run(1, use_restart=False, num_cores=NCORES, overwrite_data=True)