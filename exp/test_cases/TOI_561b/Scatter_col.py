"""
Phase 1 test: direct-beam geometry (coszen_fixed) in two_stream_scatter_rad v1.4.
TOI-561b dayside-mean column, clear sky, no scattering, pure radiative equilibrium.

Runs
  Regression (must reproduce the earlier validated runs exactly):
    gray_trap          Frierson, trapezoidal: reference for the 0.25 mapping
    scatter_default    scatter, coszen_fixed unset (mu = 0.25 from insolation/S), sw_abs_a x 0.25
    scatter_fix025     scatter, coszen_fixed = 0.25 explicitly,              sw_abs_a x 0.25
      -> scatter_default == scatter_fix025 == gray_trap to round-off
  Physical mu (new):
    scatter_mu050, scatter_mu067, scatter_mu100
                       scatter, coszen_fixed = mu, physical sw_abs_a (no 0.25 factor)
      -> each matches its own analytic profile t_re(p, gamma_eff) with gamma_eff = gamma'/mu

Analytic grey RE (direct beam attenuated as exp(-gamma_eff * tau_LW)):
    sigma T^4(tau) = (F/2) [1 + g exp(-g tau) + (1 - exp(-g tau))/g],   g = gamma_eff
    sigma Ts^4     = (F/2) [1 + e + (1 - e)/g],                          e = exp(-g tau_s)
Each run holds the surface at its own analytic Ts (turb = False), so the surface is
neither a source nor a sink and any departure from t_re is the scheme's error.

Use a thin-layer case (PS_BAR = 1, max layer dtau ~ 0.08 on 40 levels) so the
thick-layer discretisation error does not mix into the geometry test.
"""

import copy
import numpy as np
from isca import ColumnCodeBase, DiagTable, Experiment, Namelist, GFDL_BASE

NCORES = 1

# ----------------------------------------------------------------------------
# Planet / atmosphere (matches 3D script)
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
PSTD_MKS = PS_PA * 10           # as in 3D script (sets the tau normalisation)

LW_TAU = {0.1: 1.38, 1: 13.8, 3: 41.4, 5: 69, 10: 138, 100: 1380}
SW_TAU = {0.1: 0.215, 1: 2.15, 3: 6.45, 5: 10.75, 10: 21.5, 100: 215}
TAU_LW0 = LW_TAU[PS_BAR]
TAU_SW0 = SW_TAU[PS_BAR]

NUM_LEVELS = 40
CONVECTION = 'NONE'

DT_ATMOS         = 10           # s, must divide 86400
RUN_DAYS         = 300
DAYS_PER_SEGMENT = 50

SCATTER_FLAG = 'two_stream_scatter'

# ----------------------------------------------------------------------------
# Derived
# ----------------------------------------------------------------------------
F_DAY          = 0.5 * S_STAR
SOLAR_CONSTANT = 4.0 * F_DAY            # default branch: insolation = S/4 = F_DAY

LW_ABS_A      = TAU_LW0 * GRAV / PSTD_MKS
SW_ABS_A_PHYS = TAU_SW0 * GRAV / PSTD_MKS          # physical SW opacity
SW_ABS_A_025  = 0.25 * SW_ABS_A_PHYS               # old mapping (matches Frierson at mu = 0.25)

TAU_S_LW = TAU_LW0 * PS_PA / PSTD_MKS              # surface optical depths
TAU_S_SW = TAU_SW0 * PS_PA / PSTD_MKS
GAMMA_P  = TAU_S_SW / TAU_S_LW                     # vertical SW/LW opacity ratio


def gamma_eff(mu, sw_scale=1.0):
    """Effective SW/LW ratio along the beam: (sw_scale * gamma') / mu."""
    return sw_scale * GAMMA_P / mu


def t_re(p, g):
    """Analytic grey RE temperature (K) at pressure p (Pa) for beam ratio g."""
    tau = TAU_LW0 * p / PSTD_MKS
    return ((F_DAY / 2) * (1 + g * np.exp(-g * tau)
                           + (1 - np.exp(-g * tau)) / g) / SIGMA) ** 0.25


def t_surf_re(g):
    e = np.exp(-g * TAU_S_LW)
    return ((F_DAY / 2) * (1 + e + (1 - e) / g) / SIGMA) ** 0.25


def t_top_re(g):
    return ((F_DAY / 2) * (1 + g) / SIGMA) ** 0.25


cb = ColumnCodeBase.from_directory(GFDL_BASE)

# ----------------------------------------------------------------------------
# Diagnostics
# ----------------------------------------------------------------------------
def make_diag(rad_mod):
    diag = DiagTable()
    diag.add_file('atmos_daily', 1, 'days', time_units='days')
    for f in ['ps', 'temp']:
        diag.add_field('column', f, time_avg=True)
    for f in ['olr', 'swdn_sfc', 'swdn_toa', 'lwdn_sfc', 'lwup_sfc', 'net_lw_surf',
              'tdt_rad', 'tdt_solar', 'flux_lw', 'flux_sw', 'flux_rad', 'coszen']:
        diag.add_field(rad_mod, f, time_avg=True)
    if rad_mod == 'two_stream_scatter':
        for f in ['swup_toa', 'flux_lw_up', 'flux_lw_down',
                  'flux_sw_up', 'flux_sw_down', 'flux_sw_down_direct']:
            diag.add_field(rad_mod, f, time_avg=True)
    return diag

# ----------------------------------------------------------------------------
# Shared namelist
# ----------------------------------------------------------------------------
base_nml = {
    'main_nml': {'days': DAYS_PER_SEGMENT, 'hours': 0, 'minutes': 0, 'seconds': 0,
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
    'column_init_cond_nml': {'initial_temperature': None,      # set per run
                             'surf_geopotential': 0.0, 'surface_wind': 0.0},

    'idealized_moist_phys_nml': {
        'two_stream_gray': False,
        SCATTER_FLAG: False,
        'do_rrtm_radiation': False,
        'do_socrates_radiation': False,
        'convection_scheme': CONVECTION,
        'do_damping': False,
        'turb': False,                # no BL: surface held at tconst
        'mixed_layer_bc': True,       # initialises t_surf = tconst
        'do_simple': True,
    },
    'dry_convection_nml': {'tau': 3600., 'gamma': 1.0},

    'mixed_layer_nml': {
        'depth': 5., 'albedo_value': 0.0,
        'prescribe_initial_dist': True, 'tconst': None,       # set per run
        'delta_T': 0.,
        'evaporation': False, 'do_qflux': False, 'load_qflux': False,
    },

    'lscale_cond_nml': {'do_simple': True, 'do_evap': False},
    'sat_vapor_pres_nml': {'do_simple': True, 'tcmin_simple': -273, 'tcmax_simple': 10000},

    'diag_manager_nml': {'mix_snapshot_average_fields': False},
    'fms_nml': {'domains_stack_size': 600000},
    'fms_io_nml': {'threading_write': 'single', 'fileset_write': 'single'},
}

gray_nml = {
    'two_stream_gray_rad_nml': {
        'rad_scheme': 'frierson',
        'solar_constant': SOLAR_CONSTANT, 'del_sol': 0.0, 'del_sw': 0.0,
        'do_seasonal': False, 'do_tl': False, 'do_closein': False,
        'do_toa_albedo': False,
        'ir_tau_eq': TAU_LW0, 'ir_tau_pole': TAU_LW0, 'odp': 1.0,
        'linear_tau': 1.0, 'wv_exponent': 1.0,
        'atm_abs': TAU_SW0, 'sw_diff': 0.0, 'solar_exponent': 1.0,
        'do_normal_integration_method': False,
        'do_cld_condensation': False, 'do_cld_toa_albedo': False,
        'do_cld_lw_opacity': False, 'do_cld_sw_opacity': False,
        'do_cld_sw_reflection': False,
    },
}


def scatter_nml(sw_abs_a, coszen_fixed=None):
    d = {
        'solar_constant': SOLAR_CONSTANT, 'del_sol': 0.0, 'del_sw': 0.0,
        'do_seasonal': False, 'do_tl': False, 'do_closein': False,
        'sw_optical_depth': 'generic',
        'lw_abs_a': LW_ABS_A, 'lw_abs_b': 0.0, 'lw_abs_c': 0.0,
        'lw_sca_a': 0.0, 'lw_sca_b': 0.0, 'lw_sca_c': 0.0,
        'sw_abs_a': sw_abs_a, 'sw_abs_b': 0.0,
        'sw_sca_a': 0.0, 'sw_sca_b': 0.0, 'sw_sca_c': 0.0,
        'gamma': 1.0, 'gammaprime': 1.0, 'g_asym': 0.0,
        'carbon_conc': 360.0,
        'dt_rad': 0.0,
    }
    if coszen_fixed is not None:
        d['coszen_fixed'] = coszen_fixed
    return {'two_stream_scatter_rad_nml': d}

# ----------------------------------------------------------------------------
# Runs: name -> (diag module, physics flag, radiation namelist, g_eff for analytic)
# ----------------------------------------------------------------------------
G_REF = gamma_eff(0.25, sw_scale=0.25)          # = GAMMA_P (old mapping)

runs = {
    'gray_trap':       ('two_stream', 'two_stream_gray', gray_nml, G_REF),
    'scatter_default': ('two_stream_scatter', SCATTER_FLAG, scatter_nml(SW_ABS_A_025), G_REF),
    'scatter_fix025':  ('two_stream_scatter', SCATTER_FLAG, scatter_nml(SW_ABS_A_025, 0.25), G_REF),
    'scatter_mu050':   ('two_stream_scatter', SCATTER_FLAG, scatter_nml(SW_ABS_A_PHYS, 0.5), gamma_eff(0.5)),
    'scatter_mu067':   ('two_stream_scatter', SCATTER_FLAG, scatter_nml(SW_ABS_A_PHYS, 2/3), gamma_eff(2/3)),
    'scatter_mu100':   ('two_stream_scatter', SCATTER_FLAG, scatter_nml(SW_ABS_A_PHYS, 1.0), gamma_eff(1.0)),
}


def exp_name(name):
    return f'toi561b_col_mu_{PS_BAR}bar_{name}'


if __name__ == '__main__':
    assert 86400 % DT_ATMOS == 0, 'dt_atmos must divide 86400'
    print(f'surface tau LW/SW = {TAU_S_LW:.3f}/{TAU_S_SW:.3f}, gamma\' = {GAMMA_P:.4f}')
    for name, (_, _, _, g) in runs.items():
        print(f'{name:16s} g_eff = {g:.4f}   T_surf = {t_surf_re(g):7.1f} K   T_top = {t_top_re(g):7.1f} K')

    cb.compile()
    N_SEGMENTS = RUN_DAYS // DAYS_PER_SEGMENT

    for name, (rad_mod, phys_flag, rad_nml, g) in runs.items():
        exp = Experiment(exp_name(name), codebase=cb)
        exp.clear_rundir()
        exp.diag_table = make_diag(rad_mod)

        nml = copy.deepcopy({**base_nml, **rad_nml})
        nml['idealized_moist_phys_nml'][phys_flag] = True
        ts = float(t_surf_re(g))
        nml['mixed_layer_nml']['tconst'] = ts
        nml['column_init_cond_nml']['initial_temperature'] = ts
        exp.namelist = Namelist(nml)

        exp.run(1, use_restart=False, num_cores=NCORES, overwrite_data=True)
        for i in range(2, N_SEGMENTS + 1):
            exp.run(i, num_cores=NCORES, overwrite_data=True)