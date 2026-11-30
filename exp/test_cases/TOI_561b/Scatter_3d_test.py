"""
First 3D test of two_stream_scatter_rad (v1.4) in the TOI-561b lava-planet GCM.

Two short runs with identical physics and opacities, clear sky, no scattering:
  grey     two_stream_gray_rad (Frierson), as in TOI_516b_Ps_exp but clouds off
  scatter  two_stream_scatter_rad, omega = 0, physical direct-beam path (1/mu)

Purpose
  1. exercise the do_tl / do_closein branches of the scatter module
     (per-column mu = cos(lat)cos(lon), nightside zero beam, close-in clipping)
  2. check it runs stably on the full grid with dynamics, and time it
  3. first clear-sky grey-vs-scatter comparison (phase 7)

Opacity mapping (identical vertical optical depths in both schemes):
  lw_abs_a = TAU_LW0 * g / pstd_mks,  sw_abs_a = TAU_SW0 * g / pstd_mks
No 0.25 factor: in 3D mu is physical. Frierson has no 1/mu (overhead sun everywhere),
so the two runs SHOULD differ towards the terminator, where scatter absorbs higher up.
They should agree closely near the substellar point (mu -> 1).
"""

import os
import numpy as np
from isca import GreyCodeBase, DiagTable, Experiment, Namelist, GFDL_BASE

NCORES = 16

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
PS_BAR   = 1                      # one of 0.1, 1, 3, 5, 10
N_RUNS   = 50                      # as TOI_516b_Ps_exp: 80 runs ...
MINUTES_PER_RUN = 4000             # ... of 4000 min each (~222 days total)
DT_ATMOS = 5                       # s, as in 3D runs
OUTPUT_MINUTES = 400               # atmos_10period: 400-min means, 10 per run

LW_TAU = {0.1: 1.38, 1: 13.8, 3: 41.4, 5: 69, 10: 138}
SW_TAU = {0.1: 0.215, 1: 2.15, 3: 6.45, 5: 10.75, 10: 21.5}

# ----------------------------------------------------------------------------
# Planet (as TOI_516b_Ps_exp)
# ----------------------------------------------------------------------------
S_STAR    = 4715 * 1361
RADIUS    = 1.4195 * 6.371e6
GRAV      = 6.67e-11 * 2.24 * 5.972e24 / RADIUS**2
OMEGA     = 2 * np.pi / (0.44656895 * 86400.)
MU_ATM    = 18.0153
RDGAS     = 8.314 / MU_ATM * 1e3
CP_AIR    = 2842.
KAPPA     = RDGAS / CP_AIR
R_STELLAR = 0.843 * 6.957e8
D_STELLAR = 0.01055 * 1.496e11

PS_PA    = PS_BAR * 1e5
PSTD_MKS = PS_PA * 10              # as in 3D script
TAU_LW0  = LW_TAU[PS_BAR]
TAU_SW0  = SW_TAU[PS_BAR]
LW_ABS_A = TAU_LW0 * GRAV / PS_PA
SW_ABS_A = TAU_SW0 * GRAV / PS_PA

cb = GreyCodeBase.from_directory(GFDL_BASE)

# ----------------------------------------------------------------------------
# Diagnostics
# ----------------------------------------------------------------------------
def make_diag(rad_mod):
    diag = DiagTable()
    diag.add_file('atmos_10period', OUTPUT_MINUTES, 'minutes', time_units='minutes')
    # same fields as TOI_516b_Ps_exp
    diag.add_field('dynamics', 'ps', time_avg=True)
    diag.add_field('dynamics', 'bk')
    diag.add_field('dynamics', 'pk')
    for f in ['ucomp', 'vcomp', 'temp', 'sphum', 'height']:
        diag.add_field('dynamics', f, time_avg=True)
    for f in ['flux_sw', 'flux_lw', 'olr']:
        diag.add_field(rad_mod, f, time_avg=True)
    for f in ['flux_t', 't_surf']:
        diag.add_field('mixed_layer', f, time_avg=True)
    for f in ['z_pbl', 'diff_t']:
        diag.add_field('vert_turb', f, time_avg=True)
    # extra radiation diagnostics for the grey-vs-scatter comparison
    for f in ['swdn_toa', 'swdn_sfc', 'lwdn_sfc', 'lwup_sfc', 'tdt_rad', 'tdt_solar']:
        diag.add_field(rad_mod, f, time_avg=True)
    if rad_mod == 'two_stream_scatter':
        for f in ['coszen', 'swup_toa', 'flux_sw_down_direct']:
            diag.add_field(rad_mod, f, time_avg=True)
    return diag

# ----------------------------------------------------------------------------
# Shared namelist (physics from TOI_516b_Ps_exp)
# ----------------------------------------------------------------------------
base_nml = {
    'main_nml': {'days': 0, 'hours': 0, 'minutes': MINUTES_PER_RUN, 'seconds': 0,
                 'dt_atmos': DT_ATMOS, 'current_date': [1, 1, 1, 0, 0, 0],
                 'calendar': 'thirty_day'},

    'idealized_moist_phys_nml': {
        'two_stream_gray': False,
        'two_stream_scatter': False,
        'do_rrtm_radiation': False,
        'convection_scheme': 'DRYADJ',
        'do_damping': True,
        'turb': True,
        'mixed_layer_bc': True,
        'do_virtual': True,
        'roughness_mom': 5.e-3, 'roughness_heat': 1, 'roughness_moist': 1.e-5,
        'do_simple': False,
        'do_tj_bl': True,
    },

    'vert_turb_driver_nml': {
        'do_mellor_yamada': False, 'do_diffusivity': False, 'do_edt': False,
        'constant_gust': 1.0, 'use_tau': False, 'do_entrain': False,
        'do_stable_bl': False, 'do_shallow_conv': False, 'do_simple': False,
    },

    'diffusivity_nml': {
        'do_entrain': False, 'entr_ratio': 0.0, 'free_atm_diff': False,
        'do_simple': True, 'parcel_buoy': 0.0, 'frac_inner': 0.1,
        'fixed_depth': False,
        'tj_coeff': 0.001 * 1e3, 'tj_coeff_m': 0.001 * 1e3,
        'tj_bl_pres': 85000. * PS_BAR,
        'tj_strato_pres': 10000. / 2. * PS_BAR,
    },

    'surface_flux_nml': {
        'use_virtual_temp': True, 'do_simple': False, 'old_dtaudv': False,
        'gust_const': 1.0,
        'tj_coeff': 0.001 * 1e3, 'tj_coeff_m': 0.001 * 1e3,
    },

    'atmosphere_nml': {'idealized_moist_model': True},

    'mixed_layer_nml': {
        'depth': 5, 'albedo_value': 0,
        'prescribe_initial_dist': True, 'tconst': 2000., 'delta_T': 0.,
        'evaporation': False, 'do_qflux': False, 'load_qflux': False,
    },

    'lscale_cond_nml': {'do_simple': True, 'do_evap': False},

    'sat_vapor_pres_nml': {'do_simple': True, 'tcmin_simple': -273, 'tcmax_simple': 10000},

    'damping_driver_nml': {
        'do_rayleigh': True,
        'trayfric': -0.5,
        'sponge_pbottom': 260. * PS_BAR,
        'do_conserve_energy': True,
    },

    'spectral_dynamics_nml': {
        'damping_order': 4,
        'water_correction_limit': 200.e2,
        'reference_sea_level_press': PS_PA,
        'num_levels': 40,
        'valid_range_t': [1., 6000.],
        'initial_sphum': [0.],
        'use_virtual_temperature': True,
        'vert_coord_option': 'uneven_sigma',
        'robert_coeff': 0.03,
        'lon_max': 64, 'lat_max': 32,
        'num_fourier': 21, 'num_spherical': 22,
        'surf_res': 0.05, 'exponent': 3., 'scale_heights': 10.,
    },

    'spectral_init_cond_nml': {'initial_temperature': 2000.},

    'diag_manager_nml': {'mix_snapshot_average_fields': False},
    'fms_nml': {'domains_stack_size': 600000},
    'fms_io_nml': {'threading_write': 'single', 'fileset_write': 'single'},

    'constants_nml': {
        'omega': OMEGA, 'es0': 1.e-6,
        'rdgas': RDGAS, 'kappa': KAPPA,
        'radius': RADIUS, 'grav': GRAV,
        'pstd': PS_PA, 'pstd_mks': PSTD_MKS,
    },
}

# Frierson grey, tidally locked + close-in, clouds off
grey_rad = {
    'two_stream_gray_rad_nml': {
        'rad_scheme': 'frierson',
        'do_seasonal': False, 'do_tl': True, 'do_closein': True,
        'solar_constant': S_STAR, 'del_sol': 1.2,
        'R_stellar': R_STELLAR, 'd_stellar': D_STELLAR,
        'ir_tau_eq': TAU_LW0, 'ir_tau_pole': TAU_LW0,
        'atm_abs': TAU_SW0, 'solar_exponent': 1,
        'linear_tau': 1.0, 'odp': 1.0,
        'do_cld_condensation': False, 'do_cld_toa_albedo': False,
        'do_cld_lw_opacity': False, 'do_cld_sw_opacity': False,
        'do_cld_sw_reflection': False,
    },
}

# Scatter scheme, tidally locked + close-in, omega = 0
scatter_rad = {
    'two_stream_scatter_rad_nml': {
        'do_seasonal': False, 'do_tl': True, 'do_closein': True,
        'solar_constant': S_STAR,
        'R_stellar': R_STELLAR, 'd_stellar': D_STELLAR,
        'sw_optical_depth': 'generic',
        'lw_abs_a': LW_ABS_A, 'lw_abs_b': 0.0, 'lw_abs_c': 0.0,
        'lw_sca_a': 0.0, 'lw_sca_b': 0.0, 'lw_sca_c': 0.0,
        'sw_abs_a': SW_ABS_A, 'sw_abs_b': 0.0,
        'sw_sca_a': 0.0, 'sw_sca_b': 0.0, 'sw_sca_c': 0.0,
        'gamma': 1.0, 'gammaprime': 1.0, 'g_asym': 0.0,
        'carbon_conc': 360.0,
        'dt_rad': 0.0,
    },
}

runs = {
    'grey':    ('two_stream',         'two_stream_gray',    grey_rad),
    'scatter': ('two_stream_scatter', 'two_stream_scatter', scatter_rad),
}


def exp_name(name):
    return f'TOI_561b/scatter_3d_test/clear_{PS_BAR}bar_{name}'


if __name__ == '__main__':
    assert (MINUTES_PER_RUN * 60) % DT_ATMOS == 0
    cb.compile()

    for name, (rad_mod, flag, rad_nml) in runs.items():
        exp = Experiment(exp_name(name), codebase=cb)
        exp.clear_rundir()
        exp.diag_table = make_diag(rad_mod)

        nml = {**base_nml, **rad_nml}
        nml = {k: (dict(v) if isinstance(v, dict) else v) for k, v in nml.items()}
        nml['idealized_moist_phys_nml'][flag] = True
        exp.namelist = Namelist(nml)

        exp.run(1, use_restart=False, num_cores=NCORES, overwrite_data=True)
        for i in range(2, N_RUNS + 1):
            exp.run(i, num_cores=NCORES, overwrite_data=True)