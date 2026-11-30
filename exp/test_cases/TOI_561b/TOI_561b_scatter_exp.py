import os

import numpy as np

from isca import GreyCodeBase, DiagTable, Experiment, Namelist, GFDL_BASE

# -----------------------------------------------------------------------------
# TOI-561b with the two-stream SCATTERING radiation scheme
# (two_stream_scatter_rad.F90), clear sky, Ps = 1 bar, Bond albedo 0.
#
# Requires the source changes in two_stream_scatter_driver.patch:
#   - src/atmos_param/two_stream_scatter_rad/two_stream_scatter_rad.F90
#   - path_names entry for it (src/extra/model/grey/path_names)
#   - idealized_moist_phys_nml flag `two_stream_scatter`
# -----------------------------------------------------------------------------

NCORES = 16

cb = GreyCodeBase.from_directory(GFDL_BASE)
base_dir = os.path.dirname(os.path.realpath(__file__))
cb.compile()

exp = Experiment('TOI_561b_scatter_exp', codebase=cb)

# ----------------------------------------------------------------------------- diagnostics
diag = DiagTable()
diag.add_file('atmos_10period', 400, 'minutes', time_units='minutes')

diag.add_field('dynamics', 'ps', time_avg=True)
diag.add_field('dynamics', 'bk')
diag.add_field('dynamics', 'pk')
diag.add_field('dynamics', 'ucomp', time_avg=True)
diag.add_field('dynamics', 'vcomp', time_avg=True)
diag.add_field('dynamics', 'temp', time_avg=True)
diag.add_field('dynamics', 'sphum', time_avg=True)
diag.add_field('dynamics', 'height', time_avg=True)

# radiation diagnostics now live under module 'two_stream_scatter' (not 'two_stream')
diag.add_field('two_stream_scatter', 'flux_sw', time_avg=True)
diag.add_field('two_stream_scatter', 'flux_lw', time_avg=True)
diag.add_field('two_stream_scatter', 'olr', time_avg=True)
diag.add_field('two_stream_scatter', 'swdn_toa', time_avg=True)     # insolation (check: global mean = S/4)
diag.add_field('two_stream_scatter', 'swup_toa', time_avg=True)     # reflected SW -> Bond albedo (should be 0 here)
diag.add_field('two_stream_scatter', 'swdn_sfc', time_avg=True)     # absorbed SW at surface
diag.add_field('two_stream_scatter', 'flux_sw_down_direct', time_avg=True)
diag.add_field('two_stream_scatter', 'flux_sw_down', time_avg=True) # diffuse down (0 with no scattering)
diag.add_field('two_stream_scatter', 'flux_sw_up', time_avg=True)
diag.add_field('two_stream_scatter', 'tdt_rad', time_avg=True)
diag.add_field('two_stream_scatter', 'tdt_solar', time_avg=True)
diag.add_field('two_stream_scatter', 'coszen', time_avg=True)

diag.add_field('mixed_layer', 'flux_t', time_avg=True)
diag.add_field('mixed_layer', 't_surf', time_avg=True)
diag.add_field('vert_turb', 'z_pbl', time_avg=True)
diag.add_field('vert_turb', 'diff_t', time_avg=True)

exp.diag_table = diag
exp.clear_rundir()

# ----------------------------------------------------------------------------- namelist
exp.namelist = namelist = Namelist({
    'main_nml': {
        'days'   : 0,
        'hours'  : 0,
        'minutes': 4000,
        'seconds': 0,
        'dt_atmos': 5,
        'current_date' : [1,1,1,0,0,0],
        'calendar' : 'thirty_day'
    },

    'idealized_moist_phys_nml': {
        'two_stream_gray': False,       # CHANGED: grey Frierson scheme off
        'two_stream_scatter': True,     # NEW: two-stream scattering scheme on
        'do_rrtm_radiation': False,
        'convection_scheme': 'DRYADJ',
        'do_damping': True,
        'turb': True,
        'mixed_layer_bc': True,
        'do_virtual': True,
        'roughness_mom': 5.e-3,
        'roughness_heat': 1,
        'roughness_moist': 1.e-5,
        'do_simple': False,
        'do_tj_bl': True,
    },

    'vert_turb_driver_nml': {
        'do_mellor_yamada': False,
        'do_diffusivity': False,
        'do_edt': False,
        'constant_gust': 1.0,
        'use_tau': False,
        'do_entrain': False,
        'do_stable_bl': False,
        'do_shallow_conv': False,
        'do_simple': False
    },

    'diffusivity_nml': {
        'do_entrain': False,
        'entr_ratio': 0.0,
        'free_atm_diff': False,
        'do_simple': True,
        'parcel_buoy': 0.0,
        'frac_inner': 0.1,
        'fixed_depth': False,
        'tj_coeff': 0.001*1e3,
        'tj_coeff_m': 0.001*1e3,
        'tj_bl_pres': 85000.,
        'tj_strato_pres': 10000./2.
    },

    'surface_flux_nml': {
        'use_virtual_temp': True,
        'do_simple': False,
        'old_dtaudv': False,
        'gust_const': 1.0,
        'tj_coeff': 0.001*1e3,
        'tj_coeff_m': 0.001*1e3,
    },

    'atmosphere_nml': {
        'idealized_moist_model': True
    },

    'mixed_layer_nml': {
        'depth': 5,
        'albedo_value': 0,              # surface albedo 0 (passed to the scatter scheme as alpha_g)
        'prescribe_initial_dist': True,
        'tconst': 2000.,
        'delta_T': 0.,
        'evaporation': False,
        'do_qflux': False,
        'load_qflux': False,
    },

    'lscale_cond_nml': {
        'do_simple': True,
        'do_evap': False
    },

    'sat_vapor_pres_nml': {
        'do_simple': True,
        'tcmin_simple': -273,
        'tcmax_simple': 10000,
    },

    'damping_driver_nml': {
        'do_rayleigh': True,
        'trayfric': -0.5,
        'sponge_pbottom': 260.,
        'do_conserve_energy': True,
    },

    # NEW: replaces two_stream_gray_rad_nml
    # Opacities are mass coefficients (m^2/kg): dtau = kappa * dp / g.
    # The *_abs_a / *_sca_a values are set per experiment in the loop below.
    'two_stream_scatter_rad_nml': {
        'do_tl': True,
        'do_closein': True,
        'solar_constant': 4715*1361,
        'R_stellar': 0.843*6.957e8,
        'd_stellar': 0.01055*1.496e11,
        'dt_rad' : 10,
        'sw_optical_depth': 'generic',

        # LW: grey absorption only, no q or CO2 dependence
        'lw_abs_a': 0.0,
        'lw_abs_b': 0.0,
        'lw_abs_c': 0.0,
        'lw_sca_a': 0.0,
        'lw_sca_b': 0.0,

        # SW: grey absorption only; no scattering -> Bond albedo 0 (surface albedo 0)
        'sw_abs_a': 0.0,
        'sw_abs_b': 0.0,
        'sw_sca_a': 0.0,
        'sw_sca_b': 0.0,

        # closure: gamma = gammaprime = 1 -> diffusivity 1, i.e. the same
        # "flux optical depth" convention as the Frierson scheme
        'gamma': 1.0,
        'gammaprime': 1.0,
        'g_asym': 0.0,
    },

        'spectral_dynamics_nml': {
        'damping_order': 4,
        'water_correction_limit': 200.e2,
        'reference_sea_level_press':10.0e5,
        'num_levels':40,
        'valid_range_t':[1.,6000.],
        'initial_sphum':[0.],
        'use_virtual_temperature':True,
        'vert_coord_option':'uneven_sigma',
        'robert_coeff':0.03,
        'lon_max': 64,
        'lat_max': 32,
        'num_fourier': 21,
        'num_spherical': 22,
        'surf_res': 0.05,
        'exponent': 3.,
        'scale_heights': 10.,
    },

    'spectral_init_cond_nml': {
        'initial_temperature': 2000.,
    },

    'diag_manager_nml': {
        'mix_snapshot_average_fields': False
    },

    'fms_nml': {
        'domains_stack_size': 600000
    },

    'fms_io_nml': {
        'threading_write': 'single',
        'fileset_write': 'single',
    },

    'constants_nml': {
        'omega': 2*np.pi / (0.44656895*86400.),
        'es0': 1.e-6,
        'rdgas': 8.314/28.0134*1e3,
        'kappa': (8.314/28.0134*1e3)/(1285-(8.314/28.0134)*1e3),
        'radius': 1.4195*6.371e6,
        'grav': (6.67e-11*2.24*5.972e24)/((1.4195*6.371e6)**2),
        'pstd': 10.e5,
        'pstd_mks': 10.e6,
    },
})


if __name__ == "__main__":
    # Same parameter tables as the grey runs; this script runs only Ps = 1 bar, Ab = 0.
    Ab_list = [0.0]
    pressures_bar = [1]
    lw_optical_depths = {0.1: 1.38, 1: 13.8, 3: 41.4, 5: 69, 10: 138}
    sw_optical_depths = {0.1: 0.215, 1: 2.15, 3: 6.45, 5: 10.75, 10: 21.5}

    M = 18.0153
    Rd = 8.314 / M * 1e3
    Cp = 2842
    gamma = Rd / Cp
    grav = namelist['constants_nml']['grav']

    for Ps in pressures_bar:
        for Ab in Ab_list:
            od_lw = lw_optical_depths[Ps]
            od_sw = sw_optical_depths[Ps]
            Ps_Pa = Ps * 1e5

            # --- Convert the Frierson inputs to the mass coefficients this scheme uses.
            # In the grey runs (linear_tau = 1, solar_exponent = 1):
            #     tau(p) = od * p / pstd_mks,  with pstd_mks = 10 * Ps_Pa
            # so the surface optical depth actually applied was od * Ps_Pa / pstd_mks.
            # The scatter scheme does not use pstd_mks; tau(p) = kappa * p / g,
            # so kappa = tau_surf * g / Ps_Pa reproduces the same tau(p) profile.
            pstd_mks_grey = Ps_Pa * 1
            tau_lw_surf = od_lw * Ps_Pa / pstd_mks_grey
            tau_sw_surf = od_sw * Ps_Pa / pstd_mks_grey
            kappa_lw = tau_lw_surf * grav / Ps_Pa
            kappa_sw = tau_sw_surf * grav / Ps_Pa
            print(f"Ps = {Ps} bar: tau_lw_surf = {tau_lw_surf:.4g} (kappa_lw = {kappa_lw:.4e} m2/kg), "
                  f"tau_sw_surf = {tau_sw_surf:.4g} (kappa_sw = {kappa_sw:.4e} m2/kg)")
 
            run_exp = exp.derive(
                f"TOI_561b/Scatter/H2O/Clear/T21/TOI_561b_H2O_scatter_lw_{od_lw}_sw_{od_sw}_{Ps}_bar_albedo_{Ab}"
            )

            run_exp.namelist['constants_nml']['pstd'] = Ps_Pa
            run_exp.namelist['constants_nml']['pstd_mks'] = Ps_Pa * 10
            run_exp.namelist['constants_nml']['rdgas'] = Rd
            run_exp.namelist['constants_nml']['kappa'] = gamma
            run_exp.namelist['spectral_dynamics_nml']['reference_sea_level_press'] = Ps_Pa
            run_exp.namelist['diffusivity_nml']['tj_bl_pres'] = 85000. * Ps
            run_exp.namelist['diffusivity_nml']['tj_strato_pres'] = 10000. / 2. * Ps
            run_exp.namelist['damping_driver_nml']['sponge_pbottom'] = 260. * Ps

            run_exp.namelist['two_stream_scatter_rad_nml']['lw_abs_a'] = kappa_lw
            run_exp.namelist['two_stream_scatter_rad_nml']['sw_abs_a'] = kappa_sw
            # Ab = 0: no TOA albedo knob in this scheme. With no SW scattering and a
            # black surface, the Bond albedo is 0 automatically (check swup_toa = 0).

            overwrite = False

            # New experiment, so start from scratch rather than from run 50 restarts
            run_exp.run(1, use_restart=False, num_cores=NCORES, overwrite_data=overwrite)
            for i in range(2, 31):
                run_exp.run(i, num_cores=NCORES, overwrite_data=overwrite)