import os

import numpy as np

from isca import GreyCodeBase, DiagTable, Experiment, Namelist, GFDL_BASE

# -----------------------------------------------------------------------------
# High-frequency cloud output continuation runs.
#
# Continues the existing Grey_clouds13 experiments from the run-50 restart for
# two more runs (51 and 52), with an extra output file that writes instantaneous
# cloud fields every OUTPUT_EVERY_N_STEPS timesteps.
#
# Experiment names and namelists must match the original runs exactly so that
# each run picks up its own res0050 restart file.
# -----------------------------------------------------------------------------

NCORES = 16

DT_ATMOS             = 5                      # s, must match main_nml dt_atmos
OUTPUT_EVERY_N_STEPS = 10
HF_FREQ_SECONDS      = DT_ATMOS * OUTPUT_EVERY_N_STEPS   # 50 s

FIRST_RUN = 51        # first new run (restarts from run 50)
LAST_RUN  = 52        # last new run (inclusive)

# Point to code as defined by $GFDL_BASE
cb = GreyCodeBase.from_directory(GFDL_BASE)

base_dir = os.path.dirname(os.path.realpath(__file__))

#cb.use_single_precision()
cb.compile()  # compile the source code to working directory $GFDL_WORK/codebase

# create an Experiment object to handle the configuration of model parameters
# and output diagnostics
exp = Experiment('TOI_516b_Ps_exp', codebase=cb)


# -----------------------------------------------------------------------------
# Diagnostics
# -----------------------------------------------------------------------------
diag = DiagTable()

# (1) Standard output, same as the original runs, so runs 51-52 are directly
#     comparable with runs 1-50.
std_file = 'atmos_10period'
diag.add_file(std_file, 400, 'minutes', time_units='minutes')

std_fields = [
    ('dynamics',    'ps'),
    ('dynamics',    'ucomp'),
    ('dynamics',    'vcomp'),
    ('dynamics',    'temp'),
    ('dynamics',    'sphum'),
    ('dynamics',    'height'),
    ('two_stream',  'flux_sw'),
    ('two_stream',  'flux_lw'),
    ('two_stream',  'olr'),
    ('mixed_layer', 'flux_t'),
    ('mixed_layer', 't_surf'),
    ('vert_turb',   'z_pbl'),
    ('vert_turb',   'diff_t'),
    # condensate cloud diagnostics
    ('two_stream',  'cld_tcond'),
    ('two_stream',  'cld_flag'),
    ('two_stream',  'cld_toa_albedo'),
    ('two_stream',  'cld_mgas'),
    ('two_stream',  'cld_tau_lw'),
    ('two_stream',  'cld_tau_sw'),
]
diag.add_field('dynamics', 'bk', files=[std_file])
diag.add_field('dynamics', 'pk', files=[std_file])
for module, name in std_fields:
    diag.add_field(module, name, time_avg=True, files=[std_file])

# (2) High-frequency cloud output: instantaneous snapshots every
#     OUTPUT_EVERY_N_STEPS timesteps (50 s).
#     Each 4000-minute run gives 4800 snapshots:
#       2D field (64x32)    ~ 40 MB per run
#       3D field (64x32x40) ~ 1.6 GB per run
hf_file = 'atmos_cld_hf'
diag.add_file(hf_file, HF_FREQ_SECONDS, 'seconds', time_units='seconds')

# 2D cloud maps (cheap)

diag.add_field('two_stream', 'cld_toa_albedo', time_avg=False, files=[hf_file])
diag.add_field('two_stream', 'olr',            time_avg=False, files=[hf_file])
diag.add_field('mixed_layer', 't_surf',        time_avg=False, files=[hf_file])

# 3D cloud structure (large: ~1.6 GB per field per run)
diag.add_field('two_stream', 'cld_flag',       time_avg=False, files=[hf_file])
diag.add_field('two_stream', 'cld_tau_lw',       time_avg=False, files=[hf_file])
# Uncomment for the full picture (each adds ~1.6 GB per run):
# diag.add_field('dynamics',   'temp',           time_avg=False, files=[hf_file])
# diag.add_field('two_stream', 'cld_tau_lw',     time_avg=False, files=[hf_file])

exp.diag_table = diag  # register diag table


#Empty the run directory ready to run
exp.clear_rundir()

#Define values for the 'core' namelist
# NOTE: identical to the original Grey_clouds13 runs. Do not change anything
# here, or the continuation will no longer match runs 1-50.
exp.namelist = namelist = Namelist({
    'main_nml': {
        'days'   : 0,
        'hours'  : 0,
        'minutes': 4000,
        'seconds': 0,
        'dt_atmos': DT_ATMOS,
        'current_date' : [1,1,1,0,0,0],
        'calendar' : 'thirty_day'
    },

    'idealized_moist_phys_nml': {
        'two_stream_gray': True,
        'do_rrtm_radiation': False,
        'convection_scheme': 'DRYADJ',
        'do_damping': True,
        'turb':True,
        'mixed_layer_bc':True,
        'do_virtual' :True,
        'roughness_mom':5.e-3,
        'roughness_heat':1,
        'roughness_moist':1.e-5,
        'do_simple':False,
        'do_tj_bl':True,
    },

    'vert_turb_driver_nml': {
        'do_mellor_yamada': False,
        'do_diffusivity': False,
        'do_edt':False,
        'constant_gust': 1.0,
        'use_tau': False,
        'do_entrain':False,
        'do_stable_bl':False,
        'do_shallow_conv':False,
        'do_simple':False
    },

    'diffusivity_nml': {
        'do_entrain':False,
        'entr_ratio': 0.0,
        'free_atm_diff':False,
        'do_simple': True,
        'parcel_buoy': 0.0,
        'frac_inner': 0.1,
        'fixed_depth': False,
        'tj_coeff':0.001*1e3,
        'tj_coeff_m':0.001*1e3,
        'tj_bl_pres':85000.,
        'tj_strato_pres':10000./2.
    },

    'surface_flux_nml': {
        'use_virtual_temp': True,
        'do_simple': False,
        'old_dtaudv': False,
        'gust_const':1.0,
        'tj_coeff':0.001*1e3,
        'tj_coeff_m':0.001*1e3,
    },

    'atmosphere_nml': {
        'idealized_moist_model': True
    },

    'mixed_layer_nml': {
        'depth': 5,
        'albedo_value': 0,
        'prescribe_initial_dist':True,
        'tconst' : 2000.,
        'delta_T': 0.,
        'evaporation':False,
        'do_qflux': False,
        'load_qflux':False,
    },

    'lscale_cond_nml': {
        'do_simple':True,
        'do_evap':False
    },

    'sat_vapor_pres_nml': {
        'do_simple':True,
        'tcmin_simple': -273,
        'tcmax_simple': 10000,
    },

    'damping_driver_nml': {
        'do_rayleigh': True,
        'trayfric': -0.5,
        'sponge_pbottom':  260.,
        'do_conserve_energy': True,
    },

    'two_stream_gray_rad_nml': {
        'rad_scheme': 'frierson',
        'do_seasonal': False,
        'do_tl':True,
        'do_closein':True,
        'atm_abs': 0.,
        'solar_exponent':1,
        'ir_tau_eq':1,
        'ir_tau_pole':1,
        'del_sol':1.2,
        'solar_constant':4715*1361,
        'R_stellar':0.843*6.957e8,
        'd_stellar':0.01055*1.496e11,
        'linear_tau':1.0,
        'odp':1.0,

        # ---- condensate cloud scheme (generic cld_* inputs) ----
        'cld_species' : 'MgSiO3',
        'do_cld_condensation': True,
        'cld_A' : 13.43,           # MgSiO3 (R&R 2019)
        'cld_B' : 28665.0,         # MgSiO3 (R&R 2019)
        'cld_mh' : 100.0,
        # cloud-dependent TOA albedo
        'do_cld_toa_albedo' : False,
        'cld_toa_albedo' : 0.6,
        # cloud opacity (R&R 2019 Eqs. 1-2)
        'do_cld_lw_opacity': True,
        'do_cld_sw_opacity': False,
        'do_cld_sw_reflection': True,
        'cld_x_gas' : 1e-3,
        'cld_mu_gas' : 100.8,
        'cld_Q_lw_eff' : 0.01,
        'cld_Q_sw_eff' : 2.76,
        'cld_r_part' : 0.2e-6,
        'cld_rho_part' : 3.2e3,
        'cld_f_cond' : 0.01,
        'cld_sw_albedo' : 0.7,
        'cld_extent' : 'thick',
        'cld_thick_ptop' : 100, #Pa
        'cld_thin_nscale' : 1.0,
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

    'spectral_init_cond_nml':{
        'initial_temperature':2000.,
    },

    # FMS Framework configuration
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

    'constants_nml':{
        'omega': 2*np.pi / (0.44656895*86400.),
        'es0': 1.e-6,
        'rdgas':8.314/28.0134*1e3,
        'kappa':(8.314/28.0134*1e3)/(1285-(8.314/28.0134)*1e3),
        'radius':1.4195*6.371e6,
        'grav':(6.67e-11*2.24*5.972e24)/((1.4195*6.371e6)**2),
        'pstd':10.e5,
        'pstd_mks':10.e6,
    },
})


if __name__ == "__main__":
    # Same parameter sweep as the original runs
    F_list = [0.1, 0.01, 0.001]
    pressures_bar = [10]   # in bar
    Albedo_list = [0.7]
    lw_optical_depths = {0.1:1.38, 1:13.8, 3:41.4, 5:69, 10:138}       # Ps -> tau_lw
    sw_optical_depths = {0.1:0.215, 1:2.15, 3:6.45, 5:10.75, 10:21.5}  # Ps -> tau_sw
    M = 18.0153
    Rd = 8.314 / M * 1e3
    Cp = 2842
    gamma = Rd / Cp

    for Ps in pressures_bar:
        for F in F_list:
            for Ab in Albedo_list:
                od_lw = lw_optical_depths[Ps]
                od_sw = sw_optical_depths[Ps]
                f = F

                # Same name as the original runs, so the run-50 restarts are found
                run_exp = exp.derive(f"TOI_561b/Grey_clouds13/TOI_561b_H2O_atm_lw_{od_lw}_sw_{od_sw}_{Ps}_bar_f_{f}_thick_clouds_Ab_{Ab}")
                run_exp.diag_table = diag   # make sure the high-frequency table is used

                Ps_Pa = Ps * 1e5

                run_exp.namelist['constants_nml']['pstd'] = Ps_Pa
                run_exp.namelist['constants_nml']['pstd_mks'] = Ps_Pa * 10
                run_exp.namelist['spectral_dynamics_nml']['reference_sea_level_press'] = Ps_Pa
                run_exp.namelist['two_stream_gray_rad_nml']['ir_tau_eq'] = od_lw
                run_exp.namelist['two_stream_gray_rad_nml']['ir_tau_pole'] = od_lw
                run_exp.namelist['two_stream_gray_rad_nml']['atm_abs'] = od_sw
                run_exp.namelist['constants_nml']['rdgas'] = Rd
                run_exp.namelist['constants_nml']['kappa'] = gamma
                run_exp.namelist['diffusivity_nml']['tj_bl_pres'] = 85000. * Ps
                run_exp.namelist['diffusivity_nml']['tj_strato_pres'] = 10000. / 2. * Ps
                run_exp.namelist['damping_driver_nml']['sponge_pbottom'] = 260. * Ps
                run_exp.namelist['two_stream_gray_rad_nml']['cld_f_cond'] = f
                run_exp.namelist['two_stream_gray_rad_nml']['cld_sw_albedo'] = Ab

                # Continue from the run-50 restart. No run(1, use_restart=False):
                # that would start again from the initial conditions.
                overwrite = False
                for i in range(FIRST_RUN, LAST_RUN + 1):
                    run_exp.run(i, num_cores=NCORES, overwrite_data=overwrite)