"""
SiO2 vapour tracer test for TOI-561b.

Template: TOI_561b_sw_sweep_3.py (Lava_planet_clouds branch), H2O fits at
Ps = 1 bar, Bond albedo 0, no clouds. Run from the sio2_tracer branch.

Cases
-----
uniform          Flat table, x = X_UNIFORM at every T_s. With no sinks the
                 steady state must be x = X_UNIFORM everywhere, so any
                 departure measures numerical error (advection, sponge,
                 Robert filter, restart handling). Run this first.
vaporock         Your VapoRock table: the physical test.
vaporock_noconv  As vaporock with convective tracer mixing off, to isolate
                 how much of the vertical transport comes from DRYADJ mixing
                 versus resolved motion and the TJ boundary-layer diffusion.

Spin-up
-------
Set SPINUP_RESTART to the restart archive of an equilibrated H2O 1 bar,
albedo-0 run (e.g. .../run0050/... res0050.tar.gz). The tracer is absent from
that restart and starts at zero; the dynamics start equilibrated, so N_RUNS can
be short. With SPINUP_RESTART = None everything spins up from rest.

Check results with check_sio2_test.py.
"""
import copy
import os
import sys

import numpy as np

from isca import GreyCodeBase, DiagTable, Experiment, Namelist, GFDL_BASE

NCORES = 8
base_dir = os.path.dirname(os.path.realpath(__file__))

# ---------------------------------------------------------------- user settings
VAPOROCK_TABLE = os.path.join(base_dir, 'tables', 'sio2_vaporock.txt')  # T_s [K], x_SiO2 [mol/mol]
SPINUP_RESTART = None   # e.g. '/path/to/GFDL_DATA/TOI_561b/.../run0050/restarts/res0050.tar.gz'
N_RUNS = 20 if SPINUP_RESTART else 50   # each run = 4000 min (~6.2 orbits)
X_UNIFORM = 1.0e-4
CASES = ['uniform', 'vaporock', 'vaporock_noconv']
EXP_ROOT = 'TOI_561b/sio2_tracer_test/H2O_1bar_Ab0'

# Ps = 1 bar entries of the sweep_3 fits
PS_BAR = 1.0
OD_LW = 0.57
OD_SW = 0.061
# Gas constants exactly as in TOI_561b_sw_sweep_3.py (M = 31.98, cp = 1181).
# NOTE: these are O2 values. Change them here if the H2O runs you are comparing
# against used a different M / cp.
M = 31.98
CP = 1181.
RD = 8.314 / M * 1e3


# ---------------------------------------------------------------- tables
def write_table(path, T, x, header):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savetxt(path, np.column_stack([T, x]), fmt=['%10.2f', '%.6e'],
               header='T_surf [K]   x_SiO2 [mol/mol]   ' + header)


def check_table(path, t_cold=300., t_hot=3500.):
    """Same checks the Fortran reader makes, plus a range warning."""
    T, x = np.loadtxt(path, comments=['#', '!'], unpack=True)
    if T.size < 2 or np.unique(T).size != T.size:
        sys.exit(f'{path}: need >= 2 rows and no repeated temperatures')
    if np.any(T <= 0) or np.any(~np.isfinite(x)) or np.any(x <= 0):
        sys.exit(f'{path}: T must be > 0 and every x finite and > 0 (use 1e-30 for "none")')
    if T.min() > t_cold or T.max() < t_hot:
        print(f'WARNING {path}: table covers {T.min():.0f}-{T.max():.0f} K; values outside are '
              f'held at the end points. Expect T_s roughly {t_cold:.0f}-{t_hot:.0f} K.')


UNIFORM_TABLE = os.path.join(base_dir, 'tables', 'sio2_uniform.txt')
write_table(UNIFORM_TABLE, np.array([10., 10000.]), np.full(2, X_UNIFORM),
            f'uniform test table, x = {X_UNIFORM:g}')

# ---------------------------------------------------------------- codebase
cb = GreyCodeBase.from_directory(GFDL_BASE)   # compiled in __main__, so check_sio2_test.py can import settings

exp = Experiment('TOI_561b_sio2_test', codebase=cb)
exp.field_table_file = os.path.join(GFDL_BASE, 'src', 'extra', 'model', 'isca', 'field_table_sio2')

# ---------------------------------------------------------------- diagnostics
diag = DiagTable()
diag.add_file('atmos_10period', 400, 'minutes', time_units='minutes')
for mod, name in [('dynamics', 'ps'), ('dynamics', 'ucomp'), ('dynamics', 'vcomp'),
                  ('dynamics', 'omega'), ('dynamics', 'temp'), ('dynamics', 'height'),
                  ('dynamics', 'sio2'),
                  ('two_stream', 'flux_sw'), ('two_stream', 'flux_lw'), ('two_stream', 'olr'),
                  ('mixed_layer', 'flux_t'), ('mixed_layer', 't_surf'),
                  ('vert_turb', 'z_pbl'), ('vert_turb', 'diff_t'),
                  ('sio2_tracer', 'sio2_x_bottom'), ('sio2_tracer', 'sio2_bc_tend'),
                  ('sio2_tracer', 'sio2_conv_tend'), ('sio2_tracer', 'sio2_column')]:
    diag.add_field(mod, name, time_avg=True)
diag.add_field('dynamics', 'bk')
diag.add_field('dynamics', 'pk')
exp.diag_table = diag

# ---------------------------------------------------------------- namelist
# Identical to TOI_561b_sw_sweep_3.py except: Ps-dependent values set for 1 bar,
# no cloud_albedo (no clouds here), and the do_sio2_tracer / sio2_tracer_nml additions.
exp.namelist = Namelist({
    'main_nml': {
        'days': 0, 'hours': 0, 'minutes': 4000, 'seconds': 0,
        'dt_atmos': 5,
        'current_date': [1, 1, 1, 0, 0, 0],
        'calendar': 'thirty_day',
    },
    'idealized_moist_phys_nml': {
        'two_stream_gray': True,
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
        'do_sio2_tracer': True,
    },
    'sio2_tracer_nml': {
        'tracer_name': 'sio2',
        'table_file': 'INPUT/sio2_table.txt',
        'interp_log': True,
        'interp_inverse_T': True,
        'extrapolate': False,
        'x_min': 0.0,
        'tau_bottom': 0.0,        # lowest level set to x(T_s) every step
        'n_bottom_levels': 1,
        'do_conv_mixing': True,
        'tau_conv_mix': 0.0,      # full mixing of DRYADJ-adjusted layers each step
    },
    'vert_turb_driver_nml': {
        'do_mellor_yamada': False, 'do_diffusivity': False, 'do_edt': False,
        'constant_gust': 1.0, 'use_tau': False, 'do_entrain': False,
        'do_stable_bl': False, 'do_shallow_conv': False, 'do_simple': False,
    },
    'diffusivity_nml': {
        'do_entrain': False, 'entr_ratio': 0.0, 'free_atm_diff': False,
        'do_simple': True, 'parcel_buoy': 0.0, 'frac_inner': 0.1, 'fixed_depth': False,
        'tj_coeff': 0.001 * 1e3, 'tj_coeff_m': 0.001 * 1e3,
        'tj_bl_pres': 85000. * PS_BAR,
        'tj_strato_pres': 10000. / 2. * PS_BAR,
    },
    'surface_flux_nml': {
        'use_virtual_temp': True, 'do_simple': False, 'old_dtaudv': False,
        'gust_const': 1.0, 'tj_coeff': 0.001 * 1e3, 'tj_coeff_m': 0.001 * 1e3,
    },
    'atmosphere_nml': {'idealized_moist_model': True},
    'mixed_layer_nml': {
        'depth': 5,
        'albedo_value': 0.,          # Bond albedo 0
        'prescribe_initial_dist': True,
        'tconst': 2000.,
        'delta_T': 0.,
        'evaporation': False,
        'do_qflux': False,
        'load_qflux': False,
    },
    'lscale_cond_nml': {'do_simple': True, 'do_evap': False},
    'sat_vapor_pres_nml': {'do_simple': True, 'tcmin_simple': -273, 'tcmax_simple': 10000},
    'damping_driver_nml': {
        'do_rayleigh': True,
        'trayfric': -0.5,
        'sponge_pbottom': 260. * PS_BAR,
        'do_conserve_energy': True,
    },
    'two_stream_gray_rad_nml': {
        'rad_scheme': 'frierson',
        'do_seasonal': False,
        'do_tl': True,
        'do_closein': True,
        'atm_abs': OD_SW,
        'solar_exponent': 1,
        'ir_tau_eq': OD_LW,
        'ir_tau_pole': OD_LW,
        'del_sol': 1.2,
        'solar_constant': 4715 * 1361,
        'R_stellar': 0.843 * 6.957e8,
        'd_stellar': 0.01055 * 1.496e11,
        'linear_tau': 1.0,
        'odp': 1.0,
    },
    'spectral_dynamics_nml': {
        'damping_order': 4,
        'water_correction_limit': 200.e2,
        'reference_sea_level_press': PS_BAR * 1e5,
        'num_levels': 30,
        'valid_range_t': [1., 6000.],
        'initial_sphum': [0.],
        'use_virtual_temperature': True,
        'vert_coord_option': 'uneven_sigma',
        'robert_coeff': 0.03,
        'lon_max': 64, 'lat_max': 32, 'num_fourier': 21, 'num_spherical': 22,
        'surf_res': 0.05, 'exponent': 3., 'scale_heights': 5.,
    },
    'spectral_init_cond_nml': {'initial_temperature': 2000.},
    'diag_manager_nml': {'mix_snapshot_average_fields': False},
    'fms_nml': {'domains_stack_size': 600000},
    'fms_io_nml': {'threading_write': 'single', 'fileset_write': 'single'},
    'constants_nml': {
        'omega': 2 * np.pi / (0.44656895 * 86400.),
        'es0': 1.e-6,
        'rdgas': RD,
        'kappa': RD / CP,
        'radius': 1.4195 * 6.371e6,
        'grav': (6.67e-11 * 2.24 * 5.972e24) / ((1.4195 * 6.371e6) ** 2),
        'pstd': PS_BAR * 1e5,
        'pstd_mks': PS_BAR * 1e6,
    },
})


def make_case(name):
    e = exp.derive(f'{EXP_ROOT}/{name}')
    # Experiment.derive() copies the namelist shallowly (edits would leak back into
    # `exp` and other cases) and does not copy field_table_file, so fix both here.
    e.namelist = copy.deepcopy(exp.namelist)
    e.field_table_file = exp.field_table_file
    if name == 'uniform':
        table = UNIFORM_TABLE
    else:
        check_table(VAPOROCK_TABLE)
        table = VAPOROCK_TABLE
    if name.endswith('_noconv'):
        e.namelist['sio2_tracer_nml']['do_conv_mixing'] = False
    # copied into each run's INPUT/ under its own name; point the namelist at it
    e.inputfiles = [table]
    e.namelist['sio2_tracer_nml']['table_file'] = 'INPUT/' + os.path.basename(table)
    return e


if __name__ == '__main__':
    cb.compile()
    cases = sys.argv[1:] or CASES        # e.g. python TOI_561b_sio2_tracer_test.py uniform
    for name in cases:
        if name not in CASES:
            sys.exit(f'unknown case {name}; choose from {CASES}')
        e = make_case(name)
        e.clear_rundir()
        if SPINUP_RESTART:
            e.run(1, restart_file=SPINUP_RESTART, use_restart=True, num_cores=NCORES)
        else:
            e.run(1, use_restart=False, num_cores=NCORES)
        for i in range(2, N_RUNS + 1):
            e.run(i, num_cores=NCORES)
