"""
3D clear-sky test of two_stream_scatter_rad (v1.6) for a pure-H2O TOI-561b atmosphere,
with grey opacities fitted to an AGNI real-gas RCM (guillot_fit_scatter.ipynb).

Experiment matrix (surface albedo 0, omega = 0, no clouds, tidally locked + close-in star)
-------------------------------------------------------------------------------------------
  run                 Ps     levels  radiation
  h2o_1bar_scatter    1 bar  40      two_stream_scatter_rad, LW 'hemi', SW 'eddington'
  h2o_1bar_grey       1 bar  40      two_stream_gray_rad (Frierson, trap), same tau(p)
  h2o_10bar_scatter   10 bar 40      as above
  h2o_10bar_grey      10 bar 40      as above
  h2o_10bar_scatter_L60  10 bar 60   vertical-resolution check (max layer dtau ~ 2.5 vs 3.8)

What each comparison tests
  * scatter vs grey (same Ps): LW is identical by construction (Frierson tau_F = 2 x scatter
    tau, i.e. hemi diffusivity 2; gray_trap == scatter at omega = 0 in the column tests).
    The only physical difference is the scatter code's slant beam exp(-tau_v/mu): the runs
    must agree at the substellar point (mu -> 1) and diverge towards the terminator, where
    scatter deposits the stellar flux higher up.
  * 1 vs 10 bar: thick-layer behaviour of the solver in 3D, and the Ps sensitivity of the
    day-night contrast with fixed gas opacities (kappa is a gas property: the same
    lw_abs_a / sw_abs_a for both Ps).
  * L40 vs L60 at 10 bar: whether the thickest layers (sigma ~ 0.5) bias the solution.

Exact checks for the analysis script (Check_scatter_H2O_3d.py)
  * swup_toa == 0 and flux_sw_up == 0 everywhere (omega = 0, black surface)
  * swdn_sfc, tdt_solar == 0 on the nightside (beyond the close-in terminator)
  * global-mean OLR == global-mean swdn_toa at equilibrium (no internal heat flux in the GCM)
  * substellar column vs the analytic hemi RE profile at mu = 1 (dynamics cools it)

Opacities
  Typed in below (KAPPA_TH, KAPPA_V): copy them from the notebook's '[scatter code, hemi]' line,
  not the '[Guillot 2010]' line, since this experiment runs LW 'hemi'. The same values are used
  for both Ps (kappa is a gas property). The fit's gravity must match GRAV here: tau = kappa p/g,
  so kappas fitted at another g put the photosphere at the wrong pressure. Set G_FIT to the g
  the notebook printed; G_MISMATCH controls what happens if it differs (default: stop).
  The GCM has no internal heat flux, so its deep atmosphere will be colder than a fit with Tint > 0.

Usage
  python Scatter_H2O_3d.py --dry-run     # preflight (dtau, energy, g check) + namelists, no Isca
  python Scatter_H2O_3d.py               # compile and run everything in RUNS
  python Scatter_H2O_3d.py h2o_1bar_scatter h2o_1bar_grey   # selected runs
"""

import sys
import numpy as np

NCORES = 16

# ----------------------------------------------------------------------------
# Opacities (user input): the notebook's '[scatter code, hemi]' line
# ----------------------------------------------------------------------------
KAPPA_TH   = 1.2477e-03    # lw_abs_a [m2/kg]
KAPPA_V    = 5.1637e-04    # sw_abs_a [m2/kg]
G_FIT      = 10.9166    # m/s2, gravity the notebook used (printed in its section 3); None = skip check
G_MISMATCH = 'stop'  # 'stop' | 'rescale' (kappa *= GRAV/G_FIT: keeps the fitted tau(p), i.e. T(p))
                     # | 'ignore'

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
N_RUNS     = 90                   # 50 x 4000 min ~ 139 days (tau_rad ~ 0.5 d even at 10 bar)
MINUTES_PER_RUN = 4000
DT_ATMOS   = 5                    # s, as in the other 3D runs
OUTPUT_MINUTES = 400              # 10 time means per run
EXP_ROOT   = 'TOI_561b/scatter_h2o_3d'

# name: (Ps [bar], num_levels, scheme)
RUNS = {
    #'h2o_1bar_scatter':      (1,  40, 'scatter'),
    #'h2o_1bar_grey':         (1,  40, 'grey'),
    'h2o_10bar_scatter':     (10, 40, 'scatter'),
    'h2o_10bar_grey':        (10, 40, 'grey'),
    'h2o_10bar_scatter_L60': (10, 60, 'scatter'),
}

# ----------------------------------------------------------------------------
# Planet (as Scatter_3d_test.py / TOI_516b_Ps_exp), pure H2O
# ----------------------------------------------------------------------------
S_STAR    = 4715 * 1361                     # W/m2, substellar instellation
RADIUS    = 1.4195 * 6.371e6
GRAV      = 6.67e-11 * 2.24 * 5.972e24 / RADIUS**2   # 10.91 m/s2
OMEGA     = 2 * np.pi / (0.44656895 * 86400.)
MU_ATM    = 18.0153
RDGAS     = 8.314 / MU_ATM * 1e3
CP_AIR    = 2842.
KAPPA     = RDGAS / CP_AIR
R_STELLAR = 0.843 * 6.957e8
D_STELLAR = 0.01055 * 1.496e11
SIGMA_SB  = 5.670374419e-8


# ----------------------------------------------------------------------------
# Opacities from the fit
# ----------------------------------------------------------------------------
def get_opacities(kth=None, kv=None, g_fit=None):
    """Opacities from the user inputs above (arguments override, for testing)."""
    kth = KAPPA_TH if kth is None else kth
    kv = KAPPA_V if kv is None else kv
    g_fit = G_FIT if g_fit is None else g_fit
    if kth is None or kv is None:
        sys.exit("Set KAPPA_TH and KAPPA_V at the top of Scatter_H2O_3d.py "
                 "(the notebook's '[scatter code, hemi]' line).")
    if not (kth > 0 and kv > 0):
        sys.exit(f"KAPPA_TH = {kth}, KAPPA_V = {kv}: both must be > 0")
    msg = [f"opacities: kappa_th = {kth:.4e}, kappa_v = {kv:.4e} m2/kg (LW hemi), "
           f"gamma_v = {kv/kth:.4g};  GRAV = {GRAV:.3f} m/s2"]
    if g_fit is None:
        msg.append("     G_FIT not set: gravity consistency not checked")
        return kth, kv, msg
    rel = abs(g_fit / GRAV - 1)
    if rel > 0.02:
        txt = (f"     G_FIT = {g_fit:.3f} m/s2 but GRAV = {GRAV:.3f} m/s2 ({100*rel:.0f}% off): "
               f"tau_LW = 1 would sit at {GRAV/kth/1e5:.3g} bar instead of the fitted "
               f"{g_fit/kth/1e5:.3g} bar.")
        if G_MISMATCH == 'stop':
            print('\n'.join(msg))
            sys.exit(txt + "\n     Check the gravity used in AGNI and the notebook and refit, or set "
                     "G_MISMATCH = 'rescale' (keeps the fitted tau(p)).")
        if G_MISMATCH == 'rescale':
            kth, kv = kth * GRAV / g_fit, kv * GRAV / g_fit
            txt += f"\n     RESCALED by GRAV/G_FIT: kappa_th = {kth:.4e}, kappa_v = {kv:.4e}"
        msg.append(txt)
    else:
        msg.append(f"     G_FIT = {g_fit:.3f} m/s2 matches GRAV")
    return kth, kv, msg


# ----------------------------------------------------------------------------
# Vertical grid and preflight
# ----------------------------------------------------------------------------
GRID = dict(surf_res=0.05, exponent=3., scale_heights=10.)


def sigma_half(n, surf_res=0.05, exponent=3., scale_heights=10.):
    """Isca compute_uneven_sigma (vert_coordinate.F90), zero_top."""
    zeta = 1.0 - np.arange(n) / n
    b = np.exp(-(surf_res * zeta + (1 - surf_res) * zeta ** exponent) * scale_heights)
    b = np.append(b, 1.0)
    b[0] = 0.0
    return b


def preflight(name, ps_bar, nlev, scheme, kth, kv):
    ps = ps_bar * 1e5
    db = np.diff(sigma_half(nlev, **GRID))
    tau_lw, tau_sw = kth * ps / GRAV, kv * ps / GRAV
    dtau = kth * ps * db.max() / GRAV
    fac = 2.0 if scheme == 'grey' else 1.0          # Frierson tau_F = 2 tau
    line = (f"  {name:24s} tau_LW(ps) = {tau_lw:6.1f}  tau_SW(ps) = {tau_sw:6.1f}  "
            f"max layer dtau = {fac*dtau:5.2f}" + (" (Frierson units)" if fac > 1 else ""))
    if fac * dtau > 2.0:
        line += "  > 2: thick layers (" + ("trap factor (2-dt)/(2+dt) < 0" if scheme == 'grey'
                                          else "scatter column-tested to ~8") + ")"
    # photosphere inside the model domain?
    p1 = GRAV / kth
    if p1 > ps:
        line += f"\n  {'':24s} WARNING: tau_LW = 1 at {p1/1e5:.2f} bar, below the surface"
    return line


# ----------------------------------------------------------------------------
# Namelists
# ----------------------------------------------------------------------------
def make_diag(rad_mod):
    from isca import DiagTable
    diag = DiagTable()
    diag.add_file('atmos_10period', OUTPUT_MINUTES, 'minutes', time_units='minutes')
    diag.add_field('dynamics', 'ps', time_avg=True)
    diag.add_field('dynamics', 'bk')
    diag.add_field('dynamics', 'pk')
    for f in ['ucomp', 'vcomp', 'omega', 'temp', 'height']:
        diag.add_field('dynamics', f, time_avg=True)
    for f in ['flux_t', 't_surf']:
        diag.add_field('mixed_layer', f, time_avg=True)
    for f in ['olr', 'swdn_toa', 'swdn_sfc', 'lwdn_sfc', 'lwup_sfc', 'tdt_rad', 'tdt_solar',
              'flux_sw', 'flux_lw']:
        diag.add_field(rad_mod, f, time_avg=True)
    if rad_mod == 'two_stream_scatter':
        for f in ['swup_toa', 'coszen', 'flux_sw_down_direct', 'flux_sw_up', 'flux_sw_down',
                  'flux_lw_up', 'flux_lw_down']:
            diag.add_field(rad_mod, f, time_avg=True)
    return diag


def base_namelist(ps_bar, nlev):
    ps = ps_bar * 1e5
    return {
        'main_nml': {'days': 0, 'hours': 0, 'minutes': MINUTES_PER_RUN, 'seconds': 0,
                     'dt_atmos': DT_ATMOS, 'current_date': [1, 1, 1, 0, 0, 0],
                     'calendar': 'thirty_day'},
        'idealized_moist_phys_nml': {
            'two_stream_gray': False, 'two_stream_scatter': False, 'do_rrtm_radiation': False,
            'convection_scheme': 'DRYADJ', 'do_damping': True, 'turb': True,
            'mixed_layer_bc': True, 'do_virtual': True,
            'roughness_mom': 5.e-3, 'roughness_heat': 1, 'roughness_moist': 1.e-5,
            'do_simple': False, 'do_tj_bl': True},
        'vert_turb_driver_nml': {
            'do_mellor_yamada': False, 'do_diffusivity': False, 'do_edt': False,
            'constant_gust': 1.0, 'use_tau': False, 'do_entrain': False,
            'do_stable_bl': False, 'do_shallow_conv': False, 'do_simple': False},
        'diffusivity_nml': {
            'do_entrain': False, 'entr_ratio': 0.0, 'free_atm_diff': False,
            'do_simple': True, 'parcel_buoy': 0.0, 'frac_inner': 0.1, 'fixed_depth': False,
            'tj_coeff': 1.0, 'tj_coeff_m': 1.0,
            'tj_bl_pres': 85000. * ps_bar, 'tj_strato_pres': 5000. * ps_bar},
        'surface_flux_nml': {
            'use_virtual_temp': True, 'do_simple': False, 'old_dtaudv': False,
            'gust_const': 1.0, 'tj_coeff': 1.0, 'tj_coeff_m': 1.0},
        'atmosphere_nml': {'idealized_moist_model': True},
        'mixed_layer_nml': {                    # surface albedo 0 (radiation reads it from here)
            'depth': 5, 'albedo_value': 0.0,
            'prescribe_initial_dist': True, 'tconst': 2000., 'delta_T': 0.,
            'evaporation': False, 'do_qflux': False, 'load_qflux': False},
        'lscale_cond_nml': {'do_simple': True, 'do_evap': False},
        'sat_vapor_pres_nml': {'do_simple': True, 'tcmin_simple': -273, 'tcmax_simple': 10000},
        'damping_driver_nml': {
            'do_rayleigh': True, 'trayfric': -0.5, 'sponge_pbottom': 260. * ps_bar,
            'do_conserve_energy': True},
        'spectral_dynamics_nml': {
            'damping_order': 4, 'water_correction_limit': 200.e2,
            'reference_sea_level_press': ps, 'num_levels': nlev,
            'valid_range_t': [1., 6000.], 'initial_sphum': [0.],
            'use_virtual_temperature': True, 'vert_coord_option': 'uneven_sigma',
            'robert_coeff': 0.03, 'lon_max': 64, 'lat_max': 32,
            'num_fourier': 21, 'num_spherical': 22, **GRID},
        'spectral_init_cond_nml': {'initial_temperature': 2000.},
        'diag_manager_nml': {'mix_snapshot_average_fields': False},
        'fms_nml': {'domains_stack_size': 600000},
        'fms_io_nml': {'threading_write': 'single', 'fileset_write': 'single'},
        'constants_nml': {
            'omega': OMEGA, 'es0': 1.e-6, 'rdgas': RDGAS, 'kappa': KAPPA,
            'radius': RADIUS, 'grav': GRAV, 'pstd': ps, 'pstd_mks': ps * 10},
    }


def rad_namelist(scheme, ps_bar, kth, kv):
    if scheme == 'scatter':
        return 'two_stream_scatter', 'two_stream_scatter', {'two_stream_scatter_rad_nml': {
            'do_seasonal': False, 'do_tl': True, 'do_closein': True,
            'solar_constant': S_STAR, 'R_stellar': R_STELLAR, 'd_stellar': D_STELLAR,
            'sw_optical_depth': 'generic',
            'lw_abs_a': kth, 'lw_abs_b': 0.0, 'lw_abs_c': 0.0,      # b defaults to nonzero (x q)
            'lw_sca_a': 0.0, 'lw_sca_b': 0.0, 'lw_sca_c': 0.0,
            'sw_abs_a': kv, 'sw_abs_b': 0.0,
            'sw_sca_a': 0.0, 'sw_sca_b': 0.0, 'sw_sca_c': 0.0,
            'lw_two_stream_closure': 'hemi',        # closure the kappas were fitted in
            'sw_two_stream_closure': 'eddington',   # recommended; inert at omega = 0, albedo 0
            'do_delta_scaling': False, 'g_asym': 0.0,
            'carbon_conc': 360.0, 'dt_rad': 0.0}}
    # Frierson grey with the same tau(p): tau_F = 2 kappa p/g (diffusivity), SW vertical tau
    pstd_mks = ps_bar * 1e5 * 10
    tau_f = 2.0 * kth * pstd_mks / GRAV
    return 'two_stream', 'two_stream_gray', {'two_stream_gray_rad_nml': {
        'rad_scheme': 'frierson', 'do_normal_integration_method': False,   # gray_trap
        'do_seasonal': False, 'do_tl': True, 'do_closein': True,
        'solar_constant': S_STAR, 'del_sol': 1.2,
        'R_stellar': R_STELLAR, 'd_stellar': D_STELLAR,
        'ir_tau_eq': tau_f, 'ir_tau_pole': tau_f, 'linear_tau': 1.0, 'odp': 1.0,
        'atm_abs': kv * pstd_mks / GRAV, 'solar_exponent': 1.0, 'sw_diff': 0.0,
        'do_cld_condensation': False, 'do_cld_toa_albedo': False,
        'do_cld_lw_opacity': False, 'do_cld_sw_opacity': False, 'do_cld_sw_reflection': False}}


def exp_name(name):
    return f'{EXP_ROOT}/{name}'


def build(name, kth, kv):
    ps_bar, nlev, scheme = RUNS[name]
    rad_mod, flag, rad = rad_namelist(scheme, ps_bar, kth, kv)
    nml = {**base_namelist(ps_bar, nlev), **rad}
    nml['idealized_moist_phys_nml'][flag] = True
    return rad_mod, nml


# ----------------------------------------------------------------------------
if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('-')]
    dry = '--dry-run' in sys.argv
    names = args or list(RUNS)
    for n in names:
        if n not in RUNS:
            sys.exit(f'unknown run {n}; choose from {list(RUNS)}')
    assert (MINUTES_PER_RUN * 60) % DT_ATMOS == 0

    kth, kv, msg = get_opacities()
    print('\n'.join(msg))
    print('preflight:')
    for n in names:
        print(preflight(n, *RUNS[n], kth, kv))

    if dry:
        for n in names:
            _, nml = build(n, kth, kv)
            radkey = [k for k in nml if k.startswith('two_stream')][0]
            print(f'\n[{n}] {radkey}:')
            for k, v in nml[radkey].items():
                print(f'    {k:30s} {v}')
        sys.exit(0)

    from isca import GreyCodeBase, Experiment, Namelist, GFDL_BASE
    cb = GreyCodeBase.from_directory(GFDL_BASE)
    cb.compile()
    for n in names:
        rad_mod, nml = build(n, kth, kv)
        exp = Experiment(exp_name(n), codebase=cb)
        exp.clear_rundir()
        exp.diag_table = make_diag(rad_mod)
        exp.namelist = Namelist(nml)
        exp.run(1, use_restart=True, num_cores=NCORES, overwrite_data=False)
        for i in range(2, N_RUNS + 1):
            exp.run(i, num_cores=NCORES, overwrite_data=False)