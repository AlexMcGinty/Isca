"""
Phase 3 (LW scattering) tests of two_stream_scatter_rad v1.6 in the single-column model.

Checks that the LW source term carries the (1 - omega) emission factor
(gammab = gamma1 - gamma2 = 2 gamma' (1 - omega)) and that LW scattering is solved correctly.

Every run is a single radiation call on a prescribed isothermal atmosphere (T_a) over a
surface at T_s: the column runs 2 steps and the checker reads the first per-step snapshot,
so the fluxes belong to the initial state. SW is off (solar_constant = 0), the optical
properties are uniform (all *_b, *_c coefficients zero), LW closure = 'hemi'
(gamma = gamma' = 1, ghat = 1.5 g), half_tau_diffuse = .false. (tau_fac = 1).

  A. deep-interior Kirchhoff   T_a = T_s, tau* = 100, omega <= 0.99, several g.
       The centred scheme admits I+ = I- = pi B exactly only if gammab = gamma1 - gamma2,
       so the fluxes relax to pi B with depth. Check: lwdn_sfc / pi B_s - 1 equals the
       analytic tail -T_d(tau*) (~0 when k tau* >> 1). Without the (1 - omega) factor the
       deep-layer fluxes are pi B / (1 - omega) instead (O(1) failure).
  B. pure scattering          omega = 1, T_s = 2000 K, T_a = 500 K and 3000 K.
       gammab = 0, so the fluxes must not depend on T_a at all, and
       OLR = pi B_s / (1 + a tau*), a = gamma (1 - ghat): exact for this discretisation.
  C. analytic slab            T_a = 1500 K, T_s = 2500 K, intermediate omega, at 40/80/160
       levels. Compared with the exact homogeneous two-stream slab; the centred scheme is
       second order, so the error should drop by ~4x per doubling of resolution.

Usage
  python Column_lw_scatter_phase3.py run      # compile and run all cases
  python Column_lw_scatter_phase3.py check    # read output and print pass/fail tables
"""

import copy
import os
import sys
import numpy as np

# ----------------------------------------------------------------------------
# Planet / atmosphere (as Column_v15_test.py)
# ----------------------------------------------------------------------------
RADIUS  = 1.4195 * 6.371e6
GRAV    = 6.67e-11 * 2.24 * 5.972e24 / RADIUS**2
OMEGA   = 2 * np.pi / (0.44656895 * 86400.)
MU_ATM  = 18.0153
RDGAS   = 8.314 / MU_ATM * 1e3
CP_AIR  = 2842.
KAPPA   = RDGAS / CP_AIR
STEFAN  = 5.6734e-8          # Isca constants_mod value (the code's pi B uses this)

PS_BAR   = 1
PS_PA    = PS_BAR * 1e5
PSTD_MKS = PS_PA * 10        # irrelevant here (only lw_abs_a/lw_sca_a are used) but kept consistent

DT_ATMOS = 10
N_STEPS  = 2                 # snapshot 0 = radiation on the initial state
NCORES   = 1
DATA     = os.environ.get('GFDL_DATA', '/data/phys-pcdgroup/phys2519/Isca_data')

# hemi closure constants (set_closure in two_stream_scatter_rad.F90)
GAM, GAMP, GHAT_FACTOR = 1.0, 1.0, 1.5


# ----------------------------------------------------------------------------
# Analytic two-stream helpers (shared by run definitions and checker)
# ----------------------------------------------------------------------------
def scaled_props(omega, g, delta):
    """delta-Eddington as in delta_scale(): returns (omega', ext factor, ghat)."""
    if delta and g != 0.0:
        f = g * g
        omega_s = (1 - f) * omega / (1 - omega * f)
        ext_fac = 1 - omega * f
        g_eff = g / (1 + g)
    else:
        omega_s, ext_fac, g_eff = omega, 1.0, g
    return omega_s, ext_fac, GHAT_FACTOR * g_eff


def gammas(omega, g, delta):
    w, ext_fac, ghat = scaled_props(omega, g, delta)
    g1 = GAM * (1 - ghat * w) + GAMP * (1 - w)
    g2 = GAM * (1 - ghat * w) - GAMP * (1 - w)
    return g1, g2, ext_fac


def slab(tau, g1, g2):
    """Diffuse transmission and reflection of a homogeneous slab (black boundaries)."""
    k = np.sqrt(max(g1 * g1 - g2 * g2, 0.0))
    if k * tau < 1e-6:                      # conservative limit (gamma1 = gamma2)
        return 1 / (1 + g1 * tau), g1 * tau / (1 + g1 * tau), k
    rho = g2 / (g1 + k)
    E = np.exp(-k * tau)
    den = 1 - rho**2 * E**2
    return (1 - rho**2) * E / den, rho * (1 - E**2) / den, k


def analytic_fluxes(piBs, piBa, tau, g1, g2):
    """Isothermal slab at pi B_a over a black surface at pi B_s, nothing incident at TOA."""
    T, R, k = slab(tau, g1, g2)
    olr  = piBa + (piBs - piBa) * T - piBa * R
    dsfc = piBa - piBa * T + (piBs - piBa) * R
    return olr, dsfc, k


def coeffs(tau_star, omega):
    """lw_abs_a, lw_sca_a giving column optical depth tau_star (dtau = ext dp / g)."""
    ext = tau_star * GRAV / PS_PA
    return (1 - omega) * ext, omega * ext


# ----------------------------------------------------------------------------
# Run definitions
# ----------------------------------------------------------------------------
runs = {}

def add(name, group, omega, g, delta, tau, Ta, Ts, nlev=40):
    runs[name] = dict(group=group, omega=omega, g=g, delta=delta, tau=tau,
                      Ta=Ta, Ts=Ts, nlev=nlev)

# A. deep-interior Kirchhoff
for w in [0.0, 0.5, 0.9, 0.99]:
    for g, d in [(0.0, False), (0.5, True), (0.9, True), (0.5, False)]:
        add(f'A_w{w:g}_g{g:g}_{"ds" if d else "nods"}', 'A', w, g, d, 100.0, 2000., 2000.)

# B. pure scattering, two atmospheric temperatures
for tau in [0.1, 1.0, 10.0, 100.0]:
    for Ta in [500., 3000.]:
        add(f'B_tau{tau:g}_Ta{Ta:g}', 'B', 1.0, 0.0, False, tau, Ta, 2000.)

# C. analytic slab, resolution sweep
for w, tau in [(0.0, 1.0), (0.5, 1.0), (0.9, 1.0), (0.5, 10.0), (0.9, 10.0), (0.99, 10.0)]:
    for n in [40, 80, 160]:
        add(f'C_w{w:g}_tau{tau:g}_n{n}', 'C', w, 0.0, False, tau, 1500., 2500., nlev=n)
add('C_w0.9_g0.5_ds_tau10_n80', 'C', 0.9, 0.5, True, 10.0, 1500., 2500., nlev=80)


def exp_name(name):
    return f'toi561b_col_lw3_{name}'


# ----------------------------------------------------------------------------
# Namelists
# ----------------------------------------------------------------------------
def build_nml(r):
    lw_abs_a, lw_sca_a = coeffs(r['tau'], r['omega'])
    return {
        'main_nml': {'days': 0, 'hours': 0, 'minutes': 0, 'seconds': N_STEPS * DT_ATMOS,
                     'dt_atmos': DT_ATMOS, 'current_date': [1, 1, 1, 0, 0, 0],
                     'calendar': 'thirty_day'},
        'atmosphere_nml': {'idealized_moist_model': True},
        'constants_nml': {'omega': OMEGA, 'es0': 1.e-6, 'rdgas': RDGAS, 'kappa': KAPPA,
                          'radius': RADIUS, 'grav': GRAV,
                          'pstd': PS_PA, 'pstd_mks': PSTD_MKS},
        'column_nml': {'lon_max': 1, 'lat_max': 1, 'num_levels': r['nlev'],
                       'vert_coord_option': 'uneven_sigma',
                       'surf_res': 0.05, 'exponent': 3., 'scale_heights': 10.,
                       'reference_sea_level_press': PS_PA,
                       'valid_range_t': [1., 10000.], 'initial_sphum': 0.0},
        'column_init_cond_nml': {'initial_temperature': r['Ta'],      # isothermal atmosphere
                                 'surf_geopotential': 0.0, 'surface_wind': 0.0},
        'idealized_moist_phys_nml': {'two_stream_gray': False, 'two_stream_scatter': True,
                                     'do_rrtm_radiation': False, 'do_socrates_radiation': False,
                                     'convection_scheme': 'NONE', 'do_damping': False,
                                     'turb': False, 'mixed_layer_bc': True, 'do_simple': True},
        'mixed_layer_nml': {'depth': 5., 'albedo_value': 0.0,
                            'prescribe_initial_dist': True, 'tconst': r['Ts'], 'delta_T': 0.,
                            'evaporation': False, 'do_qflux': False, 'load_qflux': False},
        'lscale_cond_nml': {'do_simple': True, 'do_evap': False},
        'sat_vapor_pres_nml': {'do_simple': True, 'tcmin_simple': -273, 'tcmax_simple': 10000},
        'two_stream_scatter_rad_nml': {
            'solar_constant': 0.0, 'del_sol': 0.0, 'del_sw': 0.0,     # SW off
            'do_seasonal': False, 'do_tl': False, 'do_closein': False,
            'coszen_fixed': 1.0, 'sw_optical_depth': 'generic',
            'lw_abs_a': lw_abs_a, 'lw_abs_b': 0.0, 'lw_abs_c': 0.0,
            'lw_sca_a': lw_sca_a, 'lw_sca_b': 0.0, 'lw_sca_c': 0.0,
            'sw_abs_a': 0.0, 'sw_abs_b': 0.0,
            'sw_sca_a': 0.0, 'sw_sca_b': 0.0, 'sw_sca_c': 0.0,
            'g_asym': r['g'], 'do_delta_scaling': r['delta'],
            'two_stream_closure': 'custom', 'half_tau_diffuse': False,
            'sw_two_stream_closure': 'eddington', 'lw_two_stream_closure': 'hemi',
            'carbon_conc': 360.0, 'dt_rad': 0.0},
        'diag_manager_nml': {'mix_snapshot_average_fields': False},
        'fms_nml': {'domains_stack_size': 600000},
        'fms_io_nml': {'threading_write': 'single', 'fileset_write': 'single'},
    }


def make_diag():
    from isca import DiagTable
    diag = DiagTable()
    diag.add_file('atmos_step', DT_ATMOS, 'seconds', time_units='seconds')
    diag.add_field('column', 'temp', time_avg=False)
    for f in ['olr', 'lwdn_sfc', 'lwup_sfc', 'net_lw_surf', 'tdt_rad',
              'flux_lw_up', 'flux_lw_down']:
        diag.add_field('two_stream_scatter', f, time_avg=False)
    return diag


def run_all(only=None):
    from isca import ColumnCodeBase, Experiment, Namelist, GFDL_BASE
    cb = ColumnCodeBase.from_directory(GFDL_BASE)
    cb.compile()
    for name, r in runs.items():
        if only and not name.startswith(only):
            continue
        exp = Experiment(exp_name(name), codebase=cb)
        exp.clear_rundir()
        exp.diag_table = make_diag()
        exp.namelist = Namelist(copy.deepcopy(build_nml(r)))
        exp.run(1, use_restart=False, num_cores=NCORES, overwrite_data=True)


# ----------------------------------------------------------------------------
# Checker
# ----------------------------------------------------------------------------
def load(name):
    import xarray as xr
    f = os.path.join(DATA, exp_name(name), 'run0001', 'atmos_step.nc')
    # Record 0 (t = dt) has zero radiation fields: step 1's radiation diagnostics are
    # stamped at t = 0, which is not an output time. Record 1 (t = 2 dt) holds step 2's
    # radiation, computed from tg(previous) = the initial isothermal level, and temp after
    # the leapfrog update temp = T_a + 2 dt tdt_rad. Its pi B_s comes from t_surf at the
    # start of step 2 (mixed layer updated once), so the checker uses lwup_sfc for pi B_s.
    ds = xr.open_dataset(f, decode_times=False).squeeze().isel(time=-1)
    # sanity: temp - T_a = c * tdt_rad * dt with the SAME c (expect 2) in every layer.
    # Had the radiation seen a non-isothermal state, c would vary with height.
    r = runs[name]
    assert float(ds.lwup_sfc) > 0, f'{name}: radiation fields are zero in the last record'
    inc = ds.tdt_rad.values * DT_ATMOS
    big = np.abs(inc) > 0.1          # float32 temp (~1e-4 K at 2000 K) stays < 0.1% of inc
    if big.any():
        c = (ds.temp.values[big] - r['Ta']) / inc[big]
        c0 = np.median(c)
        ok = (abs(c0 - 1) < 0.02 or abs(c0 - 2) < 0.02) and np.all(np.abs(c - c0) < 0.02 * c0)
        assert ok, (f'{name}: snapshot is not step 1: (temp - T_a)/(tdt_rad dt) ranges '
                    f'{c.min():.3f} to {c.max():.3f}')
    return ds


def model_tau(ds, r):
    """Column optical depth the code used: ext' * (p_s - p_top) / g."""
    dp = (float(ds.phalf.max()) - float(ds.phalf.min())) * 100.0      # hPa -> Pa
    _, _, ext_fac = gammas(r['omega'], r['g'], r['delta'])
    ext = r['tau'] * GRAV / PS_PA                    # lw_abs_a + lw_sca_a
    return ext * ext_fac * dp / GRAV                 # dtau = ext dp / g


def check():
    rows = {'A': [], 'B': [], 'C': []}
    missing = []
    for name, r in runs.items():
        try:
            ds = load(name)
        except FileNotFoundError:
            missing.append(name)
            continue
        piBs = float(ds.lwup_sfc)                  # code's own sigma T_s^4
        piBa = STEFAN * r['Ta']**4
        g1, g2, _ = gammas(r['omega'], r['g'], r['delta'])
        tau = model_tau(ds, r)
        olr_a, dsfc_a, k = analytic_fluxes(piBs, piBa, tau, g1, g2)
        rows[r['group']].append((name, r, ds, piBs, piBa, g1, g2, tau, olr_a, dsfc_a, k))

    ok_all = True

    print('\n=== A: deep-interior Kirchhoff (T_a = T_s, tau* = 100) ===')
    print(f'{"run":28s} {"k tau*":>7s} {"dn_sfc/piB-1":>13s} {"expected":>11s} {"verdict":>8s}')
    for name, r, ds, piBs, piBa, g1, g2, tau, olr_a, dsfc_a, k in rows['A']:
        err = float(ds.lwdn_sfc) / piBs - 1
        exp_tail = dsfc_a / piBs - 1               # = -T_d(tau*)
        ok = abs(err - exp_tail) < 1e-5 + 0.1 * abs(exp_tail)
        ok_all &= ok
        print(f'{name:28s} {k*tau:7.1f} {err:13.2e} {exp_tail:11.2e} {"PASS" if ok else "FAIL":>8s}')

    print('\n=== B: pure scattering (omega = 1): independent of T_a, OLR = piB_s/(1 + a tau*) ===')
    print(f'{"tau*":>6s} {"OLR(500K)/piBs":>15s} {"OLR(3000K)/piBs":>16s} {"analytic":>10s} {"verdict":>8s}')
    by_tau = {}
    for name, r, ds, piBs, piBa, g1, g2, tau, olr_a, dsfc_a, k in rows['B']:
        by_tau.setdefault(r['tau'], {})[r['Ta']] = (float(ds.olr) / piBs, olr_a / piBs)
    for t, d in sorted(by_tau.items()):
        if len(d) < 2:
            continue
        (o1, a1), (o2, _) = d[500.], d[3000.]
        ok = abs(o1 - o2) < 1e-6 and abs(o1 - a1) < 1e-5
        ok_all &= ok
        print(f'{t:6g} {o1:15.7f} {o2:16.7f} {a1:10.7f} {"PASS" if ok else "FAIL":>8s}')

    print('\n=== C: isothermal slab vs analytic (T_a = 1500 K, T_s = 2500 K) ===')
    print(f'{"run":28s} {"OLR err":>10s} {"dn_sfc err":>11s}')
    conv = {}
    for name, r, ds, piBs, piBa, g1, g2, tau, olr_a, dsfc_a, k in rows['C']:
        e_olr = float(ds.olr) / olr_a - 1
        e_dn = float(ds.lwdn_sfc) / dsfc_a - 1
        print(f'{name:28s} {e_olr:10.2e} {e_dn:11.2e}')
        if not r['delta']:
            conv.setdefault((r['omega'], r['tau']), {})[r['nlev']] = e_olr
    print('\n  convergence of OLR error (centred scheme: expect ratio ~4, |err| < 1e-3 at 160)')
    for key, e in sorted(conv.items()):
        if not all(n in e for n in (40, 80, 160)):
            continue
        r1, r2 = e[40] / e[80], e[80] / e[160]
        ok = 3.0 < r1 < 5.0 and 3.0 < r2 < 5.0 and abs(e[160]) < 1e-3
        ok_all &= ok
        print(f'  omega={key[0]:<5g} tau*={key[1]:<5g} ratios {r1:5.2f} {r2:5.2f}  '
              f'{"PASS" if ok else "FAIL"}')

    if missing:
        print(f'\nmissing output for {len(missing)} runs, e.g. {missing[:3]}')
    print('\nALL PASS' if ok_all and not missing else '\nSOME TESTS FAILED OR MISSING')


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'run'
    if mode == 'run':
        run_all(sys.argv[2] if len(sys.argv) > 2 else None)   # optional prefix, e.g. 'A_'
    elif mode == 'check':
        check()
    else:
        sys.exit('usage: Column_lw_scatter_phase3.py [run [prefix] | check]')