"""
Phase 3, items 2-3: LW scattering in radiative equilibrium (two_stream_scatter_rad v1.6).
Scattering greenhouse vs the analytic hemispheric two-stream solution, which is
Heng, Mendonca & Lee (2014) Eq. 122 with eps_L = 1/2, eps_L3 = 1/4 and ghat in beta_L0.

Setup: the D-group column of Column_v15_test.py (TOI-561b, 1 bar, mu = 1, physical SW
opacity, SW non-scattering, black surface, turb = False), integrated to RE. LW absorption is
held FIXED at LW_ABS_A_HEMI; scattering is added with lw_sca_a = omega/(1-omega) * lw_abs_a,
so every difference between runs is the scattering greenhouse alone.

Analytic RE (tau = LW extinction depth from top, delta-scaled if used; q = SW/LW ext / mu):
    sigma T^4(tau) = (F/2) [1 + 2(1 - ghat w)(1 - e^{-q tau})/q + q e^{-q tau} / (2(1 - w))]
    sigma Ts^4     = (S + D)/2 at tau*,  S = F[1 + 2(1 - ghat w)(1 - e^{-q tau*})/q],  D = F e^{-q tau*}
In absorption depth tau_a the deep term carries 1/beta^2 = (1 - ghat w)/(1 - w); the skin term
does not, so  sigma T^4(w) - sigma T^4(0) = (1/beta^2 - 1) F (1 - e^{-q_a tau_a})/q_a  exactly.

Groups
  R0  omega = 0 (40 and 160 levels)             regression vs D_clear_hemi; greenhouse baselines
  R1  omega = 0.5, 0.8, 0.9, g = 0, 'hemi'      profile vs analytic; greenhouse slope = 1/beta^2 - 1
  R2  omega = 0.9, g = 0.5, 0.9, delta on/off,  Heng convention (custom: gamma = gamma' = 1,
      ghat_factor = 1)                          ghat = g); delta on/off must give the same profile,
                                                since delta-scaling leaves (1 - w g) tau invariant
  R3  R1 omega = 0.9 at 80 and 160 levels       second-order convergence
  R4  omega = 0.95, 0.99 at 160 levels          omega -> 1 stress test (watch for
                                                "MATRIX IS ILL-CONDITIONED" in the logs)
Energy closure (Phase 3 item 3) is checked for every run: OLR/F, surface residual, max |tdt_rad|.

Usage
  python Column_lw_scatter_RE.py run [prefix]   # e.g. 'run R1_' ; no prefix = all 13 runs
  python Column_lw_scatter_RE.py check
"""

import copy
import glob
import os
import sys
import numpy as np

NCORES = 1
DATA = os.environ.get('GFDL_DATA', '/data/phys-pcdgroup/phys2519/Isca_data')

# ----------------------------------------------------------------------------
# Planet / atmosphere (identical to Column_v15_test.py)
# ----------------------------------------------------------------------------
S_STAR  = 4715 * 1361
RADIUS  = 1.4195 * 6.371e6
GRAV    = 6.67e-11 * 2.24 * 5.972e24 / RADIUS**2
OMEGA   = 2 * np.pi / (0.44656895 * 86400.)
MU_ATM  = 18.0153
RDGAS   = 8.314 / MU_ATM * 1e3
CP_AIR  = 2842.
KAPPA   = RDGAS / CP_AIR
STEFAN  = 5.6734e-8                    # Isca constants_mod value

PS_BAR   = 1
PS_PA    = PS_BAR * 1e5
PSTD_MKS = PS_PA * 10

LW_TAU  = {0.1: 1.38, 1: 13.8, 3: 41.4, 5: 69, 10: 138}
SW_TAU  = {0.1: 0.215, 1: 2.15, 3: 6.45, 5: 10.75, 10: 21.5}
TAU_LW0 = LW_TAU[PS_BAR]
TAU_SW0 = SW_TAU[PS_BAR]

LW_ABS_A_HEMI = 0.5 * TAU_LW0 * GRAV / PSTD_MKS     # v1.5 hemi mapping (as D_clear_hemi)
SW_ABS_A_PHYS = TAU_SW0 * GRAV / PSTD_MKS

DT_ATMOS         = 10
RUN_DAYS         = int(os.environ.get('RE_RUN_DAYS', 300))
DAYS_PER_SEGMENT = 50
F_DAY            = 0.5 * S_STAR
SOLAR_CONSTANT   = 4.0 * F_DAY         # insolation = 0.25 * solar_constant = F_DAY
MU               = 1.0

# pass thresholds (set from the solver port on this grid; see notes in check())
TOL_T        = 0.5      # K, profile vs analytic (p > 0.01 ps) and Ts
TOL_T_R4     = 1.0      # K, same for the omega -> 1 stress test (R4)
TOL_ENERGY   = 1e-4     # OLR/F - 1 and surface residual / F
TOL_TDT      = 0.1      # K/day, max |tdt_rad| at the end of the run
TOL_SLOPE    = 1e-3     # relative error of the greenhouse slope
TOL_DELTA    = 0.05     # K, delta on vs off (R2)
P_MASK       = 0.01     # exclude layers with p < P_MASK * ps from profile metrics


# ----------------------------------------------------------------------------
# Analytic hemispheric two-stream RE
# ----------------------------------------------------------------------------
def scaled(omega, g, delta, ghat_factor):
    """delta_scale() in the F90: (omega', ext factor, ghat)."""
    if delta and g != 0.0:
        f = g * g
        return (1 - f) * omega / (1 - omega * f), 1 - omega * f, ghat_factor * g / (1 + g)
    return omega, 1.0, ghat_factor * g


def analytic_T4(tau, F, q, w, gh):
    e = np.exp(-q * tau)
    return 0.5 * F * (1 + 2 * (1 - gh * w) * (1 - e) / q + q * e / (2 * (1 - w)))


def analytic_Ts4(taus, F, q, w, gh):
    e = np.exp(-q * taus)
    S = F * (1 + 2 * (1 - gh * w) * (1 - e) / q)
    return 0.5 * (S + F * e)


def greenhouse_coeff(omega, g, delta, ghat_factor):
    """1/beta^2: deep-term coefficient per unit ABSORPTION depth (= 1 at omega = 0)."""
    w, ext_fac, gh = scaled(omega, g, delta, ghat_factor)
    return (1 - gh * w) * ext_fac / (1 - omega)


# ----------------------------------------------------------------------------
# Runs
# ----------------------------------------------------------------------------
runs = {}

def add(name, group, omega, g=0.0, delta=False, heng=False, nlev=40):
    runs[name] = dict(group=group, omega=omega, g=g, delta=delta, heng=heng, nlev=nlev,
                      ghat_factor=1.0 if heng else 1.5)

add('R0_n40', 'R0', 0.0)
add('R0_n160', 'R0', 0.0, nlev=160)
for w in [0.5, 0.8, 0.9]:
    add(f'R1_w{w:g}', 'R1', w)
for g in [0.5, 0.9]:
    for d in [False, True]:
        add(f'R2_w0.9_g{g:g}_{"ds" if d else "nods"}', 'R2', 0.9, g=g, delta=d, heng=True)
for n in [80, 160]:
    add(f'R3_w0.9_n{n}', 'R3', 0.9, nlev=n)
for w in [0.95, 0.99]:
    add(f'R4_w{w:g}_n160', 'R4', w, nlev=160)


def exp_name(name):
    return f'toi561b_col_lwRE_{PS_BAR}bar_{name}'


def column_tau_q(r, ps=PS_PA):
    """Scaled LW extinction column depth and q, as the code computes them."""
    ext = LW_ABS_A_HEMI / (1 - r['omega'])                 # lw_abs_a + lw_sca_a
    _, ext_fac, _ = scaled(r['omega'], r['g'], r['delta'], r['ghat_factor'])
    tau_star = ext * ext_fac * ps / GRAV
    q = SW_ABS_A_PHYS / (ext * ext_fac) / MU
    return tau_star, q


def t_surf_analytic(r):
    tau_star, q = column_tau_q(r)
    w, _, gh = scaled(r['omega'], r['g'], r['delta'], r['ghat_factor'])
    return float((analytic_Ts4(tau_star, F_DAY, q, w, gh) / STEFAN) ** 0.25)


# ----------------------------------------------------------------------------
# Namelists
# ----------------------------------------------------------------------------
def build_nml(r, seg_days):
    t_init = t_surf_analytic(r)
    lw_abs_a = LW_ABS_A_HEMI
    lw_sca_a = r['omega'] / (1 - r['omega']) * LW_ABS_A_HEMI
    if r['heng']:       # Heng hemispheric convention: ghat = g
        clo = {'two_stream_closure': 'custom', 'gamma': 1.0, 'gammaprime': 1.0,
               'ghat_factor': 1.0, 'half_tau_diffuse': False,
               'sw_two_stream_closure': 'hemi', 'lw_two_stream_closure': 'custom'}
    else:
        clo = {'two_stream_closure': 'hemi', 'gamma': 1.0, 'gammaprime': 1.0,
               'ghat_factor': 1.5, 'half_tau_diffuse': False,
               'sw_two_stream_closure': '', 'lw_two_stream_closure': ''}
    return {
        'main_nml': {'days': seg_days, 'hours': 0, 'minutes': 0, 'seconds': 0,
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
        'column_init_cond_nml': {'initial_temperature': t_init,
                                 'surf_geopotential': 0.0, 'surface_wind': 0.0},
        'idealized_moist_phys_nml': {'two_stream_gray': False, 'two_stream_scatter': True,
                                     'do_rrtm_radiation': False, 'do_socrates_radiation': False,
                                     'convection_scheme': 'NONE', 'do_damping': False,
                                     'turb': False, 'mixed_layer_bc': True, 'do_simple': True},
        'mixed_layer_nml': {'depth': 5., 'albedo_value': 0.0,
                            'prescribe_initial_dist': True, 'tconst': t_init, 'delta_T': 0.,
                            'evaporation': False, 'do_qflux': False, 'load_qflux': False},
        'lscale_cond_nml': {'do_simple': True, 'do_evap': False},
        'sat_vapor_pres_nml': {'do_simple': True, 'tcmin_simple': -273, 'tcmax_simple': 10000},
        'two_stream_scatter_rad_nml': {
            'solar_constant': SOLAR_CONSTANT, 'del_sol': 0.0, 'del_sw': 0.0,
            'do_seasonal': False, 'do_tl': False, 'do_closein': False,
            'coszen_fixed': MU, 'sw_optical_depth': 'generic',
            'lw_abs_a': lw_abs_a, 'lw_abs_b': 0.0, 'lw_abs_c': 0.0,
            'lw_sca_a': lw_sca_a, 'lw_sca_b': 0.0, 'lw_sca_c': 0.0,
            'sw_abs_a': SW_ABS_A_PHYS, 'sw_abs_b': 0.0,
            'sw_sca_a': 0.0, 'sw_sca_b': 0.0, 'sw_sca_c': 0.0,
            'g_asym': r['g'], 'do_delta_scaling': r['delta'],
            **clo,
            'carbon_conc': 360.0, 'dt_rad': 0.0},
        'diag_manager_nml': {'mix_snapshot_average_fields': False},
        'fms_nml': {'domains_stack_size': 600000},
        'fms_io_nml': {'threading_write': 'single', 'fileset_write': 'single'},
    }


def make_diag():
    from isca import DiagTable
    diag = DiagTable()
    diag.add_file('atmos_daily', 1, 'days', time_units='days')
    for f in ['ps', 'temp']:
        diag.add_field('column', f, time_avg=True)
    for f in ['swdn_toa', 'swup_toa', 'swdn_sfc', 'olr', 'lwdn_sfc', 'lwup_sfc',
              'tdt_rad', 'tdt_solar', 'flux_lw', 'flux_sw']:
        diag.add_field('two_stream_scatter', f, time_avg=True)
    return diag


def run_all(prefix=None):
    from isca import ColumnCodeBase, Experiment, Namelist, GFDL_BASE
    assert 86400 % DT_ATMOS == 0
    cb = ColumnCodeBase.from_directory(GFDL_BASE)
    cb.compile()
    seg = min(RUN_DAYS, DAYS_PER_SEGMENT)
    n_seg = max(1, RUN_DAYS // seg)
    for name, r in runs.items():
        if prefix and not name.startswith(prefix):
            continue
        exp = Experiment(exp_name(name), codebase=cb)
        exp.clear_rundir()
        exp.diag_table = make_diag()
        exp.namelist = Namelist(copy.deepcopy(build_nml(r, seg)))
        exp.run(1, use_restart=False, num_cores=NCORES, overwrite_data=True)
        for i in range(2, n_seg + 1):
            exp.run(i, num_cores=NCORES, overwrite_data=True)


# ----------------------------------------------------------------------------
# Checker
# ----------------------------------------------------------------------------
def load(name):
    import xarray as xr
    files = sorted(glob.glob(os.path.join(DATA, exp_name(name), 'run*', 'atmos_daily.nc')))
    if not files:
        return None
    return xr.open_dataset(files[-1], decode_times=False).squeeze().isel(time=-1)


def analyse(name, r, ds):
    ph = ds.phalf.values * 100.0                       # Pa, top -> surface
    ps = ph[-1]
    tau_star, q = column_tau_q(r, ps)
    tau_h = tau_star * ph / ps
    tau_f = 0.5 * (tau_h[1:] + tau_h[:-1])             # layer-mean comparison point
    sig_f = 0.5 * (ph[1:] + ph[:-1]) / ps
    w, _, gh = scaled(r['omega'], r['g'], r['delta'], r['ghat_factor'])
    F = float(ds.swdn_toa)
    T = ds.temp.values
    T_an = (analytic_T4(tau_f, F, q, w, gh) / STEFAN) ** 0.25
    Ts = (float(ds.lwup_sfc) / STEFAN) ** 0.25
    Ts_an = (analytic_Ts4(tau_star, F, q, w, gh) / STEFAN) ** 0.25
    mask = sig_f > P_MASK
    return dict(
        F=F, T=T, sig_f=sig_f, mask=mask, tau_a_f=LW_ABS_A_HEMI * ps * (ph[1:] + ph[:-1]) / 2 / ps / GRAV,
        err=np.abs(T - T_an)[mask].max(), err_all=np.abs(T - T_an).max(),
        dTs=Ts - Ts_an, Ts=Ts,
        olr=float(ds.olr) / F - 1,
        sfc=(float(ds.swdn_sfc) + float(ds.lwdn_sfc) - float(ds.lwup_sfc)) / F,
        swup=float(ds.swup_toa) / F,
        tdt=np.abs(ds.tdt_rad.values).max() * 86400.,
        dtau_max=np.diff(tau_h).max())


def check():
    res, ok_all, missing = {}, True, []
    for name, r in runs.items():
        ds = load(name)
        if ds is None:
            missing.append(name)
            continue
        res[name] = analyse(name, r, ds)

    def verdict(ok):
        nonlocal ok_all
        ok_all &= bool(ok)
        return 'PASS' if ok else 'FAIL'

    print('\n=== Profile vs analytic and energy closure (all runs) ===')
    print(f'{"run":24s} {"max dtau":>8s} {"|dT| K":>7s} {"(all)":>6s} {"Ts-an K":>8s} '
          f'{"OLR/F-1":>9s} {"sfc/F":>9s} {"|tdt| K/d":>9s} {"verdict":>7s}')
    for name, a in res.items():
        tol = TOL_T_R4 if runs[name]['group'] == 'R4' else TOL_T
        ok = (a['err'] < tol and abs(a['dTs']) < tol and abs(a['olr']) < TOL_ENERGY
              and abs(a['sfc']) < TOL_ENERGY and a['tdt'] < TOL_TDT)
        print(f'{name:24s} {a["dtau_max"]:8.2f} {a["err"]:7.3f} {a["err_all"]:6.2f} {a["dTs"]:8.3f} '
              f'{a["olr"]:9.1e} {a["sfc"]:9.1e} {a["tdt"]:9.1e} {verdict(ok):>7s}')
    print(f'  (|dT| over p > {P_MASK:g} ps; port on this grid gives <= 0.15 K at 40 levels for '
          f'omega <= 0.9. swup_toa should be 0: max {max([abs(a["swup"]) for a in res.values()] or [0]):.1e})')

    print('\n=== Scattering greenhouse: sigma dT^4 vs (1/beta^2 - 1) F (1 - e^{-q_a tau_a})/q_a ===')
    print(f'{"run":24s} {"baseline":>9s} {"fit":>9s} {"predicted":>10s} {"rel err":>9s} {"verdict":>7s}')
    q_a = SW_ABS_A_PHYS / LW_ABS_A_HEMI / MU
    for name, a in res.items():
        r = runs[name]
        if r['omega'] == 0 or r['group'] == 'R3':
            continue
        base = 'R0_n160' if r['nlev'] == 160 else 'R0_n40'
        if base not in res:
            continue
        b = res[base]
        G = a['F'] * (1 - np.exp(-q_a * a['tau_a_f'])) / q_a
        dS = STEFAN * (a['T']**4 - b['T']**4)
        m = a['mask']
        fit = (dS[m] @ G[m]) / (G[m] @ G[m])
        pred = greenhouse_coeff(r['omega'], r['g'], r['delta'], r['ghat_factor']) - 1
        rel = fit / pred - 1
        print(f'{name:24s} {base:>9s} {fit:9.4f} {pred:10.4f} {rel:9.1e} '
              f'{verdict(abs(rel) < TOL_SLOPE):>7s}')

    print('\n=== R2: delta-scaling invariance with ghat = g (Heng convention) ===')
    for g in [0.5, 0.9]:
        a, b = f'R2_w0.9_g{g:g}_nods', f'R2_w0.9_g{g:g}_ds'
        if a in res and b in res:
            d = np.abs(res[a]['T'] - res[b]['T']).max()
            print(f'  g = {g:g}: max |T_ds - T_nods| = {d:.4f} K   {verdict(d < TOL_DELTA)}')

    print('\n=== R3: convergence (omega = 0.9) ===')
    keys = ['R1_w0.9', 'R3_w0.9_n80', 'R3_w0.9_n160']
    if all(k in res for k in keys):
        e = [res[k]['err'] for k in keys]
        ok = e[0] / e[1] > 2.5 and (e[2] < 1.5 * e[1] or e[2] < 0.02)
        print(f'  |dT| at 40/80/160 levels: {e[0]:.4f} {e[1]:.4f} {e[2]:.4f} K, '
              f'ratio 40/80 = {e[0]/e[1]:.2f}   {verdict(ok)}')
        print('  (port: ~4x from 40 to 80; beyond that the T error is limited by how closely the '
              'run reaches RE and by float32 output, so 160 only needs to stay within 1.5x of 80)')

    print('\n=== R0: regression vs D_clear_hemi (Column_v15_test.py) ===')
    import xarray as xr
    ref = sorted(glob.glob(os.path.join(DATA, f'toi561b_col_v16_{PS_BAR}bar_D_clear_hemi',
                                        'run*', 'atmos_daily.nc')))
    if ref and 'R0_n40' in res:
        Tref = xr.open_dataset(ref[-1], decode_times=False).squeeze().isel(time=-1).temp.values
        d = np.abs(Tref - res['R0_n40']['T']).max()
        print(f'  max |T(R0_n40) - T(D_clear_hemi)| = {d:.4f} K   {verdict(d < 0.01)}')
    else:
        print('  D_clear_hemi output not found; skipped')

    if missing:
        print(f'\nmissing output for {len(missing)} runs: {missing}')
    print('\nALL PASS' if ok_all and not missing else '\nSOME TESTS FAILED OR MISSING')


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'run'
    if mode == 'run':
        run_all(sys.argv[2] if len(sys.argv) > 2 else None)
    elif mode == 'check':
        check()
    else:
        sys.exit('usage: Column_lw_scatter_RE.py [run [prefix] | check]')