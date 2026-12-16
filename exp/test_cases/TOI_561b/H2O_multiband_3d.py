"""
3D clear-sky test of the multi-band radiation in two_stream_scatter_rad (v1.13 SW bands,
v1.14 multi-band LW) for the pure-H2O TOI-561b atmosphere: the first GCM run with band
opacities fitted to AGNI (Guillot_fits.ipynb, numerical RE, Isca L40 weighting).

Everything except the radiation opacities is H2O_scatter_3d.py's clear-sky setup (grid,
dynamics, sponge, black surface, close-in tidally locked geometry, dt_atmos 5 s, 4000-min
segments, NCORES) with the v1.7 solvers (adding SW / dda LW), so the grey reference is the
h2o_1bar_AD / h2o_10bar_AD run of H2O_scatter_3d_solvers.py (same solvers, one grey band each).

Runs (omega = 0, black surface, no clouds)
  name             Ps      levels  radiation
  h2o_1bar_MB      1 bar   40      adding / dda, 4 SW + 3 LW bands (BANDS['joint_lw3'])   main test
  h2o_10bar_MB     10 bar  40      same bands (kappa is a gas property: same for both Ps)
  h2o_1bar_AD_sp   1 bar   40      grey control: one SW + one LW band (H2O_scatter_3d kappas), with
                                   everything else as h2o_1bar_MB (adding/dda, DT_ATMOS_MB, SPONGE_MB)
  h2o_10bar_AD_sp  10 bar  40      same at 10 bar

The band set (BANDS['joint_lw3'], = src/.../tests/re_column_joint_lw3.nml):
  1D radiative equilibrium with the real module at L40 vs AGNI: 1 bar 19 K rms, 10 bar 26 K,
  against ~340 / ~460 K for the single grey bands (run_re_column_bands.sh).

What to look at (vs h2o_1bar_AD)
  * stability over the first segments (thick band: tau_LW(ps) ~ 800 at 1 bar, ~8000 at 10 bar)
  * energy closure: global-mean OLR = global-mean swdn_toa (no SW is reflected: omega = 0)
  * substellar column vs the 1D RE profile (dynamics cools it); nightside / day-night contrast
  * per-band diagnostics: olr_b<k>, swdn_sfc_b<k>, tdt_lw_b<k>, tdt_solar_b<k>
  * cost: radiation ~ (n_sw + n_lw) / 2 = 3.5x the grey solvers per call; check with --timing

Timestep (DT_ATMOS_MB = 2 s, not 5 s): the thick LW band (kappa 0.086 vs grey 1.2e-3) makes the
top layers' radiative damping time -1/(d tdt_k / d T_k) 2.7 s at 1 bar and 4.1 s at 10 bar
(0.1-1 hPa, on the 1D RE profile with this namelist), against 35-70 s for the grey h2o_*_AD runs.
Isca applies the physics tendency explicitly over the leapfrog step 2 dt, which is unstable for
dt > ~tau_rad. 2 s leaves some margin; with 5 s expect the top levels to blow up within a segment.
Total cost vs the grey AD runs: ~3.5 x 2.5 ~ 9x.

Sponge (SPONGE_MB): debug runs (Dec 15) with the H2O_scatter_3d sponge (Rayleigh drag 0.5 day above
260 Pa x Ps) spun the top two levels (0.03-0.13 hPa) up at ~0.5 m/s2 to 10-15 km/s within ~300 min,
identically at dt 1 and 2 s: the thick LW band + NIR SW band give a ~550 K / ~2600 K night/day
contrast there within minutes, and 0.5-day drag only limits winds at ~20 km/s. At these levels
tau_rad (seconds) << advective time (R/U ~ 900 s at 10 km/s), so drag barely changes T there.
Default here: 0.03-day drag (~2600 s; limits u ~ 1.3 km/s at 0.5 m/s2) above 1000 Pa (10 hPa), with
Isca's (1 - p/p_bottom)^2 profile: full strength at the top, 0.76 at 1.3 hPa (the thick band's
tau = 1 level), 0.25 at 5 hPa. --trayfric / --spb override for tests; the grey h2o_*_AD reference
keeps the weak sponge, so compare with that in mind (or run it with the same sponge).

Code: the bands need the multiband_sw branch. CODE_DIR (default: $ISCA_MB_CODE, else $GFDL_BASE)
is compiled into its own codebase folder (Isca names it after the source path), so pointing it at a
separate checkout does not touch the executables of runs using $GFDL_BASE. The script stops if
CODE_DIR has no multi-band radiation.

Usage
  export ISCA_MB_CODE=/network/group/aopp/planetary/RTP039_MCGINTY_LAVA/isca_swtest
  python H2O_multiband_3d.py --dry-run               # preflight + namelist, no Isca
  python H2O_multiband_3d.py --timing 30 h2o_1bar_MB # 30 model-min fresh run in <name>_timing
  python H2O_multiband_3d.py                         # DEFAULT_RUNS, N_RUNS segments (resumes)
  python H2O_multiband_3d.py h2o_1bar_MB h2o_10bar_MB --jobs 2
  python H2O_multiband_3d.py --debug 600 --dt 1 h2o_1bar_MB  # 600 model-min fresh run in <name>_debug_dt1,
                                                             # snapshots every minute (atmos_debug.nc)
  python H2O_multiband_3d.py --report --dt 1 h2o_1bar_MB     # summary of that debug run (no Isca)
  python H2O_multiband_3d.py --debug 600 --trayfric 0.5 --spb 260 h2o_1bar_MB  # sponge override (days, Pa);
                                                             # the debug run name includes the sponge
Do not change or pull CODE_DIR while runs are going (each segment copies the executable).
"""

import copy
import functools
import multiprocessing as mp
import os
import sys
import time

import numpy as np

import H2O_scatter_3d as R

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
N_RUNS = 15                       # segments of R.MINUTES_PER_RUN (4000 min) -> ~42 days; extend later
DT_ATMOS_MB = 2                   # s; see 'Timestep' above (H2O_scatter_3d uses 5 s)
SPONGE_MB = dict(trayfric=-0.03, sponge_pbottom=1000.)   # days (< 0), Pa; see 'Sponge' above
CODE_DIR = os.environ.get('ISCA_MB_CODE') or os.environ.get('GFDL_BASE')

# Band sets [kappa in m2/kg at the planet's g; shares sum to 1]
BANDS = {
    # Guillot_fits.ipynb, Dec 15 2026: AGNI no-scattering H2O, Ps = 1 + 10 bar joint, p > 50 Pa,
    # scored on Isca L40 levels; SW groups < 0.55, 0.55-0.7, 0.7-0.9, 0.9-5 um (no-scattering
    # 10 bar direct beam). Fit gravity 10.92 m/s2 (AGNI) vs GRAV 10.91: 0.1%, not rescaled.
    'joint_lw3': dict(
        sw_band_frac=[0.2332, 0.1785, 0.1801, 0.4082],
        sw_abs_a_band=[9.3481e-07, 3.3197e-05, 5.5445e-04, 4.9107e-02],
        lw_band_frac=[0.0929, 0.1142, 0.7929],
        lw_abs_a_band=[8.9523e-06, 4.3947e-04, 8.5512e-02]),
}

# v1.15 calibrated LW (AGNI_picket_calibration.ipynb): T-dependent Planck shares from a table
# (lw_beta_file) and kappa_b(p) = kappa_b (p/p_ref)**alpha_b. kappa, alpha and p_ref are read from the
# table header written by the notebook ('... | kappa [m2/kg] k1 .. kn | alpha a1 .. an P_REF p Pa').
# Copy the table from atmlxint2 into the code tree: $CODE_DIR/input/lw_beta/<file>.
CAL_TABLES = {
    'cal_nb4_alpha': 'lw_beta_T_cal_nb4_alpha.txt',          # Dec 16: 4 bins, alpha, grey runs at weight 0.3
}
for _key, _f in CAL_TABLES.items():
    BANDS[_key] = dict(sw_band_frac=BANDS['joint_lw3']['sw_band_frac'],
                       sw_abs_a_band=BANDS['joint_lw3']['sw_abs_a_band'],
                       lw_beta_table=_f)          # LW filled in from the table header by check_bands


def read_cal_table(fname):
    """kappa, alpha, p_ref and the number of bins from a calibration table header."""
    path = os.path.join(CODE_DIR or '', 'input', 'lw_beta', fname)
    try:
        head = open(path).readline()
    except OSError:
        sys.exit(f'{path} not found: copy it from atmlxint2 (data/picket_cal/) into $CODE_DIR/input/lw_beta/')
    parts = [x.strip() for x in head.lstrip('#').split('|')]
    nb = len(parts[0].split()) - 1
    kap = [float(v) for v in parts[1].split()[2:]]          # 'kappa [m2/kg] k1 .. kn'
    alpha, p_ref = [0.0] * nb, 1.0e4
    if len(parts) > 2 and parts[2].startswith('alpha'):
        w = parts[2].split()
        alpha = [float(v) for v in w[1:1 + nb]]
        p_ref = float(w[w.index('P_REF') + 1])
    if len(kap) != nb or len(alpha) != nb:
        sys.exit(f'{path}: header has {nb} bins but {len(kap)} kappas / {len(alpha)} alphas')
    return dict(lw_beta_file=path, lw_abs_a_band=kap, lw_alpha_band=alpha, lw_p_ref=p_ref,
                lw_band_frac=[1.0 / nb] * nb)                 # unused by the module with lw_beta_file


# name: (Ps [bar], num_levels, band set; None = grey control, one band each)
RUNS = {
    'h2o_1bar_MB':     (1,  40, 'joint_lw3'),
    'h2o_1bar_MBcal':  (1,  40, 'cal_nb4_alpha'),
    'h2o_10bar_MBcal': (10, 40, 'cal_nb4_alpha'),
    'h2o_10bar_MB':    (10, 40, 'joint_lw3'),
    'h2o_1bar_AD_sp':  (1,  40, None),
    'h2o_10bar_AD_sp': (10, 40, None),
}
DEFAULT_RUNS = ['h2o_1bar_MB']
REFERENCE = {'h2o_1bar_MB': 'h2o_1bar_AD_sp', 'h2o_10bar_MB': 'h2o_10bar_AD_sp',   # grey, same everything
             'h2o_1bar_MBcal': 'h2o_1bar_MB', 'h2o_10bar_MBcal': 'h2o_10bar_MB',   # old fixed-share bands
             'h2o_1bar_AD_sp': 'h2o_1bar_AD', 'h2o_10bar_AD_sp': 'h2o_10bar_AD'}    # same, weak sponge

MAX_BANDS = 8                     # MAX_SW_BANDS / MAX_LW_BANDS in two_stream_scatter_rad.F90


# ----------------------------------------------------------------------------
def check_bands(key):
    b = BANDS[key]
    if 'lw_beta_table' in b and 'lw_beta_file' not in b:
        b.update(read_cal_table(b['lw_beta_table']))
    for kind in ('sw', 'lw'):
        f, k = np.asarray(b[f'{kind}_band_frac'], float), np.asarray(b[f'{kind}_abs_a_band'], float)
        if not (1 <= f.size <= MAX_BANDS and f.size == k.size):
            sys.exit(f'{key}: {kind} bands: {f.size} shares, {k.size} kappas (1..{MAX_BANDS}, equal)')
        if np.any(f < 0) or abs(f.sum() - 1) > 1e-6:
            sys.exit(f'{key}: {kind}_band_frac must be >= 0 and sum to 1 (sum {f.sum():.8f})')
        if np.any(k < 0):
            sys.exit(f'{key}: {kind}_abs_a_band must be >= 0')
    return b


def check_code(code_dir):
    """Stop early if the source has no multi-band radiation (wrong branch)."""
    f90 = os.path.join(code_dir or '', 'src', 'atmos_param', 'two_stream_scatter_rad',
                       'two_stream_scatter_rad.F90')
    try:
        src = open(f90).read()
    except OSError:
        sys.exit(f'CODE_DIR = {code_dir}: {f90} not found (set ISCA_MB_CODE)')
    if any(BANDS[RUNS[r][2]].get('lw_beta_table') for r in RUNS if RUNS[r][2]) and 'lw_beta_file' not in src:
        print(f'note: CODE_DIR = {code_dir} has no lw_beta_file (v1.15): the *_MBcal runs need it')
    if 'n_lw_bands' not in src or 'n_sw_bands' not in src:
        sys.exit(f'CODE_DIR = {code_dir} has no n_sw_bands / n_lw_bands: check out the multiband_sw '
                 f'branch there (git -C {code_dir} branch --show-current)')


def build(name):
    """H2O_scatter_3d scatter namelist at this Ps / levels, adding / dda, plus the band set."""
    ps_bar, nlev, key = RUNS[name]
    kth, kv, _ = R.get_opacities()       # band runs: grey fallbacks only (every band overrides them)
    rad_mod, flag, rad = R.rad_namelist('scatter', ps_bar, kth, kv)
    nml = {**R.base_namelist(ps_bar, nlev), **copy.deepcopy(rad)}
    nml['idealized_moist_phys_nml'][flag] = True
    nml['main_nml']['dt_atmos'] = DT_ATMOS_MB
    nml['damping_driver_nml'].update(SPONGE_MB)
    sr = nml['two_stream_scatter_rad_nml']
    sr['sw_solver'] = 'adding'
    sr['lw_solver'] = 'dda'
    if key is None:                       # grey control
        return rad_mod, nml
    b = check_bands(key)
    sr['n_sw_bands'] = len(b['sw_band_frac'])
    sr['sw_band_frac'] = list(b['sw_band_frac'])
    sr['sw_abs_a_band'] = list(b['sw_abs_a_band'])
    sr['n_lw_bands'] = len(b['lw_band_frac'])
    sr['lw_band_frac'] = list(b['lw_band_frac'])
    sr['lw_abs_a_band'] = list(b['lw_abs_a_band'])
    if 'lw_beta_file' in b:               # v1.15 calibrated picket fence
        sr['lw_beta_file'] = b['lw_beta_file']
        sr['lw_alpha_band'] = list(b['lw_alpha_band'])
        sr['lw_p_ref'] = b['lw_p_ref']
    return rad_mod, nml


def make_diag(rad_mod, name):
    diag = R.make_diag(rad_mod)
    if RUNS[name][2] is None:
        return diag
    b = BANDS[RUNS[name][2]]
    for k in range(1, len(b['sw_band_frac']) + 1):
        for f in ('swdn_sfc_b', 'tdt_solar_b'):
            diag.add_field(rad_mod, f'{f}{k}', time_avg=True)
    for k in range(1, len(b['lw_band_frac']) + 1):
        for f in ('olr_b', 'lwdn_sfc_b', 'tdt_lw_b'):
            diag.add_field(rad_mod, f'{f}{k}', time_avg=True)
    return diag


def preflight(name):
    ps_bar, nlev, key = RUNS[name]
    ps = ps_bar * 1e5
    db = np.diff(R.sigma_half(nlev, **R.GRID))
    if key is None:
        kth, kv, _ = R.get_opacities()
        return (f'  {name:15s} {ps_bar:>3} bar L{nlev}  adding/dda  grey: kappa_th {kth:.4e}, kappa_v {kv:.4e}  '
                f'(compare: {REFERENCE[name]})')
    b = check_bands(key)
    lines = [f'  {name:15s} {ps_bar:>3} bar L{nlev}  adding/dda  bands {key}  (grey control: {REFERENCE[name]})']
    for f, k in zip(b['sw_band_frac'], b['sw_abs_a_band']):
        p1 = R.GRAV / k if k > 0 else np.inf          # 1/e depth of the direct beam at mu = 1
        lines.append(f'      SW share {f:.4f}  kappa {k:.3e}  1/e at mu=1: '
                     + (f'{p1/100:9.3g} hPa' if p1 < ps else f'below the surface (tau_sfc {k*ps/R.GRAV:.3g})'))
    if 'lw_beta_file' in b:
        pr = b['lw_p_ref']; sig = R.sigma_half(nlev, **R.GRID); ph = sig * ps
        lines.append(f'      LW: shares beta(T) from {b["lw_beta_file"]}, p_ref {pr:g} Pa')
        for k, a in zip(b['lw_abs_a_band'], b['lw_alpha_band']):
            tau = k * pr / (R.GRAV * (1 + a)) * (ph / pr) ** (1 + a)            # tau from the top
            lines.append(f'      LW kappa(p_ref) {k:.3e}  alpha {a:.3f}  tau(ps) = {tau[-1]:8.3g}  '
                         f'max layer tau = {np.diff(tau).max():7.3g}  top-layer tau = {tau[1]:.3g}')
        return '\n'.join(lines)
    for f, k in zip(b['lw_band_frac'], b['lw_abs_a_band']):
        lines.append(f'      LW share {f:.4f}  kappa {k:.3e}  tau(ps) = {k*ps/R.GRAV:8.3g}  '
                     f'max layer tau = {k*ps*db.max()/R.GRAV:7.3g}')
    return '\n'.join(lines)


def exp_name(name):
    return R.exp_name(name)


# ----------------------------------------------------------------------------
def run_one(name):
    try:
        from isca import Experiment, Namelist
        rad_mod, nml = build(name)
        exp = Experiment(exp_name(name), codebase=CB)
        exp.clear_rundir()
        exp.diag_table = make_diag(rad_mod, name)
        exp.namelist = Namelist(nml)
        exp.run(1, use_restart=True, num_cores=R.NCORES, overwrite_data=False)
        for i in range(2, N_RUNS + 1):
            exp.run(i, num_cores=R.NCORES, overwrite_data=False)
        return f'{name} done'
    except Exception as e:                      # noqa: BLE001
        return f'{name} FAILED: {e}'


def timing_one(name, minutes):
    from isca import Experiment, Namelist
    rad_mod, nml = build(name)
    nml['main_nml']['minutes'] = minutes
    exp = Experiment(exp_name(name) + '_timing', codebase=CB)
    exp.clear_rundir()
    exp.diag_table = make_diag(rad_mod, name)
    exp.namelist = Namelist(nml)
    t0 = time.time()
    exp.run(1, use_restart=False, num_cores=R.NCORES, overwrite_data=True)
    return f'{name}: {minutes} model min ({minutes*60//DT_ATMOS_MB} steps) in {time.time()-t0:.0f} s wall'


DEBUG_FIELDS_DYN = ['ps', 'temp', 'ucomp', 'vcomp']
DEBUG_FIELDS_RAD = ['olr', 'tdt_rad', 'tdt_solar', 'swdn_sfc']


def sponge_tag():
    return f"_sp{abs(SPONGE_MB['trayfric']):g}d{SPONGE_MB['sponge_pbottom']:g}Pa"


def debug_name(name, dt):
    return f'{exp_name(name)}_debug_dt{dt:g}{sponge_tag()}'


def debug_one(name, minutes, dt):
    """Fresh-start run with instantaneous snapshots every model minute, to see how and where it
    goes unstable (top-level 2-dt oscillation = timestep; smooth wind growth = forcing / sponge)."""
    from isca import DiagTable, Experiment, Namelist
    rad_mod, nml = build(name)
    nml['main_nml']['minutes'] = minutes
    nml['main_nml']['dt_atmos'] = dt
    diag = DiagTable()
    diag.add_file('atmos_debug', 1, 'minutes', time_units='minutes')
    diag.add_field('dynamics', 'bk')
    diag.add_field('dynamics', 'pk')
    for f in DEBUG_FIELDS_DYN:
        diag.add_field('dynamics', f, time_avg=False)
    diag.add_field('mixed_layer', 't_surf', time_avg=False)
    for f in DEBUG_FIELDS_RAD:
        diag.add_field(rad_mod, f, time_avg=False)
    exp = Experiment(debug_name(name, dt), codebase=CB)
    exp.clear_rundir()
    exp.diag_table = diag
    exp.namelist = Namelist(nml)
    t0 = time.time()
    try:
        exp.run(1, use_restart=False, num_cores=R.NCORES, overwrite_data=True)
        out = 'finished'
    except Exception as e:                      # noqa: BLE001
        out = f'stopped ({e})'
    return (f'{name} dt = {dt:g} s: {minutes} model min {out} after {time.time()-t0:.0f} s wall; '
            f'python H2O_multiband_3d.py --report --dt {dt:g} {name}')


def report(name, dt, every=10, u_alert=2000.0):
    """Per snapshot (every `every` minutes, and every one once max |u| > u_alert): max |u|, |v| and the
    pressure of max |u|; T range in the top 3 levels and overall; surface T range; max |tdt_rad| and
    its pressure; mean OLR. Reads <GFDL_DATA>/<debug exp>/run0001/atmos_debug.nc with xarray
    (part of Isca's environment; netCDF4 not needed)."""
    import xarray as xr
    path = os.path.join(os.environ['GFDL_DATA'], debug_name(name, dt), 'run0001', 'atmos_debug.nc')
    if not os.path.exists(path):
        sys.exit(f'{path} not found (run --debug first; a crashed run may leave it in the run dir)')
    d = xr.open_dataset(path, decode_times=False)
    p = d['pfull'].values if 'pfull' in d else np.arange(d['temp'].shape[1])
    t = d['time'].values
    print(f'{path}\n  pfull: {p[0]:.3g} .. {p[-1]:.3g} hPa ({p.size} levels), {t.size} snapshots')
    print(f"{'min':>5s} {'max|u|':>8s} {'p[hPa]':>8s} {'max|v|':>8s} {'T top3 min/max':>16s} "
          f"{'T min/max':>12s} {'Ts min/max':>12s} {'max|tdt_rad|':>13s} {'@p[hPa]':>8s} {'OLR mean':>10s}")
    for i in range(t.size):
        u = np.abs(d['ucomp'][i].values)
        umax = np.nanmax(u)
        if not (i % every == every - 1 or i == 0 or i == t.size - 1 or umax > u_alert or not np.isfinite(umax)):
            continue
        v = np.abs(d['vcomp'][i].values)
        T = d['temp'][i].values; Ts = d['t_surf'][i].values
        q = np.abs(d['tdt_rad'][i].values)
        ku = np.unravel_index(np.nanargmax(u), u.shape)[0]
        kq = np.unravel_index(np.nanargmax(q), q.shape)[0]
        print(f'{t[i]:5.0f} {umax:8.0f} {p[ku]:8.3g} {np.nanmax(v):8.0f} '
              f'{np.nanmin(T[:3]):7.0f}/{np.nanmax(T[:3]):<7.0f} {np.nanmin(T):5.0f}/{np.nanmax(T):<5.0f} '
              f'{np.nanmin(Ts):5.0f}/{np.nanmax(Ts):<5.0f} {np.nanmax(q):11.3g}  {p[kq]:8.3g} '
              f'{np.nanmean(d["olr"][i].values):10.4g}')
    d.close()


CB = None

if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('-')]
    dry = '--dry-run' in sys.argv
    force = '--force' in sys.argv
    jobs, tmin, dmin, dt = 1, None, None, DT_ATMOS_MB
    if '--debug' in sys.argv:
        dmin = int(sys.argv[sys.argv.index('--debug') + 1])
        args = [a for a in args if a != str(dmin)]
    for flag, key in (('--trayfric', 'trayfric'), ('--spb', 'sponge_pbottom')):
        if flag in sys.argv:
            val = sys.argv[sys.argv.index(flag) + 1]
            SPONGE_MB[key] = -abs(float(val)) if key == 'trayfric' else float(val)
            args = [a for a in args if a != val]
    if '--dt' in sys.argv:
        dt_arg = sys.argv[sys.argv.index('--dt') + 1]
        dt = float(dt_arg)
        dt = int(dt) if dt == int(dt) else dt
        args = [a for a in args if a != dt_arg]
    if '--timing' in sys.argv:
        tmin = int(sys.argv[sys.argv.index('--timing') + 1])
        args = [a for a in args if a != str(tmin)]
    if '--jobs' in sys.argv:
        jobs = int(sys.argv[sys.argv.index('--jobs') + 1])
        args = [a for a in args if a != str(jobs)]
    names = args or DEFAULT_RUNS
    for n in names:
        if n not in RUNS:
            sys.exit(f'unknown run {n}; choose from {list(RUNS)}')
    assert (R.MINUTES_PER_RUN * 60) % DT_ATMOS_MB == 0

    if '--report' in sys.argv:
        for n in names:
            report(n, dt)
        sys.exit(0)

    print(f'code: {CODE_DIR}')
    print(f'{N_RUNS} segments x {R.MINUTES_PER_RUN} min = {N_RUNS*R.MINUTES_PER_RUN/1440:.0f} days, '
          f'dt = {DT_ATMOS_MB} s, {R.NCORES} cores per run, sponge {SPONGE_MB}')
    print('preflight:')
    for n in names:
        print(preflight(n))

    if dry:
        for n in names:
            _, nml = build(n)
            print(f'\n[{n}] two_stream_scatter_rad_nml:')
            for k, v in nml['two_stream_scatter_rad_nml'].items():
                print(f'    {k:30s} {v}')
        sys.exit(0)

    check_code(CODE_DIR)
    from isca import GreyCodeBase
    import H2O_scatter_3d_solvers as S          # compile lock shared with the other 3D scripts
    CB = GreyCodeBase.from_directory(CODE_DIR)
    S.compile_locked(CB, force)
    work = run_one if tmin is None else functools.partial(timing_one, minutes=tmin)
    if dmin is not None:
        work = functools.partial(debug_one, minutes=dmin, dt=dt)
    if jobs > 1:
        with mp.Pool(jobs) as pool:
            for out in pool.imap_unordered(work, names):
                print(out, flush=True)
    else:
        for n in names:
            out = work(n)
            print(out, flush=True)
            if 'FAILED' in out and len(names) == 1:
                sys.exit(1)
