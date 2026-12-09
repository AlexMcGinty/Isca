"""
Single-column test of the v1.9 vapour supply options of two_stream_scatter_rad
(cld_vapour = 'constant' | 'excess' | 'cold_trap'; see the module header).

Question: how much does a column cold trap change the cloud, compared with the unlimited
vapour supply of v1.8 ('constant')? In the 1 bar 3D run the cloud between ~1 and 100 hPa sets
the cloud effect (cloud-top sweep, H2O_cloud_ptop_3d.py), and with 'constant' every cell with
T < Tcond gets the full cld_x_gas. With 'cold_trap' the total condensible (vapour +
condensate) enters the bottom layer at cld_x_gas and is carried up, and where it exceeds
saturation the condensate settles out at a rate set by cld_f_sed (Ackerman & Marley 2001):
vapour above a cold layer is limited to what got through it, and far below Tcond the cloud
mass falls as (p/p_bottom)**f_sed. 'excess' keeps the v1.8 flags but makes tau grow
smoothly from 0 at Tcond (= 'cold_trap' with f_sed = 0): it separates the smooth onset from
the trap.

Column: the TOI-561b column of Scatter_cloud_port_col.py (1 bar, pure H2O-like grey gas,
hemi LW mapping, coszen_fixed = 0.5, black surface held at the clear-sky analytic RE
temperature, turb = False, 60 days, dt = 10 s), cloud parameters as H2O_cloud_3d.py
(MgSiO3, cld_mh 100, cld_x_gas 1e-3, f_cond 0.01, Q 2.76 / 0.01, r 0.2 um) with the
R&R (2019) optics and the Mie omega_SW (ssa 0.99957 / 0.16, g 0.65 / 0.03), adding / dda.

Three insolation regimes (fraction of the dayside-mean insolation; the surface is held at
that regime's clear-sky analytic RE temperature):
  day    0.5   the cloud-port column: T_s just below Tcond(1 bar), condensation over most
               of the column (the dayside-mean column, 1.0, never condenses)
  term   0.3   colder: a terminator-like column
  night  0.1   T_s ~ 1650 K, far below Tcond everywhere: the nightside-like limit, where the
               cold trap should leave only a bottom deck
Runs per regime (L40):
  clear         no cloud
  const         cld_vapour 'constant', cld_extent 'none' (= the 3D h2o_1bar_cld_rr_AD setup)
  excess        cld_vapour 'excess',   'none'
  ctrap         cld_vapour 'cold_trap', 'none', cld_f_sed = 1
  ctrap_fs03    as ctrap, f_sed = 0.3 (slow settling: closer to 'excess')
  ctrap_fs3     as ctrap, f_sed = 3   (fast settling: closer to the pure vapour trap)
  const_cap10   'constant', 'thick', cld_thick_ptop = 10 hPa (the cloud-port cap)
  ctrap_cap10   'cold_trap', 'thick', 10 hPa, f_sed = 1
plus ctrap at L80 and L160 for day and term (the settling ODE makes the cloud mass
resolution independent: the column tau should converge).
Bit-identity check: const_cap10_day has exactly the settings of the cloud-port run
rr_w9996_AD (L40, 60 days), so Check_cold_trap_col.py compares the two outputs: v1.9
'constant' must reproduce v1.8.

Usage
  python Scatter_cold_trap_col.py --dry-run           # preflight: predicted e, s per regime
  python Scatter_cold_trap_col.py --jobs 8
  python Scatter_cold_trap_col.py --only night        # names containing 'night'
Then: python Check_cold_trap_col.py
Each run takes ~the time of a cloud-port run (1 core); 28 runs.
Shares the ColumnCodeBase build and $GFDL_DATA with Scatter_thick_cloud_col.py and
Scatter_cloud_port_col.py, and takes the same lock file: one column batch at a time.
"""

import argparse
import copy
import json
import multiprocessing as mp
import os

import numpy as np

import Scatter_cloud_port_col as P

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
REGIMES = {'day': 0.5, 'term': 0.3, 'night': 0.1}
RR_MIE = dict(cld_ssa_sw=0.99957, cld_ssa_lw=0.16, cld_g_sw=0.65, cld_g_lw=0.03)
CAP_PA = 1.0e3

# run: (cld_vapour or None for clear, cld_extent, cld_f_sed)
RUNS = {
    'clear':       (None, None, None),
    'const':       ('constant', 'none', None),
    'excess':      ('excess', 'none', None),
    'ctrap':       ('cold_trap', 'none', 1.0),
    'ctrap_fs03':  ('cold_trap', 'none', 0.3),
    'ctrap_fs3':   ('cold_trap', 'none', 3.0),
    'const_cap10': ('constant', 'thick', None),
    'ctrap_cap10': ('cold_trap', 'thick', 1.0),
}
LEVELS = [40]
EXTRA_LEVELS = {('ctrap', 'day'): [80, 160], ('ctrap', 'term'): [80, 160]}
RUN_DAYS = P.RUN_DAYS
DAYS_PER_SEGMENT = P.DAYS_PER_SEGMENT

CLD_FIELDS = P.CLD_FIELDS + ['cld_qt_frac', 'cld_cond_frac']
DATA = P.DATA
STATUS = os.path.join(DATA, 'toi561b_ctrap_status.json')       # read by Check_cold_trap_col.py
BITID_REF = 'toi561b_cldport_rr_w9996_AD_L40'                  # v1.8 output to compare with


def f_day(regime):
    return 0.5 * P.S_STAR * REGIMES[regime]


def t_surf(regime):
    """Clear-sky analytic RE surface temperature (Scatter_cloud_port_col.t_surf_re) for this
    regime's insolation."""
    e = np.exp(-P.G_EFF * P.TAU_S_LW)
    return float(((f_day(regime) / 2) * (1 + e + (1 - e) / P.G_EFF) / P.SIGMA) ** 0.25)


def t_clear(regime, L):
    ph = P.p_half(L)
    pm = 0.5 * (ph[1:] + ph[:-1])
    tau = P.TAU_LW0 * pm / P.PSTD_MKS
    e = np.exp(-P.G_EFF * tau)
    return pm, ((f_day(regime) / 2) * (1 + (1 - e) / P.G_EFF + P.G_EFF * e) / P.SIGMA) ** 0.25


def r_sat(pm, T, c=P.CLD):
    """v1.9: x_sat / x_gas = 10**((A - mh_coeff log10 mh - B/T)/p_coeff - log10 P_bar)."""
    lr = ((c['cld_A'] - c['cld_mh_coeff'] * np.log10(c['cld_mh']) - c['cld_B'] / T) / c['cld_p_coeff']
          - np.log10(pm / 1e5))
    return 10.0 ** np.clip(lr, -30, 30)


def vapour(pm, T, mode, f_sed=1.0):
    """v1.9 total condensible q_t and condensing fraction e (k = 0 is the model top), as
    cld_condensation: 'cold_trap' carries q_t up from the bottom (q_t = 1) in two half-steps
    per level interval, each relaxing toward that level's r_sat by exp(-f_sed dz/2)."""
    rs = r_sat(pm, T)
    if mode == 'constant':
        e = (T < P.tcond(pm)).astype(float)
        return np.ones_like(T), e
    if mode == 'excess':
        return np.ones_like(T), np.maximum(1 - rs, 0.0)
    qt = np.empty_like(T)
    e = np.empty_like(T)
    q = 1.0
    for k in range(T.size - 1, -1, -1):
        if k < T.size - 1:
            d = np.exp(-0.5 * f_sed * np.log(pm[k + 1] / pm[k]))
            for r in (rs[k + 1], rs[k]):
                if q > r:
                    q = r + (q - r) * d
        qt[k] = q
        e[k] = max(q - rs[k], 0.0)
    return qt, e


def preflight(levels=LEVELS):
    print('TOI-561b cold-trap column: Ps = 1 bar, R&R MgSiO3 optics (Mie omega_SW), f_cond = '
          f"{P.CLD['cld_f_cond']}, x_gas = {P.CLD['cld_x_gas']}")
    print('Clear-sky analytic profile -> predicted cloud before any feedback (cap: 10 hPa):')
    print(f"{'regime':>6s} {'fac':>4s} {'T_s':>6s} {'mode':>9s} {'ncld':>4s} {'p_top hPa':>9s} "
          f"{'sum e':>7s} {'tau_sw col':>10s} {'tau_sw >10hPa':>13s} {'tau_lw col':>10s}")
    for reg, fac in REGIMES.items():
        for L in levels:
            ph = P.p_half(L)
            pm, T = t_clear(reg, L)
            for mode, fs in (('constant', None), ('excess', None), ('cold_trap', 0.3),
                             ('cold_trap', 1.0), ('cold_trap', 3.0)):
                s, e = vapour(pm, T, mode, fs)
                lab = mode if fs is None else f'trap {fs:g}'
                flag = (e > 0).astype(float)
                tsw = P.cloud_tau(ph, e, P.CLD['cld_Q_sw_eff'])
                tlw = P.cloud_tau(ph, e, P.CLD['cld_Q_lw_eff'])
                top = pm[flag > 0].min() / 100 if flag.any() else np.nan
                hi = pm < CAP_PA
                print(f'{reg:>6s} {fac:4.1f} {t_surf(reg):6.0f} {lab:>9s} {int(flag.sum()):4d} '
                      f'{top:9.3g} {e.sum():7.3f} {tsw.sum():10.3g} {tsw[hi].sum():13.3g} {tlw.sum():10.3g}')
    print('Resolution check, cold trap f_sed = 1 (clear-sky profile): column tau_sw at L40 / L80 / L160')
    for reg in REGIMES:
        out = []
        for L in (40, 80, 160):
            ph = P.p_half(L)
            pm, T = t_clear(reg, L)
            out.append(P.cloud_tau(ph, vapour(pm, T, 'cold_trap', 1.0)[1], P.CLD['cld_Q_sw_eff']).sum())
        print(f'  {reg:>6s}: ' + ' / '.join(f'{x:.4g}' for x in out))


# ----------------------------------------------------------------------------
# Runs
# ----------------------------------------------------------------------------
def exp_name(run, regime, L):
    return f'toi561b_ctrap_{run}_{regime}_L{L}'


def all_runs(levels=LEVELS):
    out = {}
    for reg in REGIMES:
        for run in RUNS:
            for L in sorted(set(levels) | set(EXTRA_LEVELS.get((run, reg), []))):
                out[exp_name(run, reg, L)] = dict(run=run, regime=reg, L=L)
    return out


def cloud_nml(run):
    vap, ext, fs = RUNS[run]
    if vap is None:
        return {'do_cld_condensation': False}
    out = dict(P.CLD)
    out.update(RR_MIE)
    out.update(do_cld_condensation=True, do_cld_lw_opacity=True, do_cld_sw_opacity=True,
               cld_extent=ext, cld_thick_ptop=CAP_PA)
    if vap != 'constant':            # 'constant' is the default: leave it out (bit identity)
        out['cld_vapour'] = vap
    if fs is not None:
        out['cld_f_sed'] = fs
    return out


def make_diag(run):
    diag = P.DiagTable()
    diag.add_file('atmos_daily', 1, 'days', time_units='days')
    diag.add_file('atmos_inst', 1, 'days', time_units='days')
    for f in ['ps', 'temp']:
        diag.add_field('column', f, time_avg=True, files=['atmos_daily'])
        diag.add_field('column', f, time_avg=False, files=['atmos_inst'])
    for f in ['olr', 'swdn_sfc', 'swdn_toa', 'swup_toa', 'lwdn_sfc', 'lwup_sfc', 'net_lw_surf',
              'tdt_rad', 'tdt_solar', 'flux_lw', 'flux_sw', 'flux_rad',
              'flux_lw_up', 'flux_lw_down', 'flux_sw_up', 'flux_sw_down', 'flux_sw_down_direct']:
        diag.add_field(P.SCATTER_FLAG, f, time_avg=True, files=['atmos_daily'])
    diag.add_field(P.SCATTER_FLAG, 'tdt_rad', time_avg=False, files=['atmos_inst'])
    if RUNS[run][0] is not None:
        for f in CLD_FIELDS:
            diag.add_field(P.SCATTER_FLAG, f, time_avg=True, files=['atmos_daily'])
            diag.add_field(P.SCATTER_FLAG, f, time_avg=False, files=['atmos_inst'])
    return diag


def namelist(r):
    """The cloud-port namelist with this regime's insolation and held surface temperature."""
    nml = P.namelist(dict(run='clear_AD', L=r['L']))         # adding / dda, g_asym = 0, no cloud
    sn = nml['two_stream_scatter_rad_nml']
    for k in [k for k in sn if k.startswith('cld_') or k.startswith('do_cld_')]:
        del sn[k]
    sn['solar_constant'] = 4.0 * f_day(r['regime'])
    sn.update(cloud_nml(r['run']))
    ts = t_surf(r['regime'])
    nml['column_init_cond_nml']['initial_temperature'] = ts
    nml['mixed_layer_nml']['tconst'] = ts
    return nml


def run_one(item):
    try:
        _run_one(item)
        return item[0], 'ok'
    except Exception as e:                      # noqa: BLE001
        return item[0], f'failed: {e}'


def _run_one(item):
    name, r, days = item
    exp = P.Experiment(name, codebase=P.cb)
    exp.clear_rundir()
    exp.diag_table = make_diag(r['run'])
    nml = namelist(r)
    nml['main_nml']['days'] = min(DAYS_PER_SEGMENT, days)
    exp.namelist = P.Namelist(copy.deepcopy(nml))
    n_seg = max(1, days // nml['main_nml']['days'])
    exp.run(1, use_restart=False, num_cores=P.NCORES, overwrite_data=True)
    for i in range(2, n_seg + 1):
        exp.run(i, num_cores=P.NCORES, overwrite_data=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--levels', type=int, nargs='+', default=LEVELS)
    ap.add_argument('--only', nargs='+', default=None,
                    help='run names containing any of these substrings (e.g. night, ctrap)')
    ap.add_argument('--days', type=int, default=RUN_DAYS)
    ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--dry-run', action='store_true', help='print the preflight table and stop')
    ap.add_argument('--force', action='store_true', help='remove a stale batch lock')
    a = ap.parse_args()

    preflight(sorted(a.levels))
    runs = all_runs(sorted(a.levels))
    if a.only:
        runs = {k: v for k, v in runs.items() if any(s in k for s in a.only)}
    items = [(name, r, a.days) for name, r in runs.items()]
    print(f'\n{len(items)} runs, {a.days} days each, dt = {P.DT} s')
    for name, r, _ in items:
        print(f'  {name:42s} T_s = {t_surf(r["regime"]):.0f} K')
    if a.dry_run:
        raise SystemExit

    P.take_lock(a.force)
    status = {}
    if os.path.exists(STATUS):
        with open(STATUS) as f:
            status = json.load(f)
    try:
        P.cb.compile()
        if a.jobs > 1:
            with mp.Pool(a.jobs) as pool:
                for name, st in pool.imap_unordered(run_one, items):
                    status[name] = st
                    print(name, st, flush=True)
        else:
            for it in items:
                name, st = run_one(it)
                status[name] = st
                print(name, st, flush=True)
    finally:
        with open(STATUS, 'w') as f:
            json.dump(status, f, indent=1, sort_keys=True)
        P.release_lock()
