"""
Checks for Scatter_cold_trap_col.py (two_stream_scatter_rad v1.9 cld_vapour options).

A. Exact / near-exact tests on the instantaneous output (atmos_inst, every record):
  A1  'constant' runs: cld_cond_frac in {0, 1}, cld_qt_frac = 1, and cld_flag = cld_cond_frac
      (below cld_thick_ptop in the capped runs: e is set before the cld_extent rule)
  A2  'excess' runs: cld_qt_frac = 1, 0 <= e <= 1
  A3  'cold_trap' runs: q_t = 1 in the bottom layer, q_t non-increasing upward, 0 <= e <= q_t
  A4  cld_flag = (e > 0), and cld_flag = 0 above cld_thick_ptop in the capped runs
  A5  cld_tau_lw/sw = Q 3 f_cond / (4 r rho) (dP/g) x_gas mu_gas/mu_atm e (float32)
  A6  'cold_trap' settling recurrence without T: where layers k and k+1 are both cloudy,
      r_sat = q_t - e exactly, so q_t(k) = r(k) + (r(k+1) + (q_t(k+1) - r(k+1)) d - r(k)) d,
      d = exp(-f_sed ln(p(k+1)/p(k)) / 2) (float32 tolerance)
  A7  bit identity: const_cap10_day_L40 has the settings of the v1.8 cloud-port run
      rr_w9996_AD_L40, so their daily temp, olr, swup_toa and cld_tau_sw must be equal
      (INFO if the cloud-port output is not in $GFDL_DATA)
B. Atmospheric energy budget at the last daily mean (Check_cloud_port_col.energy): pass at 1e-3.
C. Summary per regime: albedo, OLR/F, cloud base / top, column cloud tau (SW total, SW above
   10 hPa, LW), T at the top, at 10 hPa and at the bottom, flicker (partly cloudy layer-days
   in the last 10 daily means), and the change vs 'constant'.
D. Resolution of 'cold_trap' (day, term): L40 / L80 / L160 column tau, albedo, OLR/F and the
   mass-weighted rms T difference vs L160.
Plots (--no-plots to skip) in --outdir: cold_trap_TP.png (T(p) per regime, all runs, with Tcond)
and cold_trap_cloud.png (condensing fraction e and cumulative SW cloud tau from the top).

Usage
  python Check_cold_trap_col.py
  python Check_cold_trap_col.py --outdir plots --no-plots
"""

import argparse
import json
import os

import numpy as np

import Scatter_cloud_port_col as P
import Check_cloud_port_col as CP
import Scatter_cold_trap_col as E

TOL = 2e-5                  # float32 output
STATUS = {}
if os.path.exists(E.STATUS):
    with open(E.STATUS) as _f:
        STATUS = json.load(_f)


def report(test, name, ok, msg):
    CP.report(test, name, ok, msg)


def geom(q):
    c = P.CLD
    mu_atm = 8314.4621 / P.RDGAS
    return q * 3.0 * c['cld_f_cond'] / (4.0 * c['cld_r_part'] * c['cld_rho_part']) / P.GRAV \
        * c['cld_x_gas'] * c['cld_mu_gas'] / mu_atm


def exact(name, run, L):
    vap, ext, fs = E.RUNS[run]
    ds = CP.load(name, 'atmos_inst')
    if ds is None or 'cld_cond_frac' not in ds:
        report('A1-6', name, False, 'no atmos_inst cloud output')
        return
    e = np.atleast_2d(ds['cld_cond_frac'].values)
    qt = np.atleast_2d(ds['cld_qt_frac'].values)
    fl = np.atleast_2d(ds['cld_flag'].values)
    ph = CP.half_levels(ds, L)
    pm = 0.5 * (ph[:, 1:] + ph[:, :-1])
    dp = np.diff(ph, axis=1)
    if vap == 'constant':
        # e is the condensing fraction before the cld_extent rule; cld_flag is after it
        same = np.all(e == fl) if ext == 'none' else np.all(fl == e * (pm >= E.CAP_PA))
        report('A1', name, same and np.all(qt == 1.0) and np.all((e == 0) | (e == 1)),
               'e in 0/1, q_t = 1, cld_flag = e' + (' below the cap' if ext == 'thick' else '')
               + f' ({e.shape[0]} records)')
    elif vap == 'excess':
        report('A2', name, np.all(qt == 1.0) and e.min() >= 0 and e.max() <= 1,
               f'q_t = 1, e in [{e.min():.3g}, {e.max():.3g}]')
    else:
        mono = np.all(qt[:, :-1] <= qt[:, 1:] * (1 + TOL) + 1e-12)
        report('A3', name, np.all(qt[:, -1] == 1.0) and mono and e.min() >= 0
               and np.all(e <= qt * (1 + TOL) + 1e-12),
               'q_t(bottom) = 1, q_t non-increasing upward, 0 <= e <= q_t')
    ok = np.all((fl > 0.5) == (e > 0)) if ext == 'none' else np.all((fl <= 0.5) | (e > 0))
    if ext == 'thick':
        ok = ok and np.all(fl[pm < E.CAP_PA] == 0)
    report('A4', name, ok, 'cld_flag = (e > 0)' + (', clear above 10 hPa' if ext == 'thick' else ''))
    for band, q in (('lw', P.CLD['cld_Q_lw_eff']), ('sw', P.CLD['cld_Q_sw_eff'])):
        tau = np.atleast_2d(ds[f'cld_tau_{band}'].values)
        ref = geom(q) * dp * e * (fl > 0.5)
        err = np.max(np.abs(tau - ref)) / max(np.max(ref), 1e-30)
        report('A5', f'{name} {band}', err < TOL, f'max |tau - formula| / max tau = {err:.1e}')
    if vap == 'cold_trap':
        r = qt - e
        d = np.exp(-0.5 * fs * np.log(pm[:, 1:] / pm[:, :-1]))      # interval k -> k+1 (k up)
        both = (e[:, :-1] > 0) & (e[:, 1:] > 0)
        q1 = r[:, 1:] + (qt[:, 1:] - r[:, 1:]) * d
        pred = r[:, :-1] + (q1 - r[:, :-1]) * d
        if both.any():
            err = np.max(np.abs(pred - qt[:, :-1])[both] / qt[:, :-1][both])
            report('A6', name, err < 10 * TOL, f'settling recurrence in {int(both.sum())} cloudy '
                                               f'layer pairs, max rel. error {err:.1e}')
        else:
            report('A6', name, None, 'no two adjacent cloudy layers')


def bit_identity():
    a = CP.load(E.exp_name('const_cap10', 'day', 40), 'atmos_daily')
    b = CP.load(E.BITID_REF, 'atmos_daily')
    if a is None or b is None:
        report('A7', 'const_cap10_day_L40', None, f'{E.BITID_REF} not found: bit identity not checked')
        return
    fields = [f for f in ('temp', 'olr', 'swup_toa', 'cld_tau_sw') if f in a and f in b]
    n = min(a.sizes.get('time', 1), b.sizes.get('time', 1))
    diff = {f: float(np.max(np.abs(np.atleast_1d(a[f].values)[:n] - np.atleast_1d(b[f].values)[:n])))
            for f in fields}
    report('A7', 'const_cap10_day_L40', all(v == 0.0 for v in diff.values()),
           f'vs v1.8 {E.BITID_REF}, max |diff|: ' + ', '.join(f'{k} {v:.1e}' for k, v in diff.items()))


def summary_row(name, L):
    d = CP.load(name, 'atmos_daily')
    if d is None:
        return None
    last = lambda f: float(np.atleast_1d(d[f].values)[-1])
    ph = CP.half_levels(d, L)[-1]
    pm = 0.5 * (ph[1:] + ph[:-1])
    T = np.atleast_2d(d['temp'].values)
    row = dict(albedo=last('swup_toa') / last('swdn_toa'), olr=last('olr') / last('swdn_toa'),
               T_top=T[-1, 0], T_bot=T[-1, -1], T_10=float(np.interp(np.log(1e3), np.log(pm), T[-1])),
               pm=pm, T=T[-1])
    if 'cld_flag' in d:
        fl = np.atleast_2d(d['cld_flag'].values)
        tsw = np.atleast_2d(d['cld_tau_sw'].values)[-1]
        cld = np.where(fl[-1] > 0.5)[0]
        row.update(tau_sw=tsw.sum(), tau_sw_hi=tsw[pm < E.CAP_PA].sum(),
                   tau_lw=np.atleast_2d(d['cld_tau_lw'].values)[-1].sum(),
                   p_top=pm[cld.min()] / 100 if cld.size else np.nan,
                   p_base=pm[cld.max()] / 100 if cld.size else np.nan,
                   flicker=int(((fl[-10:] > 0) & (fl[-10:] < 1)).sum()),
                   e=np.atleast_2d(d['cld_cond_frac'].values)[-1], tsw_prof=tsw)
    return row


def summary(rows):
    print('\nC. Summary (last daily mean; tau = column cloud optical depth)')
    for reg in E.REGIMES:
        print(f'  {reg} (insolation {E.REGIMES[reg]} x dayside mean, T_s = {E.t_surf(reg):.0f} K)')
        print(f"    {'run':12s} {'albedo':>7s} {'OLR/F':>6s} {'p_top':>8s} {'p_base':>7s} {'tau_sw':>8s} "
              f"{'sw>10hPa':>9s} {'tau_lw':>7s} {'T_top':>6s} {'T_10hPa':>7s} {'T_bot':>6s} {'flick':>5s} "
              f"{'dT_10 vs const':>14s}")
        ref = rows.get(('const', reg, 40))
        for run in E.RUNS:
            r = rows.get((run, reg, 40))
            if r is None:
                print(f'    {run:12s}  (no output)')
                continue
            c = lambda k, f: (f.format(r[k]) if k in r else '-')
            dT = f"{r['T_10'] - ref['T_10']:+.0f}" if ref else '-'
            print(f"    {run:12s} {r['albedo']:7.3f} {r['olr']:6.3f} {c('p_top', '{:8.3g}'):>8s} "
                  f"{c('p_base', '{:7.3g}'):>7s} {c('tau_sw', '{:8.3g}'):>8s} {c('tau_sw_hi', '{:9.3g}'):>9s} "
                  f"{c('tau_lw', '{:7.3g}'):>7s} {r['T_top']:6.0f} {r['T_10']:7.0f} {r['T_bot']:6.0f} "
                  f"{c('flicker', '{:5d}'):>5s} {dT:>14s}")


def resolution(rows):
    print('\nD. Resolution of the cold trap (f_sed = 1)')
    for reg in ('day', 'term'):
        rs = {L: rows.get(('ctrap', reg, L)) for L in (40, 80, 160)}
        if any(v is None for v in rs.values()):
            print(f'  {reg}: missing levels')
            continue
        ref = rs[160]
        for L, r in rs.items():
            Ti = np.interp(np.log(r['pm']), np.log(ref['pm']), ref['T'])
            w = np.gradient(r['pm'])
            rms = np.sqrt(np.sum(w * (r['T'] - Ti) ** 2) / np.sum(w))
            print(f"  {reg:5s} L{L:<4d} tau_sw {r['tau_sw']:8.4g}  albedo {r['albedo']:.4f}  "
                  f"OLR/F {r['olr']:.4f}  rms T vs L160 {rms:6.2f} K")


def plots(rows, outdir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    sty = {'clear': ('k', '-'), 'const': ('tab:red', '-'), 'excess': ('tab:orange', '--'),
           'ctrap': ('tab:blue', '-'), 'ctrap_fs03': ('tab:cyan', '--'), 'ctrap_fs3': ('navy', ':'),
           'const_cap10': ('tab:red', ':'), 'ctrap_cap10': ('tab:blue', ':')}
    fig, ax = plt.subplots(1, len(E.REGIMES), figsize=(5 * len(E.REGIMES), 5), sharey=True)
    for a, reg in zip(np.atleast_1d(ax), E.REGIMES):
        for run, (c, ls) in sty.items():
            r = rows.get((run, reg, 40))
            if r is not None:
                a.plot(r['T'], r['pm'] / 100, color=c, ls=ls, label=run)
        r = rows.get(('clear', reg, 40))
        if r is not None:
            a.plot(P.tcond(r['pm']), r['pm'] / 100, color='0.5', lw=0.8, ls='-.', label='Tcond')
        a.set_yscale('log'); a.set_title(reg); a.set_xlabel('T [K]')
    np.atleast_1d(ax)[0].invert_yaxis(); np.atleast_1d(ax)[0].set_ylabel('p [hPa]')
    np.atleast_1d(ax)[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, 'cold_trap_TP.png'), dpi=120)
    fig, ax = plt.subplots(2, len(E.REGIMES), figsize=(5 * len(E.REGIMES), 8), sharey=True)
    for j, reg in enumerate(E.REGIMES):
        for run, (c, ls) in sty.items():
            r = rows.get((run, reg, 40))
            if r is None or 'e' not in r:
                continue
            ax[0, j].plot(r['e'], r['pm'] / 100, color=c, ls=ls, label=run)
            ax[1, j].plot(np.cumsum(r['tsw_prof']), r['pm'] / 100, color=c, ls=ls, label=run)
        ax[0, j].set_xscale('symlog', linthresh=1e-4); ax[0, j].set_title(f'{reg}: condensing fraction e')
        ax[1, j].set_xscale('symlog', linthresh=1e-2); ax[1, j].set_title(f'{reg}: SW cloud tau from the top')
        for a in ax[:, j]:
            a.set_yscale('log'); a.axhline(10, color='m', lw=0.6, ls='--')
    ax[0, 0].invert_yaxis(); ax[0, 0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, 'cold_trap_cloud.png'), dpi=120)
    print(f'\nplots: {outdir}/cold_trap_TP.png, cold_trap_cloud.png')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--outdir', default=os.getcwd())
    ap.add_argument('--no-plots', action='store_true')
    a = ap.parse_args()
    runs = E.all_runs()
    for name, st in sorted(STATUS.items()):
        if st != 'ok' and name in runs:
            report('run', name, False, st)
    print('A. Exact tests')
    rows = {}
    for name, r in runs.items():
        if E.RUNS[r['run']][0] is not None:
            exact(name, r['run'], r['L'])
    bit_identity()
    print('\nB. Atmospheric energy budget')
    for name, r in runs.items():
        CP.energy(name, r['L'])
        row = summary_row(name, r['L'])
        if row is not None:
            rows[(r['run'], r['regime'], r['L'])] = row
    summary(rows)
    resolution(rows)
    if not a.no_plots and rows:
        os.makedirs(a.outdir, exist_ok=True)
        plots(rows, a.outdir)
    n_fail = sum(1 for t in CP.results if t[2] == 'FAIL')
    n_pass = sum(1 for t in CP.results if t[2] == 'PASS')
    print(f'\n{n_pass} PASS, {n_fail} FAIL, {sum(1 for t in CP.results if t[2] == "INFO")} INFO')
