"""
Checks for Scatter_cloud_port_col.py (two_stream_scatter_rad v1.8 condensate clouds).

A. Exact / near-exact tests
  A1  cld_tcond = cld_B / (cld_A - log10(P_bar) - log10(cld_mh)) at the half-level-mean P
  A2  cld_cond_flag = (T < Tcond), except where |T - Tcond| is within the step-to-step
      T change (radiation diagnostics are stamped at the start of the step, temp at the end).
      Mismatches within one level of a condensation edge are reported but do not fail. In a
      run whose cloud edge moves between layers (the scattering cloud's cloud-top
      thermostat) the top layers jump by tens of K per step (up to ~90 K at L160), so the
      output T is not the T the radiation saw and A2 is reported only (INFO); the steady
      runs exercise the same code and are the decisive A2 test
  A3  cld_flag = cld_cond_flag with the cld_extent rule applied ('thick': P >= cld_thick_ptop;
      'thin': P >= P_base exp(-cld_thin_nscale); 'none': unchanged)
  A4  cld_p_cbase / cld_p_ctop = deepest / highest cloudy full-level P
  A5  cld_tau_lw/sw = Q 3 f_cond / (4 r rho) (dP/g) x_gas mu_gas/mu_atm in cloudy layers
  A6  flagonly_AD identical to clear_AD (cloud flags diagnosed only, radiation untouched)
  A7  scat_gsame_AD vs scat_AD (gas g irrelevant, per-layer g path): equal to round-off on
      day 1; the final state is reported (a flag flipping on a round-off difference can
      move the cloud edge one layer, so it is not a pass/fail test)
  A8  scat_C_fatal stopped with FATAL; every other run finished
A1-A5 use the instantaneous file (atmos_inst), every record of every segment.

B. Atmospheric energy budget at the last daily mean. The surface is held at T_s
   (turb = False), so it supplies or absorbs whatever the column needs and the TOA balance
   is not a test. Instead: net down at TOA (swdn_toa - swup_toa - olr) minus net down at the
   surface (swdn_sfc, which is net SW, + lwdn_sfc - lwup_sfc) minus the column heat storage
   cp (dP/g) dT/dt over the last 5 days, / swdn_toa. Pass at 1e-3. The surface flux
   (net down at the surface / swdn_toa) is printed alongside.

C. Summary per run: cloud base/top, column cloud tau, TOA albedo, OLR, T at top/bottom,
   and whether the cloud base/top layer changed over the last 10 days.

W. omega_SW sensitivity of the R&R MgSiO3 case (rr_AD, rr_w*_AD): albedo, OLR/F, SW absorbed
   in the cloud (net SW below the cloud base minus above the cloud top, last daily mean, % of
   insolation) next to the two-stream semi-infinite estimate, and two flicker measures:
   partly cloudy layer-days in the last 10 daily means (0 < cld_flag < 1) and the spread of
   the instantaneous cloud-top pressure over the last 20 records. Report only.

Plots (default; --no-plots to skip), written to --outdir (default: this directory):
  cloud_port_omega_L<L>.png  omega_SW sensitivity: T(p) for the series; albedo and cloud SW
                           absorption vs 1 - omega (two-stream estimate dashed); flicker
                           measures vs 1 - omega. omega = 1 is drawn at 1 - omega = 1e-6;
                           dotted line: Mie band-mean omega
  cloud_port_TP_L<L>.png   T(p) at the last daily mean, four panels: absorbing LW cloud by
                           cld_extent; scattering cloud by solver; absorbing vs placeholder
                           scattering vs R&R 2019 MgSiO3 optics;
                           T - T(clear) for every run. Dashed: MgSiO3 Tcond. Markers on the
                           cloudy layers (daily-mean cld_flag): filled = cloudy all day, open =
                           cloudy part of the day (cloud edge moving between layers).

Usage
  python Check_cloud_port_col.py                # all levels found
  python Check_cloud_port_col.py --levels 40 --outdir plots
"""

import argparse
import glob
import json
import os
import numpy as np
import xarray as xr

import Scatter_cloud_port_col as E

DATA = os.environ.get('GFDL_DATA', '.')
TOL_REL = 2e-5          # float32 output
STATUS = {}
if os.path.exists(E.STATUS):
    with open(E.STATUS) as _f:
        STATUS = json.load(_f)
results = []


def report(test, name, ok, msg):
    if ok is not None:
        ok = bool(ok)               # numpy bools from comparisons
    tag = 'PASS' if ok is True else ('FAIL' if ok is False else 'INFO')
    results.append((test, name, tag))
    print(f'  [{tag}] {test} {name}: {msg}')


def seg_files(name, kind):
    return sorted(glob.glob(os.path.join(DATA, name, 'run*', f'{kind}.nc')))


def load(name, kind):
    files = seg_files(name, kind)
    if not files:
        return None
    # concatenate only time-dependent variables (bk, pk etc. are taken from the first file).
    # Cell bounds (lonb, latb) are not used; dropping them and join='override' avoids aligning
    # them across segments (a single column can carry duplicate bound values).
    try:
        ds = xr.open_mfdataset(files, combine='by_coords', decode_times=False,
                               data_vars='minimal', coords='minimal', compat='override',
                               join='override', drop_variables=['lonb', 'latb'])
    except Exception as e:                                  # noqa: BLE001
        print(f'  could not read {name} {kind}: {type(e).__name__}: {e}')
        for f in files:
            print(f'     {f}')
        return None
    return ds.squeeze(drop=True).load()


def half_levels(ds, L):
    """P at half levels (Pa) for every record: ps * bk (bk from the file if written)."""
    if 'bk' in ds:
        bk = ds['bk'].values
    else:
        bk = E.p_half(L) / E.PS_PA
    ps = ds['ps'].values
    ps = np.atleast_1d(ps)
    return ps[:, None] * bk[None, :]


def check_cloud_fields(name, run, L):
    ds = load(name, 'atmos_inst')
    if ds is None or 'cld_tcond' not in ds:
        report('A1-5', name, False, 'no atmos_inst cloud output')
        return
    nml = E.cloud_nml(run)
    ph = half_levels(ds, L)
    pm = 0.5 * (ph[:, 1:] + ph[:, :-1])
    T = np.atleast_2d(ds['temp'].values)
    tc = np.atleast_2d(ds['cld_tcond'].values)
    cond = np.atleast_2d(ds['cld_cond_flag'].values)
    flag = np.atleast_2d(ds['cld_flag'].values)
    pb = np.atleast_1d(ds['cld_p_cbase'].values)
    pt = np.atleast_1d(ds['cld_p_ctop'].values)
    nt = T.shape[0]

    # A1
    tc_ref = E.tcond(pm, nml)
    err = np.max(np.abs(tc / tc_ref - 1))
    report('A1', name, err < TOL_REL, f'max rel error Tcond {err:.1e} over {nt} records')

    # A2
    dTstep = 2 * E.DT * np.abs(np.atleast_2d(ds['tdt_rad'].values)) + 0.01
    sure = np.abs(T - tc) > dTstep
    ref = T < tc
    bad = sure & (ref != (cond > 0.5))
    # cells within one level of a condensation edge of the output T (T - Tcond changes sign).
    # Defined from T alone, so a wrong flag cannot create its own excuse.
    def near_change(m):
        ch = np.zeros_like(m, dtype=bool)
        d = m[:, 1:] != m[:, :-1]
        ch[:, 1:] |= d
        ch[:, :-1] |= d
        out = ch.copy()
        out[:, 1:] |= ch[:, :-1]
        out[:, :-1] |= ch[:, 1:]
        return out
    edge = near_change(ref)
    n_edge, n_off = int((bad & edge).sum()), int((bad & ~edge).sum())
    worst = float(np.max(np.abs(T - tc)[bad])) if bad.any() else 0.0
    # moving cloud edge: cloud base or top changes over the second half of the run
    half = nt // 2
    moving = np.unique(pt[half:]).size > 1 or np.unique(pb[half:]).size > 1
    msg = (f'{n_off} mismatches away from a condensation edge, {n_edge} at an edge, of '
           f'{int(sure.sum())} decidable cells ({int((~sure).sum())} within one step of Tcond); '
           f'max |T - Tcond| at a mismatch {worst:.2f} K')
    if moving:
        report('A2', name, None, msg + ' [cloud edge moves: report only]')
    else:
        report('A2', name, n_off == 0, msg)

    # A3 / A4
    nbad3 = nbad4 = 0
    for it in range(nt):
        f_ref, pb_ref, pt_ref = E.cloud_flags(pm[it], cond[it] > 0.5, nml['cld_extent'], nml)
        nbad3 += int(np.sum((f_ref > 0.5) != (flag[it] > 0.5)))
        if not (np.isclose(pb[it], pb_ref, rtol=TOL_REL, atol=1e-6) and
                np.isclose(pt[it], pt_ref, rtol=TOL_REL, atol=1e-6)):
            nbad4 += 1
    report('A3', name, nbad3 == 0, f'{nbad3} cld_flag cells differ from the {nml["cld_extent"]} rule')
    report('A4', name, nbad4 == 0, f'{nbad4} of {nt} records with wrong cloud base/top P')

    # A5
    for band, q, on in [('lw', nml['cld_Q_lw_eff'], nml.get('do_cld_lw_opacity')),
                        ('sw', nml['cld_Q_sw_eff'], nml.get('do_cld_sw_opacity'))]:
        if not on:
            continue
        key = f'cld_tau_{band}'
        tau = np.atleast_2d(ds[key].values)
        ref = np.array([E.cloud_tau(ph[it], flag[it], q, nml) for it in range(nt)])
        scale = max(ref.max(), 1e-30)
        err = np.max(np.abs(tau - ref)) / scale
        report('A5', f'{name} {band}', err < TOL_REL,
               f'max |tau - formula| / max tau = {err:.1e}; column tau (last) = {tau[-1].sum():.4g}')


def compare(a, b, test, fields, strict, tol=0.0, which=slice(None)):
    not_run = [x for x in (a, b) if STATUS.get(x, 'not run') == 'not run']
    if not_run:
        report(test, f'{a} vs {b}', None, 'skipped: not run (' + ', '.join(not_run) + ')')
        return
    da, db = load(a, 'atmos_daily'), load(b, 'atmos_daily')
    if da is None or db is None:
        report(test, f'{a} vs {b}', False, 'missing output')
        return
    worst = {}
    for f in fields:
        if f in da and f in db:
            x = np.atleast_1d(da[f].values)[which]
            y = np.atleast_1d(db[f].values)[which]
            worst[f] = float(np.max(np.abs(x - y)))
    m = max(worst.values())
    top = ', '.join(f'{k} {v:.2e}' for k, v in sorted(worst.items(), key=lambda kv: -kv[1])[:3])
    ok = (m <= tol) if strict else None
    report(test, f'{a} vs {b}', ok, f'max |diff| {m:.2e} ({top})')


def energy(name, L):
    d = load(name, 'atmos_daily')
    if d is None:
        return None
    last = lambda f: float(np.atleast_1d(d[f].values)[-1])
    sw_in = last('swdn_toa')
    toa = sw_in - last('swup_toa') - last('olr')
    T = np.atleast_2d(d['temp'].values)
    dp = np.diff(half_levels(d, L)[-1])
    n = min(5, T.shape[0] - 1)
    store = E.CP_AIR * np.sum(dp / E.GRAV * (T[-1] - T[-1 - n]) / (n * 86400.)) if n > 0 else np.nan
    if not all(f in d for f in ('swdn_sfc', 'lwdn_sfc', 'lwup_sfc')):
        report('B', name, None, f'no surface fluxes in the output; TOA net {toa / sw_in:+.2e}, '
                                f'storage {store / sw_in:+.2e} of insolation')
        return d
    sfc = last('swdn_sfc') + last('lwdn_sfc') - last('lwup_sfc')
    res = (toa - sfc - store) / sw_in
    report('B', name, abs(res) < 1e-3,
           f'atmosphere residual {res:+.2e} (TOA net {toa / sw_in:+.3f}, surface net {sfc / sw_in:+.3f}, '
           f'storage {store / sw_in:+.1e} of insolation)')
    return d


PANELS = [
    ('Absorbing LW cloud: cld_extent', ['clear_AD', 'abs_AD', 'abs_thin_AD', 'abs_none_AD']),
    ('Scattering cloud: solver', ['clear_AD', 'scat_AD', 'scat_AT', 'scat_C_gsame']),
    ('Absorbing vs scattering vs R&R 2019', ['clear_AD', 'abs_AD', 'scat_AD', 'rr_AD', 'rr_AT']),
]
STYLE = {
    'clear_AD':     dict(color='k', lw=1.6, label='clear (AD)'),
    'abs_AD':       dict(color='tab:red', lw=1.4, label='absorbing, thick (AD)'),
    'abs_C':        dict(color='tab:red', lw=1.2, ls=':', label='absorbing, thick (C)'),
    'abs_thin_AD':  dict(color='tab:orange', lw=1.4, label='absorbing, thin (AD)'),
    'abs_none_AD':  dict(color='tab:purple', lw=1.4, label='absorbing, none (AD)'),
    'scat_AD':      dict(color='tab:blue', lw=1.4, label='scattering (AD)'),
    'scat_AT':      dict(color='tab:cyan', lw=1.2, ls='--', label='scattering (AT)'),
    'scat_C_gsame': dict(color='tab:green', lw=1.2, ls=':', label='scattering (C, g_asym = cld_g)'),
    'rr_AD':        dict(color='tab:brown', lw=1.6, label='R&R 2019 MgSiO3 (AD)'),
    'rr_AT':        dict(color='tab:pink', lw=1.2, ls='--', label='R&R 2019 MgSiO3 (AT)'),
}


def profile(name, L):
    """Last daily mean T(p) and the daily-mean cloud flag (None if no cloud scheme)."""
    d = load(name, 'atmos_daily')
    if d is None:
        return None
    ph = half_levels(d, L)[-1]
    pm = 0.5 * (ph[1:] + ph[:-1])
    T = np.atleast_2d(d['temp'].values)[-1]
    flag = np.atleast_2d(d['cld_flag'].values)[-1] if 'cld_flag' in d else None
    return pm, T, flag


def plot_tp(L, outdir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    prof = {run: profile(E.exp_name(run, L), L) for run in STYLE}
    if prof['clear_AD'] is None:
        print(f'  no clear_AD output at L{L}: no T(p) plot')
        return None
    pm_c, T_c, _ = prof['clear_AD']
    pb_c = pm_c / 1e5
    tc_curve = E.tcond(pm_c, E.CLD)

    fig, ax = plt.subplots(1, 4, figsize=(18, 6.2), sharey=True)

    def draw(a, run, dT=False):
        x = prof.get(run)
        if x is None:
            return
        pm, T, flag = x
        pb = pm / 1e5
        st = STYLE[run]
        y = T - np.interp(np.log(pm), np.log(pm_c), T_c) if dT else T
        a.plot(y, pb, color=st['color'], lw=st['lw'], ls=st.get('ls', '-'), label=st['label'])
        if flag is not None:
            full, part = flag > 0.999, (flag > 0.001) & (flag <= 0.999)
            a.plot(y[full], pb[full], 'o', ms=3.5, color=st['color'])
            a.plot(y[part], pb[part], 'o', ms=5, mfc='none', mec=st['color'], mew=1.0)

    for j, (title, runs) in enumerate(PANELS):
        ax[j].plot(tc_curve, pb_c, color='0.4', ls='--', lw=1.0, label=f'Tcond ({E.CLD["cld_species"]})')
        for run in runs:
            draw(ax[j], run)
        ax[j].set_title(title)
        ax[j].set_xlabel('T (K)')
        ax[j].legend(fontsize=7.5, loc='lower left')
    for run in STYLE:
        if run != 'clear_AD':
            draw(ax[3], run, dT=True)
    ax[3].axvline(0, color='k', lw=0.6)
    ax[3].set_title('Cloud effect: T - T(clear AD)')
    ax[3].set_xlabel('dT (K)')
    ax[3].legend(fontsize=7, loc='best')

    for a in ax:
        a.set_yscale('log')
        a.grid(alpha=0.3, which='both', lw=0.4)
        a.axhline(E.CLD['cld_thick_ptop'] / 1e5, color='0.6', lw=0.6, ls='-.')
    ax[0].set_ylim(E.PS_PA / 1e5, pb_c[0])
    ax[0].set_ylabel('p (bar)')
    ax[0].text(0.98, E.CLD['cld_thick_ptop'] / 1e5, ' cld_thick_ptop', transform=ax[0].get_yaxis_transform(),
               ha='right', va='bottom', fontsize=7, color='0.4')
    fig.suptitle(f'TOI-561b cloud-port column, L{L}, last daily mean '
                 f'({E.INSOL_FAC} x dayside insolation, T_s held at {E.TS:.0f} K). '
                 f'Filled: cloudy all day; open: cloudy part of the day', fontsize=10)
    fig.tight_layout()
    os.makedirs(outdir, exist_ok=True)
    f = os.path.join(outdir, f'cloud_port_TP_L{L}.png')
    fig.savefig(f, dpi=130)
    plt.close(fig)
    return f


X_OMEGA1 = 1e-6        # where omega = 1 sits on the log(1 - omega) axis


def omega_metrics(name, L):
    d = load(name, 'atmos_daily')
    if d is None or 'cld_flag' not in d:
        return None
    last = lambda f: np.atleast_1d(d[f].values)[-1]
    F = float(last('swdn_toa'))
    flag = np.atleast_2d(d['cld_flag'].values)
    part = int(np.sum((flag[-10:] > 0.001) & (flag[-10:] < 0.999)))
    cl = np.where(flag[-1] > 0.001)[0]
    sw_cld = np.nan
    if cl.size and 'flux_sw' in d:
        fsw = np.atleast_2d(d['flux_sw'].values)[-1]          # net SW, positive up, half levels
        sw_cld = (fsw[cl.max() + 1] - fsw[cl.min()]) / F
    spread = np.nan
    i = load(name, 'atmos_inst')
    if i is not None and 'cld_p_ctop' in i:
        pt = np.atleast_1d(i['cld_p_ctop'].values)[-20:]
        spread = (pt.max() - pt.min()) / 100.0
    ph = half_levels(d, L)[-1]
    return dict(albedo=float(last('swup_toa')) / F, olr=float(last('olr')) / F, sw_cld=sw_cld,
                part=part, spread=spread, pm=0.5 * (ph[1:] + ph[:-1]),
                T=np.atleast_2d(d['temp'].values)[-1], flag=flag[-1])


def omega_section(L, outdir, plots_on):
    rows = []
    for run, w in E.OMEGA_RUNS:
        name = E.exp_name(run, L)
        if STATUS.get(name) != 'ok':
            continue
        m = omega_metrics(name, L)
        if m is not None:
            g = E.RUNS[run][3]['cld_g_sw']
            m.update(run=run, w=w, est=E.cloud_sw_absorbed_estimate(min(w, 1 - 1e-12), g)[0])
            rows.append(m)
    if not rows:
        return None
    print('\nW. omega_SW sensitivity (R&R MgSiO3; only cld_ssa_sw changes)')
    print(f"{'run':16s} {'omega_SW':>9s} {'albedo':>7s} {'OLR/F':>6s} {'SWcld%':>7s} {'est%':>6s} "
          f"{'part.cloudy':>11s} {'ctop spread hPa':>15s}")
    for m in rows:
        print(f"{m['run']:16s} {m['w']:9.5f} {m['albedo']:7.3f} {m['olr']:6.3f} {100 * m['sw_cld']:7.2f} "
              f"{100 * m['est']:6.2f} {m['part']:11d} {m['spread']:15.1f}")
    print('  est: two-stream semi-infinite cloud, % of the SW incident on the cloud (rough)')
    if not plots_on:
        return None

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cmap = plt.get_cmap('viridis')
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.6))
    x = np.array([max(1 - m['w'], X_OMEGA1) for m in rows])
    for j, m in enumerate(rows):
        col = cmap(j / max(1, len(rows) - 1))
        pb = m['pm'] / 1e5
        ax[0].plot(m['T'], pb, color=col, lw=1.4, label=f"omega_SW = {m['w']:.5g}")
        full, part = m['flag'] > 0.999, (m['flag'] > 0.001) & (m['flag'] <= 0.999)
        ax[0].plot(m['T'][full], pb[full], 'o', ms=3, color=col)
        ax[0].plot(m['T'][part], pb[part], 'o', ms=5, mfc='none', mec=col)
    pm0 = rows[0]['pm']
    ax[0].plot(E.tcond(pm0, E.CLD), pm0 / 1e5, color='0.4', ls='--', lw=1.0, label='Tcond')
    ax[0].axhline(E.CLD['cld_thick_ptop'] / 1e5, color='0.6', lw=0.6, ls='-.')
    ax[0].set_yscale('log')
    ax[0].set_ylim(E.PS_PA / 1e5, pm0[0] / 1e5)
    ax[0].set_xlabel('T (K)')
    ax[0].set_ylabel('p (bar)')
    ax[0].set_title('T(p), last daily mean (filled: cloudy all day; open: part of the day)', fontsize=9)
    ax[0].legend(fontsize=7.5, loc='lower left')

    xe = np.logspace(-6, -1.7, 60)
    est = [E.cloud_sw_absorbed_estimate(1 - v, 0.65)[0] for v in xe]
    ax[1].plot(x, [m['albedo'] for m in rows], 'o-', color='tab:blue', label='albedo')
    ax[1].plot(x, [m['sw_cld'] for m in rows], 's-', color='tab:red', label='SW absorbed in cloud / insolation')
    ax[1].plot(xe, est, '--', color='tab:red', lw=0.9, label='two-stream estimate (semi-infinite)')
    ax[1].set_ylabel('fraction of insolation')
    ax[1].set_title('Albedo and cloud SW absorption', fontsize=9)
    ax[1].legend(fontsize=7.5)
    ax[2].plot(x, [m['part'] for m in rows], 'o-', color='tab:purple', label='partly cloudy layer-days (last 10 d)')
    ax2 = ax[2].twinx()
    ax2.plot(x, [m['spread'] for m in rows], 's--', color='tab:green', label='cloud-top spread (hPa, last 20 records)')
    ax[2].set_ylabel('layer-days')
    ax2.set_ylabel('hPa')
    ax[2].set_title('Flicker measures', fontsize=9)
    h1, l1 = ax[2].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax[2].legend(h1 + h2, l1 + l2, fontsize=7.5, loc='upper left')
    for a in ax[1:]:
        a.set_xscale('log')
        a.set_xlim(5e-7, 2e-2)
        a.axvline(1 - E.OMEGA_MIE, color='0.5', ls=':', lw=1.0)
        a.set_xlabel('1 - omega_SW  (omega = 1 drawn at 1e-6; dotted: Mie band mean)')
        a.grid(alpha=0.3, which='both', lw=0.4)
    fig.suptitle(f'TOI-561b cloud-port column, L{L}: omega_SW sensitivity of the R&R 2019 MgSiO3 cloud '
                 f'(omega_LW 0.16, g 0.65/0.03)', fontsize=10)
    fig.tight_layout()
    os.makedirs(outdir, exist_ok=True)
    f = os.path.join(outdir, f'cloud_port_omega_L{L}.png')
    fig.savefig(f, dpi=130)
    plt.close(fig)
    return f


def summary(names):
    print('\nC. Summary (last daily mean; cloud from the last instantaneous record)')
    print(f"{'run':38s} {'p_base':>8s} {'p_top':>8s} {'tau_lw':>7s} {'tau_sw':>8s} {'albedo':>6s} "
          f"{'OLR/F':>6s} {'T_top':>6s} {'T_bot':>6s}  edge moved (10 d)")
    for name in names:
        d = load(name, 'atmos_daily')
        if d is None:
            print(f'{name:38s}  (no output)')
            continue
        F = float(np.atleast_1d(d['swdn_toa'].values)[-1])
        alb = float(np.atleast_1d(d['swup_toa'].values)[-1]) / F
        olr = float(np.atleast_1d(d['olr'].values)[-1]) / F
        T = np.atleast_2d(d['temp'].values)[-1]
        i = load(name, 'atmos_inst')
        pb = pt = tlw = tsw = np.nan
        moved = ''
        if i is not None and 'cld_p_cbase' in i:
            pbs = np.atleast_1d(i['cld_p_cbase'].values)
            pts = np.atleast_1d(i['cld_p_ctop'].values)
            pb, pt = pbs[-1], pts[-1]
            if 'cld_tau_lw' in i:
                tlw = float(np.atleast_2d(i['cld_tau_lw'].values)[-1].sum())
            if 'cld_tau_sw' in i:
                tsw = float(np.atleast_2d(i['cld_tau_sw'].values)[-1].sum())
            k = min(10, pbs.size)
            moved = 'yes' if (np.unique(pbs[-k:]).size > 1 or np.unique(pts[-k:]).size > 1) else 'no'
        print(f'{name:38s} {pb:8.3g} {pt:8.3g} {tlw:7.3g} {tsw:8.3g} {alb:6.3f} {olr:6.3f} '
              f'{T[0]:6.0f} {T[-1]:6.0f}  {moved}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--levels', type=int, nargs='+', default=None)
    ap.add_argument('--outdir', default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument('--no-plots', action='store_true')
    a = ap.parse_args()
    plots = []

    status = STATUS
    levels = a.levels or sorted({int(n.rsplit('_L', 1)[1]) for n in status} or set(E.LEVELS))
    daily_fields = ['temp', 'olr', 'swup_toa', 'swdn_sfc', 'lwdn_sfc', 'flux_lw', 'flux_sw',
                    'tdt_rad', 'tdt_solar']

    for L in levels:
        print(f'\n===== L{L} =====')
        n = {run: E.exp_name(run, L) for run in E.RUNS}

        print('A8. run status')
        for run, name in n.items():
            st = status.get(name, 'not run')
            expect_fail = E.RUNS[run][4]
            if st == 'not run':
                report('A8', name, None, 'not run (skipped)')
            elif expect_fail:
                ok = st.startswith('failed') and not seg_files(name, 'atmos_daily')
                report('A8', name, ok, f'status "{st[:60]}" (expected FATAL at init)')
            else:
                report('A8', name, st == 'ok', f'status "{st[:60]}"')

        print('A1-A5. cloud fields vs the formulas')
        for run, name in n.items():
            if E.RUNS[run][3] is not None and not E.RUNS[run][4] and status.get(name) == 'ok':
                check_cloud_fields(name, run, L)

        print('A6. flag-only = clear (bit for bit)')
        compare(n['flagonly_AD'], n['clear_AD'], 'A6', daily_fields, strict=True, tol=0.0)

        print('A7. per-layer g: g_asym irrelevant where only the cloud scatters')
        compare(n['scat_gsame_AD'], n['scat_AD'], 'A7 day1', daily_fields, strict=True,
                tol=1e-3, which=slice(0, 1))
        compare(n['scat_gsame_AD'], n['scat_AD'], 'A7 final', daily_fields, strict=False,
                which=slice(-1, None))

        print('B. energy closure')
        for run, name in n.items():
            if not E.RUNS[run][4] and status.get(name) == 'ok':
                energy(name, L)

        print('Solver comparisons (report only)')
        compare(n['abs_C'], n['abs_AD'], 'S1', ['temp', 'olr'], strict=False, which=slice(-1, None))
        compare(n['scat_AT'], n['scat_AD'], 'S2', ['temp', 'olr', 'swup_toa'], strict=False,
                which=slice(-1, None))
        compare(n['scat_C_gsame'], n['scat_gsame_AD'], 'S3', ['temp', 'olr', 'swup_toa'],
                strict=False, which=slice(-1, None))
        compare(n['rr_AT'], n['rr_AD'], 'S4', ['temp', 'olr', 'swup_toa'], strict=False,
                which=slice(-1, None))

        summary([n[r] for r in E.RUNS if not E.RUNS[r][4]])
        if not a.no_plots:
            f = plot_tp(L, a.outdir)
            if f:
                plots.append(f)
        f = omega_section(L, a.outdir, not a.no_plots)
        if f:
            plots.append(f)

    nfail = sum(1 for r in results if r[2] == 'FAIL')
    npass = sum(1 for r in results if r[2] == 'PASS')
    print(f'\n{npass} pass, {nfail} fail')
    for t, name, tag in results:
        if tag == 'FAIL':
            print(f'  FAIL {t} {name}')
    if plots:
        print('\nplots:')
        for f in plots:
            print(f'   {f}')
