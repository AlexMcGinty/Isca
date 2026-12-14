"""
Analysis of the cold-start (hysteresis) test, H2O_cloud_cold_3d.py: did the cloudy dayside
survive, burn off, or settle in between?

Runs (names under $GFDL_DATA, or paths to experiment directories; any missing one is skipped):
  --cold        h2o_1bar_cld_rr_cold1700   cloudy, cold start (the experiment)
  --clear-cold  h2o_1bar_clr_cold1700      clear, same cold start: warm-up without cloud
  --control     h2o_1bar_cld_rr_none       same cloud physics from the clear restart
  --clear-ref   h2o_1bar_AD_sp2            clear, spun up (reference lines only)

1. Time series, one point per 400-min record of atmos_10period, time in days since each run's
   first record (the control is plotted on its own clock, from its restart):
     Bond albedo and dayside albedo
     dayside cloudy-column fraction (any cld_flag in the column) and dayside HIGH-cloud
       fraction (any cld_flag at p < P_ALOFT, default 100 hPa). In the cap sweep almost all of
       the albedo came from cloud above 100 hPa, so the high-cloud fraction is the one that
       tracks the albedo
     dayside / nightside brightness T from the OLR
     dayside mean T - Tcond at the levels nearest LEV_HPA (default 10, 100 hPa): < 0 means
       the mean dayside is below Tcond (cloudy) there
   Tcond = cld_B / (cld_A - cld_p_coeff log10 P_bar - cld_mh_coeff log10 cld_mh), constants
   read from the run's input.nml if saved, else the H2O_cloud_3d.py values.

2. Relaxation times: for each series, the first time |X - X_final| <= |X_0 - X_final| / e,
   X_final the mean of the last NSEG segments. Compare dayside Tb of the cloudy and clear cold
   starts: if the cloudy dayside takes much longer to warm, the cloud is holding it.

3. Burn-off front (atmos_movie, hourly instantaneous, first MOVIE_SEGS segments of the cold
   run): fraction of the dayside that is clear aloft (cld_p_ctop = 0, or cloud top deeper
   than P_ALOFT), split into the western (morning) and eastern (evening) halves, and the
   half-angle theta_c of the equivalent substellar clear cap (dayside area fraction
   f = 1 - cos theta_c). A front that keeps moving out ends in burn-off; one that stalls
   marks a partly cloudy state.

4. Verdict, from the last NSEG segment means of the cold run against the control:
     steady       the per-segment albedo trend over the last NTREND segments changes it by
                  < TOL_TREND; otherwise the verdict is provisional (extend with --segments)
     burn-off     |A_cold - A_control| < max(TOL_SAME, 3 x the segment-to-segment s.d.)
     cloudy       A_cold - A_control > CLOUDY_JUMP (default 0.3): a second, cloudy equilibrium
     in between   anything else
   Observed: Bond albedo 0.74 (+0.08/-0.10) (Boucher et al. 2026); their best GCMs had 0.6.

5. Figures (--outdir, default current directory):
     Check_cloud_cold_3d_series.png   the section-1 series, all runs
     Check_cloud_cold_3d_front.png    the section-3 burn-off front
     Check_cloud_cold_3d_maps.png     cold-run cloud-top pressure at four movie times, and
                                      equatorial (|lat| < EQ_LAT) longitude-pressure sections
                                      of T - Tcond (last NSEG segments) for the cold run and
                                      the control, with the T = Tcond contour

Heat storage, model top and the full observables table stay in Check_cloud_3d.py:
  python Check_cloud_3d.py h2o_1bar_cld_rr_cold1700 h2o_1bar_cld_rr_none h2o_1bar_AD_sp2

Usage
  python Check_cloud_cold_3d.py                                # default run names
  python Check_cloud_cold_3d.py --nseg 10 --movie-segs 5 --outdir figs
  python Check_cloud_cold_3d.py --cold $GFDL_DATA/TOI_561b/scatter_h2o_3d_SiO2/h2o_1bar_cld_rr_cold1700
  python Check_cloud_cold_3d.py --no-plots
"""

import argparse
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
for _d in (HERE, os.path.join(os.environ.get('GFDL_BASE', ''), 'exp', 'test_cases', 'TOI_561b')):
    if os.path.exists(os.path.join(_d, 'Check_cloud_3d.py')):
        sys.path.insert(0, _d)
        break
else:
    sys.exit('Check_cloud_cold_3d.py: Check_cloud_3d.py not found next to the script or in '
             '$GFDL_BASE/exp/test_cases/TOI_561b')
import Check_cloud_3d as CC                   # noqa: E402
import H2O_scatter_3d_checks as K             # noqa: E402

STEFAN = K.STEFAN
NSEG = 10
NTREND = 10
MOVIE_SEGS = 5
P_ALOFT = 100.          # hPa: 'high' cloud is cloud above this
LEV_HPA = [10., 100.]
EQ_LAT = 20.
TOL_TREND = 0.005       # albedo change over the last NTREND segments
TOL_SAME = 0.02         # albedo difference counted as 'the same state'
CLOUDY_JUMP = 0.3       # albedo excess over the control counted as a cloudy branch
A_OBS, A_OBS_LO, A_OBS_HI = 0.74, 0.64, 0.82
A_GCM_BEST = 0.6

VARS = ['swdn_toa', 'swup_toa', 'olr', 'cld_flag', 'cld_p_ctop', 'temp', 'ps', 'pk', 'bk']
VARS_MOVIE = ['cld_p_ctop', 'swup_toa', 'swdn_toa']
TCOND_KEYS = ['cld_A', 'cld_B', 'cld_mh', 'cld_p_coeff', 'cld_mh_coeff']
TCOND_DEFAULT = {'cld_A': 13.43, 'cld_B': 28665.0, 'cld_mh': 100.0,
                 'cld_p_coeff': 1.0, 'cld_mh_coeff': 1.0}      # H2O_cloud_3d.CLOUD


# ---------------------------------------------------------------------------- helpers
def tcond_constants(segs):
    """Condensation-curve constants from a saved input.nml (seg/ or seg/run/), else defaults."""
    for d in segs[:1]:
        for f in (os.path.join(d, 'input.nml'), os.path.join(d, 'run', 'input.nml')):
            if not os.path.exists(f):
                continue
            txt = open(f).read()
            m = re.search(r'&two_stream_scatter_rad_nml(.*?)/\s*$', txt, re.S | re.I | re.M)
            if not m:
                continue
            out = dict(TCOND_DEFAULT)
            for k in TCOND_KEYS:
                mm = re.search(rf'^\s*{k}\s*=\s*([-+0-9.eEdD]+)', m.group(1), re.I | re.M)
                if mm:
                    out[k] = float(mm.group(1).replace('d', 'e').replace('D', 'e'))
            return out, f
    return dict(TCOND_DEFAULT), 'H2O_cloud_3d.py defaults (no input.nml found)'


def tcond(p_pa, c):
    return c['cld_B'] / (c['cld_A'] - c['cld_p_coeff'] * np.log10(p_pa / 1e5)
                         - c['cld_mh_coeff'] * np.log10(c['cld_mh']))


def relax_time(t, x, xf):
    """First t with |x - xf| <= |x0 - xf|/e (nan if x0 is already within noise of xf)."""
    if len(x) < 2 or not np.isfinite(xf):
        return np.nan
    d0 = abs(x[0] - xf)
    if d0 == 0:
        return np.nan
    ok = np.nonzero(np.abs(x - xf) <= d0 / np.e)[0]
    return float(t[ok[0]]) if ok.size else np.nan


def dmean(f, W, mask):
    """Area mean over mask of f (..., lat, lon)."""
    w = W * mask
    return (f * w).sum((-2, -1)) / w.sum()


# ---------------------------------------------------------------------------- one run
class Series:
    """Per-record series of one run from atmos_10period."""

    def __init__(self, label, name, nseg):
        self.label = label
        self.path = CC.exp_dir(name)
        self.name = os.path.basename(os.path.normpath(self.path))
        self.segs = CC.seg_dirs(self.path)
        self.ok = bool(self.segs)
        if not self.ok:
            where = (self.path if (os.sep in name or os.path.isdir(name)) else
                     ' or '.join(os.path.join(CC.DATA, r, name) for r in CC.EXP_ROOTS))
            print(f'  {label}: no completed segment (run0001, ...) in {where}, skipped. Isca '
                  'moves a segment there only when it finishes: check the job is running '
                  '(squeue) and its log')
            return
        ds = CC.open_segs(self.segs, vars_=VARS)
        self.cloudy = 'cld_flag' in ds
        t = ds.time.values.astype(float)                      # minutes
        dt = t[1] - t[0] if len(t) > 1 else 400.
        self.t = (t - t[0] + dt) / 1440.                       # days since the run's start
        self.seg_of = np.concatenate([np.full(n, i) for i, n in enumerate(self.records_per_seg())])
        self.lat, self.lon = ds.lat.values, ds.lon.values
        self.W = K.area_weights(self.lat, len(self.lon))
        sw_in = ds.swdn_toa.mean('time').values
        jss, iss = np.unravel_index(np.argmax(sw_in), sw_in.shape)
        self.lon_ss = float(self.lon[iss])
        self.theta = K.angle_from(self.lat, self.lon, self.lon_ss)
        self.day = self.theta < 90.
        dlon = K.wrap(self.lon - self.lon_ss)[None, :] * np.ones((len(self.lat), 1))
        self.west, self.east = self.day & (dlon < 0), self.day & (dlon >= 0)
        self.const, self.const_src = tcond_constants(self.segs)

        W, day = self.W, self.day
        swd, swu, olr = (ds[v].values for v in ('swdn_toa', 'swup_toa', 'olr'))
        s = {}
        s['albedo'] = (swu * W).sum((1, 2)) / (swd * W).sum((1, 2))
        s['albedo_day'] = (swu * W * day).sum((1, 2)) / (swd * W * day).sum((1, 2))
        s['Tb_day'] = (dmean(olr, W, day) / STEFAN) ** .25
        s['Tb_night'] = (dmean(olr, W, ~day) / STEFAN) ** .25
        pk = np.asarray(ds.pk.values).reshape(-1)
        bk = np.asarray(ds.bk.values).reshape(-1)
        ps = ds.ps.values                                           # (time, lat, lon)
        ph = pk[None, :, None, None] + bk[None, :, None, None] * ps[:, None]
        pf = 0.5 * (ph[:, 1:] + ph[:, :-1])                         # (time, pfull, lat, lon)
        pf = pf.astype(np.float32)
        dT = (ds.temp.values - tcond(pf, self.const)).astype(np.float32)
        self.pf_mean, self.dT = pf, dT
        for p0 in LEV_HPA:
            k = np.argmin(np.abs(np.log(pf / (p0 * 100.))), axis=1)          # (time, lat, lon)
            lev = np.take_along_axis(dT, k[:, None], axis=1)[:, 0]
            s[f'dT_{p0:g}'] = dmean(lev, W, day)
        if self.cloudy:
            f = ds.cld_flag.values
            s['cc_day'] = dmean(f.max(1), W, day)
            s['cc_night'] = dmean(f.max(1), W, ~day)
            high = np.where(pf < P_ALOFT * 100., f, 0.).max(1)
            s['high_day'] = dmean(high, W, day)
        self.s = s
        self.nseg_total = len(self.segs)
        self.nseg = min(nseg, self.nseg_total)

    def records_per_seg(self):
        out = []
        for d in self.segs:
            f = os.path.join(d, 'atmos_10period.nc')
            if os.path.exists(f):
                import xarray as xr
                with xr.open_dataset(f, decode_times=False) as x:
                    out.append(x.sizes['time'])
        return out

    def seg_means(self, key):
        x = self.s[key]
        return np.array([x[self.seg_of == i].mean() for i in range(self.seg_of.max() + 1)])

    def final(self, key):
        return float(self.seg_means(key)[-self.nseg:].mean())

    def last_mean_field(self):
        """Time mean of T - Tcond and p_full over the last nseg segments."""
        m = self.seg_of >= self.seg_of.max() + 1 - self.nseg
        return self.dT[m].mean(0), self.pf_mean[m].mean(0)


def movie(run, nsegs):
    """Burn-off front from the hourly atmos_movie of the first nsegs segments."""
    ds = CC.open_segs(run.segs[:nsegs], kind='atmos_movie', vars_=VARS_MOVIE)
    if ds is None or 'cld_p_ctop' not in ds:
        return None
    t = ds.time.values.astype(float)
    t0 = t[0] - (t[1] - t[0] if len(t) > 1 else 60.)
    ct = ds.cld_p_ctop.values                                       # Pa, 0 = clear
    clear = (ct <= 0.) | (ct > P_ALOFT * 100.)
    W = run.W
    out = {'t': (t - t0) / 1440.,
           'clear_day': dmean(clear, W, run.day),
           'clear_west': dmean(clear, W, run.west),
           'clear_east': dmean(clear, W, run.east),
           'ctop': ct}
    out['theta_c'] = np.degrees(np.arccos(np.clip(1. - out['clear_day'], -1., 1.)))
    if 'swup_toa' in ds and 'swdn_toa' in ds:
        out['albedo'] = ((ds.swup_toa.values * W).sum((1, 2))
                         / (ds.swdn_toa.values * W).sum((1, 2)))
    return out


# ---------------------------------------------------------------------------- printing
KEYS = [('Bond albedo', 'albedo', '{:.3f}'), ('dayside albedo', 'albedo_day', '{:.3f}'),
        ('dayside Tb [K]', 'Tb_day', '{:.0f}'), ('nightside Tb [K]', 'Tb_night', '{:.0f}'),
        ('dayside cloudy-column frac', 'cc_day', '{:.2f}'),
        (f'dayside high-cloud frac (<{P_ALOFT:g} hPa)', 'high_day', '{:.2f}'),
        ('nightside cloudy-column frac', 'cc_night', '{:.2f}')] + \
       [(f'dayside T - Tcond ~{p:g} hPa [K]', f'dT_{p:g}', '{:+.0f}') for p in LEV_HPA]


def print_table(runs):
    w = max(16, max(len(r.name) for r in runs) + 2)
    print('\n1. Final state: mean of the last segments, and the first record')
    print(f'{"":46s}' + ''.join(f'{r.name:>{w}s}' for r in runs))
    print(f'{"segments (mean of last / total)":46s}'
          + ''.join(f'{f"{r.nseg}/{r.nseg_total}":>{w}s}' for r in runs))
    for lab, key, fmt in KEYS:
        print(f'{lab:46s}' + ''.join(
            f'{(fmt.format(r.final(key)) if key in r.s else "-"):>{w}s}' for r in runs))
    for lab, key, fmt in KEYS[:6]:
        print(f'{"  first record: " + lab:46s}' + ''.join(
            f'{(fmt.format(r.s[key][0]) if key in r.s else "-"):>{w}s}' for r in runs))
    print(f'Tcond constants ({runs[0].name}): {runs[0].const_src}')


def print_relax(runs):
    print('\n2. Relaxation time [days]: first t with |X - X_final| <= |X_0 - X_final| / e')
    keys = ['albedo', 'high_day', 'Tb_day', 'Tb_night'] + [f'dT_{p:g}' for p in LEV_HPA]
    w = max(16, max(len(r.name) for r in runs) + 2)
    print(f'{"":20s}' + ''.join(f'{r.name:>{w}s}' for r in runs))
    for k in keys:
        cells = []
        for r in runs:
            if k not in r.s:
                cells.append('-')
                continue
            tau = relax_time(r.t, r.s[k], r.final(k))
            cells.append('-' if np.isnan(tau) else f'{tau:.2f}')
        print(f'{k:20s}' + ''.join(f'{c:>{w}s}' for c in cells))
    print('  (the control starts from the spun-up clear state: its times measure cloud '
          'formation, not a warm-up)')


def print_front(run, mv, nsegs):
    print(f'\n3. Burn-off front: {run.name}, hourly movie of segments 1-{nsegs}, clear aloft = '
          f'no cloud above {P_ALOFT:g} hPa')
    if mv is None:
        print('  no atmos_movie with cld_p_ctop')
        return
    print(f'  {"day":>7s}{"clear day":>11s}{"west":>7s}{"east":>7s}{"theta_c":>9s}'
          + (f'{"albedo":>8s}' if 'albedo' in mv else ''))
    n = len(mv['t'])
    idx = sorted(set(np.unique(np.geomspace(1, n, min(n, 14)).astype(int) - 1)))
    for i in idx:
        line = (f'  {mv["t"][i]:7.2f}{mv["clear_day"][i]:11.2f}{mv["clear_west"][i]:7.2f}'
                f'{mv["clear_east"][i]:7.2f}{mv["theta_c"][i]:9.1f}')
        if 'albedo' in mv:
            line += f'{mv["albedo"][i]:8.3f}'
        print(line)


def verdict(cold, ctrl):
    print('\n4. Verdict')
    a = cold.seg_means('albedo')
    n = min(NTREND, len(a))
    if n >= 3:
        x = np.arange(n)
        coef = np.polyfit(x, a[-n:], 1)
        change = coef[0] * n
        resid = a[-n:] - np.polyval(coef, x)                 # noise about the trend
        steady = abs(change) < TOL_TREND
        print(f'  albedo trend over the last {n} segments: {change:+.4f} '
              f'({"steady" if steady else "STILL TRENDING: verdict provisional, extend the run"})')
        sd = float(np.std(resid, ddof=2)) if n > 3 else 0.
    else:
        steady, sd = False, 0.
        print(f'  only {len(a)} segments: verdict provisional')
    A = cold.final('albedo')
    print(f'  cold-start albedo {A:.3f} (observed {A_OBS} +{A_OBS_HI - A_OBS:.2f}/'
          f'-{A_OBS - A_OBS_LO:.2f}; best Boucher et al. GCMs {A_GCM_BEST})')
    if ctrl is None or not ctrl.ok:
        print('  no control: cannot classify')
        return
    Ac = ctrl.final('albedo')
    d = A - Ac
    tol = max(TOL_SAME, 3 * sd) if steady else TOL_SAME   # noise only means something when steady
    if abs(d) < tol:
        v = 'BURN-OFF: the cold start ends in the clear-start state (one equilibrium)'
    elif d > CLOUDY_JUMP:
        v = 'CLOUDY BRANCH: a second, cloudy equilibrium (bistable)'
    else:
        v = 'IN BETWEEN: a partly cloudy state distinct from the control'
    print(f'  control albedo {Ac:.3f}; difference {d:+.3f} (same-state tolerance {tol:.3f})')
    if 'high_day' in cold.s and 'high_day' in ctrl.s:
        print(f'  dayside high-cloud fraction {cold.final("high_day"):.2f} vs control '
              f'{ctrl.final("high_day"):.2f}')
    print(f'  -> {v}' + ('' if steady else ' [provisional]'))


# ---------------------------------------------------------------------------- figures
def plot_series(runs, ref, outdir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    panels = [('albedo', 'Bond albedo'), ('high_day', f'dayside cloud fraction above {P_ALOFT:g} hPa'),
              ('cc_day', 'dayside cloudy-column fraction'), ('Tb_day', 'dayside Tb [K]'),
              ('Tb_night', 'nightside Tb [K]')] + \
             [(f'dT_{p:g}', f'dayside mean T - Tcond, ~{p:g} hPa [K]') for p in LEV_HPA]
    nc = 3
    nr = int(np.ceil(len(panels) / nc))
    fig, ax = plt.subplots(nr, nc, figsize=(5 * nc, 3.3 * nr), squeeze=False)
    sty = {'cold': ('C3', '-'), 'clear_cold': ('C0', '-'), 'control': ('k', '--')}
    for a, (k, lab) in zip(ax.flat, panels):
        for r in runs:
            if k in r.s:
                c, ls = sty.get(r.label, ('C2', '-'))
                a.plot(r.t, r.s[k], ls, color=c, lw=1, label=r.name)
        if ref is not None and ref.ok and k in ref.s:
            a.axhline(ref.final(k), color='0.5', ls=':', lw=1, label=f'{ref.name} (final)')
        if k == 'albedo':
            a.axhspan(A_OBS_LO, A_OBS_HI, color='C1', alpha=0.15, label='observed (Boucher+26)')
            a.axhline(A_GCM_BEST, color='C1', ls='--', lw=0.8, label='best GCM A$_B$')
        if k.startswith('dT_'):
            a.axhline(0., color='k', lw=0.6)
        a.set_title(lab, fontsize=9)
        a.set_xlabel('days since run start')
    for a in ax.flat[len(panels):]:
        a.axis('off')
    ax.flat[0].legend(fontsize=6)
    fig.tight_layout()
    out = os.path.join(outdir, 'Check_cloud_cold_3d_series.png')
    fig.savefig(out, dpi=120)
    print(f'saved {out}')


def plot_front(run, mv, outdir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
    ax[0].plot(mv['t'], mv['theta_c'], 'k')
    ax[0].axhline(90., color='0.5', lw=0.6)
    ax[0].set_ylabel(r'clear-cap half-angle $\theta_c$ [deg]')
    ax[0].set_ylim(0, 95)
    for k, c, lab in (('clear_day', 'k', 'dayside'), ('clear_west', 'C0', 'west (morning)'),
                      ('clear_east', 'C3', 'east (evening)')):
        ax[1].plot(mv['t'], mv[k], color=c, label=lab)
    ax[1].set_ylabel(f'fraction clear above {P_ALOFT:g} hPa')
    ax[1].set_ylim(0, 1)
    ax[1].legend(fontsize=7)
    for a in ax:
        a.set_xlabel('days since run start')
    fig.suptitle(f'{run.name}: burn-off front (hourly snapshots)')
    fig.tight_layout()
    out = os.path.join(outdir, 'Check_cloud_cold_3d_front.png')
    fig.savefig(out, dpi=120)
    print(f'saved {out}')


def plot_maps(cold, mv, ctrl, outdir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    fig = plt.figure(figsize=(17, 7))
    gs = fig.add_gridspec(2, 4)
    lev = np.logspace(-1, 3, 13)                       # hPa
    cs, top = None, []
    if mv is not None:
        n = len(mv['t'])
        for j, i in enumerate(sorted(set([0, n // 10, n // 3, n - 1]))[:4]):
            a = fig.add_subplot(gs[0, j])
            top.append(a)
            ct = mv['ctop'][i] / 100.
            ct = np.where(ct > 0, ct, np.nan)
            cs = a.contourf(cold.lon, cold.lat, np.clip(ct, lev[0], lev[-1]), levels=lev,
                            norm=LogNorm(), cmap='viridis_r')
            a.contour(cold.lon, cold.lat, cold.theta, levels=[90.], colors='w',
                      linewidths=1, linestyles='--')
            a.plot(cold.lon_ss, 0., 'r*', ms=9)
            a.set_title(f'cloud top, day {mv["t"][i]:.2f} (white: clear)', fontsize=9)
            a.set_xlim(0, 360)
            a.set_facecolor('w')
        if cs is not None:
            fig.colorbar(cs, ax=top, label='cloud-top pressure [hPa]', shrink=0.9)
    for j, r in enumerate([cold, ctrl]):
        if r is None or not r.ok:
            continue
        a = fig.add_subplot(gs[1, 2 * j:2 * j + 2])
        dT, pf = r.last_mean_field()
        eq = np.abs(r.lat) < EQ_LAT
        w = r.W[eq]                                                 # (lat_eq, lon)
        sec = (dT[:, eq] * w[None]).sum(1) / w.sum(0)[None]        # (pfull, lon)
        p = (pf[:, eq] * w[None]).sum(1) / w.sum(0)[None] / 100.
        dlon = K.wrap(r.lon - r.lon_ss)
        o = np.argsort(dlon)
        X = np.repeat(dlon[o][None], p.shape[0], 0)
        cf = a.contourf(X, p[:, o], sec[:, o], levels=np.arange(-800, 801, 100),
                        cmap='RdBu_r', extend='both')
        a.contour(X, p[:, o], sec[:, o], levels=[0.], colors='k', linewidths=1.2)
        a.set_yscale('log')
        a.invert_yaxis()
        a.axvline(-90, color='0.4', ls='--', lw=0.8)
        a.axvline(90, color='0.4', ls='--', lw=0.8)
        a.set_xlabel('longitude from substellar [deg] (west < 0 < east)')
        a.set_ylabel('p [hPa]')
        a.set_title(f'{r.name}: T - Tcond, |lat| < {EQ_LAT:g}, last {r.nseg} segments '
                    '(black: T = Tcond)', fontsize=9)
        fig.colorbar(cf, ax=a, label='K')
    out = os.path.join(outdir, 'Check_cloud_cold_3d_maps.png')
    fig.savefig(out, dpi=110, bbox_inches='tight')
    print(f'saved {out}')


# ---------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--cold', default='h2o_1bar_cld_rr_cold1700')
    ap.add_argument('--clear-cold', default='h2o_1bar_clr_cold1700')
    ap.add_argument('--control', default='h2o_1bar_cld_rr_none')
    ap.add_argument('--clear-ref', default='h2o_1bar_AD_sp2')
    ap.add_argument('--nseg', type=int, default=NSEG, help='segments in the final mean')
    ap.add_argument('--movie-segs', type=int, default=MOVIE_SEGS,
                    help='segments of hourly movie for the burn-off front')
    ap.add_argument('--no-plots', action='store_true')
    ap.add_argument('--outdir', default=None, help='where to save PNGs (default: current dir)')
    a = ap.parse_args()
    outdir = os.path.abspath(a.outdir) if a.outdir else os.getcwd()
    os.makedirs(outdir, exist_ok=True)

    print('reading atmos_10period ...')
    cold = Series('cold', a.cold, a.nseg)
    if not cold.ok:
        sys.exit('the cold-start run is required')
    runs = [cold]
    for lab, n in (('clear_cold', a.clear_cold), ('control', a.control)):
        r = Series(lab, n, a.nseg)
        if r.ok:
            runs.append(r)
    ctrl = next((r for r in runs if r.label == 'control'), None)
    ref = Series('clear_ref', a.clear_ref, a.nseg)

    print_table(runs + ([ref] if ref.ok else []))
    print_relax(runs)
    mv = movie(cold, a.movie_segs) if cold.cloudy else None
    print_front(cold, mv, a.movie_segs)
    verdict(cold, ctrl)

    if not a.no_plots:
        plot_series(runs, ref, outdir)
        if mv is not None:
            plot_front(cold, mv, outdir)
        plot_maps(cold, mv, ctrl, outdir)


if __name__ == '__main__':
    main()
