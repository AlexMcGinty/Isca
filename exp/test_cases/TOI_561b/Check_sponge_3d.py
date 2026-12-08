"""
Checks for H2O_sponge_3d.py: does a sponge setting remove the top-level wind spikes, the
top-level T kink and the upper-atmosphere oscillation, without changing the circulation and
the observables below the sponge?

Window: the last NWIN segments that every compared run has (default 5 = 2000 model-min x 10
means each = 14 days), so all runs are compared at the same model time.

U. Upper atmosphere (what the sponge should fix)
  U1 max |u| at each of the top 6 levels: from the 6-hourly instantaneous snapshots (max and
     99th percentile over all snapshots and columns) and from the 400-min means
  U2 top-level kink: T(level 1) - T(level 2), area mean and max |.| over columns (time mean),
     and the max |.| over the snapshots
  U3 two-level oscillation for 1e2 < p < 3e4 Pa (0.001-0.3 bar, below the top 3 levels): per
     column of the time mean, the largest A such that 4 consecutive second differences
     T[k+1] - 2T[k] + T[k-1] alternate in sign with |.| >= A (a single sharp corner gives 0);
     reported as the max over columns and the pressure where it sits. A is a second
     difference: a +-a K two-level wiggle gives A = 4a
  U4 sponge dissipation heating tdt_diss_rdamp: area-mean and max at the top level [K/day]

O. Observables and circulation, run minus the control (sp0)
  global OLR / <ins>, day/night OLR ratio, hot-spot offset, phase-curve amplitude and peak
  offset, peak zonal-mean u and its pressure, mass-weighted rms dT below 0.01 bar and above it.
  Noise: the same quantities for sp0, first half of the window minus second half. A setting
  "changes nothing below the sponge" if its O differences are comparable to that noise.

Choosing a setting: the weakest sponge that removes the spikes (U1) and the kink (U2) with O
differences within the noise; then apply it to the 10 bar and cloud runs.

Usage
  python Check_sponge_3d.py                 # all runs with output
  python Check_sponge_3d.py --nwin 3 --plot
"""

import argparse
import glob
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
import H2O_scatter_3d as R                    # noqa: E402
import H2O_scatter_3d_checks as K             # noqa: E402
import H2O_sponge_3d as SP                    # noqa: E402

DATA = K.DATA
CTRL = 'h2o_1bar_AD_sp0'


def seg_dirs(name):
    return sorted(glob.glob(os.path.join(DATA, R.exp_name(name), 'run[0-9]*')))


def files(name, kind, segs):
    out = []
    for d in segs:
        f = os.path.join(d, f'{kind}.nc')
        if os.path.exists(f):
            out.append(f)
    return out


def open_all(fl):
    import xarray as xr
    if not fl:
        return None
    return xr.open_mfdataset(fl, decode_times=False, combine='by_coords',
                             data_vars='minimal', coords='minimal', compat='override',
                             join='override', drop_variables=['lonb', 'latb']).load()


class RunData:
    def __init__(self, name, segs, half=None):
        self.name = name
        if half is not None:                      # 'a' / 'b': first / second half of the window
            n = len(segs) // 2
            segs = segs[:n] if half == 'a' else segs[n:]
        ds = open_all(files(name, 'atmos_10period', segs))
        self.m = ds.mean('time', keep_attrs=True)
        self.lat, self.lon = self.m.lat.values, self.m.lon.values
        self.W = K.area_weights(self.lat, len(self.lon))
        self.ph = K.p_half_of(self.m)
        self.pf = 0.5 * (self.ph[1:] + self.ph[:-1])
        self.ins = self.m.swdn_toa.values
        jss, iss = np.unravel_index(np.argmax(self.ins), self.ins.shape)
        self.lon_ss = float(self.lon[iss])
        self.theta = K.angle_from(self.lat, self.lon, self.lon_ss)
        self.snap = open_all(files(name, 'atmos_snap6h', segs)) if half is None else None

    def v(self, f):
        return self.m[f].values


# ----------------------------------------------------------------------------
def upper(r):
    out = {}
    u_mean = np.abs(r.v('ucomp'))
    out['umean_top'] = [float(u_mean[k].max()) for k in range(6)]
    out['p_top'] = [float(r.pf[k].mean()) for k in range(6)]
    if r.snap is not None and 'ucomp' in r.snap:
        us = np.abs(r.snap['ucomp'].values)                  # (time, pfull, lat, lon)
        out['usnap_max'] = [float(us[:, k].max()) for k in range(6)]
        out['usnap_p99'] = [float(np.percentile(us[:, k], 99)) for k in range(6)]
        Ts = r.snap['temp'].values
        out['kink_snap_max'] = float(np.abs(Ts[:, 0] - Ts[:, 1]).max())
        out['umax_profile'] = us.max(axis=(0, 2, 3))
    T = r.v('temp')
    kink = T[0] - T[1]
    out['kink_mean'] = K.gmean(kink, r.W)
    out['kink_max'] = float(np.abs(kink).max())
    # U3 oscillation amplitude
    d2 = T[2:] - 2 * T[1:-1] + T[:-2]                       # centred at k = 1 .. n-2
    pc = r.pf[1:-1]
    best, pbest = 0.0, np.nan
    for j in range(T.shape[1]):
        for i in range(T.shape[2]):
            col, pcol = d2[:, j, i], pc[:, j, i]
            for k in range(2, len(col) - 3):                 # centres k+1 >= 3 (below top 3)
                w = col[k:k + 4]
                if not (1e2 < pcol[k] and pcol[k + 3] < 3e4):
                    continue
                if np.all(w[:-1] * w[1:] < 0):
                    a = float(np.abs(w).min())
                    if a > best:
                        best, pbest = a, float(pcol[k + 1])
    out['osc'] = best
    out['osc_p'] = pbest
    if 'tdt_diss_rdamp' in r.m:
        h = r.v('tdt_diss_rdamp')[0] * 86400
        out['heat_mean'] = K.gmean(h, r.W)
        out['heat_max'] = float(h.max())
    out['Tg'] = (r.v('temp') * r.W[None]).sum((1, 2))
    out['pg'] = (r.pf * r.W[None]).sum((1, 2))
    return out


def observables(r):
    olr = r.v('olr')
    ins = K.gmean(r.ins, r.W)
    day = r.theta < 90.
    Wd, Wn = r.W * day, r.W * ~day
    eq = np.abs(r.lat) < 15.
    oe = (olr[eq] * r.W[eq]).sum(0) / r.W[eq].sum(0)
    u = r.v('ucomp').mean(-1)
    k, j = np.unravel_index(np.argmax(np.abs(u)), u.shape)
    lob = np.arange(0., 360., 5.)
    la = np.radians(r.lat)[:, None]
    Fp = np.array([(olr * np.maximum(np.cos(la) * np.cos(np.radians(r.lon[None, :] - L)), 0.)
                    * r.W).sum() / (np.maximum(np.cos(la) * np.cos(np.radians(r.lon[None, :] - L)),
                                               0.) * r.W).sum() for L in lob])
    return dict(olr=K.gmean(olr, r.W) / ins,
                dn=((olr * Wd).sum() / Wd.sum()) / ((olr * Wn).sum() / Wn.sum()),
                hot=K.wrap(r.lon[np.argmax(oe)] - r.lon_ss),
                amp=(Fp.max() - Fp.min()) / Fp.max(),
                peak=K.wrap(lob[np.argmax(Fp)] - r.lon_ss),
                jet=float(u[k, j]), jet_p=float(r.pf[k].mean() / 1e5),
                phase=(K.wrap(lob - r.lon_ss), Fp))


def rms_dT(a, b, pmin=None, pmax=None):
    """Mass-weighted rms of T_a - T_b on a's levels (same grid: same sigma levels)."""
    d = a.v('temp') - b.v('temp')
    dp = np.diff(a.ph, axis=0)
    m = np.ones_like(d, dtype=bool)
    if pmin is not None:
        m &= a.pf >= pmin
    if pmax is not None:
        m &= a.pf < pmax
    w = dp * a.W[None] * m
    return float(np.sqrt((d ** 2 * w).sum() / w.sum())) if w.sum() > 0 else np.nan


def obs_diff(oa, ob):
    return dict(olr=oa['olr'] - ob['olr'], dn=oa['dn'] - ob['dn'], hot=oa['hot'] - ob['hot'],
                amp=oa['amp'] - ob['amp'], peak=oa['peak'] - ob['peak'],
                jet=oa['jet'] - ob['jet'], jet_p=oa['jet_p'] - ob['jet_p'])


def fmt_obs(d):
    return (f"OLR/ins {d['olr']:+.1e}  day/night {d['dn']:+.2f}  hot spot {d['hot']:+.1f} deg  "
            f"PC amp {d['amp']:+.3f}  PC peak {d['peak']:+.0f} deg  jet {d['jet']:+.0f} m/s "
            f"(p {d['jet_p']:+.3f} bar)")


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='*')
    ap.add_argument('--nwin', type=int, default=5, help='segments in the comparison window')
    ap.add_argument('--plot', action='store_true')
    a = ap.parse_args()
    names = a.runs or [n for n in SP.RUNS if seg_dirs(n)]
    names = [n for n in names if files(n, 'atmos_10period', seg_dirs(n))]
    if not names:
        sys.exit('no sponge runs with output found in ' + DATA)
    nmax = min(len([d for d in seg_dirs(n) if os.path.exists(os.path.join(d, 'atmos_10period.nc'))])
               for n in names)
    nwin = min(a.nwin, nmax)
    print(f'window: segments {nmax - nwin + 1}-{nmax} of every run ({nwin * R.MINUTES_PER_RUN / 1440:.0f} days)')
    runs = {}
    for n in names:
        segs = [d for d in seg_dirs(n) if os.path.exists(os.path.join(d, 'atmos_10period.nc'))][:nmax]
        runs[n] = RunData(n, segs[-nwin:])

    print('\n=== U. upper atmosphere ===')
    up = {n: upper(r) for n, r in runs.items()}
    ptop = up[names[0]]['p_top']
    print('U1 max |u| [m/s] at the top 6 levels (' + ', '.join(f'{p:.0f}' for p in ptop) + ' Pa)')
    for n in names:
        u = up[n]
        line = f'  {n:18s} {SP.DESCRIPTION[n]:40s}'
        if 'usnap_max' in u:
            line += ' snap max ' + ' '.join(f'{x:5.0f}' for x in u['usnap_max'])
            line += ' | p99 ' + ' '.join(f'{x:5.0f}' for x in u['usnap_p99'])
        line += ' | mean ' + ' '.join(f'{x:5.0f}' for x in u['umean_top'])
        print(line)
    print('U2 top-level kink T1 - T2 [K]: area mean / max |.| (time mean) / max |.| (snapshots)')
    for n in names:
        u = up[n]
        print(f"  {n:18s} {u['kink_mean']:+7.1f} {u['kink_max']:7.1f} "
              f"{u.get('kink_snap_max', np.nan):7.1f}")
    print('U3 two-level oscillation, 1e2 < p < 3e4 Pa (time mean): second-difference amplitude A [K] '
          '(+-a K wiggle: A = 4a) at p [Pa]')
    for n in names:
        print(f"  {n:18s} {up[n]['osc']:6.2f} at {up[n]['osc_p']:8.0f}")
    print('U4 sponge dissipation heating at the top level [K/day]: area mean / max')
    for n in names:
        u = up[n]
        print(f"  {n:18s} {u.get('heat_mean', np.nan):9.1f} {u.get('heat_max', np.nan):9.1f}")

    print('\n=== O. observables and circulation, run - control (sp0) ===')
    obs = {n: observables(r) for n, r in runs.items()}
    if CTRL in runs:
        segs = [d for d in seg_dirs(CTRL) if os.path.exists(os.path.join(d, 'atmos_10period.nc'))][:nmax]
        if nwin >= 2:
            ra, rb = RunData(CTRL, segs[-nwin:], 'a'), RunData(CTRL, segs[-nwin:], 'b')
            print(f"  noise (sp0 1st - 2nd half): {fmt_obs(obs_diff(observables(ra), observables(rb)))}")
            print(f"     rms dT p > 0.01 bar {rms_dT(ra, rb, pmin=1e3):.2f} K, "
                  f"p < 0.01 bar {rms_dT(ra, rb, pmax=1e3):.2f} K")
        o0 = obs[CTRL]
        print(f"  control absolute: OLR/ins {o0['olr']:.4f}  day/night {o0['dn']:.2f}  hot spot "
              f"{o0['hot']:+.1f}  PC amp {o0['amp']:.3f}  PC peak {o0['peak']:+.0f}  jet {o0['jet']:+.0f} "
              f"m/s at {o0['jet_p']:.3f} bar")
        for n in names:
            if n == CTRL:
                continue
            print(f'  {n:18s} {fmt_obs(obs_diff(obs[n], o0))}')
            print(f"  {'':18s} rms dT vs sp0: p > 0.01 bar {rms_dT(runs[n], runs[CTRL], pmin=1e3):.2f} K, "
                  f"p < 0.01 bar {rms_dT(runs[n], runs[CTRL], pmax=1e3):.2f} K")
    else:
        print('  no control run (h2o_1bar_AD_sp0) output: differences skipped')

    if a.plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        cmap = plt.get_cmap('tab10')
        fig, ax = plt.subplots(1, 4, figsize=(19, 5.5))
        for i, n in enumerate(names):
            c = cmap(i)
            u, o, r = up[n], obs[n], runs[n]
            pg = u['pg'] / 1e5
            if 'umax_profile' in u:
                ax[0].plot(u['umax_profile'], pg, color=c, label=SP.DESCRIPTION[n])
            ax[1].plot(u['Tg'], pg, color=c, label=SP.DESCRIPTION[n])
            if CTRL in runs and n != CTRL:
                d = r.v('temp') - runs[CTRL].v('temp')
                ax[2].plot(np.sqrt((d ** 2 * r.W[None]).sum((1, 2))), pg, color=c,
                           label=SP.DESCRIPTION[n])
            ax[3].plot(o['phase'][0], o['phase'][1], '.', ms=3, color=c, label=SP.DESCRIPTION[n])
        for k in (0, 1, 2):
            ax[k].set_yscale('log')
            ax[k].invert_yaxis()
            ax[k].set_ylabel('p (bar)')
            ax[k].grid(alpha=0.3, which='both', lw=0.4)
        ax[0].set_xlabel('max |u| over 6-h snapshots (m/s)')
        ax[0].set_title('wind spikes')
        ax[1].set_xlabel('area-mean T (K)')
        ax[1].set_title('global-mean T (time mean)')
        ax[2].set_xlabel('area-rms T - T(sp0) per level (K)')
        ax[2].set_title('change vs control')
        ax[3].set_xlabel('observer longitude - substellar (deg)')
        ax[3].set_ylabel('disc-integrated OLR (W/m2)')
        ax[3].set_title('bolometric phase curve')
        ax[0].legend(fontsize=7)
        fig.suptitle(f'TOI-561b 1 bar adding/dda: sponge test, segments {nmax - nwin + 1}-{nmax}')
        fig.tight_layout()
        f = os.path.join(HERE, 'sponge_3d_check.png')
        fig.savefig(f, dpi=130)
        print(f'\nplot: {f}')


if __name__ == '__main__':
    main()
