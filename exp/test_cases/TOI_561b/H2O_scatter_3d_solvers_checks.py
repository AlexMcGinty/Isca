"""
Checks for H2O_scatter_3d_solvers.py: the v1.7 thick-layer solvers (adding / dda / toon89)
in 3D against the centred runs of H2O_scatter_3d.py.

  python H2O_scatter_3d_solvers_checks.py                 # every run with output
  python H2O_scatter_3d_solvers_checks.py --ps 10 --plot  # 10 bar only, + figure
Options: --upto N    use segments 1..N of every run (default: the largest N all compared runs
                     have, so runs are compared at the same model time; 0 = each run's latest)
         --nfiles N  time mean over the last N of those segments (default 1 = 4000 min)
         --trend N   spin-up window for B4 (default 10)

Groups A-D are the tests of H2O_scatter_3d_checks.py, applied to the v1.7 runs and the
centred references:
  A  exact: A1 no reflected / diffuse SW, A2 nightside, A3 slant direct beam, A6/A7 heating
     (at omega = 0, black surface the adding solver returns the direct beam only, so A3 is the
     same exact test as for the centred code)
  B  energy and spin-up (B4 heat storage < 1e-4 of insolation)
  C  physics, reported (C1 compares with the analytic HEMI RE profile: for DDA/Toon89 runs
     part of the difference is the closure, not dynamics)
  D  numerics: zig-zag, NaNs, top-level winds; D2 centred L40 vs L60
New:
  E1 v1.7 run minus its centred reference (same Ps, same levels): global OLR, day/night OLR
     ratio, hot-spot offset, peak jet, phase-curve amplitude and peak
  E2 T difference binned by angle from the substellar point at sigma 0.01, 0.1, 0.7
  E3 vertical-resolution sensitivity, L40 vs L60, for the centred solver and for adding/dda:
     global OLR difference and mass-weighted rms / max |dT| (L60 interpolated in ln p to the
     L40 levels, column by column). The thick-layer test: the adding/DDA layer solution is
     exact for any layer tau, so AD should depend much less on resolution than C where x > 1.
  E4 adding/toon89 vs adding/dda (two independent thick-layer LW solvers)
  E5 where AD and C differ: rms dT over layers with x = kappa_th dp/g > 1 vs x <= 1. At 1 bar
     (no layer has x > 1) the difference is the LW closure alone; compare its size with 10 bar.
  E6 cost: 'Two-stream scatter radiation' share of the run time, from any logs found
"""

import argparse
import glob
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
import H2O_scatter_3d as R                    # noqa: E402
import H2O_scatter_3d_solvers as S            # noqa: E402
import H2O_scatter_3d_checks as K             # noqa: E402

# Register the v1.7 runs and the centred references with the H2O checker's run table, so its
# Run class and tests work unchanged ('scatter' = two_stream_scatter_rad output).
for _n, (_ps, _nl, *_rest) in S.RUNS.items():
    R.RUNS[_n] = (_ps, _nl, 'scatter')
for _n, _v in {'h2o_1bar_scatter': (1, 40, 'scatter'), 'h2o_10bar_scatter': (10, 40, 'scatter'),
               'h2o_10bar_scatter_L60': (10, 60, 'scatter')}.items():
    R.RUNS.setdefault(_n, _v)

_files_all = K.files_of


def kappas(name):
    if name in S.RUNS:
        kth, kv, _ = S.opacities(name)
    else:
        kth, kv, _ = R.get_opacities()
    return kth, kv


def label(name):
    if name in S.RUNS:
        return f'{name} ({S.RUNS[name][2]}/{S.RUNS[name][3]})'
    return f'{name} (centred)'


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def eq_mean(r, f):
    """Equatorial (|lat| < 15) area-weighted mean of a (pfull, lat, lon) field -> (pfull, lon)."""
    eq = np.abs(r.lat) < 15.
    w = r.W[eq][None]
    return (f[:, eq] * w).sum(1) / w.sum(1)


def on_levels(a, b, f_b):
    """Field of run b interpolated in ln p to run a's full levels, column by column."""
    out = np.empty_like(a.pf)
    lpa, lpb = np.log(a.pf), np.log(b.pf)
    for j in range(a.pf.shape[1]):
        for i in range(a.pf.shape[2]):
            out[:, j, i] = np.interp(lpa[:, j, i], lpb[:, j, i], f_b[:, j, i])
    return out


def mass_rms(r, d, mask=None):
    dp = np.diff(r.ph, axis=0)
    w = dp * r.W[None]
    if mask is not None:
        w = w * mask
    return float(np.sqrt((d ** 2 * w).sum() / w.sum())) if w.sum() > 0 else np.nan


def day_night(r):
    olr = r.v('olr')
    day = r.theta < 90.
    Wd, Wn = r.W * day, r.W * ~day
    return (olr * Wd).sum() / Wd.sum(), (olr * Wn).sum() / Wn.sum()


def hotspot(r):
    olr = r.v('olr')
    eq = np.abs(r.lat) < 15.
    oe = (olr[eq] * r.W[eq]).sum(0) / r.W[eq].sum(0)
    return K.wrap(r.lon[np.argmax(oe)] - r.lon_ss)


def jet(r):
    u = r.v('ucomp').mean(-1)
    k, j = np.unravel_index(np.argmax(np.abs(u)), u.shape)
    return u[k, j], r.pf[k].mean() / 1e5


# ----------------------------------------------------------------------------
# group E
# ----------------------------------------------------------------------------
def tests_E(by):
    K.header('E. v1.7 solvers vs centred')
    rep = K.report

    # E1, E2: each v1.7 run against its centred reference
    for n in S.RUNS:
        ref = S.REFERENCE[n]
        if n not in by or ref not in by:
            continue
        a, c = by[n], by[ref]
        tag = f'{n} - C'
        ins = K.gmean(c.ins, c.W)
        rep('E1', tag, 'global OLR difference / <ins>',
            (K.gmean(a.v('olr'), a.W) - K.gmean(c.v('olr'), c.W)) / ins, fmt='{:+.2e}')
        (Oda, Ona), (Odc, Onc) = day_night(a), day_night(c)
        rep('E1', tag, 'day/night OLR ratio: v1.7 / centred', f'{Oda/Ona:.2f} / {Odc/Onc:.2f}')
        rep('E1', tag, 'dayside brightness T difference [K]',
            (Oda / K.STEFAN) ** .25 - (Odc / K.STEFAN) ** .25, fmt='{:+.1f}')
        rep('E1', tag, 'nightside brightness T difference [K]',
            (Ona / K.STEFAN) ** .25 - (Onc / K.STEFAN) ** .25, fmt='{:+.1f}')
        rep('E1', tag, 'hot-spot offset: v1.7 / centred [deg]', f'{hotspot(a):+.1f} / {hotspot(c):+.1f}')
        (ua, pa), (uc, pc) = jet(a), jet(c)
        rep('E1', tag, 'peak zonal-mean u: v1.7 / centred [m/s] (bar)',
            f'{ua:+.0f} ({pa:.2g}) / {uc:+.0f} ({pc:.2g})')
        if hasattr(a, 'phase') and hasattr(c, 'phase'):
            Fa, Fc = a.phase[1], c.phase[1]
            rep('E1', tag, 'phase-curve amplitude: v1.7 / centred',
                f'{(Fa.max()-Fa.min())/Fa.max():.3f} / {(Fc.max()-Fc.min())/Fc.max():.3f}')
            rep('E1', tag, 'phase-curve peak offset: v1.7 / centred [deg]',
                f'{K.wrap(a.phase[0][np.argmax(Fa)] - a.lon_ss):+.0f} / '
                f'{K.wrap(c.phase[0][np.argmax(Fc)] - c.lon_ss):+.0f}')
        if a.nlev == c.nlev:
            sig = (0.01, 0.1, 0.7)
            ks = {s: int(np.argmin(np.abs(a.pf[:, a.jss, a.iss] / a.ph[-1, a.jss, a.iss] - s)))
                  for s in sig}
            dT = a.v('temp') - c.v('temp')
            print(f'  E2  {tag:24s} T difference binned by angle from the substellar point [K]:')
            print(f'      {"angle":>10s}' + ''.join(f'{"sigma " + str(s):>13s}' for s in sig))
            for lo, hi in [(0, 30), (30, 60), (60, 80), (80, 100), (100, 180.1)]:
                m = (a.theta >= lo) & (a.theta < hi)
                if not m.any():
                    continue
                w = a.W * m
                row = [(dT[ks[s]] * w).sum() / w.sum() for s in sig]
                print(f'      {lo:4.0f}-{min(hi, 180):<5.0f}' + ''.join(f'{v:13.1f}' for v in row))

    # E3: resolution sensitivity per solver
    for lo, hi, what in [('h2o_10bar_scatter', 'h2o_10bar_scatter_L60', 'centred'),
                         ('h2o_10bar_AD', 'h2o_10bar_AD_L60', 'adding/dda')]:
        if lo in by and hi in by:
            a, b = by[lo], by[hi]
            ins = K.gmean(a.ins, a.W)
            d = a.v('temp') - on_levels(a, b, b.v('temp'))
            tag = f'L40 - L60 {what}'
            rep('E3', tag, 'global OLR difference / <ins>',
                (K.gmean(a.v('olr'), a.W) - K.gmean(b.v('olr'), b.W)) / ins, fmt='{:+.2e}')
            rep('E3', tag, 'mass-weighted rms dT [K]', mass_rms(a, d), fmt='{:.2f}')
            x = a.kth * np.diff(a.ph, axis=0) / R.GRAV
            rep('E3', tag, '   rms dT in layers with x > 1 [K]', mass_rms(a, d, x > 1), fmt='{:.2f}')
            rep('E3', tag, 'max |dT| below the top 3 levels [K]', float(np.abs(d[3:]).max()),
                fmt='{:.2f}')
            rep('E3', tag, 'substellar max |dT| [K]', float(np.abs(d[:, a.jss, a.iss]).max()),
                fmt='{:.2f}')

    # E4: two thick-layer LW solvers
    if 'h2o_10bar_AD' in by and 'h2o_10bar_AT' in by:
        a, t = by['h2o_10bar_AD'], by['h2o_10bar_AT']
        ins = K.gmean(a.ins, a.W)
        d = t.v('temp') - a.v('temp')
        rep('E4', 'AT - AD 10bar', 'global OLR difference / <ins>',
            (K.gmean(t.v('olr'), t.W) - K.gmean(a.v('olr'), a.W)) / ins, fmt='{:+.2e}')
        rep('E4', 'AT - AD 10bar', 'mass-weighted rms dT [K]', mass_rms(a, d), fmt='{:.2f}')
        rep('E4', 'AT - AD 10bar', 'max |dT| below the top 3 levels [K]',
            float(np.abs(d[3:]).max()), fmt='{:.2f}')

    # E5: where AD and C differ (thick vs thin layers)
    for n in ('h2o_10bar_AD', 'h2o_1bar_AD', 'h2o_10bar_AD_edd'):
        ref = S.REFERENCE[n]
        if n in by and ref in by:
            a, c = by[n], by[ref]
            d = a.v('temp') - c.v('temp')
            x = c.kth * np.diff(c.ph, axis=0) / R.GRAV
            tag = f'{n} - C'
            rep('E5', tag, f'rms dT, layers x > 1 ({(x > 1).mean()*100:.0f}% of cells) [K]',
                mass_rms(a, d, x > 1), fmt='{:.2f}')
            rep('E5', tag, 'rms dT, layers x <= 1 [K]', mass_rms(a, d, x <= 1), fmt='{:.2f}')

    # E6: cost from logs
    for n in list(S.RUNS) + ['h2o_10bar_scatter']:
        if n not in by:
            continue
        rad, tot = [], []
        for f in glob.glob(os.path.join(K.DATA, R.exp_name(n), '**', '*'), recursive=True):
            if not os.path.isfile(f) or f.endswith(('.nc', '.gz', '.tar')):
                continue
            try:
                with open(f, errors='ignore') as fh:
                    for line in fh:
                        if 'Two-stream scatter radiation' in line:
                            rad.append(float(line.split()[-8]))
                        elif 'Total runtime' in line:
                            tot.append(float(line.split()[-8]))
            except (OSError, ValueError, IndexError):
                pass
        if rad and tot:
            rep('E6', n, f'radiation share of run time ({len(rad)} segments)',
                float(np.sum(rad) / np.sum(tot)), fmt='{:.2f}')
            rep('E6', n, 'mean wall time per segment [s]', float(np.mean(tot)), fmt='{:.0f}')
        else:
            rep('E6', n, 'run-time logs', 'not found')


# ----------------------------------------------------------------------------
def plot(by, tag):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    sty = {'h2o_10bar_scatter': ('tab:blue', '-'), 'h2o_10bar_scatter_L60': ('tab:blue', ':'),
           'h2o_10bar_AD': ('tab:orange', '-'), 'h2o_10bar_AD_L60': ('tab:orange', ':'),
           'h2o_10bar_AT': ('tab:green', '--'), 'h2o_10bar_AD_edd': ('tab:red', '-'),
           'h2o_1bar_scatter': ('tab:blue', '-'), 'h2o_1bar_AD': ('tab:orange', '-')}
    fig, ax = plt.subplots(2, 3, figsize=(16, 10))
    for n, r in by.items():
        c, ls = sty.get(n, ('k', '-'))
        lw = 1.0 if r.ps_bar == 1 else 1.6
        p = r.pf / 1e5
        jas = np.unravel_index(np.argmax(r.theta), r.theta.shape)      # antistellar column
        ax[0, 0].semilogy(r.v('temp')[:, r.jss, r.iss], p[:, r.jss, r.iss], color=c, ls=ls,
                          lw=lw, label=label(n))
        ax[0, 1].semilogy(r.v('temp')[:, jas[0], jas[1]], p[:, jas[0], jas[1]], color=c, ls=ls,
                          lw=lw, label=n)
        if hasattr(r, 'phase'):
            ax[0, 2].plot(K.wrap(r.phase[0] - r.lon_ss), r.phase[1], '.', color=c, ms=3,
                          label=n)
    for a_, t in [(ax[0, 0], 'substellar column'), (ax[0, 1], 'antistellar column')]:
        a_.invert_yaxis(); a_.set_xlabel('T [K]'); a_.set_ylabel('p [bar]'); a_.set_title(t)
        a_.grid(alpha=0.3, which='both', lw=0.4)
    ax[0, 0].legend(fontsize=7)
    ax[0, 2].set_xlabel('observer lon - lon_ss [deg]'); ax[0, 2].set_ylabel('disc-mean OLR [W/m2]')
    ax[0, 2].set_title('bolometric phase curve'); ax[0, 2].legend(fontsize=7)

    def xsec(a_, A, B, title, interp=False):
        if A not in by or B not in by:
            a_.set_visible(False)
            return
        a, b = by[A], by[B]
        Tb = on_levels(a, b, b.v('temp')) if interp else b.v('temp')
        d = eq_mean(a, a.v('temp') - Tb)
        pe = eq_mean(a, a.pf) / 1e5
        lon = K.wrap(a.lon - a.lon_ss)
        o = np.argsort(lon)
        v = np.nanmax(np.abs(d))
        m = a_.pcolormesh(lon[o], pe.mean(1), d[:, o], cmap='RdBu_r', vmin=-v, vmax=v,
                          shading='auto')
        a_.set_yscale('log'); a_.invert_yaxis()
        a_.set_xlabel('lon - lon_ss [deg]'); a_.set_ylabel('p [bar]'); a_.set_title(title)
        plt.colorbar(m, ax=a_, label='K')

    xsec(ax[1, 0], 'h2o_10bar_AD', 'h2o_10bar_scatter', 'equatorial T: AD - C (10 bar, L40)')
    xsec(ax[1, 1], 'h2o_10bar_scatter', 'h2o_10bar_scatter_L60',
         'equatorial T: L40 - L60, centred', interp=True)
    xsec(ax[1, 2], 'h2o_10bar_AD', 'h2o_10bar_AD_L60', 'equatorial T: L40 - L60, adding/dda',
         interp=True)
    fig.tight_layout()
    out = os.path.join(HERE, f'check_h2o_3d_solvers_{tag}.png')
    fig.savefig(out, dpi=120)
    print(f'\nfigure: {out}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ps', type=float, nargs='*')
    ap.add_argument('--upto', type=int, default=None)
    ap.add_argument('--nfiles', type=int, default=1)
    ap.add_argument('--trend', type=int, default=10)
    ap.add_argument('--plot', action='store_true')
    a = ap.parse_args()

    names = [n for n in list(S.RUNS) + list(set(S.REFERENCE.values()))
             if a.ps is None or R.RUNS[n][0] in a.ps]
    names = list(dict.fromkeys(names))
    have = {n: len(_files_all(n)) for n in names}
    found = [n for n in names if have[n] > 0]
    if not found:
        sys.exit(f'no output under {K.DATA}/{R.EXP_ROOT} for {names}')
    upto = a.upto if a.upto is not None else min(have[n] for n in found)
    if upto > 0:
        K.files_of = lambda n: _files_all(n)[:upto]
    print('segments available: ' + ', '.join(f'{n} {have[n]}' for n in names))
    print(f'comparing at segment {upto} of each run' if upto > 0 else 'each run at its latest segment')

    runs = []
    for n in found:
        kth, kv = kappas(n)
        runs.append(K.Run(n, a.nfiles, a.trend, kth, kv))
    for r in runs:
        print(f'  {label(r.name)}: means over segments {upto - a.nfiles + 1 if upto else "last"}..'
              f'{upto or r.nfiles_total}; snapshot: '
              f'{r.snap_label or "none (H2O_scatter_3d_solvers.py --snap ...)"}')
    by = {r.name: r for r in runs}

    K.tests_A(runs, [])
    K.tests_B(runs)
    K.tests_C(runs, [])
    K.tests_D(runs)
    K.test_D2(runs)
    tests_E(by)
    if a.plot:
        plot(by, '_'.join(f'{p:g}bar' for p in sorted({r.ps_bar for r in runs})))
    nf = K.results.count('FAIL')
    print(f'\n{K.results.count("PASS")} PASS, {nf} FAIL, {K.results.count("INFO")} INFO')
    print('ALL PASS' if nf == 0 else 'SOME TESTS FAILED')


if __name__ == '__main__':
    main()
