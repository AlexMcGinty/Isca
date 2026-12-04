"""
Analyse the Scatter_thick_cloud_col.py runs (solver comparison for optically thick cloud
layers). Run in the 'plotting' env from this folder (isca is not needed):

    python Check_thick_cloud_col.py [--data DIR] [--ref-levels 640] [--outdir DIR] [--no-plots]

Tables
  0. Status: missing / NaN runs and equilibrium (heat storage of the final day as a
     fraction of insolation; want < 1e-4; the daily output resolves ~1e-8).
  1. Self-convergence: every run against the same config at the reference resolution.
       dOLR, dSWup   TOA flux error, % of insolation (the clean solver-error measure)
       dSWcld        error in the SW absorbed by the cloud, % of insolation: net upward
                     SW (flux_sw, direct included) at the first half level at or below
                     the slab base minus at the last half level at or above the slab top,
                     i.e. absorption in every layer that holds cloud. Exact half-level
                     fluxes: interpolating to the slab edges inside a partly cloudy layer
                     misplaces the absorption (with tau_sw = 200 nearly all the SW goes
                     into the cloudy part of the top edge layer). The bracket also holds
                     up to one layer of clear gas at each edge (gas SW absorption there
                     <~0.5% of insolation at 40 levels). (In radiative equilibrium the
                     NET flux convergence is zero everywhere, so SW is used; the LW
                     cooling balances it.)
       |dT|in        max |T - T_ref| in layers lying wholly inside the slab (K)
       |dT|out       max |T - T_ref| outside the slab (K)
                     Both leave out the layers straddling a slab edge and their
                     neighbours: there T has a near-step that a partly cloudy layer
                     cannot resolve, so the error there measures edge resolution, not
                     the solver.
       osc           longest run of alternating-sign 2nd differences of T in the cloud
                     region, edge layers excluded (>= 4: zig-zag), and its amplitude (K)
       order         log2(|dSWup|(L/2) / |dSWup|(L)): ~2 for the centred scheme once
                     x < 1, ~0 while x > 1
  2. Configs against each other at the reference resolution (closure / stream number):
     differences from C, and cloud radiative effect (cloud - clear) per config.

Plots (default; --no-plots to skip), written to --outdir:
  thick_cloud_<case>.png    rows: T(p), SW heating tdt_solar (K/day, symmetric log axis;
                            balanced by LW cooling in RE; negative = solver failure), T - T_ref; one column per config; lines per
                            resolution; slab shaded
  thick_cloud_convergence.png   |dSWup| and |dOLR| vs levels, per case and config
  thick_cloud_configs.png   T(p) of the configs at the reference resolution, per case
"""
import argparse
import glob
import os
import numpy as np
import xarray as xr

import Scatter_thick_cloud_col as M

DATA_DEFAULT = os.environ.get('GFDL_DATA', '/data/phys-pcdgroup/phys2519/Isca_data')
COLORS = {'C': 'tab:blue', 'AD': 'tab:orange', 'AT': 'tab:green'}
STYLE = {'C': ('o', '-'), 'AD': ('s', '-'), 'AT': ('^', '--')}   # AD and AT often overlap


def load(data, name):
    paths = sorted(glob.glob(os.path.join(data, name, 'run*/atmos_daily.nc')))
    if not paths:
        return None
    return xr.open_dataset(paths[-1], decode_times=False).squeeze()


def pa(x):
    """Isca writes pfull/phalf in hPa."""
    x = np.asarray(x, dtype=float)
    return x * 100.0 if np.nanmax(x) < 2.0e3 else x


def field(x, name, n):
    return x[name].values.astype(float) if name in x else np.full(n, np.nan)


def final(ds):
    """Final daily-mean record plus the day-to-day temperature change for the storage check."""
    x = ds.isel(time=-1)
    p = pa(ds['pfull'].values)
    ph = pa(ds['phalf'].values)
    T = x['temp'].values.astype(float)
    if ds.sizes.get('time', 1) > 1:
        dT = T - ds['temp'].isel(time=-2).values.astype(float)
        storage = M.CP_AIR / M.GRAV * np.sum(dT / 86400. * np.diff(ph)) / M.F_DAY
    else:
        storage = np.nan
    return dict(p=p, ph=ph, T=T,
                tdt_sw=field(x, 'tdt_solar', p.size) * 86400.,
                fsw=field(x, 'flux_sw', ph.size),
                olr=float(x['olr']), swup=float(x['swup_toa']),
                storage=storage, nan=bool(np.any(~np.isfinite(T))))


def interp_lnp(p_to, p_from, y):
    return np.interp(np.log(p_to), np.log(p_from), y)


def flux_at(r, f, p):
    ph = r['ph'].copy()
    ph[0] = max(ph[0], 1e-3)
    return float(np.interp(np.log(p), np.log(ph), f))


def cloud_sw_abs(r):
    """SW absorbed in the layers holding cloud (W/m2): net upward SW at the first half
    level at or below the slab base minus at the last half level at or above the top."""
    ph = r['ph']
    kt = int(np.searchsorted(ph, M.CLD_P_TOP, side='right')) - 1   # ph[kt] <= p_top
    kb = int(np.searchsorted(ph, M.CLD_P_BOT, side='left'))        # ph[kb] >= p_bot
    kb = min(kb, ph.size - 1)
    return float(r['fsw'][kb] - r['fsw'][max(kt, 0)])


def masks(r):
    """Layer masks: inside the slab, outside, and edge (straddling an edge, +/- 1 layer)."""
    ph = r['ph']
    n = ph.size - 1
    edge = np.zeros(n, bool)
    for pe in (M.CLD_P_TOP, M.CLD_P_BOT):
        k = np.searchsorted(ph, pe) - 1           # layer containing the edge
        edge[max(k - 1, 0):min(k + 2, n)] = True
    inside = (ph[:-1] >= M.CLD_P_TOP) & (ph[1:] <= M.CLD_P_BOT) & ~edge
    outside = ~inside & ~edge & ((ph[1:] <= M.CLD_P_TOP) | (ph[:-1] >= M.CLD_P_BOT))
    region = (r['p'] >= 0.5 * M.CLD_P_TOP) & (r['p'] <= 2.0 * M.CLD_P_BOT) & ~edge
    return inside, outside, edge, region


def osc_metric(T, mask):
    """Longest run of alternating-sign second differences inside the mask, and the
    largest |second difference| within such runs of length >= 4 (K)."""
    d2 = T[2:] - 2 * T[1:-1] + T[:-2]
    m = mask[1:-1]
    best, run, amp, cur = 0, 0, 0.0, []
    for k in range(len(d2)):
        if m[k] and k > 0 and m[k - 1] and d2[k] * d2[k - 1] < 0:
            run += 1
            cur.append(abs(d2[k]))
        else:
            run = 1 if m[k] else 0
            cur = [abs(d2[k])] if m[k] else []
        if run > best:
            best = run
            if run >= 4:
                amp = max(cur)
    return best, amp


def maxabs(a, m):
    return float(np.max(np.abs(a[m]))) if np.any(m) else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=DATA_DEFAULT)
    ap.add_argument('--levels', type=int, nargs='+', default=M.LEVELS)
    ap.add_argument('--ref-levels', type=int, default=None, help='default: finest of --levels')
    ap.add_argument('--outdir', default='.', help='where the plots go')
    ap.add_argument('--no-plots', action='store_true')
    a = ap.parse_args()
    levels = sorted(a.levels)
    Lref = a.ref_levels or levels[-1]
    F = M.F_DAY

    res = {}
    print('0. status (storage = heat storage of the final day / insolation; want < 1e-4)')
    for name, r in M.all_runs(levels).items():
        ds = load(a.data, name)
        if ds is None:
            print(f'   {name:36s} missing')
            continue
        x = final(ds)
        res[(r['case'], r['config'], r['L'])] = x
        flag = 'NaN' if x['nan'] else ('not in equilibrium' if abs(x['storage']) > 1e-4 else 'ok')
        print(f'   {name:36s} storage {x["storage"]:+.1e}  {flag}')

    err = {}   # (case, cfg, L) -> dict of errors, for the convergence plot
    print(f'\n1. self-convergence against L{Lref} of the same config (fluxes in % of insolation)')
    hdr = (f"{'case':7s} {'cfg':3s} {'L':>4s} {'dOLR%':>8s} {'dSWup%':>8s} {'dSWcld%':>8s} "
           f"{'|dT|in':>7s} {'|dT|out':>7s} {'osc':>4s} {'amp':>7s} {'order':>6s}")
    for case in M.CASES:
        print(hdr)
        for cfg in M.CONFIGS:
            ref = res.get((case, cfg, Lref))
            prev = None
            for L in levels:
                x = res.get((case, cfg, L))
                if x is None:
                    continue
                inside, outside, edge, region = masks(x)
                o, amp = osc_metric(x['T'], region)
                if ref is None or x['nan'] or ref['nan']:
                    print(f'{case:7s} {cfg:3s} {L:4d}   (no reference or NaN)   osc {o}')
                    continue
                ok = x['p'] > ref['p'][0]
                dT = x['T'] - interp_lnp(x['p'], ref['p'], ref['T'])
                e = dict(olr=100 * (x['olr'] - ref['olr']) / F,
                         swup=100 * (x['swup'] - ref['swup']) / F,
                         swcld=100 * (cloud_sw_abs(x) - cloud_sw_abs(ref)) / F,
                         tin=maxabs(dT, ok & inside), tout=maxabs(dT, ok & outside))
                err[(case, cfg, L)] = e
                order = (np.log2(abs(prev) / abs(e['swup']))
                         if (prev and e['swup'] != 0 and L != Lref) else np.nan)
                print(f"{case:7s} {cfg:3s} {L:4d} {e['olr']:8.3f} {e['swup']:8.3f} {e['swcld']:8.3f} "
                      f"{e['tin']:7.1f} {e['tout']:7.1f} {o:4d} {amp:7.1f} {order:6.2f}")
                if L != Lref:
                    prev = e['swup']
        print()

    print(f'2. configs at L{Lref}: difference from C, and cloud radiative effect (cloud - clear)')
    print(f"{'case':7s} {'cfg':3s} {'OLR%':>8s} {'SWup%':>8s} {'SWcld%':>8s} {'dOLR%vC':>8s} "
          f"{'dSWup%vC':>8s} {'max|dT|vC':>9s} {'CRE_LW%':>8s} {'CRE_SW%':>8s}")
    for case in M.CASES:
        c = res.get((case, 'C', Lref))
        for cfg in M.CONFIGS:
            x = res.get((case, cfg, Lref))
            clr = res.get(('clear', cfg, Lref))
            if x is None:
                continue
            dvc = ((100 * (x['olr'] - c['olr']) / F, 100 * (x['swup'] - c['swup']) / F,
                    np.max(np.abs(x['T'] - c['T']))) if c is not None else (np.nan,) * 3)
            cre = ((100 * (clr['olr'] - x['olr']) / F, 100 * (clr['swup'] - x['swup']) / F)
                   if clr is not None else (np.nan, np.nan))
            print(f"{case:7s} {cfg:3s} {100*x['olr']/F:8.2f} {100*x['swup']/F:8.2f} "
                  f"{100*cloud_sw_abs(x)/F:8.2f} {dvc[0]:8.3f} {dvc[1]:8.3f} {dvc[2]:9.2f} "
                  f"{cre[0]:8.2f} {cre[1]:8.2f}")
    print('\nSection 1 is solver error (each config against itself); section 2 differences at')
    print('the reference resolution are mostly closure (C: hemi LW / Eddington SW two-stream;')
    print('AD/AT: angular integration), plus any remaining error of the C reference (x > 0.5).')

    if not a.no_plots:
        make_plots(res, err, levels, Lref, a.outdir)


def shade(ax, r=None):
    ax.axhspan(M.CLD_P_TOP / 1e5, M.CLD_P_BOT / 1e5, color='0.88', zorder=0)


def make_plots(res, err, levels, Lref, outdir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    os.makedirs(outdir, exist_ok=True)
    cmap = plt.get_cmap('viridis')
    cfgs = list(M.CONFIGS)
    written = []

    # per case: T, SW heating, T - T_ref
    for case in M.CASES:
        fig, ax = plt.subplots(3, len(cfgs), figsize=(4.2 * len(cfgs), 11), sharey=True,
                               squeeze=False)
        pmin = np.inf
        for j, cfg in enumerate(cfgs):
            ref = res.get((case, cfg, Lref))
            for i, L in enumerate(levels):
                x = res.get((case, cfg, L))
                if x is None:
                    continue
                pb = x['p'] / 1e5
                pmin = min(pmin, pb[0])
                col = cmap(i / max(1, len(levels) - 1))
                kw = dict(color=col, lw=1.2 if L != Lref else 2.0, marker='.', ms=3, label=f'L{L}')
                ax[0, j].plot(x['T'], pb, **kw)
                ax[1, j].plot(x['tdt_sw'], pb, **kw)
                if ref is not None and L != Lref:
                    dT = x['T'] - interp_lnp(x['p'], ref['p'], ref['T'])
                    ax[2, j].plot(dT, pb, **kw)
            for k in range(3):
                shade(ax[k, j])
                ax[k, j].set_yscale('log')
                ax[k, j].grid(alpha=0.3, which='both', lw=0.4)
            ax[2, j].axvline(0, color='k', lw=0.6)
            # SW heating spans ~0 to ~1e6 K/day (tau_sw = 200 absorbs in a few hPa) and the
            # centred solver can go negative there: symmetric log axis shows both
            ax[1, j].set_xscale('symlog', linthresh=10.0)
            ax[1, j].axvline(0, color='k', lw=0.6)
            ax[0, j].set_title(f'{case}: {cfg} ({"/".join(M.CONFIGS[cfg])})')
            ax[0, j].set_xlabel('T (K)')
            ax[1, j].set_xlabel('SW heating (K/day, symlog)')
            ax[2, j].set_xlabel(f'T - T(L{Lref}) (K)')
        if not np.isfinite(pmin):
            plt.close(fig)
            continue
        ax[0, 0].set_ylim(M.PS_PA / 1e5, pmin)          # shared y: surface at the bottom
        for k in range(3):
            ax[k, 0].set_ylabel('p (bar)')
        ax[0, 0].legend(fontsize=8, loc='lower left')
        fig.suptitle(f'TOI-561b column, {case} cloud (shaded): resolution dependence per solver',
                     y=0.995)
        fig.tight_layout()
        f = os.path.join(outdir, f'thick_cloud_{case}.png')
        fig.savefig(f, dpi=130)
        plt.close(fig)
        written.append(f)

    # convergence of the TOA fluxes
    fig, ax = plt.subplots(2, len(M.CASES), figsize=(4.2 * len(M.CASES), 7.5), squeeze=False)
    for j, case in enumerate(M.CASES):
        for k, (key, lab) in enumerate([('swup', '|reflected SW error|'), ('olr', '|OLR error|')]):
            for cfg in cfgs:
                Ls = [L for L in levels if L != Lref and (case, cfg, L) in err]
                v = [max(abs(err[(case, cfg, L)][key]), 1e-6) for L in Ls]
                if Ls:
                    mk, ls = STYLE.get(cfg, ('o', '-'))
                    ax[k, j].loglog(Ls, v, marker=mk, ls=ls, color=COLORS.get(cfg), label=cfg,
                                    mfc='none' if cfg == 'AT' else None)
            Ls = np.array([L for L in levels if L != Lref], float)
            if Ls.size:
                ax[k, j].loglog(Ls, 1.0 * (Ls[0] / Ls) ** 2, 'k:', lw=0.8, label='slope -2')
            ax[k, j].set_title(f'{case}: {lab}')
            ax[k, j].set_xlabel('levels')
            ax[k, j].set_ylabel(f'% of insolation (vs L{Lref})')
            ax[k, j].grid(alpha=0.3, which='both', lw=0.4)
            ax[k, j].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax[k, j].set_xticks(Ls)
            ax[k, j].set_xticklabels([str(int(L)) for L in Ls])
    ax[0, 0].legend(fontsize=8)
    fig.tight_layout()
    f = os.path.join(outdir, 'thick_cloud_convergence.png')
    fig.savefig(f, dpi=130)
    plt.close(fig)
    written.append(f)

    # configs against each other at the reference resolution
    cases = list(M.CASES) + ['clear']
    fig, ax = plt.subplots(1, len(cases), figsize=(3.8 * len(cases), 5), sharey=True, squeeze=False)
    pmin = np.inf
    for j, case in enumerate(cases):
        for cfg in cfgs:
            x = res.get((case, cfg, Lref))
            if x is None:
                continue
            pmin = min(pmin, x['p'][0] / 1e5)
            ax[0, j].plot(x['T'], x['p'] / 1e5, color=COLORS.get(cfg), ls=STYLE[cfg][1], label=cfg)
        if case != 'clear':
            shade(ax[0, j])
        ax[0, j].set_yscale('log')
        ax[0, j].set_title(f'{case}, L{Lref}')
        ax[0, j].set_xlabel('T (K)')
        ax[0, j].grid(alpha=0.3, which='both', lw=0.4)
    if np.isfinite(pmin):
        ax[0, 0].set_ylim(M.PS_PA / 1e5, pmin)
    ax[0, 0].set_ylabel('p (bar)')
    ax[0, 0].legend(fontsize=8)
    fig.tight_layout()
    f = os.path.join(outdir, 'thick_cloud_configs.png')
    fig.savefig(f, dpi=130)
    plt.close(fig)
    written.append(f)

    print('\nplots:')
    for f in written:
        print('  ', os.path.abspath(f))


if __name__ == '__main__':
    main()
