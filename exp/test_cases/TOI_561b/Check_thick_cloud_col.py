"""
Analyse the Scatter_thick_cloud_col.py runs (solver comparison for optically thick cloud
layers). Run in the 'plotting' env from this folder (isca is not needed):

    python Check_thick_cloud_col.py [--data DIR] [--ref-levels 640] [--plots]

Tables
  0. Status: missing / NaN runs and equilibrium (heat storage of the final day as a
     fraction of insolation; want < 1e-4).
  1. Self-convergence: every run against the same config at the reference resolution.
       dOLR, dSWup      TOA flux error, % of insolation
       dFcld            error in the radiative flux convergence across the cloud slab
                        (F_net(p_top) - F_net(p_bot)), % of insolation
       |dT|cld          max |T - T_ref| within the cloud slab +/- a factor 2 in p (K)
       |dT|all          max |T - T_ref| over the column (K)
       osc              longest run of alternating-sign 2nd differences of T in the
                        cloud region (>= 4 means a solver zig-zag; 'osc' metric of
                        Plot_zigzag_h2o_3d) and its amplitude (K)
       order            log2(|dT|cld(L/2) / |dT|cld(L)): ~2 for the centred scheme once
                        x < 1, ~1-2 for the new solvers (source interpolation only)
  2. Configs against each other at the reference resolution (closure / stream number):
     differences from C, and cloud radiative effect (cloud - clear) per config.
Plots (--plots): per cloud case, T(p) and radiative heating (K/day) for every resolution,
one column per config, cloud slab shaded; saved as thick_cloud_<case>.png.
"""
import argparse
import glob
import os
import numpy as np
import xarray as xr

import Scatter_thick_cloud_col as M

DATA_DEFAULT = os.environ.get('GFDL_DATA', '/data/phys-pcdgroup/phys2519/Isca_data')


def load(data, name):
    paths = sorted(glob.glob(os.path.join(data, name, 'run*/atmos_daily.nc')))
    if not paths:
        return None
    ds = xr.open_dataset(paths[-1], decode_times=False).squeeze()
    return ds


def pa(x):
    """Isca writes pfull/phalf in hPa."""
    x = np.asarray(x, dtype=float)
    return x * 100.0 if np.nanmax(x) < 2.0e3 else x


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
                tdt=x['tdt_rad'].values.astype(float) * 86400.,
                frad=x['flux_rad'].values.astype(float),
                olr=float(x['olr']), swup=float(x['swup_toa']), swdn=float(x['swdn_toa']),
                storage=storage, nan=bool(np.any(~np.isfinite(T))))


def interp_lnp(p_to, p_from, y):
    return np.interp(np.log(p_to), np.log(p_from), y)


def flux_at(r, p):
    ph = r['ph'].copy()
    ph[0] = max(ph[0], 1e-3)
    return float(np.interp(np.log(p), np.log(ph), r['frad']))


def cloud_flux_conv(r):
    return flux_at(r, M.CLD_P_TOP) - flux_at(r, M.CLD_P_BOT)


def cloud_mask(p):
    return (p >= 0.5 * M.CLD_P_TOP) & (p <= 2.0 * M.CLD_P_BOT)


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=DATA_DEFAULT)
    ap.add_argument('--levels', type=int, nargs='+', default=M.LEVELS)
    ap.add_argument('--ref-levels', type=int, default=None, help='default: finest of --levels')
    ap.add_argument('--plots', action='store_true')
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

    print(f'\n1. self-convergence against L{Lref} of the same config')
    hdr = (f"{'case':7s} {'cfg':3s} {'L':>4s} {'dOLR%':>8s} {'dSWup%':>8s} {'dFcld%':>8s} "
           f"{'|dT|cld':>8s} {'|dT|all':>8s} {'osc':>4s} {'amp':>7s} {'order':>6s}")
    for case in M.CASES:
        print(hdr)
        for cfg in M.CONFIGS:
            ref = res.get((case, cfg, Lref))
            prev = None
            for L in levels:
                x = res.get((case, cfg, L))
                if x is None:
                    continue
                o, amp = osc_metric(x['T'], cloud_mask(x['p']))
                if ref is None or x['nan'] or ref['nan']:
                    print(f'{case:7s} {cfg:3s} {L:4d}   (no reference or NaN)   osc {o}')
                    continue
                Tref = interp_lnp(x['p'], ref['p'], ref['T'])
                ok = x['p'] > ref['p'][0]          # inside the reference column
                dT = np.abs(x['T'] - Tref)
                dTc = np.max(dT[ok & cloud_mask(x['p'])]) if np.any(ok & cloud_mask(x['p'])) else np.nan
                dTa = np.max(dT[ok])
                order = np.log2(prev / dTc) if (prev and dTc > 0 and L != Lref) else np.nan
                print(f'{case:7s} {cfg:3s} {L:4d} {100*(x["olr"]-ref["olr"])/F:8.3f} '
                      f'{100*(x["swup"]-ref["swup"])/F:8.3f} '
                      f'{100*(cloud_flux_conv(x)-cloud_flux_conv(ref))/F:8.3f} '
                      f'{dTc:8.2f} {dTa:8.2f} {o:4d} {amp:7.2f} {order:6.2f}')
                prev = dTc if L != Lref else prev
        print()

    print(f'2. configs at L{Lref}: difference from C, and cloud radiative effect (cloud - clear)')
    print(f"{'case':7s} {'cfg':3s} {'OLR%':>8s} {'SWup%':>8s} {'dOLR%vC':>8s} {'dSWup%vC':>8s} "
          f"{'max|dT|vC':>9s} {'CRE_LW%':>8s} {'CRE_SW%':>8s}")
    for case in M.CASES:
        c = res.get((case, 'C', Lref))
        for cfg in M.CONFIGS:
            x = res.get((case, cfg, Lref))
            clr = res.get(('clear', cfg, Lref))
            if x is None:
                continue
            dvc = (100 * (x['olr'] - c['olr']) / F, 100 * (x['swup'] - c['swup']) / F,
                   np.max(np.abs(x['T'] - c['T']))) if c is not None else (np.nan,) * 3
            cre = ((100 * (clr['olr'] - x['olr']) / F, 100 * (clr['swup'] - x['swup']) / F)
                   if clr is not None else (np.nan, np.nan))
            print(f'{case:7s} {cfg:3s} {100*x["olr"]/F:8.2f} {100*x["swup"]/F:8.2f} '
                  f'{dvc[0]:8.3f} {dvc[1]:8.3f} {dvc[2]:9.2f} {cre[0]:8.2f} {cre[1]:8.2f}')
    print('\nExpect: thin - all configs converged at every L. thick/vthick - C errors and osc >= 4')
    print('where the preflight x > 1; AD/AT errors small at every L (no oscillation), shrinking')
    print('as the T interpolation improves. Section 2 differences are closure effects, not errors.')

    if a.plots:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        cmap = plt.get_cmap('viridis')
        for case in M.CASES:
            fig, ax = plt.subplots(2, len(M.CONFIGS), figsize=(4 * len(M.CONFIGS), 8),
                                   sharey=True, squeeze=False)
            for j, cfg in enumerate(M.CONFIGS):
                for i, L in enumerate(levels):
                    x = res.get((case, cfg, L))
                    if x is None:
                        continue
                    col = cmap(i / max(1, len(levels) - 1))
                    ax[0, j].plot(x['T'], x['p'] / 1e5, '.-', ms=3, color=col, label=f'L{L}')
                    ax[1, j].plot(x['tdt'], x['p'] / 1e5, '.-', ms=3, color=col)
                for k in range(2):
                    ax[k, j].axhspan(M.CLD_P_TOP / 1e5, M.CLD_P_BOT / 1e5, color='0.85', zorder=0)
                    ax[k, j].set_yscale('log')
                ax[0, j].set_title(f'{case}: {cfg} ({"/".join(M.CONFIGS[cfg])})')
                ax[0, j].set_xlabel('T (K)')
                ax[1, j].set_xlabel('radiative heating (K/day)')
            ax[0, 0].invert_yaxis()
            ax[0, 0].set_ylabel('p (bar)')
            ax[1, 0].set_ylabel('p (bar)')
            ax[0, 0].legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(f'thick_cloud_{case}.png', dpi=130)
            print(f'wrote thick_cloud_{case}.png')


if __name__ == '__main__':
    main()
