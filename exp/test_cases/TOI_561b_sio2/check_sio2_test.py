"""
Checks and plots for TOI_561b_sio2_tracer_test.py.

usage: python check_sio2_test.py [run number, default = last available]

For each case it reads $GFDL_DATA/<EXP_ROOT>/<case>/runXXXX/atmos_10period.nc and
reports:
  * equilibration: global tracer column per run (should level off)
  * lookup check:  sio2_x_bottom vs the table evaluated at t_surf
  * uniform case:  max |x / X_UNIFORM - 1| over the whole atmosphere
  * day/night and vertical structure, conv-mixing on vs off
and writes sio2_test_<case>.png next to this script.
"""
import glob
import os
import sys

import numpy as np
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from TOI_561b_sio2_tracer_test import EXP_ROOT, CASES, X_UNIFORM, UNIFORM_TABLE, VAPOROCK_TABLE

DATA = os.environ['GFDL_DATA']
here = os.path.dirname(os.path.realpath(__file__))


def table_interp(table, ts):
    """Same interpolation as the Fortran (log10 x linear in 1/T, clamped)."""
    T, x = np.loadtxt(table, comments=['#', '!'], unpack=True)
    o = np.argsort(T)
    T, x = T[o], x[o]
    ts = np.clip(ts, T[0], T[-1])
    return 10 ** np.interp(-1 / ts, -1 / T, np.log10(x))


def runs_of(case):
    return sorted(glob.glob(os.path.join(DATA, EXP_ROOT, case, 'run*', 'atmos_10period.nc')))


def substellar_lon(ds):
    """Longitude of max time-mean t_surf on the equator (tidally locked)."""
    return float(ds.t_surf.mean('time').sel(lat=0, method='nearest').idxmax('lon'))


results = {}
for case in CASES:
    files = runs_of(case)
    if not files:
        print(f'{case}: no output yet')
        continue
    n = int(sys.argv[1]) if len(sys.argv) > 1 else len(files)
    ds = xr.open_dataset(files[n - 1], decode_times=False)
    tm = ds.mean('time')
    table = UNIFORM_TABLE if case == 'uniform' else VAPOROCK_TABLE

    # equilibration
    cols = [float(xr.open_dataset(f, decode_times=False).sio2_column.mean()) for f in files[:n]]
    w = np.cos(np.deg2rad(ds.lat))
    drift = abs(cols[-1] / cols[-2] - 1) if len(cols) > 1 else np.nan

    # lookup check (per-timestep vs time-mean t_surf differ, so compare instantaneous-ish)
    xb_expected = table_interp(table, ds.t_surf.values)
    lookup_err = np.nanmax(np.abs(ds.sio2_x_bottom.values / xb_expected - 1))
    lowest_ratio = (tm.sio2.isel(pfull=-1) / tm.sio2_x_bottom)

    print(f'\n=== {case}  (run {n} of {len(files)}) ===')
    print(f'column change over last run: {100 * drift:.2f}%   (aim < 1% before trusting structure)')
    print(f'x_bottom vs table(t_surf): max rel diff {lookup_err:.2e}  (time-averaged fields, small ~ OK)')
    print(f'lowest level / x_bottom: median {float(lowest_ratio.median()):.3f}')
    print(f'min sio2 {float(ds.sio2.min()):.2e}')
    if case == 'uniform':
        dev = np.abs(tm.sio2 / X_UNIFORM - 1)
        print(f'UNIFORM TEST max |x/x0-1| {float(dev.max()):.2e}, mean {float(dev.weighted(w).mean()):.2e}')
        kmax = dev.max(('lat', 'lon')).argmax().item()
        print(f'   worst level p = {float(ds.pfull[kmax]):.2f} hPa')

    lon0 = substellar_lon(ds)
    dlon = ((ds.lon - lon0 + 180) % 360) - 180
    day = np.abs(dlon) < 90
    xday = tm.sio2.where(day).weighted(w).mean(('lat', 'lon'))
    xnight = tm.sio2.where(~day).weighted(w).mean(('lat', 'lon'))
    results[case] = dict(p=ds.pfull.values, xday=xday.values, xnight=xnight.values)

    # figure: lowest-level map, equatorial lon-p section, day/night profiles, equilibration
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    eps = 1e-30
    a = ax[0, 0].pcolormesh(ds.lon, ds.lat, np.log10(tm.sio2.isel(pfull=-1) + eps), shading='auto')
    plt.colorbar(a, ax=ax[0, 0], label='log10 x (lowest level)')
    ax[0, 0].contour(ds.lon, ds.lat, tm.t_surf, colors='w', linewidths=0.6)
    ax[0, 0].set(title='lowest-level SiO2, white = t_surf', xlabel='lon', ylabel='lat')
    eq = tm.sio2.sel(lat=slice(-15, 15)).mean('lat')
    b = ax[0, 1].pcolormesh(ds.lon, ds.pfull, np.log10(eq + eps), shading='auto')
    plt.colorbar(b, ax=ax[0, 1], label='log10 x')
    ax[0, 1].set(yscale='log', title='equatorial band (|lat|<15)', xlabel='lon', ylabel='p [hPa]')
    ax[0, 1].invert_yaxis()
    ax[1, 0].semilogx(xday + eps, ds.pfull, label='dayside')
    ax[1, 0].semilogx(xnight + eps, ds.pfull, label='nightside')
    ax[1, 0].set(yscale='log', xlabel='x SiO2', ylabel='p [hPa]', title='hemispheric means')
    ax[1, 0].invert_yaxis()
    ax[1, 0].legend()
    ax[1, 1].plot(range(1, len(cols) + 1), cols, 'o-')
    ax[1, 1].set(xlabel='run', ylabel='mean sio2_column', title='equilibration')
    fig.suptitle(f'{case}, run {n}')
    fig.tight_layout()
    fig.savefig(os.path.join(here, f'sio2_test_{case}.png'), dpi=120)
    plt.close(fig)

if 'vaporock' in results and 'vaporock_noconv' in results:
    r, q = results['vaporock'], results['vaporock_noconv']
    print('\n=== effect of convective mixing (dayside mean x, conv / noconv) ===')
    for k in range(len(r['p']) - 1, -1, -4):
        print(f'p = {r["p"][k]:8.2f} hPa   ratio {r["xday"][k] / max(q["xday"][k], 1e-300):.3g}')
