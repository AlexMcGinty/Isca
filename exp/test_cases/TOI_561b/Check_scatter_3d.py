"""
Checks for the 3D grey-vs-scatter test (80 x 4000-min runs, atmos_10period output).
Run in the 'plotting' env from the folder containing Scatter_3d_test.py.
"""
import os, sys, types, glob
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

sys.modules.setdefault('isca', types.SimpleNamespace(
    GreyCodeBase=types.SimpleNamespace(from_directory=lambda *a, **k: None),
    DiagTable=None, Experiment=None, Namelist=None, GFDL_BASE=None))
import Scatter_3d_test as M

DATA = '/data/phys-pcdgroup/phys2519/Isca_data'
N_RUNS = M.N_RUNS
OUT_PER_RUN = M.MINUTES_PER_RUN // M.OUTPUT_MINUTES      # 10 outputs per run
FNAME = 'atmos_10period.nc'


def load(name):
    paths = sorted(glob.glob(os.path.join(DATA, M.exp_name(name), f'run*/{FNAME}')))[:N_RUNS]
    if not paths:
        raise FileNotFoundError(f'no {FNAME} for {name}')
    print(f'{name:8s}: {len(paths)}/{N_RUNS} runs found')
    return xr.open_mfdataset(paths, combine='nested', concat_dim='time',
                             data_vars='minimal', coords='minimal', compat='override',
                             decode_times=False)


def gmean(da):
    w = np.cos(np.deg2rad(da.lat))
    return da.weighted(w).mean(('lat', 'lon'))


sc = load('scatter')
gr = load('grey')
S = M.S_STAR

# Compare on the overlapping period only (one experiment may be further along)
nt = min(sc.sizes['time'], gr.sizes['time'])
sc, gr = sc.isel(time=slice(0, nt)), gr.isel(time=slice(0, nt))
t_days = (sc.time - sc.time[0]) / 1440.

# "Final state" = mean over the last run (10 x 400 min), not a single output
sc_last = sc.isel(time=slice(-OUT_PER_RUN, None)).mean('time').load()
gr_last = gr.isel(time=slice(-OUT_PER_RUN, None)).mean('time').load()
print(f'final state = mean over days {float(t_days[-OUT_PER_RUN]):.1f}-{float(t_days[-1]):.1f}')

# ---------------------------------------------------------------- 1. NaNs
print('\n1. finite fields')
for lab, ds in [('scatter', sc), ('grey', gr)]:
    bad = [v for v in ['temp', 't_surf', 'olr', 'swdn_toa'] if not bool(np.isfinite(ds[v]).all())]
    print(f'   {lab:8s}', 'OK' if not bad else f'NON-FINITE in {bad}')

# ---------------------------------------------------------------- 2. geometry
mu = sc_last.coszen
lat = np.deg2rad(sc_last.lat)
lon = np.deg2rad(sc_last.lon)
mu_pt = np.maximum(np.cos(lat) * np.cos(lon - np.pi), 0.0)   # do_closein: substellar at lon = 180

print('\n2. geometry (scatter, last run)')
print(f'   max coszen          = {float(mu.max()):.4f}   (expect ~1 near lat=0, lon=180)')
night = mu_pt == 0
print(f'   max coszen on night = {float(mu.where(night).max()):.3e}'
      '   (close-in: small > 0 just past the terminator is expected)')
print(f'   max |coszen - cos(lat)cos(lon-180)| on dayside away from terminator = '
      f'{float(abs(mu - mu_pt).where(mu_pt > 0.2).max()):.3e}   (close-in: small, ~R*/d)')
ratio = (sc_last.swdn_toa / (S * mu)).where(mu > 0.05)
print(f'   swdn_toa / (S coszen) on dayside: min {float(ratio.min()):.4f}  max {float(ratio.max()):.4f}'
      '   (expect 1 where coszen is not clipped)')

# ---------------------------------------------------------------- 3. energy input
print('\n3. global-mean TOA insolation (last run)')
for lab, x in [('scatter', sc_last), ('grey', gr_last)]:
    print(f'   {lab:8s} <swdn_toa> / (S/4) = {float(gmean(x.swdn_toa)) / (S/4):.4f}'
          '   (point source = 1; close-in ~1.037)')

# ---------------------------------------------------------------- 4. grey vs scatter
print('\n4. grey vs scatter (last run)')
for lab, x in [('scatter', sc_last), ('grey', gr_last)]:
    print(f'   {lab:8s} <OLR>/<SW in> = {float(gmean(x.olr) / gmean(x.swdn_toa)):.4f}   '
          f'<t_surf> = {float(gmean(x.t_surf)):.1f} K   max t_surf = {float(x.t_surf.max()):.1f} K')

# ---------------------------------------------------------------- 5. spin-up
print('\n5. spin-up: global means per run (every 10th run)')
ts = {}
for lab, ds in [('scatter', sc), ('grey', gr)]:
    imb = (gmean(ds.swdn_toa) - gmean(ds.olr)).load()
    tsf = gmean(ds.t_surf).load()
    umax = abs(ds.ucomp).max(('lat', 'lon', 'pfull')).load()
    ts[lab] = (imb, tsf, umax)
    per_run = lambda da: da.coarsen(time=OUT_PER_RUN, boundary='trim').mean().values
    print(f'   {lab:8s} imbalance/SWin [%]:',
          np.round(100 * per_run(imb) / per_run(gmean(ds.swdn_toa).load()), 2)[::10])
    print(f'   {lab:8s} <t_surf> [K]       :', np.round(per_run(tsf), 1)[::10])
    print(f'   {lab:8s} max|u| [m/s]       :', np.round(per_run(umax)).astype(int)[::10])
    lev = abs(ds.ucomp).isel(time=slice(-OUT_PER_RUN, None)).mean('time').max(('lat', 'lon'))
    print(f'   {lab:8s} level of max|u| (last run): {float(lev.pfull[int(np.argmax(lev.values))]):.1f} hPa')

# ---------------------------------------------------------------- figures
fig, ax = plt.subplots(2, 2, figsize=(12, 7))
mu.plot(ax=ax[0, 0], cmap='viridis'); ax[0, 0].set_title('scatter coszen')
(sc_last.swdn_toa - gr_last.swdn_toa).plot(ax=ax[0, 1], cmap='RdBu_r')
ax[0, 1].set_title('swdn_toa: scatter - grey (expect ~0)')
(sc_last.t_surf - gr_last.t_surf).plot(ax=ax[1, 0], cmap='RdBu_r')
ax[1, 0].set_title('t_surf: scatter - grey (last run)')
(sc_last.olr - gr_last.olr).plot(ax=ax[1, 1], cmap='RdBu_r')
ax[1, 1].set_title('OLR: scatter - grey (last run)')
plt.tight_layout()
plt.savefig('scatter_3d_check.png', dpi=150)

fig, ax = plt.subplots(1, 3, figsize=(14, 3.5))
for lab, (imb, tsf, umax) in ts.items():
    ax[0].plot(t_days, imb / (S / 4) * 100, label=lab)
    ax[1].plot(t_days, tsf, label=lab)
    ax[2].plot(t_days, umax, label=lab)
ax[0].axhline(0, c='k', lw=0.5)
ax[0].set(xlabel='day', ylabel='(SW in - OLR) / (S/4) [%]')
ax[1].set(xlabel='day', ylabel=r'$\langle T_s \rangle$ [K]')
ax[2].set(xlabel='day', ylabel='max |u| [m/s]')
ax[0].legend()
plt.tight_layout()
plt.savefig('scatter_3d_spinup.png', dpi=150)
plt.show()

# ---------------------------------------------------------------- misc
x = sc_last
i = int(np.argmax(x.coszen.values)); j = np.unravel_index(i, x.coszen.shape)
print('\nmax coszen at lat, lon =', float(x.lat[j[0]]), float(x.lon[j[1]]))
print('max t_surf at lon     =', float(x.lon[int(np.argmax(x.t_surf.max('lat').values))]))

print('\n6. timing: grep the run logs for the radiation clock, e.g.')
print("   grep -h 'Two-stream scatter radiation' "
      f"{os.path.join(DATA, M.exp_name('scatter'))}/run*/*.out 2>/dev/null")