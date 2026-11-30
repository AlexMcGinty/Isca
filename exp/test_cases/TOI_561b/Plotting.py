"""
Check the phase 1 (coszen_fixed) runs. Run in the 'plotting' env from the folder
containing column_mu_test.py. Only the constants/functions are imported from it,
so isca itself is not needed here.
"""
import os, sys, types
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

# import column_mu_test without needing isca installed in this env
sys.modules.setdefault('isca', types.SimpleNamespace(
    ColumnCodeBase=types.SimpleNamespace(from_directory=lambda *a, **k: None),
    DiagTable=None, Experiment=None, Namelist=None, GFDL_BASE=None))
import Scatter_col as M

DATA = '/data/phys-pcdgroup/phys2519/Isca_data'
N_RUNS = M.RUN_DAYS // M.DAYS_PER_SEGMENT


def _clean(ds):
    ds = ds.drop_vars(['lonb', 'latb'], errors='ignore')
    return ds.squeeze(['lon', 'lat'], drop=True)


def load(name):
    paths = [os.path.join(DATA, M.exp_name(name), f'run{i:04d}/atmos_daily.nc')
             for i in range(1, N_RUNS + 1)]
    paths = [p for p in paths if os.path.exists(p)]
    return xr.open_mfdataset(paths, preprocess=_clean, combine='nested', concat_dim='time',
                             data_vars='minimal', coords='minimal',
                             compat='override', join='override', decode_times=False)


ds = {name: load(name) for name in M.runs}

# ---------------------------------------------------------------- 1. regression
print('Regression (expect ~0, i.e. round-off):')
ref = ds['gray_trap'].temp.isel(time=-1)
for name in ['scatter_default', 'scatter_fix025', 'scatter_mu100']:   # mu=1 + physical opacity == Frierson
    d = ds[name].temp.isel(time=-1) - ref
    print(f'  max |{name} - gray_trap| = {float(abs(d).max()):.3e} K')
d = ds['scatter_fix025'].temp.isel(time=-1) - ds['scatter_default'].temp.isel(time=-1)
print(f'  max |scatter_fix025 - scatter_default| = {float(abs(d).max()):.3e} K')

# ---------------------------------------------------------------- 2. coszen + energy
print('\nGeometry and energy balance (final day):')
for name, run in ds.items():
    x = run.isel(time=-1)
    mu = float(x.coszen) if 'coszen' in x else np.nan
    olr_f = float(x.olr / x.swdn_toa)
    net_sfc = float(x.swdn_sfc + x.lwdn_sfc - x.lwup_sfc)
    print(f'  {name:16s} coszen = {mu:.4f}   OLR/F = {olr_f:.6f}   '
          f'net into sfc = {net_sfc:+.3e} W/m2   max|tdt_rad| = {float(abs(x.tdt_rad).max()):.1e} K/s')

# ---------------------------------------------------------------- 3. vs analytic
fig, ax = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
for name, run in ds.items():
    g = M.runs[name][3]
    t = run.temp.isel(time=-1)
    p_pa = run.pfull.values * 100.
    pb = run.pfull / 1e3
    line, = ax[0].semilogy(t, pb, label=name)
    ax[0].semilogy(M.t_re(p_pa, g), pb, '--', color=line.get_color(), lw=0.8)
    ax[1].semilogy(t - M.t_re(p_pa, g), pb, color=line.get_color(), label=name)
    print(f'  {name:16s} max |T - T_analytic| = {float(np.max(np.abs(t.values - M.t_re(p_pa, g)))):.3f} K')

ax[0].set_xlabel('T (K)  [dashed: analytic]')
ax[1].set_xlabel('T - T_analytic (K)')
ax[0].set_ylabel('p (bar)')
ax[0].invert_yaxis()
ax[0].legend(fontsize=8)
plt.tight_layout()
plt.savefig('mu_test.png', dpi=150)
plt.show()