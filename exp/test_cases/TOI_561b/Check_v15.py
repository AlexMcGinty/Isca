"""
Check the v1.6 validation runs. Run in the 'plotting' env from the folder containing
column_v16_test.py (isca is not needed).
"""
import os, sys, types, glob
import numpy as np
import xarray as xr

sys.modules.setdefault('isca', types.SimpleNamespace(
    ColumnCodeBase=types.SimpleNamespace(from_directory=lambda *a, **k: None),
    DiagTable=None, Experiment=None, Namelist=None, GFDL_BASE=None))
import Column_v15_test as M

DATA = '/data/phys-pcdgroup/phys2519/Isca_data'


def albedo_book(tau, mu, gamma, ghat=0.0):
    """Pierrehumbert Eq. 5.36 / 5.37: conservative scattering, black surface."""
    beta = 1 - np.exp(-tau / mu)
    gt = (1 - ghat) * gamma * tau
    return ((0.5 - gamma * mu) * beta + gt) / (1 + gt)


def albedo_book_delta(tau, mu, gamma, g_asym, ghat_factor):
    """Eq. 5.37 after delta-Eddington scaling (omega = 1): tau' = (1 - g^2) tau,
    g' = g/(1+g), ghat' = ghat_factor g'; the code also attenuates the beam with tau'."""
    f = g_asym ** 2
    tau_p = (1 - f) * tau
    ghat_p = ghat_factor * g_asym / (1 + g_asym)
    return albedo_book(tau_p, mu, gamma, ghat_p)


def last(name):
    paths = sorted(glob.glob(os.path.join(DATA, M.exp_name(name), 'run*/atmos_daily.nc')))
    if not paths:
        return None
    return xr.open_dataset(paths[-1], decode_times=False).squeeze().isel(time=-1)


# ------------------------------------------------------------ A, B, C: albedo
print(f"{'run':30s} {'closure':>10s} {'R model':>8s} {'R ref':>8s} {'diff':>8s}")
for name, r in M.runs.items():
    if r['group'] == 'D':
        continue
    x = last(name)
    if x is None:
        print(f'{name:30s} no output'); continue
    S = float(x.swdn_toa)
    R = float(x.swup_toa) / S
    T = float(x.swdn_sfc) / S
    closure = R + T - 1.0                      # omega = 1: no atmospheric absorption
    if r.get('delta'):
        Rb = albedo_book_delta(r['tau'], r['mu'], r['gamma'], r['g_asym'], r['ghat_factor'])
    else:
        Rb = albedo_book(r['tau'], r['mu'], r['gamma'], r['ghat'])
    print(f'{name:30s} {closure:10.1e} {R:8.4f} {Rb:8.4f} {R - Rb:+8.4f}')

print('\nExpect: closure ~1e-8 (float32 output); A = 0.3333; all others within ~1e-3 of the')
print('reference (Eq. 5.36/5.37; delta runs use Eq. 5.37 with tau\', g\'), matching v1.5 for A-D.')
print('E_cloud_swedd_lwhemi_nods = 0.203 and _ds = 0.211 (Eddington SW, independent of LW closure).')

# ------------------------------------------------------------ D: clear sky
print('\nClear-sky RE (legacy vs hemi, LW opacity halved):')
xl, xh, xe = last('D_clear_legacy'), last('D_clear_hemi'), last('E_clear_swedd_lwhemi')
if xl is None or xh is None or xe is None:
    print('  missing output')
else:
    for lab, x in [('legacy', xl), ('hemi', xh), ('swEdd/lwHemi', xe)]:
        print(f'  {lab:13s} OLR/F = {float(x.olr / x.swdn_toa):.6f}   max|tdt_rad| = {float(abs(x.tdt_rad).max()):.1e} K/s')
    print(f'  max |T_hemi - T_legacy|          = {float(abs(xh.temp - xl.temp).max()):.3e} K   (expect 0)')
    print(f'  max |T_swEdd/lwHemi - T_hemi|    = {float(abs(xe.temp - xh.temp).max()):.3e} K   (expect 0: no SW scattering)')

print('\nLogs: grep "gamma+ < 0" and "ghat >= 1" in the run logs. gamma+ NOTE expected only in')
print('C_cloud_*_nods runs; no ghat NOTE anywhere; the start-up lines show each run\'s SW/LW closures.')