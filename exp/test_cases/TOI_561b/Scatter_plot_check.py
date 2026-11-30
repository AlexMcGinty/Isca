"""
Check the absorbing-scattering (omega) runs against the exact solution of the
code's continuous two-stream equations. Run in the 'plotting' env from the folder
containing column_omega_test.py (isca is not needed).

Continuous equations solved by two_stream_scatter_rad (gamma = gamma' = 1, g = 0),
tau measured downward from TOA, beam F0 exp(-tau/mu):
    g1 = gamma + gamma'(1 - w) = 2 - w,   g2 = gamma - gamma'(1 - w) = w,   g+- = w/2
    dD/dtau = -(g1/2) D + (g2/2) U + (w/2)(F0/mu) exp(-tau/mu)
    dU/dtau = +(g1/2) U - (g2/2) D - (w/2)(F0/mu) exp(-tau/mu)
    D(0) = 0,  U(tau_s) = 0 (black surface)
(These reproduce the w = 1 albedos R = [tau + (1-mu)(1-e^{-tau/mu})]/(2+tau) and
Frierson's LW scheme at w = 0, which the earlier tests verified.)
Solved exactly with a matrix exponential: no discretisation error, so any
model-analytic difference is the scheme's vertical discretisation.
"""
import os, sys, types
import numpy as np
import xarray as xr
from scipy.linalg import expm

sys.modules.setdefault('isca', types.SimpleNamespace(
    ColumnCodeBase=types.SimpleNamespace(from_directory=lambda *a, **k: None),
    DiagTable=None, Experiment=None, Namelist=None, GFDL_BASE=None))
import Scatter_col_TOI_561b as M

DATA = '/data/phys-pcdgroup/phys2519/Isca_data'


def two_stream_exact(tau_s, mu, w):
    """Return (R, T_sfc, A_atm) as fractions of the incident flux (F0 = 1)."""
    if w == 0.0:                                 # no scattering: beam only (also avoids the
        E = np.exp(-tau_s / mu)                  # mu = 1 resonance, 1/mu = sqrt(1 - w))
        return 0.0, E, 1.0 - E
    g1, g2, gp = 2.0 - w, w, 0.5 * w
    A = np.array([[-g1 / 2, g2 / 2],          # y = [D, U]
                  [-g2 / 2, g1 / 2]])
    b = np.array([gp / mu, -gp / mu])           # beam source coefficient of exp(-tau/mu)
    # particular solution y_p = c exp(-tau/mu):  (-1/mu) c = A c + b
    c = np.linalg.solve(-A - np.eye(2) / mu, b)
    Phi = expm(A * tau_s)
    E = np.exp(-tau_s / mu)
    # y(tau) = Phi(tau) (y0 - c) + c E(tau);  y0 = [0, U0]
    # U(tau_s) = 0  ->  solve for U0
    # y(tau_s) = Phi @ ([0,U0] - c) + c E
    col_U0 = Phi[:, 1]
    rhs = -(Phi @ (-c) + c * E)
    U0 = rhs[1] / col_U0[1]
    y_s = Phi @ (np.array([0.0, U0]) - c) + c * E
    D_s = y_s[0]
    R = U0
    T = D_s + E                                  # diffuse + direct reaching the surface
    return R, T, 1.0 - R - T


print(f"{'run':20s} {'closure':>10s} {'R model':>8s} {'R exact':>8s} "
      f"{'T model':>8s} {'T exact':>8s} {'A model':>8s} {'A exact':>8s} {'max|dR,dT,dA|':>13s}")
worst = 0.0
for tau, mu, w in M.runs:
    f = os.path.join(DATA, M.exp_name(tau, mu, w), 'run0001/atmos_daily.nc')
    if not os.path.exists(f):
        print(f'{M.run_name(tau, mu, w):20s} no output'); continue
    ds = xr.open_dataset(f, decode_times=False).squeeze()
    x = ds.isel(time=-1)
    S = float(x.swdn_toa)
    R = float(x.swup_toa) / S
    T = float(x.swdn_sfc) / S
    # atmospheric absorption from the heating rate: sum cp/g dp tdt_solar (independent of fluxes)
    dp = np.diff(ds.phalf.values * 100.0)                 # Pa, top -> surface
    A = float(np.sum(M.CP_AIR / M.GRAV * dp * x.tdt_solar.values)) / S
    closure = R + T + A - 1.0
    Re, Te, Ae = two_stream_exact(tau, mu, w)
    err = max(abs(R - Re), abs(T - Te), abs(A - Ae))
    worst = max(worst, err)
    print(f'{M.run_name(tau, mu, w):20s} {closure:10.2e} {R:8.4f} {Re:8.4f} '
          f'{T:8.4f} {Te:8.4f} {A:8.4f} {Ae:8.4f} {err:13.2e}')

print(f'\nworst |model - exact| = {worst:.2e}')
print('Pass: closure ~1e-7 or below (float32 output); model-exact differences small,')
print('growing only with layer optical depth (largest at TAU_EXT = 10).')