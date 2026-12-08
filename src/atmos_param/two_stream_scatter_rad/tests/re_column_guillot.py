"""
Compare re_column radiative-equilibrium profiles with the Guillot (2010) Eq. 27 profile for the
same grey opacities (the 'eddington' closure, a = 3/2, b = 2, no internal heat flux):

    2 sigma T^4 = F0 [1 + (a mu / gamma)(1 - e) + (gamma / (b mu)) e],
    e = exp(-gamma tau / mu),  tau = kappa_th p / g,  gamma = kappa_v / kappa_th

F0 is the absorbed SW flux = the module's insolation. re_column uses the default insolation branch,
insolation = 0.25 * solar_constant (coszen_fixed only sets the slant path), with solar_constant =
S_STAR/2, so F0 = S_STAR/8 by default (--F0 overrides). The header's 'OLR/ins' cannot be used: re_column
hard-codes ins = S_STAR/2 and computes OLR as net TOA flux + ins, so OLR/ins = 1 in any equilibrium. kappa_th, kappa_v (planet units, as passed to re_column), mu0 and
g must match the re_column call.

Usage (in the re_column build directory):
  ./re_column dda     160 10 D.txt 0.5 1.2477e-3 5.1637e-4
  ./re_column toon89  160 10 T.txt 0.5 1.2477e-3 5.1637e-4
  ./re_column centred 160 10 C.txt 0.5 1.2477e-3 5.1637e-4
  python3 re_column_guillot.py D.txt T.txt C.txt --kth 1.2477e-3 --kv 5.1637e-4 --mu 0.5
"""
import argparse
import numpy as np

SIGMA = 5.670374419e-8
S_STAR = 4715.0 * 1361.0                                          # as in re_column.f90
F0_RE_COLUMN = 0.25 * S_STAR / 2.0                                # insolation = solar_constant / 4
GRAV_PL = 6.67e-11 * 2.24 * 5.972e24 / (1.4195 * 6.371e6) ** 2   # as in re_column.f90


def read(f):
    with open(f) as fh:
        head = fh.readline().split(':')[1].split()
    d = np.loadtxt(f)                                   # '#' header skipped
    return d[:, 0], d[:, 1], float(head[1])             # p, T, Ts


def guillot(p, kth, kv, mu, F0, g=GRAV_PL, a=1.5, b=2.0):
    gam = kv / kth
    tau = kth * p / g
    e = np.exp(-gam * tau / mu)
    return (F0 / (2 * SIGMA) * (1 + (a * mu / gam) * (1 - e) + (gam / (b * mu)) * e)) ** 0.25


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('files', nargs='+')
    ap.add_argument('--kth', type=float, default=1.2477e-3)
    ap.add_argument('--kv', type=float, default=5.1637e-4)
    ap.add_argument('--mu', type=float, default=0.5)
    ap.add_argument('--pmin', type=float, default=1.0, help='ignore levels above this pressure [Pa]')
    ap.add_argument('--F0', type=float, default=F0_RE_COLUMN, help='absorbed SW flux [W/m2]')
    a = ap.parse_args()
    print(f'Guillot Eq. 27 (eddington), kappa_th = {a.kth:.4e}, kappa_v = {a.kv:.4e}, mu = {a.mu}, '
          f'g = {GRAV_PL:.3f}')
    F0 = a.F0
    print(f'F0 = {F0:.4e} W/m2')
    print(f"{'file':14s} {'Ts [K]':>8s} {'rms dT':>8s} {'max |dT|':>9s} {'at p [bar]':>10s} "
          f"{'dT deep':>8s} {'dT top':>7s}")
    for f in a.files:
        p, T, Ts = read(f)
        m = p >= a.pmin
        d = T[m] - guillot(p[m], a.kth, a.kv, a.mu, F0)
        w = np.gradient(p[m])
        rms = np.sqrt(np.sum(w * d ** 2) / np.sum(w))
        k = np.argmax(np.abs(d))
        print(f'{f:14s} {Ts:8.1f} {rms:8.2f} {abs(d[k]):9.2f} {p[m][k] / 1e5:10.4f} '
              f'{d[-1]:8.2f} {d[0]:7.2f}')
    print('dT = re_column - Guillot; rms is mass-weighted; deep = lowest level, top = highest level used')
