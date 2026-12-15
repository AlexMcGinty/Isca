"""
Compare re_column profiles (real two_stream_scatter_rad, multi-band SW/LW from an &re_column_nml
file) with the exact pure-absorption radiative equilibrium for the same bands (E3/E4 fluxes, as in
the fitting notebook fit_kth_multiband.ipynb / Guillot_fits.ipynb), and optionally with AGNI.

The difference to 'exact' is what the GCM's two-stream LW solver + vertical grid add to the fit error;
the difference to AGNI is the total error of the band model in the real module.

Usage (in the re_column build directory):
  ./re_column dda    160 10 D10.txt 0.667 1.2477e-3 5.1637e-4 joint.nml
  ./re_column toon89 160 10 T10.txt 0.667 1.2477e-3 5.1637e-4 joint.nml
  python3 re_column_bands.py joint.nml D10.txt T10.txt --mu 0.667 [--agni TOI_561b_Ps_10_...nc] [--pmin 50]
"""
import argparse
import re
import numpy as np
from scipy.special import exp1

SIG = 5.670374419e-8
GRAV_PL = 6.67e-11 * 2.24 * 5.972e24 / (1.4195 * 6.371e6) ** 2     # as in re_column.f90
S_STAR = 4715.0 * 1361.0


def read_nml(path):
    # minimal reader for the &re_column_nml group (numbers and comma lists only)
    txt = re.sub(r'!.*', '', open(path).read())
    txt = txt[txt.lower().index('&re_column_nml') + len('&re_column_nml'):]
    txt = txt[:txt.index('/')]
    out = {}
    for key, val in re.findall(r'(\w+)\s*=\s*([^=]*?)(?=,?\s*\w+\s*=|$)', txt, flags=re.S):
        nums = [float(v.replace('d', 'e').replace('D', 'e')) for v in re.split(r'[,\s]+', val.strip(' ,\n')) if v]
        out[key.lower()] = nums if len(nums) > 1 else nums[0]
    o = dict(f_abs=out.get('f_abs', S_STAR / 8))
    nsw, nlw = int(out.get('n_sw_bands', 1)), int(out.get('n_lw_bands', 1))
    o['f_sw'] = np.atleast_1d(out.get('sw_band_frac', [1.0]))[:nsw]
    o['k_sw'] = np.atleast_1d(out.get('sw_abs_a_band', [np.nan]))[:nsw]
    o['f_lw'] = np.atleast_1d(out.get('lw_band_frac', [1.0]))[:nlw]
    o['k_lw'] = np.atleast_1d(out.get('lw_abs_a_band', [np.nan]))[:nlw]
    return o


def read_col(f):
    with open(f) as fh:
        head = fh.readline().split(':')[1].split()
    d = np.loadtxt(f)
    return d[:, 0], d[:, 1], float(head[1]), float(head[3])            # p, T, Ts, residual


def En(x):
    x = np.asarray(x, float)
    pos = x > 0
    xs = np.where(pos, x, 1.0)
    e = np.exp(-x)
    e2 = e - np.where(pos, xs * exp1(xs), 0.0)
    e3 = 0.5 * (e - x * e2)
    e4 = (e - x * e3) / 3.0
    return e2, e3, e4


def solve_re(ph, pf, g, mu, F0, Fint, f_sw, k_sw, beta, k_lw):
    # exact pure-absorption RE, layer-mean-preserving linear source (copy of the notebook solver)
    n = len(ph) - 1
    sw_abs, sw_sfc = np.zeros(n), 0.0
    for f, k in zip(f_sw, k_sw):
        Fb = f * F0 * np.exp(-k * ph / (g * mu)); sw_abs += Fb[:-1] - Fb[1:]; sw_sfc += Fb[-1]
    I = np.arange(n + 1)[:, None]; J = np.arange(n)[None, :]
    below = J >= I
    A = np.zeros((n + 1, n + 1))
    for bt, k in zip(beta, k_lw):
        tau = k * ph / g
        ti, ta, tb = tau[:, None], tau[None, :-1], tau[None, 1:]
        D = tb - ta
        thin = D < 1e-6
        Ds = np.where(thin, 1.0, D)
        _, e3a, e4a = En(np.where(below, ta - ti, 0)); _, e3b, e4b = En(np.where(below, tb - ti, 0))
        G = np.where(thin, 0.5 * (e3a - e3b), (e4a - e4b) / Ds - e3b)
        up_top = 2 * (e3a - e3b - G); up_bot = 2 * G
        _, e3n, e4n = En(np.where(~below, ti - tb, 0)); _, e3f, e4f = En(np.where(~below, ti - ta, 0))
        H = np.where(thin, 0.5 * (e3n - e3f), (e4n - e4f) / Ds - e3f)
        dn_bot = 2 * (e3n - e3f - H); dn_top = 2 * H
        Ctop = np.where(below, up_top, -dn_top)
        Cbot = np.where(below, up_bot, -dn_bot)
        tc = k * pf / g
        S = np.zeros((n, n))
        S[np.arange(1, n - 1), np.arange(2, n)] = 1 / (tc[2:] - tc[:-2])
        S[np.arange(1, n - 1), np.arange(0, n - 2)] = -1 / (tc[2:] - tc[:-2])
        S[0, 1], S[0, 0] = 1 / (tc[1] - tc[0]), -1 / (tc[1] - tc[0])
        S[n - 1, n - 1], S[n - 1, n - 2] = 1 / (tc[n - 1] - tc[n - 2]), -1 / (tc[n - 1] - tc[n - 2])
        Lx = (Ctop + Cbot) + ((Cbot - Ctop) * 0.5 * D) @ S
        _, e3s, _ = En(tau[-1] - tau)
        Fn = bt * np.c_[Lx, 2 * e3s]
        A[:n] += Fn[1:] - Fn[:-1]; A[n] += Fn[n]
    x = np.linalg.solve(A, np.r_[-sw_abs, sw_sfc + Fint])
    return (x[:-1] / SIG) ** 0.25, (x[-1] / SIG) ** 0.25


def exact_profile(o, ptop, ps, mu, n=400):
    ph = np.r_[0.0, np.logspace(np.log10(ptop), np.log10(ps), n)]
    pf = np.r_[0.5 * ph[1], np.sqrt(ph[1:-1] * ph[2:])]
    T, Ts = solve_re(ph, pf, GRAV_PL, mu, o['f_abs'], 0.0, o['f_sw'], o['k_sw'], o['f_lw'], o['k_lw'])
    return pf, T, Ts


def read_agni(path):
    import netCDF4
    with netCDF4.Dataset(path) as d:
        p, T = np.asarray(d['p'][:], float), np.asarray(d['tmp'][:], float)
    o = np.argsort(p)
    return p[o], T[o]


def stats(p, T, pr, Tr, pmin):
    m = (p >= pmin) & (p >= pr.min()) & (p <= pr.max())
    d = T[m] - np.interp(np.log(p[m]), np.log(pr), Tr)
    i = np.argmax(np.abs(d))
    return np.sqrt(np.mean(d ** 2)), d[i], p[m][i]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('nml')
    ap.add_argument('files', nargs='+')
    ap.add_argument('--mu', type=float, default=0.5)
    ap.add_argument('--pmin', type=float, default=50.0, help='ignore levels above this pressure [Pa]')
    ap.add_argument('--agni', nargs='*', default=[], help='AGNI .nc files (matched to columns by surface pressure)')
    a = ap.parse_args()
    o = read_nml(a.nml)
    print(f'F_abs = {o["f_abs"]:.4e} W/m2, mu = {a.mu}, g = {GRAV_PL:.3f}')
    print('SW: ' + ', '.join(f'{f:.4f}@{k:.3e}' for f, k in zip(o['f_sw'], o['k_sw'])))
    print('LW: ' + ', '.join(f'{f:.4f}@{k:.3e}' for f, k in zip(o['f_lw'], o['k_lw'])))
    agni = {}
    for f in a.agni:
        p, T = read_agni(f)
        agni[round(np.log10(p.max()), 1)] = (f, p, T)
    print(f'p >= {a.pmin:g} Pa; dT = column - reference: rms / max (at p [hPa])')
    print(f"{'file':22s} {'res':>8s} {'Ts':>8s} {'Ts exact':>8s} {'vs exact':>24s} {'vs AGNI':>24s} "
          f"{'fit/AGNI':>9s} {'(AGNI p)':>9s}")
    if agni:
        print("  fit/AGNI: exact RE with these bands vs AGNI on the same Isca levels (the fit's own error);"
              " (AGNI p): same on AGNI's levels, as weighted in the fitting notebook")
    for f in a.files:
        p, T, Ts, res = read_col(f)
        ps = p[-1] + 0.5 * (p[-1] - p[-2])                              # approximate; only for the grid
        ps = 10 ** round(np.log10(ps), 1)
        pe, Te, Tse = exact_profile(o, p[0], ps, a.mu)
        r, mx, pm = stats(p, T, pe, Te, a.pmin)
        s_ex = f'{r:6.1f} / {mx:+7.1f} ({pm/100:7.3g})'
        s_ag = s_ea = s_ln = ''
        key = round(np.log10(ps), 1)
        if key in agni:
            _, pa, Ta = agni[key]
            r2, mx2, pm2 = stats(p, T, pa, Ta, a.pmin)
            s_ag = f'{r2:6.1f} / {mx2:+7.1f} ({pm2/100:7.3g})'
            # the fit itself (exact RE with these bands) on the same Isca levels: what the module adds
            # is the difference between this and 'vs AGNI'
            Tex = np.interp(np.log(p), np.log(pe), Te)
            r3, _, _ = stats(p, Tex, pa, Ta, a.pmin)
            s_ea = f'{r3:6.1f}'
            # the fit on AGNI's own levels (as in the fitting notebook, which also drops convective layers)
            r4, _, _ = stats(pa, np.interp(np.log(pa), np.log(pe), Te), pa, Ta, max(a.pmin, pe[0]))
            s_ln = f'{r4:6.1f}'
        print(f'{f:22s} {res:8.1e} {Ts:8.1f} {Tse:8.1f} {s_ex:>24s} {s_ag:>24s} {s_ea:>9s} {s_ln:>9s}')
