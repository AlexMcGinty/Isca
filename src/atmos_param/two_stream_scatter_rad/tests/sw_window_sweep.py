"""
Stage A of the two-band SW test (Dec 15): does a visible window in the H2O opacity raise the
Bond albedo, with Rayleigh scattering and/or a cloud deck?

SW transfer on a fixed atmosphere is linear in the incident flux, so a two-band atmosphere's
fluxes and heating are exactly the flux-weighted sum of two one-band calls:

    A_2band = f_vis A(kappa_vis, tauR, tau_c) + (1 - f_vis) A(kappa_nir, tauR * r_R, tau_c * c_nir)

Each one-band call is sw_window_column (the real two_stream_scatter_rad, adding solver, FMS stubs)
on the Isca uneven-sigma grid. The SW is independent of T here (grey gas, prescribed slab), so no
temperature profile is needed. Visible band: kappa_vis = k * kappa_v for k in --kfac; near-IR band:
kappa_nir = kappa_v (the current grey fit), Rayleigh scaled by r_R = (0.6/1.5)^4, cloud tau scaled
by c_nir (bracket: 0 = cloud transparent in the near-IR, 1 = same tau as the visible).

Usage (in the build directory made by run_sw_window.sh, or give --exe):
    python3 sw_window_sweep.py [--fvis 0.60] [--ptop 2e4 --pbot 3e4] [--csv out.csv]
f_vis: fraction of a 5300 K Planck spectrum below the band edge: 0.43 (0.7 um), 0.60 (0.9 um),
0.67 (1.0 um), 0.80 (1.3 um).
"""
import argparse
import os
import subprocess
import tempfile

import numpy as np

KAPPA_V = 5.1637e-4          # H2O_scatter_3d.py grey kappa_v (planet units, m2/kg)
R_NIR = (0.6 / 1.5) ** 4     # Rayleigh tau ratio, near-IR (~1.5 um) to visible (~0.6 um)

# Check_H2O_Rayleigh_col.py (Isca column, Dec 14): reflected W/m2 per 1000 W/m2
RAYLEIGH_REF = {(1, 0.5): (90.845, 5.200), (1, 1.0): (47.637, 3.558),
                (10, 0.5): (490.333, 5.200), (10, 1.0): (338.268, 3.558)}


class Driver:
    def __init__(self, exe, nlev, ptop, pbot, ssa, g, alb):
        self.exe = os.path.abspath(exe)
        self.nlev, self.ptop, self.pbot, self.ssa, self.g, self.alb = nlev, ptop, pbot, ssa, g, alb
        self.wd = tempfile.mkdtemp(prefix='sw_window_')
        self.cache = {}

    def run(self, ps, mu, kv, taur, tauc):
        key = (ps, mu, kv, taur, tauc)
        if key in self.cache:
            return self.cache[key]
        prof = os.path.join(self.wd, f'prof_{len(self.cache)}.txt')
        args = [self.exe, ps, mu, self.nlev, kv, taur, tauc, self.ptop, self.pbot, self.ssa, self.g,
                self.alb, prof]
        out = subprocess.run([str(a) for a in args], cwd=self.wd, capture_output=True, text=True, check=True)
        line = [l for l in out.stdout.splitlines() if l.strip() and 'two_stream' not in l][-1]
        v = [float(x) for x in line.split()]
        d = np.loadtxt(prof)
        r = dict(A=v[0], above=v[1], incl=v[2], below=v[3], sfc=v[4], closure=v[5], p50=v[6],
                 p=d[:, 0], dabs=d[:, 1])
        self.cache[key] = r
        return r


def p50(p, dabs):
    c = np.cumsum(dabs)
    if c[-1] <= 0:
        return np.nan
    return p[np.searchsorted(c, 0.5 * c[-1])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exe', default='./sw_window_column')
    ap.add_argument('--fvis', type=float, default=0.60)
    ap.add_argument('--ps', type=float, nargs='+', default=[1.0, 10.0])
    ap.add_argument('--mu', type=float, nargs='+', default=[0.5, 1.0])
    ap.add_argument('--kfac', type=float, nargs='+', default=[1, 0.3, 0.1, 0.03, 0.01, 0.001, 0])
    ap.add_argument('--tauR', type=float, default=0.1, help='visible Rayleigh tau at 1 bar')
    ap.add_argument('--tauc', type=float, nargs='+', default=[1.0, 10.0, 100.0], help='visible cloud tau')
    ap.add_argument('--ptop', type=float, default=2.0e4)
    ap.add_argument('--pbot', type=float, default=3.0e4)
    ap.add_argument('--ssa', type=float, default=0.99957)
    ap.add_argument('--g', type=float, default=0.65)
    ap.add_argument('--cnir', type=float, nargs='+', default=[0.0, 1.0])
    ap.add_argument('--alb', type=float, default=0.0, help='surface albedo')
    ap.add_argument('--nlev', type=int, default=40)
    ap.add_argument('--csv', default='')
    a = ap.parse_args()
    D = Driver(a.exe, a.nlev, a.ptop, a.pbot, a.ssa, a.g, a.alb)
    nfail = 0

    # ---- checks
    print('=== checks')
    for (ps, mu), (ref_cons, ref_mix) in RAYLEIGH_REF.items():
        rc = D.run(ps, mu, 0.0, a.tauR, 0.0)['A'] * 1000
        rm = D.run(ps, mu, KAPPA_V, a.tauR, 0.0)['A'] * 1000
        ok = abs(rc - ref_cons) < 6e-4 and abs(rm - ref_mix) < 6e-4 if a.tauR == 0.1 else True
        nfail += not ok
        print(f"  {'PASS' if ok else 'FAIL'} Rayleigh column vs Isca (Dec 14), {ps:g} bar mu {mu:g}: "
              f"conservative {rc:.3f} ({ref_cons}), mixed {rm:.3f} ({ref_mix})")
    r0 = D.run(1.0, 0.5, 0.0, 0.0, 0.0)
    ok = abs(r0['A']) < 1e-9 and abs(r0['sfc'] - 1 + a.alb) < 1e-9
    nfail += not ok
    print(f"  {'PASS' if ok else 'FAIL'} transparent column: albedo {r0['A']:.2e}, surface absorbed {r0['sfc']:.6f}")

    # ---- the sweep
    clouds = [0.0] + list(a.tauc)
    for ps in a.ps:
        for mu in a.mu:
            for taur in (0.0, a.tauR):
                for tc in clouds:
                    for k in a.kfac:
                        D.run(ps, mu, k * KAPPA_V, taur, tc)
                    for c in a.cnir:
                        D.run(ps, mu, KAPPA_V, taur * R_NIR, tc * c)
    clo = max(abs(r['closure']) for r in D.cache.values())
    ok = clo < 1e-10
    nfail += not ok
    print(f"  {'PASS' if ok else 'FAIL'} energy closure, max |R + absorbed + surface - 1| over {len(D.cache)} runs: {clo:.1e}")

    hdr_cases = [('clear', 0.0, 0.0), ('clear+R', a.tauR, 0.0)] + \
                [(f'cld{tc:g}+R', a.tauR, tc) for tc in a.tauc]
    print(f'\nCloud slab {a.ptop/100:g}-{a.pbot/100:g} hPa, ssa {a.ssa}, g {a.g}; Rayleigh tau {a.tauR} per bar '
          f'(visible), g = 0; kappa_v = {KAPPA_V}; surface albedo {a.alb}')

    print('\n=== 1. visible band alone: albedo vs kappa_vis / kappa_v')
    for ps in a.ps:
        for mu in a.mu:
            print(f'  {ps:g} bar, mu {mu:g}')
            print('   k_vis/k_v ' + ''.join(f'{h:>11s}' for h, _, _ in hdr_cases))
            for k in a.kfac:
                row = [D.run(ps, mu, k * KAPPA_V, tr, tc)['A'] for _, tr, tc in hdr_cases]
                print(f'   {k:9g} ' + ''.join(f'{x:11.4f}' for x in row))

    for c in a.cnir:
        print(f'\n=== 2. two-band Bond albedo, f_vis = {a.fvis}, near-IR: kappa_v, Rayleigh x {R_NIR:.3f}, '
              f'cloud tau x {c:g}')
        for ps in a.ps:
            for mu in a.mu:
                print(f'  {ps:g} bar, mu {mu:g}')
                print('   k_vis/k_v ' + ''.join(f'{h:>11s}' for h, _, _ in hdr_cases))
                for k in a.kfac:
                    row = [a.fvis * D.run(ps, mu, k * KAPPA_V, tr, tc)['A']
                           + (1 - a.fvis) * D.run(ps, mu, KAPPA_V, tr * R_NIR, tc * c)['A']
                           for _, tr, tc in hdr_cases]
                    print(f'   {k:9g} ' + ''.join(f'{x:11.4f}' for x in row))

    c = a.cnir[-1]
    print(f'\n=== 3. where the absorbed SW goes (two-band, cloud tau x {c:g} in the near-IR): '
          f'p50 [hPa] = pressure above which half the atmospheric absorption happens; '
          f'sfc = fraction absorbed at the surface')
    for ps in a.ps:
        for mu in a.mu:
            print(f'  {ps:g} bar, mu {mu:g}')
            print('   k_vis/k_v ' + ''.join(f'{h:>18s}' for h, _, _ in hdr_cases))
            for k in a.kfac:
                cells = []
                for _, tr, tc in hdr_cases:
                    rv = D.run(ps, mu, k * KAPPA_V, tr, tc)
                    rn = D.run(ps, mu, KAPPA_V, tr * R_NIR, tc * c)
                    dab = a.fvis * rv['dabs'] + (1 - a.fvis) * rn['dabs']
                    sfc = a.fvis * rv['sfc'] + (1 - a.fvis) * rn['sfc']
                    cells.append(f'{p50(rv["p"], dab)/100:8.1f} sfc {sfc:5.3f}')
                print(f'   {k:9g} ' + ''.join(f'{x:>18s}' for x in cells))

    if a.csv:
        with open(a.csv, 'w') as fh:
            fh.write('ps_bar,mu,kappa,tauR_per_bar,tau_c,albedo,abs_above,abs_in_cloud,abs_below,abs_sfc,p50_Pa\n')
            for (ps, mu, kv, tr, tc), r in sorted(D.cache.items()):
                fh.write(f"{ps},{mu},{kv:.6e},{tr},{tc},{r['A']:.8f},{r['above']:.8f},{r['incl']:.8f},"
                         f"{r['below']:.8f},{r['sfc']:.8f},{r['p50']:.6e}\n")
        print(f'\nwrote {a.csv} ({len(D.cache)} one-band runs)')
    print(f"\n{'ALL CHECKS PASS' if nfail == 0 else f'{nfail} CHECK(S) FAILED'}")
    raise SystemExit(1 if nfail else 0)


if __name__ == '__main__':
    main()
