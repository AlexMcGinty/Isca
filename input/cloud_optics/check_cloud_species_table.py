"""
Check cloud_species.txt (cld_species_file) against Virga's own functions.

For every row: Tcond from the table, cld_B / (cld_A - cld_p_coeff log10 P - cld_mh_coeff log10 mh),
must be where Virga's vapour pressure equals the total pressure (pvaps.<species>(T[, p], mh) = P),
for P = 1e-6 .. 100 bar and mh = 1, 100, 1000; and cld_rho_part, cld_mu_gas must equal rho_p and
gas_mw of gas_properties.<species>. Only numpy is needed: pvaps.py and gas_properties.py are
loaded straight from a Virga checkout, not imported as a package.

Usage
  git clone --depth 1 https://github.com/natashabatalha/virga
  python check_cloud_species_table.py virga                 # path to the checkout
  python check_cloud_species_table.py virga --table cloud_species.txt
"""

import argparse
import importlib.util
import inspect
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_table(path):
    rows = []
    for ln in open(path):
        ln = ln.split('#', 1)[0].strip()
        if ln:
            f = ln.split()
            rows.append((f[0], *map(float, f[1:7])))
    return rows


def virga_pvap_bar(pv, sp, T, P_bar, mh):
    f = getattr(pv, sp)
    args = inspect.signature(f).parameters
    if 'p' in args:                                   # pressure-dependent curve, p in dyn/cm2
        return f(T, P_bar * 1e6, mh=mh) / 1e6
    return f(T, mh=mh) / 1e6


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('virga', help='path to a Virga checkout (holding virga/pvaps.py)')
    ap.add_argument('--table', default=os.path.join(HERE, 'cloud_species.txt'))
    a = ap.parse_args()
    d = os.path.join(a.virga, 'virga') if os.path.isdir(os.path.join(a.virga, 'virga')) else a.virga
    pv = load(os.path.join(d, 'pvaps.py'), 'virga_pvaps')
    gp = load(os.path.join(d, 'gas_properties.py'), 'virga_gas_properties')

    nfail = 0
    P = np.logspace(-6, 2, 17)
    for sp, A, B, pc, mc, rho, mu in read_table(a.table):
        if not hasattr(pv, sp):
            print(f'skip  {sp:10s} not a Virga species (e.g. a FastChem steam fit): nothing to compare')
            continue
        worst = 0.
        for mh in (1., 100., 1000.):
            tc = B / (A - pc * np.log10(P) - mc * np.log10(mh))
            ratio = np.array([virga_pvap_bar(pv, sp, t, p, mh) / p for t, p in zip(tc, P)])
            worst = max(worst, float(np.max(np.abs(np.log10(ratio)))))
        out = gp.__dict__[sp](2.2, mh=1)           # (mw, mmr, rho_p) in Virga's order
        g_mw, g_rho = out[0], out[-1]
        ok_t = worst < 1e-8
        ok_p = abs(g_rho * 1000. - rho) < 1e-6 * rho and abs(g_mw - mu) < 1e-6 * mu
        tag = 'PASS' if ok_t and ok_p else 'FAIL'
        nfail += tag == 'FAIL'
        print(f'{tag}  {sp:10s} max |log10(Pvap/P)| at table Tcond = {worst:.1e}; '
              f'rho {rho:g} vs Virga {g_rho * 1000:g} kg/m3, mu {mu:g} vs {g_mw:g}')
    print(f'{nfail} FAIL' if nfail else 'all PASS')
    sys.exit(1 if nfail else 0)


if __name__ == '__main__':
    main()
