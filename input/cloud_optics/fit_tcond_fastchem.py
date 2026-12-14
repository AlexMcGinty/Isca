"""
Condensation curves for the GCM cloud scheme from FastChem equilibrium chemistry, for any
background gas (e.g. a steam atmosphere over a magma ocean), fitted to the cloud_species.txt form.

Workflow
  1. VapoRock (run offline) for a melt composition, fO2 and surface temperature Ts gives the
     partial pressures of the rock-vapour species over the magma. Export them as a CSV (--vapour-csv:
     a species column and a partial-pressure column in bar; '#' lines at the top, e.g.
     '# Ts = 2500 K, fO2 = IW+2, BSE', are copied into the table notes). Only the RELATIVE
     composition of the vapour is used, oxygen included: it carries the melt's redox state.
  2. The rock-vapour fraction of the atmosphere, f_rv (--rv-fraction, a list), is set by the user:
     the gas is f_rv x (rock vapour, relative composition from step 1) + (1 - f_rv) x (background
     volatiles, --background "H2O=1" or e.g. "H2O=0.9,CO2=0.1").
  3. FastChem with equilibrium condensation and ONE condensate allowed at a time (a filtered copy of
     FastChem's condensate data file) on a pressure grid --pmin..--pmax: Tcond(P) is the highest
     temperature at which that condensate is present (bisection to --tol K; points where FastChem
     does not converge are never taken as the onset). One condensate at a time gives each species
     its own curve, as the GCM's one-species scheme needs. --combined runs all of them together and
     reports which forms first.
  4. Fit over all (P, f_rv) points: 1/Tcond = a0 + a1 log10 P + a2 log10 x, with x the condensable
     mole fraction: condensate formula units the gas could form per gas molecule (SiO2: Si atoms;
     MgSiO3: min(Mg, Si); Mg2SiO4: min(Mg/2, Si)), counted from the input gas. That is exactly the
     GCM form with the planned v1.13 log x term,
         Tcond = cld_B / (cld_A - cld_p_coeff log10 P_bar - log10 x),   cld_mh = 1, cld_mh_coeff = 0,
     with cld_B = -1/a2, cld_A = a0 cld_B, cld_p_coeff = -a1 cld_B; in the GCM cld_x_gas is this x.
     Condensates built from several gas molecules (MgSiO3: Mg + SiO + H2O) whose gas speciation
     shifts with P and T need not follow one such curve: --fit-pmin/--fit-pmax limit the fit to the
     pressures the GCM covers, residuals inside and outside are printed, and a large residual
     (> 20 K) is flagged (a tabulated Tcond(P, x) would then be needed).
  The vapour's relative composition is held fixed while f_rv varies, so each fit belongs to one
  (melt, fO2, Ts); run once per VapoRock case.

Validation: --validate-solar runs FastChem's solar abundances (H2-dominated) and compares MgSiO3
with Visscher et al. (2010), 1e4/Tcond = 6.26 - 0.35 log10 P - 0.70 [M/H] (FastChem with JANAF
data is 35-78 K hotter at 1e-4..10 bar: the spread between data sets).

Outputs (in --outdir): Tcond_points_<species>_<label>.csv (every P, f_rv, x, Tcond),
fit_tcond_<species>_<label>.png, and cloud_species.txt rows printed at the end (--append adds them).

Usage
  git clone --depth 1 https://github.com/NewStrangeWorlds/FastChem; pip install pyfastchem
  python fit_tcond_fastchem.py --fastchem FastChem/input --validate-solar
  python fit_tcond_fastchem.py --fastchem FastChem/input --vapour-csv vaporock_BSE_IW+2_2500K.csv \\
      --background H2O=1 --rv-fraction 1e-4 1e-3 1e-2 --cond SiO2 MgSiO3 Mg2SiO4 --combined \\
      --label steam_IW+2_2500K
  python fit_tcond_fastchem.py --fastchem FastChem/input --vapour "SiO=0.6,O2=0.2,Mg=0.05,Na=0.15" ...
"""

import argparse
import csv
import os
import re
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# condensate label -> (FastChem condensate name, rho_part kg/m3, mu g/mol; rho, mu as in cloud_species.txt)
CONDENSATES = {
    'SiO2':    ('SiO2(s,l)',    2648., 60.08),
    'MgSiO3':  ('MgSiO3(s,l)',  3192., 100.4),
    'Mg2SiO4': ('Mg2SiO4(s,l)', 3214., 140.7),
    'Al2O3':   ('Al2O3(s,l)',   3987., 101.961),
    'Fe':      ('Fe(s,l)',      7875., 55.845),
    'CaTiO3':  ('CaTiO3(s,l)',  3987., 135.745),
}
FORMULA_RE = re.compile(r'([A-Z][a-z]?)(\d*)')


# ---------------------------------------------------------------------------- composition
def formula_atoms(sp):
    """Element counts of a gas formula ('SiO2' -> {Si: 1, O: 2}); charges and phase tags dropped."""
    s = re.sub(r'\(.*?\)|[+-]$|_.*$', '', sp.strip())
    out = {}
    for el, n in FORMULA_RE.findall(s):
        out[el] = out.get(el, 0) + (int(n) if n else 1)
    if not out or ''.join(f'{e}{n}' for e, n in FORMULA_RE.findall(s)) != s:
        sys.exit(f'cannot parse the formula "{sp}"')
    return out


def read_vapour_csv(path):
    """{species: partial pressure} and the '#' header lines (VapoRock case metadata)."""
    with open(path) as f:
        lines = f.read().splitlines()
    meta = [l.lstrip('#').strip() for l in lines if l.lstrip().startswith('#') and l.lstrip('#').strip()]
    rows = list(csv.reader(l for l in lines if l.strip() and not l.lstrip().startswith('#')))
    head = [h.strip().lower() for h in rows[0]]
    isp = next((i for i, h in enumerate(head) if h in ('species', 'name', 'gas', 'molecule')), None)
    ip = next((i for i, h in enumerate(head) if 'p_bar' in h or h in ('bar', 'p', 'pressure')
               or 'pressure' in h or h.endswith('bar')), None)
    if isp is None or ip is None:
        sys.exit(f'{path}: need a species column and a partial-pressure column (bar); header {rows[0]}')
    vap = {}
    for r in rows[1:]:
        p = float(r[ip])
        if p > 0:
            vap[r[isp].strip()] = vap.get(r[isp].strip(), 0.) + p
    return vap, meta


def normalise(mix):
    tot = sum(mix.values())
    if not tot > 0:
        sys.exit('empty composition')
    return {k: v / tot for k, v in mix.items()}


def parse_mix(text):
    out = {}
    for item in text.split(','):
        k, v = item.split('=')
        out[k.strip()] = float(v)
    return out


def element_moles(background, vapour, f_rv):
    """Element moles per mole of input gas: f_rv of rock vapour, 1 - f_rv of background (both
    relative compositions, normalised here)."""
    if not 0 < f_rv < 1:
        sys.exit(f'rock-vapour fraction {f_rv} must lie in (0, 1)')
    bg, vp = normalise(background), normalise(vapour)
    mix = {s: (1 - f_rv) * f for s, f in bg.items()}
    for s, x in vp.items():
        mix[s] = mix.get(s, 0.) + f_rv * x
    el = {}
    for s, x in mix.items():
        for e, n in formula_atoms(s).items():
            el[e] = el.get(e, 0.) + n * x
    return el


def x_condensable(el, cond_label):
    """Condensate formula units the gas could form per gas molecule (limited by the scarcest
    non-H, non-O element of the condensate)."""
    atoms = formula_atoms(cond_label)
    lim = [el.get(e, 0.) / n for e, n in atoms.items() if e not in ('O', 'H')]
    return min(lim) if lim else np.nan


# ---------------------------------------------------------------------------- FastChem files
def write_abundances(path, el):
    """FastChem element file: log10(n_el / n_H) + 12."""
    if el.get('H', 0.) <= 0:
        sys.exit('FastChem needs hydrogen in the gas (H2O background)')
    with open(path, 'w') as f:
        f.write('# written by fit_tcond_fastchem.py\n')
        for e, n in sorted(el.items()):
            if n > 0:
                f.write(f'{e} {np.log10(n / el["H"]) + 12.:.8f}\n')


def cond_blocks(path):
    """FastChem condensate data file -> (header lines, {name: block text})."""
    lines = open(path).read().splitlines()
    head, blocks, cur, name = [], {}, [], None
    for ln in lines:
        if name is None and (ln.startswith('#') or not ln.strip()):
            head.append(ln)
            continue
        if ln.strip() and not ln[0].isspace() and not ln.startswith('#'):
            if name:
                blocks[name] = '\n'.join(cur).rstrip() + '\n'
            name, cur = ln.split()[0], [ln]
        elif name is not None:
            cur.append(ln)
    if name:
        blocks[name] = '\n'.join(cur).rstrip() + '\n'
    return head, blocks


def tmax_of(block):
    """Highest temperature the condensate's data cover (second line of numbers in the block)."""
    nums = [float(v) for v in block.splitlines()[2].split()]
    return max(nums)


class quiet:
    """Silence C/C++ output on stdout/stderr (FastChem prints its species list on loading)."""
    def __enter__(self):
        sys.stdout.flush(); sys.stderr.flush()
        self.saved = [os.dup(1), os.dup(2)]
        self.null = os.open(os.devnull, os.O_WRONLY)
        os.dup2(self.null, 1); os.dup2(self.null, 2)

    def __exit__(self, *exc):
        os.dup2(self.saved[0], 1); os.dup2(self.saved[1], 2)
        for fd in self.saved + [self.null]:
            os.close(fd)


class Chem:
    def __init__(self, fc_input, gas_file, cond_file, workdir):
        import pyfastchem
        self.pf = pyfastchem
        self.gas = os.path.join(fc_input, 'logK', gas_file)
        self.cond_all = os.path.join(fc_input, 'logK', cond_file)
        self.head, self.blocks = cond_blocks(self.cond_all)
        self.work = workdir

    def cond_file_for(self, names):
        path = os.path.join(self.work, 'cond_' + '_'.join(re.sub(r'\W', '', n) for n in names) + '.dat')
        with open(path, 'w') as f:
            f.write('\n'.join(self.head) + '\n')
            for n in names:
                f.write(self.blocks[n] + '\n')
        return path

    def run(self, abund_file, cond_file, T, P):
        with quiet():
            fc = self.pf.FastChem(abund_file, self.gas, cond_file, 0)
            fin, fout = self.pf.FastChemInput(), self.pf.FastChemOutput()
            fin.temperature, fin.pressure = list(map(float, T)), list(map(float, P))
            fin.equilibrium_condensation = True
            fc.calcDensities(fin, fout)
        return fc, fout


def converged(fout):
    """Per point: FastChem converged (flag 0) and conserved the elements."""
    flag = np.array(fout.fastchem_flag)
    cons = np.array(fout.element_conserved)
    cons = cons.all(axis=1) if cons.ndim == 2 else cons.astype(bool)
    return (flag == 0) & cons


def present(fc, fout, cond_name, thresh=1e-8):
    """Condensed fraction of the scarcest element of the condensate > thresh, per point."""
    j = fc.getCondSpeciesIndex(cond_name)
    stoich = np.array(fc.getCondSpeciesStoichiometry(j))
    deg = np.array(fout.element_cond_degree)                     # (npoints, nelements)
    idx = [i for i in np.nonzero(stoich)[0] if fc.getElementSymbol(i) not in ('O', 'H')]
    return np.max(deg[:, idx], axis=1) > thresh


def tcond_curve(chem, abund_file, cond_name, P, tmin, tmax, tol):
    """Highest T at which cond_name is present, per pressure (nan if never present)."""
    cfile = chem.cond_file_for([cond_name])
    Tg = np.arange(tmax, tmin - 1e-9, -25.)
    TT, PP = np.meshgrid(Tg, P, indexing='ij')
    fc, out = chem.run(abund_file, cfile, TT.ravel(), PP.ravel())
    pres = present(fc, out, cond_name).reshape(TT.shape)
    conv = converged(out).reshape(TT.shape)
    chem.nbad = getattr(chem, 'nbad', 0) + int((~conv).sum())
    chem.npts = getattr(chem, 'npts', 0) + conv.size
    pres &= conv                       # an unconverged point never counts as the onset
    tc = np.full(len(P), np.nan)
    hi = np.full(len(P), np.nan)
    for k in range(len(P)):
        on = np.nonzero(pres[:, k])[0]
        if on.size == 0:
            continue
        i = on[0]
        if i == 0:                                       # present already at tmax
            tc[k] = np.inf
            continue
        hi[k], tc[k] = Tg[i - 1], Tg[i]                 # absent at hi, present at tc
    ok = np.isfinite(tc) & np.isfinite(hi)
    lo = tc.copy()
    while ok.any() and np.max(hi[ok] - lo[ok]) > tol:
        mid = 0.5 * (hi + lo)
        fc, out = chem.run(abund_file, cfile, mid[ok], P[ok])
        cv = converged(out)
        chem.nbad = getattr(chem, 'nbad', 0) + int((~cv).sum())
        chem.npts = getattr(chem, 'npts', 0) + cv.size
        p = present(fc, out, cond_name) & cv
        m, h = lo[ok], hi[ok]
        m[p] = mid[ok][p]
        h[~p] = mid[ok][~p]
        lo[ok], hi[ok] = m, h
    tc[ok] = lo[ok]
    return tc


# ---------------------------------------------------------------------------- fit
def fit(points):
    """points: (P_bar, x, T). Least squares 1/T = a0 + a1 log P + a2 log x -> (A, B, p_coeff)."""
    P, x, T = (np.array(c) for c in zip(*points))
    if len(P) < 4:
        sys.exit('fit: fewer than 4 points in the fitting range')
    M = np.column_stack([np.ones_like(P), np.log10(P), np.log10(x)])
    a, *_ = np.linalg.lstsq(M, 1. / T, rcond=None)
    if a[2] >= 0:
        sys.exit('fit: Tcond does not rise with the vapour amount (a2 >= 0); check the composition')
    B = -1. / a[2]
    A, pc = a[0] * B, -a[1] * B
    Tfit = B / (A - pc * np.log10(P) - np.log10(x))
    return A, B, pc, Tfit - T


def visscher_mgsio3(P, mh=1.):
    return 1e4 / (6.26 - 0.35 * np.log10(P) - 0.70 * np.log10(mh))


# ---------------------------------------------------------------------------- main
def describe_gas(el, vapour):
    """Element ratios of the input gas worth checking against the VapoRock case."""
    # oxygen beyond what H2O and CO2 hold: the rock vapour's O (in SiO, SiO2, O2, ...)
    o_free = el.get('O', 0.) - 0.5 * el.get('H', 0.) - 2. * el.get('C', 0.)
    parts = [f'{e} {el[e]:.2e}' for e in ('Si', 'Mg', 'Fe', 'Na', 'Al', 'Ca') if el.get(e, 0) > 0]
    return (f'O beyond H2O and CO2 (rock-vapour O, oxides included) {o_free:+.2e}, atoms per input gas molecule: '
            + ', '.join(parts))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--fastchem', required=True, help="FastChem's input directory (holding logK/)")
    ap.add_argument('--gas-file', default='logK_wo_ions.dat')
    ap.add_argument('--cond-file', default='logK_condensates.dat')
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--vapour-csv', help='VapoRock output: species and partial pressure [bar]')
    g.add_argument('--vapour', help='rock-vapour relative composition, "SiO=0.6,O2=0.2,..."')
    g.add_argument('--validate-solar', action='store_true',
                   help="FastChem's solar abundances; compare MgSiO3 with Visscher et al. 2010")
    ap.add_argument('--background', default='H2O=1', help='background volatiles, relative amounts')
    ap.add_argument('--rv-fraction', type=float, nargs='+', default=[1e-4, 3e-4, 1e-3, 3e-3, 1e-2],
                    help='rock-vapour mole fraction(s) of the whole atmosphere')
    ap.add_argument('--cond', nargs='+', default=['SiO2', 'MgSiO3', 'Mg2SiO4'],
                    help='condensates: ' + ', '.join(CONDENSATES))
    ap.add_argument('--pmin', type=float, default=1e-5, help='lowest pressure of the grid [bar]')
    ap.add_argument('--pmax', type=float, default=10., help='highest pressure of the grid [bar]')
    ap.add_argument('--np', type=int, default=16, help='pressure levels')
    ap.add_argument('--tmin', type=float, default=500.)
    ap.add_argument('--tmax', type=float, default=4500.)
    ap.add_argument('--tol', type=float, default=1.0, help='bisection tolerance [K]')
    ap.add_argument('--fit-pmin', type=float, default=1e-4,
                    help='lowest pressure in the fit [bar] (default 1e-4: about the GCM model top at 1 bar)')
    ap.add_argument('--fit-pmax', type=float, default=np.inf, help='highest pressure in the fit [bar]')
    ap.add_argument('--combined', action='store_true', help='also run all condensates together')
    ap.add_argument('--label', default='steam', help='suffix of the table species names')
    ap.add_argument('--outdir', default='.')
    ap.add_argument('--append', default=None, help='append the rows to this cloud_species.txt')
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    work = tempfile.mkdtemp(prefix='fit_tcond_')
    chem = Chem(a.fastchem, a.gas_file, a.cond_file, work)

    if a.validate_solar:
        validate(chem, a, work)
        return
    if not (a.vapour_csv or a.vapour):
        sys.exit('give --vapour-csv or --vapour (or --validate-solar)')
    if a.vapour_csv:
        vapour, meta = read_vapour_csv(a.vapour_csv)
        src = os.path.basename(a.vapour_csv) + (f' ({"; ".join(meta)})' if meta else '')
    else:
        vapour, meta, src = parse_mix(a.vapour), [], a.vapour
    background = parse_mix(a.background)
    for sp in list(vapour) + list(background):
        formula_atoms(sp)
    vrel = normalise(vapour)
    print('rock vapour (relative): ' + ', '.join(f'{k} {v:.3g}' for k, v in
                                                  sorted(vrel.items(), key=lambda kv: -kv[1])))
    for m in meta:
        print(f'  VapoRock case: {m}')
    print(f'background: {a.background}; rock-vapour fractions {a.rv_fraction}; '
          f'P {a.pmin:g}-{a.pmax:g} bar, fit {a.fit_pmin:g}-{min(a.fit_pmax, a.pmax):g} bar')
    for f_rv in (min(a.rv_fraction), max(a.rv_fraction)):
        print(f'  f_rv {f_rv:g}: {describe_gas(element_moles(background, vapour, f_rv), vapour)}')

    rows = []
    P = np.logspace(np.log10(a.pmin), np.log10(a.pmax), a.np)
    for lab in a.cond:
        if lab not in CONDENSATES:
            sys.exit(f'unknown condensate {lab}; choose from {list(CONDENSATES)}')
        name, rho, mu = CONDENSATES[lab]
        if name not in chem.blocks:
            sys.exit(f'{name} is not in {chem.cond_all}')
        tdata = tmax_of(chem.blocks[name])
        points, table = [], []
        for f_rv in a.rv_fraction:
            el = element_moles(background, vapour, f_rv)
            x = x_condensable(el, lab)
            if not x > 0:
                print(f'  {lab}: the vapour has none of its elements, skipped')
                break
            af = os.path.join(work, 'abund.dat')
            write_abundances(af, el)
            tc = tcond_curve(chem, af, name, P, a.tmin, a.tmax, a.tol)
            for p, t in zip(P, tc):
                table.append((lab, f_rv, p, x, t))
                if np.isfinite(t):
                    points.append((p, x, t))
            fin = np.isfinite(tc)
            print(f'  {lab}: f_rv {f_rv:g}, x = {x:.3e}: Tcond ' +
                  (f'{np.min(tc[fin]):.0f}-{np.max(tc[fin]):.0f} K' if fin.any() else 'none') +
                  (f'; {int((~fin).sum())} levels outside {a.tmin:g}-{a.tmax:g} K' if (~fin).any() else ''))
        out = os.path.join(a.outdir, f'Tcond_points_{lab}_{a.label}.csv')
        with open(out, 'w') as fh:
            fh.write(f'# {src}; background {a.background}\n')
            fh.write('condensate,f_rv,P_bar,x,Tcond_K\n')
            for r in table:
                fh.write(','.join(str(v) for v in r) + '\n')
        fpts = [p for p in points if a.fit_pmin <= p[0] <= a.fit_pmax]
        if len(fpts) < 4:
            print(f'  {lab}: fewer than 4 points in the fitting range, no fit')
            continue
        A, B, pc, res = fit(fpts)
        Pall, xall, Tall = (np.array(c) for c in zip(*points))
        res_all = B / (A - pc * np.log10(Pall) - np.log10(xall)) - Tall
        out_rng = (Pall < a.fit_pmin) | (Pall > a.fit_pmax)
        above = int(np.sum(Tall > tdata))
        print(f'  {lab} fit: cld_A = {A:.4f}, cld_B = {B:.1f} K, cld_p_coeff = {pc:.4f}; residual rms '
              f'{np.sqrt(np.mean(res**2)):.1f} K, max {np.max(np.abs(res)):.1f} K over {len(fpts)} points'
              + (f' (outside the fit range: max {np.max(np.abs(res_all[out_rng])):.0f} K)' if out_rng.any() else '')
              + (f'; WARNING {above} points above the {tdata:g} K limit of the FastChem data (extrapolated)'
                 if above else ''))
        if np.max(np.abs(res)) > 20:
            print(f'  {lab}: WARNING max residual > 20 K: one curve of the GCM form does not describe this gas well')
        note = (f'FastChem eq., vapour {src}, background {a.background}, f_rv {min(a.rv_fraction):g}-'
                f'{max(a.rv_fraction):g}, x {min(xall):.1e}-{max(xall):.1e}, P {a.fit_pmin:g}-'
                f'{min(a.fit_pmax, a.pmax):g} bar, max resid {np.max(np.abs(res)):.0f} K; cld_mh = 1')
        rows.append(f'{lab + "_" + a.label:<12s}  {A:<8.4f} {B:<8.1f} {pc:<8.4f} {0:<9g} {rho:<9g} {mu:<8g} {note}')
        plot(points, (A, B, pc), lab, a, tdata)
    if getattr(chem, 'nbad', 0):
        print(f'FastChem did not converge (or lost element conservation) at {chem.nbad} of {chem.npts} '
              '(P, T) points; those points were never taken as the condensation onset')

    if a.combined:
        combined(chem, a, background, vapour)
    if rows:
        print('\ncloud_species.txt rows (set cld_mh = 1 and cld_x_gas = x, the condensable mole fraction):')
        print('\n'.join(rows))
        if a.append:
            with open(a.append, 'a') as fh:
                fh.write('\n'.join(rows) + '\n')
            print(f'appended to {a.append}')
    print('NOTE: the GCM uses the x term only after the v1.13 fix (log10 cld_x_gas in Tcond); '
          'with the current code these rows give the wrong Tcond.')


def combined(chem, a, background, vapour):
    """All listed condensates together: which forms first (highest T) at each P, middle f_rv."""
    names = [CONDENSATES[c][0] for c in a.cond]
    cfile = chem.cond_file_for(names)
    f_rv = sorted(a.rv_fraction)[len(a.rv_fraction) // 2]
    print(f'\ncombined run (all of {", ".join(a.cond)} allowed, f_rv {f_rv:g}): first condensate per pressure')
    el = element_moles(background, vapour, f_rv)
    af = os.path.join(chem.work, 'abund_comb.dat')
    write_abundances(af, el)
    P = np.logspace(np.log10(a.pmin), np.log10(a.pmax), 6)
    Tg = np.arange(a.tmax, a.tmin - 1e-9, -10.)
    TT, PP = np.meshgrid(Tg, P, indexing='ij')
    fc, out = chem.run(af, cfile, TT.ravel(), PP.ravel())
    dens = np.array(out.number_densities_cond).reshape(len(Tg), len(P), -1)
    conv = converged(out).reshape(len(Tg), len(P))
    for k, p in enumerate(P):
        first = None
        for i in range(len(Tg)):
            if not conv[i, k]:
                continue
            on = [fc.getCondSpeciesSymbol(j) for j in range(dens.shape[2]) if dens[i, k, j] > 0]
            if on:
                first = (Tg[i], on)
                break
        print(f'  P {p:.2e} bar: ' + (f'{", ".join(first[1])} first at ~{first[0]:.0f} K' if first
                                       else 'nothing condenses'))


def validate(chem, a, work):
    """Solar (H2) gas: FastChem MgSiO3 curve vs Visscher et al. 2010."""
    src = os.path.join(a.fastchem, 'element_abundances', 'asplund_2009.dat')
    name = CONDENSATES['MgSiO3'][0]
    P = np.logspace(-4, 1, 6)
    tc = tcond_curve(chem, src, name, P, a.tmin, a.tmax, a.tol)
    print('validation, solar gas (Asplund 2009), MgSiO3 alone:')
    print(f'  {"P [bar]":>9s}{"FastChem":>10s}{"Visscher10":>12s}{"diff":>7s}')
    for p, t in zip(P, tc):
        v = visscher_mgsio3(p)
        print(f'  {p:9.1e}{t:10.0f}{v:12.0f}{t - v:+7.0f}')
    print('  (a few tens of K is the spread between thermochemical data sets)')


def plot(points, coef, lab, a, tdata):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return
    A, B, pc = coef
    P, x, T = (np.array(c) for c in zip(*points))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    xs = np.unique(np.round(np.log10(x), 6))
    cmap = plt.get_cmap('viridis')
    for i, lx in enumerate(xs):
        m = np.isclose(np.log10(x), lx)
        c = cmap(i / max(len(xs) - 1, 1))
        o = np.argsort(P[m])
        ax[0].plot(T[m][o], P[m][o], 'o', ms=3, color=c, label=f'x = {10**lx:.1e}')
        pp = np.logspace(np.log10(P[m].min()), np.log10(P[m].max()), 50)
        ax[0].plot(B / (A - pc * np.log10(pp) - lx), pp, '-', lw=1, color=c)
    ax[0].axvline(tdata, color='0.6', ls=':', lw=1, label='FastChem data limit')
    ax[0].set_yscale('log'); ax[0].invert_yaxis()
    ax[0].set_xlabel('Tcond [K]'); ax[0].set_ylabel('P [bar]'); ax[0].legend(fontsize=6)
    ax[0].set_title(f'{lab}: points (FastChem) and fit (lines)', fontsize=9)
    res = B / (A - pc * np.log10(P) - np.log10(x)) - T
    ax[1].scatter(T, res, c=np.log10(x), s=8, cmap='viridis')
    ax[1].axhline(0, color='k', lw=0.6)
    ax[1].set_xlabel('Tcond [K]'); ax[1].set_ylabel('fit - FastChem [K]')
    ax[1].set_title(f'cld_A {A:.3f}, cld_B {B:.0f}, cld_p_coeff {pc:.3f}', fontsize=9)
    fig.tight_layout()
    out = os.path.join(a.outdir, f'fit_tcond_{lab}_{a.label}.png')
    fig.savefig(out, dpi=120)
    print(f'  saved {out}')


if __name__ == '__main__':
    main()
