"""
Condensation curves for the GCM cloud scheme from FastChem equilibrium chemistry, for any
background gas (e.g. a steam atmosphere over a magma ocean), fitted to the cloud_species.txt form.

Method
  1. Composition: an H2O background (or any background given with --background) plus a rock
     vapour whose relative composition comes from VapoRock (--vapour-csv: one column of species,
     one of partial pressures at the magma surface) or is typed in (--vapour "SiO=1e-3,O2=2e-4").
     The vapour is put into an atmosphere of total pressure Ps (each value of --ps) at mole
     fractions p_i/Ps, times each factor of --scale, so the fit covers a range of vapour amounts.
     The oxygen in the vapour (O2, O, oxides) is kept: it sets the redox state, which is what
     separates a steam atmosphere from H2-dominated gas. Scaling the vapour keeps its relative
     composition (an approximation: VapoRock gives a different composition at another magma T).
  2. FastChem with equilibrium condensation and ONE condensate allowed at a time (a filtered copy of
     FastChem's condensate data file), on a pressure grid from --pmin to the largest Ps: Tcond(P)
     is the highest temperature at which that condensate is present (bisection to --tol K). One
     condensate at a time gives each species its own curve, as the GCM's one-species scheme needs.
     --combined also runs all condensates together and reports which one appears first.
  3. Fit, over all (P, x) points: 1/Tcond = a0 + a1 log10 P + a2 log10 x, with x the condensable
     mole fraction: moles of condensate formula units the gas could form per mole of gas (for SiO2
     the Si atoms per gas molecule, for MgSiO3 min(Mg, Si), for Mg2SiO4 min(Mg/2, Si)), counted
     from the input composition. That fit is exactly the GCM form with the x term of the planned
     v1.13 fix,
         Tcond = cld_B / (cld_A - cld_p_coeff log10 P_bar - log10 x),   cld_mh_coeff = 0,
     with cld_B = -1/a2, cld_A = a0 cld_B, cld_p_coeff = -a1 cld_B. The residuals are printed: if
     they reach tens of K the form does not hold for this gas and a tabulated Tcond(P, x) is needed.
     In the GCM, cld_x_gas must then be the same x (condensate formula units per gas molecule).
     Condensates that need several gas molecules (MgSiO3: Mg + SiO + H2O) and whose gas speciation
     shifts with P and T do not follow one curve of this form everywhere: --fit-pmin/--fit-pmax
     limit the fit to the pressures the GCM covers, and the residuals outside are reported.

Validation: --validate-solar runs FastChem's solar abundances (H2-dominated) and compares the
MgSiO3 curve with Visscher et al. (2010), 1e4/Tcond = 6.26 - 0.35 log10 P - 0.70 [M/H]: the method
should land within a few tens of K, the spread between FastChem's JANAF data and Visscher's.

Outputs (in --outdir): Tcond_points_<label>.csv (every P, x, Tcond), fit_tcond_<label>.png, and the
cloud_species.txt rows printed at the end (--append adds them to the table).

Usage
  git clone --depth 1 https://github.com/NewStrangeWorlds/FastChem; pip install pyfastchem
  python fit_tcond_fastchem.py --fastchem FastChem/input --validate-solar
  python fit_tcond_fastchem.py --fastchem FastChem/input --vapour-csv vaporock_2500K.csv \\
      --ps 1 10 --scale 0.1 0.3 1 3 10 --cond SiO2 MgSiO3 Mg2SiO4 --label steam_2500K
  python fit_tcond_fastchem.py --fastchem FastChem/input --vapour "SiO=1e-3,SiO2=1e-4,O2=3e-4,Mg=1e-5" ...
The VapoRock CSV needs a header with a species column (species / name / gas) and a partial-pressure
column (any header containing p_bar, bar or pressure; values in bar). Other columns are ignored.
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
    with open(path) as f:
        rows = list(csv.reader(l for l in f if l.strip() and not l.lstrip().startswith('#')))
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
    return vap


def parse_mix(text):
    out = {}
    for item in text.split(','):
        k, v = item.split('=')
        out[k.strip()] = float(v)
    return out


def element_moles(background, vapour, ps, scale):
    """Element moles per mole of input gas; vapour partial pressures (bar) at total pressure ps,
    scaled; the background fills the rest (its relative composition from `background`)."""
    xv = {s: p * scale / ps for s, p in vapour.items()}
    xtot = sum(xv.values())
    if xtot >= 1:
        raise ValueError(f'vapour mole fraction {xtot:.3g} >= 1 at Ps = {ps} bar, scale {scale}')
    btot = sum(background.values())
    mix = {s: (1 - xtot) * f / btot for s, f in background.items()}
    for s, x in xv.items():
        mix[s] = mix.get(s, 0.) + x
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
def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--fastchem', required=True, help="FastChem's input directory (holding logK/)")
    ap.add_argument('--gas-file', default='logK_wo_ions.dat')
    ap.add_argument('--cond-file', default='logK_condensates.dat')
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--vapour-csv', help='VapoRock output: species and partial pressure [bar]')
    g.add_argument('--vapour', help='vapour partial pressures [bar], "SiO=1e-3,O2=2e-4,..."')
    g.add_argument('--validate-solar', action='store_true',
                   help="FastChem's solar abundances; compare MgSiO3 with Visscher et al. 2010")
    ap.add_argument('--background', default='H2O=1', help='background gas, relative amounts')
    ap.add_argument('--ps', type=float, nargs='+', default=[1., 10.], help='surface pressures [bar]')
    ap.add_argument('--scale', type=float, nargs='+', default=[0.1, 0.3, 1., 3., 10.])
    ap.add_argument('--cond', nargs='+', default=['SiO2', 'MgSiO3', 'Mg2SiO4'],
                    help='condensates: ' + ', '.join(CONDENSATES))
    ap.add_argument('--pmin', type=float, default=1e-5, help='lowest pressure [bar]')
    ap.add_argument('--np', type=int, default=13, help='pressure levels per Ps')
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
    vapour = read_vapour_csv(a.vapour_csv) if a.vapour_csv else parse_mix(a.vapour)
    background = parse_mix(a.background)
    for s in list(vapour) + list(background):
        formula_atoms(s)
    print('vapour partial pressures [bar]: ' + ', '.join(f'{s} {p:.3g}' for s, p in vapour.items()))
    print(f'background: {a.background}; Ps = {a.ps} bar; scale factors {a.scale}')

    rows = []
    for lab in a.cond:
        if lab not in CONDENSATES:
            sys.exit(f'unknown condensate {lab}; choose from {list(CONDENSATES)}')
        name, rho, mu = CONDENSATES[lab]
        if name not in chem.blocks:
            sys.exit(f'{name} is not in {chem.cond_all}')
        tdata = tmax_of(chem.blocks[name])
        points, table = [], []
        for ps in a.ps:
            P = np.logspace(np.log10(a.pmin), np.log10(ps), a.np)
            for sc in a.scale:
                el = element_moles(background, vapour, ps, sc)
                x = x_condensable(el, lab)
                if not x > 0:
                    print(f'  {lab}: no {lab} elements in the vapour, skipped')
                    break
                af = os.path.join(work, 'abund.dat')
                write_abundances(af, el)
                tc = tcond_curve(chem, af, name, P, a.tmin, a.tmax, a.tol)
                for p, t in zip(P, tc):
                    table.append((lab, ps, sc, p, x, t))
                    if np.isfinite(t):
                        points.append((p, x, t))
                nbad = int(np.sum(~np.isfinite(tc)))
                print(f'  {lab}: Ps {ps:g} bar, scale {sc:g}, x = {x:.3e}: Tcond {np.nanmin(tc):.0f}-'
                      f'{np.nanmax(tc[np.isfinite(tc)]) if np.isfinite(tc).any() else np.nan:.0f} K'
                      + (f'; {nbad} levels outside {a.tmin:g}-{a.tmax:g} K' if nbad else ''))
        out = os.path.join(a.outdir, f'Tcond_points_{lab}_{a.label}.csv')
        with open(out, 'w') as f:
            f.write('condensate,Ps_bar,scale,P_bar,x,Tcond_K\n')
            for r in table:
                f.write(','.join(str(v) for v in r) + '\n')
        if len(points) < 4:
            print(f'  {lab}: too few points to fit')
            continue
        fpts = [p for p in points if a.fit_pmin <= p[0] <= a.fit_pmax]
        A, B, pc, res = fit(fpts)
        Pall, xall, Tall = (np.array(c) for c in zip(*points))
        res_all = B / (A - pc * np.log10(Pall) - np.log10(xall)) - Tall
        out_rng = (Pall < a.fit_pmin) | (Pall > a.fit_pmax)
        Tp = np.array([t for _, _, t in points])
        above = int(np.sum(Tp > tdata))
        print(f'  {lab} fit: cld_A = {A:.4f}, cld_B = {B:.1f} K, cld_p_coeff = {pc:.4f}, x coefficient 1; '
              f'residual rms {np.sqrt(np.mean(res**2)):.1f} K, max {np.max(np.abs(res)):.1f} K over {len(fpts)} points '
              f'at {a.fit_pmin:g}-{a.fit_pmax:g} bar'
              + (f' (outside that range: max {np.max(np.abs(res_all[out_rng])):.0f} K)' if out_rng.any() else '')
              + (f'; WARNING {above} points above the {tdata:g} K limit of the FastChem data (extrapolated)'
                 if above else ''))
        if np.max(np.abs(res)) > 20:
            print(f'  {lab}: WARNING max residual > 20 K: the GCM form does not describe this gas well')
        note = (f'FastChem equilibrium, background {a.background}, vapour '
                f'{os.path.basename(a.vapour_csv) if a.vapour_csv else a.vapour}, x {min(p[1] for p in points):.1e}-'
                f'{max(p[1] for p in points):.1e}, P {a.fit_pmin:g}-{min(a.fit_pmax, max(a.ps)):g} bar, '
                f'max resid {np.max(np.abs(res)):.0f} K; cld_mh = 1')
        rows.append(f'{lab + "_" + a.label:<12s}  {A:<8.4f} {B:<8.1f} {pc:<8.4f} {0:<9g} {rho:<9g} {mu:<8g} {note}')
        plot(points, (A, B, pc), lab, a, tdata)
    if getattr(chem, 'nbad', 0):
        print(f'FastChem did not converge (or lost element conservation) at {chem.nbad} of {chem.npts} '
              '(P, T) points; those points were never taken as the condensation onset')

    if a.combined:
        combined(chem, a, background, vapour)
    if rows:
        print('\ncloud_species.txt rows (cld_mh_coeff = 0: set cld_mh = 1; cld_x_gas = x as defined above):')
        print('\n'.join(rows))
        if a.append:
            with open(a.append, 'a') as f:
                f.write('\n'.join(rows) + '\n')
            print(f'appended to {a.append}')
    print('NOTE: the GCM uses the x term only after the v1.13 fix (log10 cld_x_gas in Tcond); '
          'with the current code these rows give the wrong Tcond.')


def combined(chem, a, background, vapour):
    """All listed condensates together: which forms first (highest T) at each P, Ps, scale 1."""
    names = [CONDENSATES[c][0] for c in a.cond]
    cfile = chem.cond_file_for(names)
    print('\ncombined run (all condensates allowed, scale 1): first condensate per pressure')
    for ps in a.ps:
        el = element_moles(background, vapour, ps, 1.)
        af = os.path.join(work_dir(chem), 'abund_comb.dat')
        write_abundances(af, el)
        P = np.logspace(np.log10(a.pmin), np.log10(ps), 5)
        Tg = np.arange(a.tmax, a.tmin - 1e-9, -10.)
        TT, PP = np.meshgrid(Tg, P, indexing='ij')
        fc, out = chem.run(af, cfile, TT.ravel(), PP.ravel())
        dens = np.array(out.number_densities_cond).reshape(len(Tg), len(P), -1)
        for k, p in enumerate(P):
            first = None
            for i in range(len(Tg)):
                on = [fc.getCondSpeciesSymbol(j) for j in range(dens.shape[2]) if dens[i, k, j] > 0]
                if on:
                    first = (Tg[i], on)
                    break
            print(f'  Ps {ps:g} bar, P {p:.2e} bar: ' +
                  (f'{", ".join(first[1])} first at ~{first[0]:.0f} K' if first else 'nothing condenses'))


def work_dir(chem):
    return chem.work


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
