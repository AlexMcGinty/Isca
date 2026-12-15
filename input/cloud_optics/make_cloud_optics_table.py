"""
Build or extend the cloud-optics table read by two_stream_scatter_rad (cld_optics_file, v1.11)
from Mie output of the form

    Single scattering albedo (w0) for 0.2 micron particle at 5.0000 micron
    w0 = 0.4917, Qext = 0.0018, Qsca = 0.0009, Qabs = 0.0009, g = 0.0124

Table format (whitespace-separated, '#' starts a comment; the GCM reads the first 7 columns):
    species  r_um  band  lambda_um  Q_ext  w0  g  Q_sca  Q_abs
band is sw for lambda < --split (default 3 um) and lw otherwise. The GCM picks the sw and lw
rows with species = cld_species and r_um = cld_r_part (in um) and uses Q_ext, w0, g as
cld_Q_*_eff, cld_ssa_*, cld_g_*. It needs exactly one row per band for that species and
radius, so this script refuses two wavelengths in one band for the same species and radius.

Usage
  python make_cloud_optics_table.py MgSiO3 mie_mgsio3.txt                  # -> cloud_optics.txt
  python make_cloud_optics_table.py SiO2 mie_sio2.txt -o cloud_optics.txt  # adds SiO2 rows
  python make_cloud_optics_table.py MgSiO3 mie.txt --replace                # replace that species
Rows for other species already in the output file are kept; rows for the same species and
radius are refused unless --replace (which drops every existing row of that species).

Multi-band SW (two_stream_scatter_rad v1.13, n_sw_bands > 1): --sw-bands E0 E1 ... EN averages the
Mie wavelengths with E(k-1) <= lambda < E(k) into one row with band sw<k>, weighted by a Planck
spectrum at --tstar (default 5300 K) times the wavelength interval each Mie point represents:
    Q_ext,b = <Q_ext>,  Q_sca,b = <Q_sca>,  w0_b = Q_sca,b / Q_ext,b,  g_b = <g Q_sca> / <Q_sca>
and lambda_um = the flux-weighted mean wavelength. Give several Mie wavelengths per band. The plain
sw row (single-band runs, and the fallback for bands without a row) is not made in this mode; keep
the one from an earlier run, e.g.
  python make_cloud_optics_table.py MgSiO3 mie_bands.txt --sw-bands 0.3 0.55 0.7 0.9 5.0

In the namelist (two_stream_scatter_rad_nml), give the file as an absolute path, since the
model runs in its own run directory, e.g. in an experiment script
  'cld_optics_file': os.path.join(os.environ['GFDL_BASE'], 'input/cloud_optics/cloud_optics.txt'),
  'cld_species_file': os.path.join(os.environ['GFDL_BASE'], 'input/cloud_optics/cloud_species.txt'),
  'cld_species': 'MgSiO3', 'cld_r_part': 0.2e-6,
cld_species_file (cloud_species.txt, v1.12) sets the condensation curve, cld_rho_part and
cld_mu_gas for the species; without it, set those in the namelist.
"""

import argparse
import math
import os
import re
import sys

HEADER = """# Cloud optical properties for two_stream_scatter_rad (cld_optics_file, v1.11).
# The GCM reads the first 7 columns; Q_sca and Q_abs are kept for reference.
# band: sw (used for the stellar band) or lw (thermal band). One row per band per
# species and radius. Built with make_cloud_optics_table.py.
# species   r_um      band  lambda_um   Q_ext     w0        g         Q_sca     Q_abs
"""

HEAD_RE = re.compile(r'for\s+([0-9.eE+-]+)\s+micron\s+particle\s+at\s+([0-9.eE+-]+)\s+micron', re.I)
VAL_RE = re.compile(r'(w0|Qext|Qsca|Qabs|g)\s*=\s*([0-9.eE+-]+)', re.I)


def parse_mie(text):
    """[(r_um, lam_um, {w0, Qext, Qsca, Qabs, g})] from the Mie output text."""
    out, cur = [], None
    for ln in text.splitlines():
        m = HEAD_RE.search(ln)
        if m:
            cur = (float(m.group(1)), float(m.group(2)))
            continue
        vals = {k.lower(): float(v) for k, v in VAL_RE.findall(ln)}
        if vals and cur is not None:
            need = {'w0', 'qext', 'g'}
            if not need <= set(vals):
                sys.exit(f'line "{ln.strip()}": needs w0, Qext and g')
            out.append((cur[0], cur[1], vals))
            cur = None
    if not out:
        sys.exit('no "... for <r> micron particle at <lambda> micron" blocks found')
    return out


def read_table(path):
    rows = []
    if not os.path.exists(path):
        return rows
    for ln in open(path):
        ln = ln.split('#', 1)[0].strip()
        if ln:
            f = ln.split()
            rows.append((f[0], float(f[1]), f[2].lower(), float(f[3]), [float(x) for x in f[4:]]))
    return rows


def planck(lam_um, tstar):
    lam = lam_um * 1e-6
    x = 6.62607015e-34 * 2.99792458e8 / (lam * 1.380649e-23 * tstar)
    return 1.0 / (lam**5 * math.expm1(x)) if x < 700 else 0.0


def band_rows(species, pts, edges, tstar):
    """Band-averaged sw<k> rows from [(r_um, lam, vals)] with lam inside the band edges."""
    out = []
    for r_um in sorted({p[0] for p in pts}):
        for k in range(len(edges) - 1):
            lo, hi = edges[k], edges[k + 1]
            pp = sorted([p for p in pts if p[0] == r_um and lo <= p[1] < hi], key=lambda p: p[1])
            if not pp:
                sys.exit(f'--sw-bands: no Mie wavelength in band sw{k + 1} ({lo}-{hi} um) for r = {r_um} um')
            lams = [p[1] for p in pp]
            mids = [lo] + [0.5 * (a + b) for a, b in zip(lams[:-1], lams[1:])] + [hi]
            w = [planck(l, tstar) * (mids[i + 1] - mids[i]) for i, l in enumerate(lams)]
            W = sum(w)
            qext = sum(wi * p[2]['qext'] for wi, p in zip(w, pp)) / W
            qsca_pt = [p[2].get('qsca', p[2]['w0'] * p[2]['qext']) for p in pp]
            qsca = sum(wi * q for wi, q in zip(w, qsca_pt)) / W
            g = sum(wi * p[2]['g'] * q for wi, p, q in zip(w, pp, qsca_pt)) / max(qsca * W, 1e-300)
            lam_c = sum(wi * l for wi, l in zip(w, lams)) / W
            out.append((species, r_um, f'sw{k + 1}', round(lam_c, 4),
                        [qext, qsca / qext if qext > 0 else 0.0, g, qsca, qext - qsca]))
            print(f'  r = {r_um} um, sw{k + 1} ({lo}-{hi} um, {len(pp)} wavelengths): Q_ext = {qext:.4f}, '
                  f'w0 = {qsca / qext if qext > 0 else 0:.5f}, g = {g:.4f}')
    return out


def band_order(b):
    return 0 if b == 'sw' else (99 if b == 'lw' else int(b[2:]))


def fmt(r):
    sp, rr, band, lam, v = r
    return f'{sp:10s}  {rr:<8.4g}  {band:4s}  {lam:<10.6g}' + ''.join(f'  {x:<8.6g}' for x in v)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('species', help='species label, matched against cld_species (case-insensitive)')
    ap.add_argument('mie', nargs='+', help='Mie output text file(s)')
    ap.add_argument('-o', '--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                        'cloud_optics.txt'))
    ap.add_argument('--split', type=float, default=3.0, help='sw/lw split wavelength [um] (default 3)')
    ap.add_argument('--replace', action='store_true', help='drop existing rows of this species first')
    ap.add_argument('--sw-bands', type=float, nargs='+', default=None, metavar='EDGE',
                    help='band edges [um] for band-averaged sw1..swN rows (v1.13 multi-band SW)')
    ap.add_argument('--tstar', type=float, default=5300.0, help='stellar temperature for the band weights [K]')
    a = ap.parse_args()

    if a.sw_bands is not None:
        if len(a.sw_bands) < 2 or any(b <= c for c, b in zip(a.sw_bands[:-1], a.sw_bands[1:])):
            sys.exit('--sw-bands needs at least two increasing edges')
        if len(a.sw_bands) - 1 > 8:
            sys.exit('--sw-bands: at most 8 bands (two_stream_scatter_rad MAX_SW_BANDS)')
        if a.sw_bands[-1] > a.split:
            print(f'note: --split raised from {a.split} to the last band edge, {a.sw_bands[-1]} um')
            a.split = a.sw_bands[-1]
    new, banded = [], []
    for f in a.mie:
        for r_um, lam, v in parse_mie(open(f).read()):
            band = 'sw' if lam < a.split else 'lw'
            if 'qsca' in v and v['qext'] > 0 and abs(v['qsca'] / v['qext'] - v['w0']) > 0.02:
                print(f'warning: r = {r_um} um, {lam} um: w0 = {v["w0"]} but Qsca/Qext = '
                      f'{v["qsca"] / v["qext"]:.4f}')
            if a.sw_bands is not None and band == 'sw':
                if a.sw_bands[0] <= lam < a.sw_bands[-1]:
                    banded.append((r_um, lam, v))
                else:
                    print(f'note: {lam} um lies outside --sw-bands; skipped')
                continue
            new.append((a.species, r_um, band, lam,
                        [v['qext'], v['w0'], v['g']] + [v[k] for k in ('qsca', 'qabs') if k in v]))
    if a.sw_bands is not None:
        if not banded:
            sys.exit('--sw-bands: no Mie wavelengths inside the band edges')
        new += band_rows(a.species, banded, a.sw_bands, a.tstar)

    old = read_table(a.out)
    if a.replace:
        old = [r for r in old if r[0].lower() != a.species.lower()]
    rows = old + new
    seen = {}
    for r in rows:
        key = (r[0].lower(), round(r[1], 6), r[2])
        if key in seen:
            sys.exit(f'two {r[2]} rows for {r[0]} at r = {r[1]} um ({seen[key]} and {r[3]} um): the GCM '
                     'needs exactly one per band (use --replace, or another --split)')
        seen[key] = r[3]
    for sp in {r[0].lower() for r in new}:
        for rr in sorted({r[1] for r in rows if r[0].lower() == sp}):
            bands = {r[2] for r in rows if r[0].lower() == sp and abs(r[1] - rr) < 1e-9}
            if not {'sw', 'lw'} <= bands:
                print(f'warning: {a.species} r = {rr} um has only {sorted(bands, key=band_order)}: the GCM '
                      'needs an sw and an lw row and will stop if this radius is used')

    rows.sort(key=lambda r: (r[0].lower(), r[1], band_order(r[2])))
    with open(a.out, 'w') as fh:
        fh.write(HEADER)
        for r in rows:
            fh.write(fmt(r).rstrip() + '\n')
    print(f'wrote {a.out}: {len(rows)} rows ({len(new)} from {", ".join(a.mie)})')


if __name__ == '__main__':
    main()
