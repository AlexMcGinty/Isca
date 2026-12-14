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

In the namelist (two_stream_scatter_rad_nml), give the file as an absolute path, since the
model runs in its own run directory, e.g. in an experiment script
  'cld_optics_file': os.path.join(os.environ['GFDL_BASE'], 'input/cloud_optics/cloud_optics.txt'),
  'cld_species_file': os.path.join(os.environ['GFDL_BASE'], 'input/cloud_optics/cloud_species.txt'),
  'cld_species': 'MgSiO3', 'cld_r_part': 0.2e-6,
cld_species_file (cloud_species.txt, v1.12) sets the condensation curve, cld_rho_part and
cld_mu_gas for the species; without it, set those in the namelist.
"""

import argparse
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
    a = ap.parse_args()

    new = []
    for f in a.mie:
        for r_um, lam, v in parse_mie(open(f).read()):
            band = 'sw' if lam < a.split else 'lw'
            if 'qsca' in v and v['qext'] > 0 and abs(v['qsca'] / v['qext'] - v['w0']) > 0.02:
                print(f'warning: r = {r_um} um, {lam} um: w0 = {v["w0"]} but Qsca/Qext = '
                      f'{v["qsca"] / v["qext"]:.4f}')
            new.append((a.species, r_um, band, lam,
                        [v['qext'], v['w0'], v['g']] + [v[k] for k in ('qsca', 'qabs') if k in v]))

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
            if bands != {'sw', 'lw'}:
                print(f'warning: {a.species} r = {rr} um has only {sorted(bands)}: the GCM will '
                      'stop if this radius is used')

    rows.sort(key=lambda r: (r[0].lower(), r[1], r[2] != 'sw'))
    with open(a.out, 'w') as fh:
        fh.write(HEADER)
        for r in rows:
            fh.write(fmt(r).rstrip() + '\n')
    print(f'wrote {a.out}: {len(rows)} rows ({len(new)} from {", ".join(a.mie)})')


if __name__ == '__main__':
    main()
