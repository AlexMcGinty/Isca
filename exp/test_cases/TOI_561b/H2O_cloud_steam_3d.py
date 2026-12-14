"""
1 bar pure-H2O TOI-561b runs with MgSiO3 or SiO2 clouds using the steam-atmosphere condensation curves
and the Mie optics table (two_stream_scatter_rad v1.12.1). The MgSiO3 run is described below; the SiO2
run (h2o_1bar_cld_sio2_steam, added Dec 14) differs only in species:
  * curve SiO2_steam_IWm2_3000K (cld_A 11.6521, cld_B 35941.2, cld_p_coeff 1.3302; fit misfit <= 14 K),
    cld_rho_part 2648 kg/m3, cld_mu_gas 60.08 g/mol (Virga, quartz density) from the species row
  * optics SiO2, r = 0.2 um: Q_ext / w0 / g = 1.6238 / 0.9930 / 0.6649 (sw), 0.0013 / 0.4991 / 0.0120 (lw)
  * same x = cld_mh = 1e-3 (here Si atoms per gas molecule)
  Expected Tcond at x = 1e-3: 1928 K at 1 mbar, 2076 K at 10 mbar, 2249 K at 0.1 bar, 2388 K at 0.5 bar,
  i.e. 80-330 K BELOW the clear-sky dayside mean at every level (MgSiO3: above it below ~15 mbar), so
  dayside SiO2 cloud only where the dayside is colder than its mean (terminators, high latitudes);
  dayside-mean condensation at 0.1 bar needs x ~ 4e-3. Per unit x the SiO2 cloud is optically thinner
  than the MgSiO3 one (tau ~ Q mu / rho: 0.71 of MgSiO3's in the sw).

What changes from the control h2o_1bar_cld_rr_none (H2O_cloud_ptop_3d.py):
  * condensation curve: cloud_species.txt row MgSiO3_steam_IWm2_3000K (FastChem equilibrium in pure
    H2O + VapoRock rock vapour, BSE-type melt, Ts 3000 K, IW-2), Tcond = cld_B / (cld_A -
    cld_p_coeff log10 P - log10 x) via cld_mh_coeff = 1 and cld_mh = cld_x_gas = x. The control used
    the Visscher/Virga H2-gas curve with cld_mh = 100, which in steam is several hundred K too cold
    at a given vapour amount and also lacked the vapour (log x) term. The species row also sets
    cld_rho_part = 3192 kg/m3 and cld_mu_gas = 100.4 g/mol (control: 3200, 100.8).
  * optics: cloud_optics.txt rows MgSiO3, r = 0.2 um (Mie, 0.5394 um sw / 5 um lw):
    Q_ext / w0 / g = 2.1165 / 0.9919 / 0.6512 (sw), 0.0018 / 0.4917 / 0.0124 (lw);
    control: R&R 2.76 / 0.99957 / 0.65 and 0.01 / 0.16 / 0.03.
  * cld_x_gas = 1e-3 as in the control, so the cloud mass per cloudy cell is the same up to rho, mu, Q.
Everything else (adding/dda, sp2 sponge, cld_extent 'none', cld_vapour 'constant', f_cond 0.01,
restart from h2o_1bar_AD res0091) is the control's.

Expectation (Tcond at x = 1e-3 vs the clear-sky dayside mean, H2O_Ps_1_Ab_0_DS_avg): 2100 K vs 2258 K
at 1 mbar, 2266 vs 2297 K at 10 mbar, 2460 vs 2342 K at 0.1 bar, 2617 vs 2469 K at 0.5 bar: dayside
cloud below ~15 mbar, unlike every earlier run (dayside clear above ~260 hPa). The nightside is cloudy
throughout. Caveats: the steam curve is an upper limit for an IW-2 melt (the H2O was not
redox-buffered to the melt, which would lower Tcond by roughly 400 K for MgSiO3); its fit misfit
reaches 82 K. w0_sw = 0.9919 sits at the cloud-top flicker onset of the column tests (between 0.999
and 0.99): watch the per-segment cloud fractions and cld_p_ctop movie.

Protocol: 30 segments (83 days) from h2o_1bar_AD res0091; steady when the albedo changes by < 0.005
over the last 10 segments and the heat storage passes (Check_cloud_3d.py prints both).

Usage
  python H2O_cloud_steam_3d.py --dry-run        # tables, Tcond profile, namelist differences
  python H2O_cloud_steam_3d.py h2o_1bar_cld_sio2_steam    # one run, N_SEG segments (resumes)
  sbatch run_h2o_cloud_steam_3d.sh                         # MgSiO3 run (default)
  sbatch run_h2o_cloud_steam_3d.sh h2o_1bar_cld_sio2_steam # SiO2 run
Checks
  python Check_cloud_3d.py h2o_1bar_cld_mgsio3_steam h2o_1bar_cld_rr_none h2o_1bar_AD_sp2 --nseg 10 --maps
  python Check_cloud_3d.py h2o_1bar_cld_sio2_steam h2o_1bar_cld_mgsio3_steam h2o_1bar_cld_rr_none --nseg 10 --maps
Needs two_stream_scatter_rad v1.12.1 (cld_optics_species). Do not change or pull the code while
runs are going.
"""

import copy
import os
import sys

import numpy as np

import H2O_scatter_3d as R
import H2O_scatter_3d_solvers as S
import H2O_cloud_3d as C
import H2O_cloud_ptop_3d as P

HERE = os.path.dirname(os.path.realpath(__file__))
TABLES = os.path.abspath(os.path.join(HERE, '..', '..', '..', 'input', 'cloud_optics'))
SPECIES_FILE = os.path.join(TABLES, 'cloud_species.txt')
OPTICS_FILE = os.path.join(TABLES, 'cloud_optics.txt')

EXP_ROOT = P.EXP_ROOT                   # TOI_561b/scatter_h2o_3d_SiO2, next to the control
BASE_CLOUD = 'h2o_1bar_cld_rr_AD'
CONTROL = 'h2o_1bar_cld_rr_none'
N_SEG = 30

# name: (species row, optics species, particle radius [m], condensable mole fraction x)
RUNS = {
    'h2o_1bar_cld_mgsio3_steam': ('MgSiO3_steam_IWm2_3000K', 'MgSiO3', 0.2e-6, 1e-3),
    'h2o_1bar_cld_sio2_steam':   ('SiO2_steam_IWm2_3000K',   'SiO2',   0.2e-6, 1e-3),
}
# the R&R / grey-cloud values the tables replace; removed so the namelist shows what is used
FROM_TABLES = ['cld_A', 'cld_B', 'cld_p_coeff', 'cld_mh_coeff', 'cld_rho_part', 'cld_mu_gas',
               'cld_Q_lw_eff', 'cld_Q_sw_eff', 'cld_ssa_sw', 'cld_ssa_lw', 'cld_g_sw', 'cld_g_lw']


def exp_name(name):
    return f'{EXP_ROOT}/{name}'


def read_rows(path, ncol):
    rows = {}
    for ln in open(path):
        f = ln.split('#', 1)[0].split()
        if len(f) >= ncol:
            rows.setdefault(f[0].upper(), []).append(f)
    return rows


def check_tables(name):
    """The species row and the two optics rows exist; returns (A, B, p_coeff, mh_coeff)."""
    sp, osp, r, x = RUNS[name]
    srows = read_rows(SPECIES_FILE, 7).get(sp.upper())
    if not srows or len(srows) != 1:
        sys.exit(f'{name}: need exactly one row {sp} in {SPECIES_FILE}')
    A, B, pc, mc = (float(v) for v in srows[0][1:5])
    orows = [f for f in read_rows(OPTICS_FILE, 7).get(osp.upper(), [])
             if abs(float(f[1]) - r * 1e6) <= 1e-3 * r * 1e6]
    bands = sorted(f[2].lower() for f in orows)
    if bands != ['lw', 'sw']:
        sys.exit(f'{name}: need one sw and one lw row for {osp}, r = {r * 1e6:g} um in {OPTICS_FILE}')
    return A, B, pc, mc, {f[2].lower(): f for f in orows}


def build(name):
    sp, osp, r, x = RUNS[name]
    rad_mod, nml = C.build(BASE_CLOUD)
    nml = copy.deepcopy(nml)
    sr = nml['two_stream_scatter_rad_nml']
    for k in FROM_TABLES:
        sr.pop(k, None)
    sr.update({
        'cld_extent': 'none', 'cld_vapour': 'constant',
        'cld_species_file': SPECIES_FILE, 'cld_species': sp,
        'cld_optics_file': OPTICS_FILE, 'cld_optics_species': osp, 'cld_r_part': float(r),
        'cld_x_gas': float(x), 'cld_mh': float(x),      # cld_mh_coeff = 1 row: the log10 x term
    })
    return rad_mod, nml


def done_segments(name):
    return P.last_restart(exp_name(name)) or 0


def run(name, nseg):
    from isca import Experiment, Namelist
    rad_mod, nml = build(name)
    exp = Experiment(exp_name(name), codebase=S.CB)
    exp.clear_rundir()
    exp.diag_table = C.make_diag(rad_mod)
    exp.namelist = Namelist(nml)
    first = done_segments(name) + 1
    if first == 1:
        restart, msg = P.start_restart()
        if restart is None:
            sys.exit(f'{name}: {msg}')
        print(f'{name}: start from {msg}', flush=True)
        exp.run(1, restart_file=restart, num_cores=R.NCORES, overwrite_data=False)
        first = 2
    else:
        print(f'{name}: resuming at segment {first}', flush=True)
    for i in range(first, nseg + 1):
        exp.run(i, num_cores=R.NCORES, overwrite_data=False)
    return f'{name}: segments 1-{nseg} done'


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('-')]
    dry = '--dry-run' in sys.argv
    force = '--force' in sys.argv
    nseg = N_SEG
    if '--segments' in sys.argv:
        nseg = int(sys.argv[sys.argv.index('--segments') + 1])
        args = [a for a in args if a != str(nseg)]
    names = args or list(RUNS)
    for n in names:
        if n not in RUNS:
            sys.exit(f'unknown run {n}; choose from {list(RUNS)}')

    _, _, msg = R.get_opacities()
    print('\n'.join(msg))
    print(f'{nseg} segments x {R.MINUTES_PER_RUN} min = {nseg * R.MINUTES_PER_RUN / 1440:.0f} days from '
          f'{P.START_RUN} res{P.START_RES:04d}; output under {EXP_ROOT}/; control {CONTROL}')
    for n in names:
        sp, osp, r, x = RUNS[n]
        A, B, pc, mc, orows = check_tables(n)
        if mc != 1:
            sys.exit(f'{n}: {sp} has cld_mh_coeff = {mc}; cld_mh = cld_x_gas gives the log10 x term '
                     'only for cld_mh_coeff = 1')
        print(f'  {n}: {sp} (cld_A {A}, cld_B {B}, cld_p_coeff {pc}), optics {osp} r = {r * 1e6:g} um, '
              f'x = cld_mh = {x:g}')
        for b in ('sw', 'lw'):
            f = orows[b]
            print(f'      {b}: lambda {f[3]} um, Q_ext {f[4]}, w0 {f[5]}, g {f[6]}')
        print('      Tcond: ' + ', '.join(f'{B / (A - pc * np.log10(p) - np.log10(x)):.0f} K at {p:g} bar'
                                      for p in (1e-3, 1e-2, 1e-1, 0.5, 1.0)))
        d = done_segments(n)
        print(f'      {d} segments done' if d else f'      start: {P.start_restart()[1]}')

    if dry:
        _, base = C.build(BASE_CLOUD)
        for n in names:
            _, nml = build(n)
            sr, b = nml['two_stream_scatter_rad_nml'], base['two_stream_scatter_rad_nml']
            changed = {k: v for k, v in sr.items() if b.get(k) != v}
            removed = [k for k in b if k not in sr]
            print(f'  [{n}] set: {changed}\n  [{n}] from the tables instead of the namelist: {removed}')
            other = [g for g in nml if g != 'two_stream_scatter_rad_nml' and nml[g] != base[g]]
            if other:
                print(f'  [{n}] other groups differ: {other}')
        sys.exit(0)

    from isca import GreyCodeBase, GFDL_BASE
    S.CB = GreyCodeBase.from_directory(GFDL_BASE)
    S.compile_locked(S.CB, force)
    for n in names:
        print(run(n, nseg), flush=True)
