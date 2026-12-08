"""
Top-level sponge test for the clear-sky TOI-561b 3D runs (h2o_1bar_AD: pure H2O, fitted grey
opacities, adding / dda, 64 x 32 x 40, close-in tidally locked geometry, dt = 5 s).

Problem (to-do list, phase 7): top-level wind spikes to ~10 km/s instantaneous (6-h mean max
~2.3 km/s at 3-13 Pa), a ~140 K kink in T at the top level, and a <= 20 K two-level oscillation
at ~0.01-0.03 bar in the thin upper atmosphere.

Current sponge (damping_driver.f90, H2O_scatter_3d.base_namelist): Rayleigh friction on u, v
  rate = (1 / |trayfric| days) ((p_b - p) / p_b)^2  for p < p_b = sponge_pbottom = 260 Ps[bar] Pa
  trayfric = -0.5 (0.5 d at the top), do_conserve_energy = .true. (lost KE returned as heat)
On the L40 grid it covers 6 levels (4.6 to 151 Pa at 1 bar) with 0.52 to 2.9 d timescales.
The top levels relax radiatively in ~10 min (thin-limit LW at 2000 K) and the slant beam heats
them at ~1e5 K/day per unit mass at mu = 1: the day-night contrast is rebuilt within minutes
while the sponge removes momentum over 12 h. With energy conservation the damped KE heats the
top level (~3300 K/day at 2.2 km/s, ~u^2), a candidate for the top-level kink. The 0.01-0.03 bar
oscillation is below the sponge (1-3 kPa vs p_b = 260 Pa), so it may need something else.

Runs: restart from the newest restart of the spun-up h2o_1bar_AD, one change at a time
  run                 change                                        tests
  h2o_1bar_AD_sp0     none (control: continuation of h2o_1bar_AD)
  h2o_1bar_AD_sp1     trayfric = -0.05 (1.2 h)                      10x faster sponge
  h2o_1bar_AD_sp2     trayfric = -0.01 (14 min)                     sponge at the radiative timescale
  h2o_1bar_AD_sp3     sp1 + sponge_pbottom = 1040 Ps Pa (4x)        deeper, smoother ramp
  h2o_1bar_AD_sp4     sp1 + do_conserve_energy = .false.            is the kink dissipation heating?
  h2o_1bar_AD_sp5     spectral damping_coeff x 4                    grid-scale horizontal damping
  h2o_1bar_AD_sp6     trayfric = -0.05, sponge_pbottom = 520 Ps Pa  ramp ending just below the spikes
  h2o_1bar_AD_sp7     trayfric = -0.01, sponge_pbottom = 520 Ps Pa  as sp6, 5x stronger
sp6 / sp7 were added after the first 14 days of sp0-sp5: the spikes reach 7-10 km/s down to
162 Pa (level 6); sp1/sp2 leave them there (sp2 pushes them to 93-162 Pa), while sp3
(p_b 1040 Pa) removes them everywhere but also damps 255-666 Pa and changes the circulation
below the sponge (day/night OLR ratio -0.11 vs noise 0.01, rms dT 20 K vs 14 K). A ramp ending
at ~520 Pa damps all six spike levels and barely touches 400 Pa and below.
Rayleigh friction is applied explicitly: rate x dt <= 1/(0.01 d) x 5 s = 0.006, stable.
Not tested here: lowering the model top (scale_heights 10 -> 8) changes the grid, so it needs a
cold start and a full spin-up; keep it as a fallback.

Output, besides the 400-min means of H2O_scatter_3d.py (atmos_10period, now with the sponge
tendencies udt_rdamp and tdt_diss_rdamp):
  atmos_snap6h   instantaneous every 360 min: ucomp, vcomp, temp, ps, bk, pk, udt_rdamp,
                 tdt_diss_rdamp (for the spikes, which time means hide)
Checks and figures: Check_sponge_3d.py.

Usage
  python H2O_sponge_3d.py --dry-run                 # namelist differences + start point
  python H2O_sponge_3d.py h2o_1bar_AD_sp1           # one run, N_SEG segments (resumes)
  python H2O_sponge_3d.py --segments 5 ...          # stop after 5 segments
  sbatch run_h2o_sponge_3d.sh                       # all eight as a SLURM array
  sbatch --array=6-7 run_h2o_sponge_3d.sh           # sp6 and sp7 only
Only the compile is serialised (the grey-codebase lock of H2O_scatter_3d_solvers.py). Do not
change or pull the code while runs are going.
"""

import copy
import os
import sys

import H2O_scatter_3d as R
import H2O_scatter_3d_solvers as S

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
BASE = 'h2o_1bar_AD'               # clear-sky run whose settings and restart are used
N_SEG = 15                         # x 4000 min = 42 days (top adjusts in hours; observables
                                   # need weeks)
SNAP_MINUTES = 360
DAMPING_COEFF_DEFAULT = 1.15740741e-4   # spectral_dynamics.F90 default, (0.1 day)^-1

# name: changes to damping_driver_nml / spectral_dynamics_nml relative to BASE
#   'sponge_pbottom_per_bar' multiplies Ps[bar] (BASE uses 260)
RUNS = {
    'h2o_1bar_AD_sp0': {},
    'h2o_1bar_AD_sp1': {'trayfric': -0.05},
    'h2o_1bar_AD_sp2': {'trayfric': -0.01},
    'h2o_1bar_AD_sp3': {'trayfric': -0.05, 'sponge_pbottom_per_bar': 1040.},
    'h2o_1bar_AD_sp4': {'trayfric': -0.05, 'do_conserve_energy': False},
    'h2o_1bar_AD_sp5': {'damping_coeff': 4 * DAMPING_COEFF_DEFAULT},
    'h2o_1bar_AD_sp6': {'trayfric': -0.05, 'sponge_pbottom_per_bar': 520.},
    'h2o_1bar_AD_sp7': {'trayfric': -0.01, 'sponge_pbottom_per_bar': 520.},
}
DESCRIPTION = {
    'h2o_1bar_AD_sp0': 'control (trayfric -0.5, p_b 260 Pa)',
    'h2o_1bar_AD_sp1': 'trayfric -0.05 (1.2 h)',
    'h2o_1bar_AD_sp2': 'trayfric -0.01 (14 min)',
    'h2o_1bar_AD_sp3': 'trayfric -0.05, p_b 1040 Pa',
    'h2o_1bar_AD_sp4': 'trayfric -0.05, no dissipation heating',
    'h2o_1bar_AD_sp5': 'spectral damping_coeff x 4',
    'h2o_1bar_AD_sp6': 'trayfric -0.05, p_b 520 Pa',
    'h2o_1bar_AD_sp7': 'trayfric -0.01, p_b 520 Pa',
}


def build(name):
    """BASE namelist (H2O_scatter_3d_solvers) with this run's sponge / damping changes."""
    rad_mod, nml = S.build(BASE)
    nml = copy.deepcopy(nml)
    ps_bar = S.RUNS[BASE][0]
    dd = nml['damping_driver_nml']
    sd = nml['spectral_dynamics_nml']
    # The top-level spikes exceed the +-1e4 m/s range registered for ucomp / vcomp, and
    # diag_manager then warns at every step (~2400 log lines in the first minutes). The
    # data are still written; the warnings only fill the SLURM output.
    nml['diag_manager_nml']['issue_oor_warnings'] = False
    for k, v in RUNS[name].items():
        if k == 'sponge_pbottom_per_bar':
            dd['sponge_pbottom'] = v * ps_bar
        elif k == 'damping_coeff':
            sd['damping_coeff'] = v
        else:
            dd[k] = v
    return rad_mod, nml


def make_diag(rad_mod):
    diag = R.make_diag(rad_mod)                    # atmos_10period, 400-min means
    for f in ['udt_rdamp', 'tdt_diss_rdamp']:
        diag.add_field('damping', f, time_avg=True, files=['atmos_10period'])
    diag.add_file('atmos_snap6h', SNAP_MINUTES, 'minutes', time_units='minutes')
    for f in ['ps', 'temp', 'ucomp', 'vcomp']:
        diag.add_field('dynamics', f, time_avg=False, files=['atmos_snap6h'])
    diag.add_field('dynamics', 'bk', files=['atmos_snap6h'])
    diag.add_field('dynamics', 'pk', files=['atmos_snap6h'])
    for f in ['udt_rdamp', 'tdt_diss_rdamp']:
        diag.add_field('damping', f, time_avg=False, files=['atmos_snap6h'])
    return diag


def sponge_table(name):
    """Sponge timescale on the BASE grid's top levels (reference pressures)."""
    _, nml = build(name)
    dd = nml['damping_driver_nml']
    ps_bar, nlev = S.RUNS[BASE][0], S.RUNS[BASE][1]
    ph = R.sigma_half(nlev, **R.GRID) * ps_bar * 1e5
    pf = 0.5 * (ph[1:] + ph[:-1])
    pf[0] = 0.5 * ph[1]
    pb, tf = dd['sponge_pbottom'], abs(dd['trayfric'])
    rows = []
    for k in range(nlev):
        if pf[k] >= pb:
            break
        hours = tf / ((pb - pf[k]) / pb) ** 2 * 24
        if hours < 240:                                  # skip levels the ramp barely touches
            rows.append(f'{pf[k]:.0f} Pa: {hours:.1f} h')
    sd = nml['spectral_dynamics_nml']
    hyper = sd.get('damping_coeff', DAMPING_COEFF_DEFAULT) / DAMPING_COEFF_DEFAULT
    return (f'  {name:18s} {DESCRIPTION[name]:40s} conserve_energy={dd["do_conserve_energy"]}  '
            f'hyperdiffusion x{hyper:g}\n      sponge levels: ' + ', '.join(rows))


def start_restart():
    import H2O_scatter_3d_snaps as SN
    last = SN.last_restart(BASE)
    if last is None:
        return None, f'no restart of {BASE} found'
    f = os.path.join(SN.DATA, R.exp_name(BASE), 'restarts', f'res{last:04d}.tar.gz')
    return f, f'{BASE} res{last:04d}'


def done_segments(name):
    import H2O_scatter_3d_snaps as SN
    return SN.last_restart(name) or 0


def run(name, nseg):
    from isca import Experiment, Namelist
    rad_mod, nml = build(name)
    exp = Experiment(R.exp_name(name), codebase=S.CB)
    exp.clear_rundir()
    exp.diag_table = make_diag(rad_mod)
    exp.namelist = Namelist(nml)
    first = done_segments(name) + 1
    if first == 1:
        restart, msg = start_restart()
        if restart is None:
            sys.exit(f'{name}: {msg}; run {BASE} first (H2O_scatter_3d_solvers.py)')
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
    print(f'{nseg} segments x {R.MINUTES_PER_RUN} min = {nseg * R.MINUTES_PER_RUN / 1440:.0f} days '
          f'from {BASE}, dt = {R.DT_ATMOS} s, {R.NCORES} cores; snapshots every {SNAP_MINUTES} min')
    for n in names:
        print(sponge_table(n))
        d = done_segments(n)
        print(f'      {d} segments done' if d else f'      start: {start_restart()[1]}')

    if dry:
        _, base_nml = S.build(BASE)
        for n in names:
            _, nml = build(n)
            diff = {f'{g}.{k}': v for g in ('damping_driver_nml', 'spectral_dynamics_nml')
                    for k, v in nml[g].items() if base_nml[g].get(k) != v}
            print(f'  [{n}] differs from {BASE}: {diff or "nothing (control)"}')
        sys.exit(0)

    from isca import GreyCodeBase, GFDL_BASE
    S.CB = GreyCodeBase.from_directory(GFDL_BASE)
    S.compile_locked(S.CB, force)
    for n in names:
        print(run(n, nseg), flush=True)
