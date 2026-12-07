"""
3D test of the two_stream_scatter_rad v1.7 thick-layer solvers (adding / dda / toon89)
against the centred solver, for the clear-sky pure-H2O TOI-561b runs of H2O_scatter_3d.py.

Everything except the solver is taken from H2O_scatter_3d.py: fitted H2O opacities, grid,
dynamics, sponge, surface, close-in tidally locked geometry, diagnostics, segment length
(4000 min), dt_atmos (5 s) and NCORES. The centred runs already made by H2O_scatter_3d.py
(h2o_1bar_scatter, h2o_10bar_scatter, h2o_10bar_scatter_L60) are the references and are
not rerun.

Runs (omega = 0, black surface, no clouds)
  name                  Ps      levels  sw_solver / lw_solver
  h2o_10bar_AD          10 bar  40      adding / dda      main test: layer x up to 6.8
  h2o_10bar_AT          10 bar  40      adding / toon89   second thick-layer LW solver
  h2o_10bar_AD_L60      10 bar  60      adding / dda      resolution sensitivity
  h2o_1bar_AD           1 bar   40      adding / dda      thin-layer control
  h2o_10bar_AD_edd      10 bar  40      adding / dda      optional: 'eddington' refit kappas

What each comparison tests (H2O_scatter_3d_solvers_checks.py)
  * SW: at omega = 0 with a black surface the adding solver returns the direct beam only,
    ins exp(-kappa_v p/(g mu)), exactly as the centred code: group A3 must pass for every run.
  * LW numerics: L40 vs L60 for AD and for C. The centred update is biased where x > 1
    (column test: resolution-independent bias, no zig-zag); the adding/DDA layer solution is
    exact for any layer tau, so AD should depend much less on resolution than C.
  * AD vs C at the same grid mixes two things: thick-layer error of C and the LW closure
    (C: 'hemi' two-stream, diffusivity 2; DDA/Toon89: angular integration, ~exact for pure
    absorption). The kappas were fitted for 'hemi', so expect AD to put the photosphere
    slightly deeper, with a higher OLR in the column test (~3-8% clear sky). The 1 bar control
    (x < 1, C converged) shows the closure part alone; the optional _edd run uses kappas
    refitted in the 'eddington' mapping (guillot_fit_scatter, the notebook's '[Guillot 2010]'
    line), which matches angular-integrated grey RE, and removes most of it.
  * AT vs AD: two independent thick-layer LW solvers; they should agree closely.

Run length: N_RUNS = 90 segments x 4000 min (250 days), as H2O_scatter_3d.py.
Rerunning the script resumes: existing segments are not overwritten (as H2O_scatter_3d.py).

Usage
  python H2O_scatter_3d_solvers.py --dry-run                 # preflight + namelists, no Isca
  python H2O_scatter_3d_solvers.py                           # all default runs, one after another
  python H2O_scatter_3d_solvers.py h2o_10bar_AD h2o_10bar_AD_L60
  python H2O_scatter_3d_solvers.py --jobs 2                  # 2 runs at once (NCORES each)
  python H2O_scatter_3d_solvers.py --snap h2o_10bar_AD ...   # instantaneous snapshots after
                                                             # the run (for exact group A)
  python H2O_scatter_3d_solvers.py --timing 30 h2o_10bar_AD  # 30 model-min fresh run in
                                                             # <name>_timing, for the clock table
  python H2O_scatter_3d_solvers.py h2o_10bar_scatter         # also accepts the centred
                                                             # references, to extend them to
                                                             # N_RUNS segments with the same
                                                             # settings (H2O_scatter_3d.build)
Several of these can run at once (e.g. a SLURM array, one run per task): only the compile is
serialised, by a lock file in $GFDL_DATA that later tasks wait for. Do not change or pull the
code while runs are going: each segment copies the executable, so a recompile with changed
code would switch the remaining segments to the new build.
"""

import copy
import functools
import multiprocessing as mp
import os
import socket
import sys
import time

import H2O_scatter_3d as R

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
N_RUNS = 90                       # segments of R.MINUTES_PER_RUN (4000 min) -> 250 days

# name: (Ps [bar], num_levels, sw_solver, lw_solver, kappa set)
RUNS = {
    'h2o_10bar_AD':     (10, 40, 'adding', 'dda',    'hemi'),
    'h2o_10bar_AT':     (10, 40, 'adding', 'toon89', 'hemi'),
    'h2o_10bar_AD_L60': (10, 60, 'adding', 'dda',    'hemi'),
    'h2o_1bar_AD':      (1,  40, 'adding', 'dda',    'hemi'),
    'h2o_10bar_AD_edd': (10, 40, 'adding', 'dda',    'eddington'),
}
DEFAULT_RUNS = ['h2o_10bar_AD', 'h2o_10bar_AT', 'h2o_10bar_AD_L60', 'h2o_1bar_AD']

# Centred reference for each run (made by H2O_scatter_3d.py)
REFERENCE = {
    'h2o_10bar_AD': 'h2o_10bar_scatter', 'h2o_10bar_AT': 'h2o_10bar_scatter',
    'h2o_10bar_AD_L60': 'h2o_10bar_scatter_L60', 'h2o_1bar_AD': 'h2o_1bar_scatter',
    'h2o_10bar_AD_edd': 'h2o_10bar_scatter',
}

# Optional: kappas refitted in the 'eddington' mapping (guillot_fit_scatter notebook,
# '[Guillot 2010]' line, same AGNI profile and gravity as KAPPA_TH / KAPPA_V in
# H2O_scatter_3d.py). Needed only for h2o_10bar_AD_edd.
KAPPA_TH_EDD = None               # lw_abs_a [m2/kg]
KAPPA_V_EDD = None                # sw_abs_a [m2/kg]

# Centred references that can also be (re)run through this script, with H2O_scatter_3d settings
REFERENCE_RUNS = {'h2o_1bar_scatter': (1, 40, 'scatter'), 'h2o_10bar_scatter': (10, 40, 'scatter'),
                  'h2o_10bar_scatter_L60': (10, 60, 'scatter')}

LOCK = os.path.join(os.environ.get('GFDL_DATA', '.'), 'grey_codebase_compile.lock')
LOCK_WAIT = 3600                  # s to wait for another task's compile
LOCK_STALE = 1800                 # s after which a lock is taken to be left by a dead task


# ----------------------------------------------------------------------------
def opacities(name):
    """(kappa_th, kappa_v) for a run: the 'hemi' fit of H2O_scatter_3d.py or the eddington refit."""
    kth, kv, msg = R.get_opacities()
    if RUNS[name][4] == 'eddington':
        if KAPPA_TH_EDD is None or KAPPA_V_EDD is None:
            sys.exit(f'{name}: set KAPPA_TH_EDD and KAPPA_V_EDD at the top of '
                     f'H2O_scatter_3d_solvers.py (eddington refit), or leave it out.')
        return KAPPA_TH_EDD, KAPPA_V_EDD, msg + [f'     {name}: eddington kappas '
                                                 f'{KAPPA_TH_EDD:.4e} / {KAPPA_V_EDD:.4e}']
    return kth, kv, msg


def build(name):
    """Namelist: H2O_scatter_3d's scatter run at this Ps / levels, with the v1.7 solvers.
    Centred references are built exactly as in H2O_scatter_3d.py."""
    if name in REFERENCE_RUNS:
        R.RUNS.setdefault(name, REFERENCE_RUNS[name])
        kth, kv, _ = R.get_opacities()
        return R.build(name, kth, kv)
    ps_bar, nlev, sw_solver, lw_solver, _ = RUNS[name]
    kth, kv, _ = opacities(name)
    rad_mod, flag, rad = R.rad_namelist('scatter', ps_bar, kth, kv)
    nml = {**R.base_namelist(ps_bar, nlev), **copy.deepcopy(rad)}
    nml['idealized_moist_phys_nml'][flag] = True
    sr = nml['two_stream_scatter_rad_nml']
    sr['sw_solver'] = sw_solver
    sr['lw_solver'] = lw_solver
    return rad_mod, nml


def preflight(name):
    """Thickest layers: tau per layer and the centred x = kappa_th dp / g ('hemi'), for context."""
    if name in REFERENCE_RUNS:
        ps_bar, nlev, _ = REFERENCE_RUNS[name]
        return f'  {name:20s} {ps_bar:>3} bar L{nlev}  centred (reference, H2O_scatter_3d settings)'
    ps_bar, nlev, sw, lw, kset = RUNS[name]
    kth, kv, _ = opacities(name)
    ps = ps_bar * 1e5
    db = R.np.diff(R.sigma_half(nlev, **R.GRID))
    x = kth * ps * db / R.GRAV
    return (f'  {name:20s} {ps_bar:>3} bar L{nlev}  {sw}/{lw}  kappas {kset:9s} '
            f'tau_LW(ps) = {kth*ps/R.GRAV:6.1f}  max layer tau = {x.max():5.2f}  '
            f'layers with x > 1: {int((x > 1).sum()):2d}  (centred ref: {REFERENCE[name]})')


def exp_name(name):
    return R.exp_name(name)


# ----------------------------------------------------------------------------
def compile_locked(cb, force=False):
    """Compile with a lock file, waiting for any other task's compile (plain O_EXCL file, so it
    works on any shared filesystem). A lock older than LOCK_STALE is taken as stale."""
    if force and os.path.exists(LOCK):
        os.remove(LOCK)
    t0 = time.time()
    while True:
        try:
            fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            try:
                age = time.time() - os.path.getmtime(LOCK)
            except FileNotFoundError:
                continue
            if age > LOCK_STALE:
                print(f'removing stale compile lock {LOCK} ({age:.0f} s old)', flush=True)
                try:
                    os.remove(LOCK)
                except FileNotFoundError:
                    pass
                continue
            if time.time() - t0 > LOCK_WAIT:
                sys.exit(f'waited {LOCK_WAIT} s for the compile lock {LOCK}; giving up')
            time.sleep(10)
    try:
        os.write(fd, f'host {socket.gethostname()} pid {os.getpid()} {sys.argv[0]}\n'.encode())
        os.close(fd)
        cb.compile()
    finally:
        try:
            os.remove(LOCK)
        except FileNotFoundError:
            pass


def run_one(name):
    """All N_RUNS segments of one run; existing segments are kept (resume)."""
    try:
        from isca import Experiment, Namelist
        rad_mod, nml = build(name)
        exp = Experiment(exp_name(name), codebase=CB)
        exp.clear_rundir()
        exp.diag_table = R.make_diag(rad_mod)
        exp.namelist = Namelist(nml)
        exp.run(1, use_restart=True, num_cores=R.NCORES, overwrite_data=False)
        for i in range(2, N_RUNS + 1):
            exp.run(i, num_cores=R.NCORES, overwrite_data=False)
        return f'{name} done'
    except Exception as e:                      # noqa: BLE001
        return f'{name} FAILED: {e}'


def snap_one(name):
    """Instantaneous snapshots (H2O_scatter_3d_snaps.py) for a v1.7 run."""
    import H2O_scatter_3d_snaps as S
    from isca import Experiment, Namelist
    last = S.last_restart(name)
    if last is None:
        return f'{name}: no restart archive found, skipped'
    rad_mod, nml = build(name)
    nml['main_nml']['minutes'] = S.SNAP_MINUTES
    exp = Experiment(exp_name(name), codebase=CB)
    exp.clear_rundir()
    exp.diag_table = S.snap_diag(rad_mod)
    exp.namelist = Namelist(nml)
    exp.run(last + 1, num_cores=R.NCORES, overwrite_data=True)
    return f'{name}: snapshots in run{last+1:04d}/atmos_inst.nc'


def timing_one(name, minutes):
    """Short fresh-start run (no data kept in the main run) to read the FMS clock table:
    which part of the model the time goes into."""
    from isca import Experiment, Namelist
    rad_mod, nml = build(name)
    nml['main_nml']['minutes'] = minutes
    exp = Experiment(exp_name(name) + '_timing', codebase=CB)
    exp.clear_rundir()
    exp.diag_table = R.make_diag(rad_mod)
    exp.namelist = Namelist(nml)
    t0 = time.time()
    exp.run(1, use_restart=False, num_cores=R.NCORES, overwrite_data=True)
    return f'{name}: {minutes} model min ({minutes*60//R.DT_ATMOS} steps) in {time.time()-t0:.0f} s wall'


CB = None

if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('-')]
    dry = '--dry-run' in sys.argv
    snap = '--snap' in sys.argv
    force = '--force' in sys.argv
    jobs = 1
    tmin = None
    if '--timing' in sys.argv:
        tmin = int(sys.argv[sys.argv.index('--timing') + 1])
        args = [a for a in args if a != str(tmin)]
    if '--jobs' in sys.argv:
        jobs = int(sys.argv[sys.argv.index('--jobs') + 1])
        args = [a for a in args if a != str(jobs)]
    names = args or DEFAULT_RUNS
    for n in names:
        if n not in RUNS and n not in REFERENCE_RUNS:
            sys.exit(f'unknown run {n}; choose from {list(RUNS) + list(REFERENCE_RUNS)}')
    assert (R.MINUTES_PER_RUN * 60) % R.DT_ATMOS == 0

    _, _, msg = R.get_opacities()
    print('\n'.join(msg))
    print(f'{N_RUNS} segments x {R.MINUTES_PER_RUN} min = {N_RUNS*R.MINUTES_PER_RUN/1440:.0f} days, '
          f'dt = {R.DT_ATMOS} s, {R.NCORES} cores per run')
    print('preflight:')
    for n in names:
        print(preflight(n))

    if dry:
        for n in names:
            _, nml = build(n)
            print(f'\n[{n}] two_stream_scatter_rad_nml:')
            for k, v in nml['two_stream_scatter_rad_nml'].items():
                print(f'    {k:30s} {v}')
        sys.exit(0)

    from isca import GreyCodeBase, GFDL_BASE
    CB = GreyCodeBase.from_directory(GFDL_BASE)
    compile_locked(CB, force)
    work = snap_one if snap else run_one
    if tmin is not None:
        work = functools.partial(timing_one, minutes=tmin)
    if jobs > 1:
        with mp.Pool(jobs) as pool:
            for out in pool.imap_unordered(work, names):
                print(out, flush=True)
    else:
        for n in names:
            out = work(n)
            print(out, flush=True)
            if 'FAILED' in out and len(names) == 1:
                sys.exit(1)
