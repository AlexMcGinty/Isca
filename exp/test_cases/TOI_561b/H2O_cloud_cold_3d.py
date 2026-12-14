"""
Cold-start (hysteresis) test for the 1 bar TOI-561b cloudy 3D run: does a cloudy dayside, once
it exists, sustain itself?

Why: every cloudy run so far (H2O_cloud_3d.py, H2O_cloud_ptop_3d.py, H2O_cloud_sio2_3d.py)
restarts from the clear, spun-up h2o_1bar_AD res0091. From that start the dayside stays clear
above ~260 hPa and the Bond albedo is ~0.08 at most (h2o_1bar_cld_rr_none: 0.084), against
0.74 (+0.08/-0.10) observed (Boucher et al. 2026, whose best GCMs have A_B = 0.6). Boucher et
al. argue that clouds condensing on the cooler parts of the dayside (morning limb) cool it
and so make more cloud, a feedback that raises the albedo. If that feedback runs away, the
model can have two equilibria, and a clear start only ever finds the clear one. The column
test supports a cloudy branch: the R&R MgSiO3 column (Scatter_cloud_port_col.py, rr_w9996_AD,
0.5 x dayside insolation) holds a cloud from the surface to the cap with albedo 0.916 and a
cloud interior of ~1460-1800 K, because almost no SW reaches below the cloud top.

Method: the physics is exactly that of the clear-start control h2o_1bar_cld_rr_none (R&R
optics, omega_SW = 0.99957, adding/dda, sp2 sponge, cld_vapour 'constant', cld_extent 'none',
no cap). Only the initial state changes: the atmosphere starts at rest at a uniform
temperature T0 below Tcond at every level, so every cell is cloudy at step 1, and the 5 m
mixed-layer surface starts at T0 too. T0 = 1700 K: Tcond(p) = cld_B / (cld_A - log10 P_bar
- log10 cld_mh) runs from 1818 K at the top full level (4.6 Pa) to 2507 K at the bottom
(T42 L40, 1 bar), so 1700 K clears it everywhere by >= 118 K. (The existing
H2O_cloud_3d.py --cold-start uses 2000 K, which is above Tcond in the top 5 levels,
4.6-87 Pa, so the column is not cloudy to the top.)

Runs (saved under TOI_561b/scatter_h2o_3d_SiO2/):
  h2o_1bar_cld_rr_cold1700    cloudy, cold start (the experiment)
  h2o_1bar_clr_cold1700       clear, the same cold start (cloud condensation and opacity off):
                              how fast the dayside warms with no cloud. If the cloudy run's
                              dayside stays cold for much longer than this, the cloud is
                              holding it, even if it burns off in the end.
Reference (already run): h2o_1bar_cld_rr_none, the same physics from the clear restart.

Possible outcomes
  1. Burn-off: the dayside cloud clears from the substellar point outward and the run ends
     at the control (albedo ~0.08, dayside cloud tops ~260 hPa): one equilibrium, and the
     feedback does not run away in this model (these opacities, unlimited vapour).
  2. A cloudy branch: high albedo stays, dayside cloud interior pinned near Tcond: two
     equilibria. Next: how far from the clear state the planet must be to tip over.
  3. In between: e.g. cloudy morning limb / high latitudes around a clear substellar region;
     the albedo can land anywhere between the branches.

Protocol: N_SEG = 30 segments (83 days; tau_rad ~ 0.5 d at 1 bar, but the circulation has to
spin up from rest). Steady when the per-segment albedo changes by < 0.005 over the last 10
segments and the heat storage passes (|.| < 1e-4 of the insolation): Check_cloud_3d.py prints
both. If still trending at 30, resume with --segments 60.
Diagnostics are those of H2O_cloud_3d.py (atmos_10period, atmos_movie every 60 min with
swup_toa / cld_p_ctop / t_surf: the burn-off front, if any, shows in the movie of
segments 1-3; atmos_snap3d).

Caveat: with cld_vapour 'constant' the cloud mass does not depend on the surface, so this
tests only the radiative-dynamical feedback. With the tracer (cld_vapour 'tracer', VapoRock
bottom boundary) a cooled surface outgasses less, which works against the feedback: run
that next if outcome 2 or 3.

Usage
  python H2O_cloud_cold_3d.py --dry-run                  # Tcond margin, namelist differences
  python H2O_cloud_cold_3d.py h2o_1bar_cld_rr_cold1700   # one run, N_SEG segments (resumes)
  python H2O_cloud_cold_3d.py --segments 60 ...          # extend
  sbatch run_h2o_cloud_cold_3d.sh                        # both runs as a SLURM array
Checks:
  python Check_cloud_cold_3d.py --outdir figs       # time series, burn-off front, verdict
  python Check_cloud_3d.py h2o_1bar_cld_rr_cold1700 h2o_1bar_cld_rr_none h2o_1bar_AD_sp2 --nseg 10
  python Check_cloud_3d.py h2o_1bar_clr_cold1700 h2o_1bar_AD_sp2 --nseg 10
Only the compile is serialised (the grey-codebase lock of H2O_scatter_3d_solvers.py). Do not
change or pull the code while runs are going.
"""

import copy
import sys

import numpy as np

import H2O_scatter_3d as R
import H2O_scatter_3d_solvers as S
import H2O_cloud_3d as C
import H2O_cloud_ptop_3d as P

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
EXP_ROOT = P.EXP_ROOT                  # TOI_561b/scatter_h2o_3d_SiO2, next to the control
BASE_CLOUD = 'h2o_1bar_cld_rr_AD'      # H2O_cloud_3d.py run whose namelist is copied
CONTROL = 'h2o_1bar_cld_rr_none'       # same physics from the clear restart (H2O_cloud_ptop_3d.py)
N_SEG = 30                             # x 4000 min = 83 days
MIN_MARGIN = 50.                       # K: T0 must sit this far below Tcond at every level

# name: (initial temperature [K], clouds on)
RUNS = {
    'h2o_1bar_cld_rr_cold1700': (1700., True),
    'h2o_1bar_clr_cold1700':    (1700., False),
}


def exp_name(name):
    return f'{EXP_ROOT}/{name}'


def build(name):
    t0, cloudy = RUNS[name]
    rad_mod, nml = C.build(BASE_CLOUD)
    nml = copy.deepcopy(nml)
    sr = nml['two_stream_scatter_rad_nml']
    sr['cld_extent'] = 'none'                     # as the control h2o_1bar_cld_rr_none
    if not cloudy:
        sr['do_cld_condensation'] = False
        sr['do_cld_lw_opacity'] = False
        sr['do_cld_sw_opacity'] = False
    nml['spectral_init_cond_nml']['initial_temperature'] = float(t0)
    nml['mixed_layer_nml']['tconst'] = float(t0)  # prescribe_initial_dist, delta_T = 0
    return rad_mod, nml


def tcond_margin(t0, nml, nlev=40):
    """min over full levels of Tcond - T0 at the reference surface pressure."""
    sr = nml['two_stream_scatter_rad_nml']
    ps = nml['spectral_dynamics_nml']['reference_sea_level_press']
    sh = R.sigma_half(nlev, **R.GRID)
    pf = 0.5 * (sh[1:] + sh[:-1]) * ps
    tc = sr['cld_B'] / (sr['cld_A'] - sr['cld_p_coeff'] * np.log10(pf / 1e5)
                        - sr['cld_mh_coeff'] * np.log10(sr['cld_mh']))
    i = int(np.argmin(tc - t0))
    return tc[i] - t0, pf[i], tc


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
        print(f'{name}: cold start from rest at {RUNS[name][0]:g} K', flush=True)
        exp.run(1, use_restart=False, num_cores=R.NCORES, overwrite_data=False)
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
          f'from rest, dt = {R.DT_ATMOS} s, {R.NCORES} cores; output under {EXP_ROOT}/; '
          f'control {CONTROL}')
    for n in names:
        t0, cloudy = RUNS[n]
        _, nml = build(n)
        m, p, _ = tcond_margin(t0, nml)
        print(f'  {n:28s} T0 = {t0:g} K, clouds {"on" if cloudy else "off"}; '
              f'min Tcond - T0 = {m:.0f} K at {p:.3g} Pa')
        if cloudy and m < MIN_MARGIN:
            sys.exit(f'{n}: T0 is within {MIN_MARGIN:g} K of Tcond (or above it): '
                     'the column would not start cloudy everywhere')
        d = done_segments(n)
        if d:
            print(f'      {d} segments done, resumes')

    if dry:
        _, base = C.build(BASE_CLOUD)
        for n in names:
            _, nml = build(n)
            for g in nml:
                diff = {k: v for k, v in nml[g].items() if base[g].get(k) != v}
                if diff:
                    print(f'  [{n}] {g} differs from {BASE_CLOUD}: {diff}')
        sys.exit(0)

    from isca import GreyCodeBase, GFDL_BASE
    S.CB = GreyCodeBase.from_directory(GFDL_BASE)
    S.compile_locked(S.CB, force)
    for n in names:
        print(run(n, nseg), flush=True)
