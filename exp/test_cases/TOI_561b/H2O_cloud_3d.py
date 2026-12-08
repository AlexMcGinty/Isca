"""
First cloudy 3D TOI-561b run: two_stream_scatter_rad v1.8 condensate clouds (MgSiO3,
scattering) on the pure-H2O 1 bar setup of H2O_scatter_3d_solvers.py (h2o_1bar_AD: fitted
H2O opacities, adding / dda solvers, T42-ish 64 x 32 x 40 grid, sponge, close-in tidally
locked geometry, dt = 5 s, 4000-min segments).

The cloud top is free: cld_extent = 'none', so every cell with T < Tcond is cloudy and the
cloud top is set by condensation alone (no cld_thick_ptop cap). The column test
(Scatter_cloud_port_col.py) showed what to expect: a fully cloudy, cold deep cloud; above it
a partly cloudy layer pinned to Tcond whose flags switch on and off from step to step; and,
with no cap, cloud wherever the upper atmosphere is below Tcond (with an absorbing LW cloud
the column ran away to the model top). Watch the top levels: instantaneous winds stay at
4-10 km/s below 50 Pa with any sponge (the flow there is physical, see H2O_sponge_3d.py).

Sponge (SPONGE): the *_cld_rr_AD runs use sp2 from the Dec 8 sponge test (H2O_sponge_3d.py):
trayfric = -0.01 (14 min) with sponge_pbottom = 260 Ps Pa and do_conserve_energy unchanged.
It clears 5-52 Pa (<= 2.6 km/s) with no measurable change below 0.01 bar. The placeholder
*_cld_AD runs keep the base control sponge (trayfric = -0.5) so existing segments resume
unchanged. All runs set issue_oor_warnings = .false. (|u| exceeds the registered 1e4 m/s
range at the top levels and diag_manager would warn every step).

Cloud parameters: TOI_561b_grey_cloud.py values (cld_mh = 100, cld_x_gas = 1e-3,
Q_lw = 0.01, Q_sw = 2.76, r = 0.2 um, rho = 3200 kg/m3, f_cond = 0.01). Scattering
properties per run (OPTICS):
  'rr'          Roman & Rauscher (2019) Table 2 MgSiO3, with omega_SW from Mie instead of the
                rounded 1.00: ssa_sw / ssa_lw = 0.99957 / 0.16, g = 0.65 / 0.03. Mie for 0.2 um
                grains with R&R's visible index (1.7 + 1e-4 i), band mean over a 5300 K star.
                Column test (Scatter_cloud_port_col.py, rr_w9996_AD): steady cloud, no
                cloud-top flicker at L40-L160 (it starts between omega_SW = 0.999 and 0.99),
                albedo 0.916 vs 0.955 at omega_SW = 1.00, 7.7% of the SW absorbed in the cloud
  'placeholder' the first runs' values (ssa_sw / ssa_lw = 0.99 / 0.5, g = 0.5): the column
                showed a cloud-top thermostat with flags flickering at Tcond
The *_cld_rr_AD runs are the default; the *_cld_AD runs keep the placeholder optics so that
existing segments resume with the optics they started with. The column tests used
cld_extent = 'thick' (10 hPa cap); a free cloud top with the R&R optics has not been tested
in the column.

Output, besides the 400-min means of H2O_scatter_3d.py (atmos_10period, now with the cloud
fields):
  atmos_movie    instantaneous every MOVIE_MINUTES (60): cld_p_ctop, cld_p_cbase, olr,
                 swup_toa, swdn_toa, t_surf, ps  (2D only, ~60 kB per frame)
  atmos_snap3d   instantaneous every 400 min: temp, cld_flag, ucomp, ps (for cross-sections)
Movies: Plot_cloud_top_movie.py.

Start: from the newest restart of the clear h2o_1bar_AD run if it exists (the clouds then
form on a spun-up atmosphere, which is what the movie should show); --cold-start for the
namelist initial state (T = 2000 K everywhere, i.e. cloudy everywhere at step 1).

Usage
  python H2O_cloud_3d.py --dry-run               # namelist + start point, no Isca
  python H2O_cloud_3d.py                         # h2o_1bar_cld_rr_AD, N_RUNS segments
  python H2O_cloud_3d.py --segments 10           # stop after 10 segments (resume later)
  python H2O_cloud_3d.py h2o_10bar_cld_rr_AD     # optional 10 bar version
  python H2O_cloud_3d.py h2o_1bar_cld_AD         # placeholder optics (first run)
  python H2O_cloud_3d.py --cold-start
Rerunning resumes from the last finished segment. The compile shares the lock of
H2O_scatter_3d_solvers.py; do not change or pull the code while a run is going.
"""

import copy
import os
import sys

import H2O_scatter_3d as R
import H2O_scatter_3d_solvers as S

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
N_RUNS = 60                       # x 4000 min = 167 days (tau_rad ~ 0.5 d at 1 bar)
MOVIE_MINUTES = 60                # instantaneous 2D frames (rotation period 643 min)
SNAP3D_MINUTES = 400

# name: (Ps [bar], levels, clear run to start from, cloud optics)
RUNS = {
    'h2o_1bar_cld_rr_AD':  (1,  40, 'h2o_1bar_AD', 'rr'),
    'h2o_10bar_cld_rr_AD': (10, 40, 'h2o_10bar_AD', 'rr'),
    'h2o_1bar_cld_AD':     (1,  40, 'h2o_1bar_AD', 'placeholder'),
    'h2o_10bar_cld_AD':    (10, 40, 'h2o_10bar_AD', 'placeholder'),
}
DEFAULT_RUNS = ['h2o_1bar_cld_rr_AD']

CLOUD = {
    'cld_species': 'MgSiO3',
    'do_cld_condensation': True,
    'cld_A': 13.43, 'cld_B': 28665.0, 'cld_mh': 100.0, 'cld_p_coeff': 1.0, 'cld_mh_coeff': 1.0,
    'cld_extent': 'none',                         # free cloud top
    'do_cld_lw_opacity': True, 'do_cld_sw_opacity': True,
    'cld_x_gas': 1e-3, 'cld_mu_gas': 100.8,
    'cld_Q_lw_eff': 0.01, 'cld_Q_sw_eff': 2.76,
    'cld_r_part': 0.2e-6, 'cld_rho_part': 3.2e3, 'cld_f_cond': 0.01,
}
OPTICS = {
    'rr':          {'cld_ssa_sw': 0.99957, 'cld_ssa_lw': 0.16, 'cld_g_sw': 0.65, 'cld_g_lw': 0.03},
    'placeholder': {'cld_ssa_sw': 0.99, 'cld_ssa_lw': 0.5, 'cld_g_sw': 0.5, 'cld_g_lw': 0.5},
}
# damping_driver_nml overrides per optics; None = base_namelist control sponge
SPONGE = {
    'rr':          {'trayfric': -0.01},           # sp2 (H2O_sponge_3d.py, Dec 8)
    'placeholder': None,                          # sp0, as the existing segments started
}
CLD_2D = ['cld_p_ctop', 'cld_p_cbase']
CLD_3D = ['cld_flag', 'cld_tau_sw', 'cld_tau_lw', 'cld_tcond']


# ----------------------------------------------------------------------------
def build(name):
    ps_bar, nlev, _, optics = RUNS[name]
    kth, kv, _ = R.get_opacities()
    rad_mod, flag, rad = R.rad_namelist('scatter', ps_bar, kth, kv)
    nml = {**R.base_namelist(ps_bar, nlev), **copy.deepcopy(rad)}
    nml['idealized_moist_phys_nml'][flag] = True
    if SPONGE[optics]:
        nml['damping_driver_nml'].update(SPONGE[optics])
    nml['diag_manager_nml']['issue_oor_warnings'] = False
    sr = nml['two_stream_scatter_rad_nml']
    sr['sw_solver'] = 'adding'
    sr['lw_solver'] = 'dda'
    sr.update(CLOUD)
    sr.update(OPTICS[optics])
    return rad_mod, nml


def make_diag(rad_mod):
    diag = R.make_diag(rad_mod)                   # atmos_10period, 400-min means
    for f in CLD_2D + CLD_3D:
        diag.add_field(rad_mod, f, time_avg=True, files=['atmos_10period'])
    diag.add_file('atmos_movie', MOVIE_MINUTES, 'minutes', time_units='minutes')
    for f in CLD_2D + ['olr', 'swup_toa', 'swdn_toa']:
        diag.add_field(rad_mod, f, time_avg=False, files=['atmos_movie'])
    diag.add_field('mixed_layer', 't_surf', time_avg=False, files=['atmos_movie'])
    diag.add_field('dynamics', 'ps', time_avg=False, files=['atmos_movie'])
    diag.add_file('atmos_snap3d', SNAP3D_MINUTES, 'minutes', time_units='minutes')
    for f in ['ps', 'temp', 'ucomp']:
        diag.add_field('dynamics', f, time_avg=False, files=['atmos_snap3d'])
    diag.add_field('dynamics', 'bk', files=['atmos_snap3d'])
    diag.add_field('dynamics', 'pk', files=['atmos_snap3d'])
    diag.add_field(rad_mod, 'cld_flag', time_avg=False, files=['atmos_snap3d'])
    return diag


def start_point(name, cold):
    """(restart archive or None, message)."""
    if cold:
        return None, 'cold start (namelist initial state)'
    clear = RUNS[name][2]
    import H2O_scatter_3d_snaps as SN
    last = SN.last_restart(clear)
    if last is None:
        return None, f'no restart of {clear} found: cold start'
    f = os.path.join(SN.DATA, R.exp_name(clear), 'restarts', f'res{last:04d}.tar.gz')
    return f, f'start from {clear} res{last:04d} ({f})'


def done_segments(name):
    import H2O_scatter_3d_snaps as SN
    last = SN.last_restart(name)
    return last or 0


def run(name, nseg, cold):
    from isca import Experiment, Namelist
    rad_mod, nml = build(name)
    exp = Experiment(R.exp_name(name), codebase=S.CB)
    exp.clear_rundir()
    exp.diag_table = make_diag(rad_mod)
    exp.namelist = Namelist(nml)
    first = done_segments(name) + 1
    if first == 1:
        restart, msg = start_point(name, cold)
        print(f'{name}: {msg}', flush=True)
        if restart is None:
            exp.run(1, use_restart=False, num_cores=R.NCORES, overwrite_data=False)
        else:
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
    cold = '--cold-start' in sys.argv
    force = '--force' in sys.argv
    nseg = N_RUNS
    if '--segments' in sys.argv:
        nseg = int(sys.argv[sys.argv.index('--segments') + 1])
        args = [a for a in args if a != str(nseg)]
    names = args or DEFAULT_RUNS
    for n in names:
        if n not in RUNS:
            sys.exit(f'unknown run {n}; choose from {list(RUNS)}')

    _, _, msg = R.get_opacities()
    print('\n'.join(msg))
    print(f'{nseg} segments x {R.MINUTES_PER_RUN} min = {nseg*R.MINUTES_PER_RUN/1440:.0f} days, '
          f'dt = {R.DT_ATMOS} s, {R.NCORES} cores; movie frames every {MOVIE_MINUTES} min '
          f'({R.MINUTES_PER_RUN // MOVIE_MINUTES} per segment)')
    for n in names:
        if done_segments(n) == 0:
            print(f'  {n}: {start_point(n, cold)[1]}')
        else:
            print(f'  {n}: {done_segments(n)} segments done, resumes')

    if dry:
        for n in names:
            _, nml = build(n)
            print(f'\n[{n}] two_stream_scatter_rad_nml:')
            for k, v in nml['two_stream_scatter_rad_nml'].items():
                print(f'    {k:30s} {v}')
        sys.exit(0)

    from isca import GreyCodeBase, GFDL_BASE
    S.CB = GreyCodeBase.from_directory(GFDL_BASE)
    S.compile_locked(S.CB, force)
    for n in names:
        print(run(n, nseg, cold), flush=True)
