"""
NaN bisection for the single-column setup.
Each test is a 1-hour run with output EVERY TIMESTEP, and changes one thing from
the full setup. The summary reports, per test, the first step at which each
variable goes non-finite.

Usage (from the directory containing your column script):
    python nan_bisect.py            # run all tests (isca_env), then try the summary
    python nan_bisect.py summary    # summary only (use an env with netCDF4/scipy, e.g. 'plotting')

Set SCRIPT below to your column script's module name (filename without .py).
"""
import sys, copy, importlib
import numpy as np

SCRIPT = 'Scatter_col'                      # <-- your column script (without .py)
DATA   = '/data/phys-pcdgroup/phys2519/Isca_data'

# ----------------------------------------------------------------------------
# Tests (each is a dict of {namelist_group: {key: value}} applied on top of base)
# ----------------------------------------------------------------------------
def merge(*ds):
    out = {}
    for d in ds:
        for g, kv in d.items():
            out.setdefault(g, {}).update(kv)
    return out

COLD  = {'column_init_cond_nml': {'initial_temperature': 300.},
         'mixed_layer_nml': {'tconst': 300.},
         'two_stream_gray_rad_nml': {'solar_constant': 1360.}}
MOIST = {'column_nml': {'initial_sphum': 1e-3},
         'mixed_layer_nml': {'evaporation': True}}

tests = {
    'moist':        MOIST,
    'cold_moist':   merge(COLD, MOIST),                                   # ~ column_test with grey RT
    'diff_simple':  {'diffusivity_nml': {'do_simple': True, 'do_entrain': False,
                                         'entr_ratio': 0.0, 'parcel_buoy': 0.0}},  # as in 3D runs
    'fixed_depth':  {'diffusivity_nml': {'fixed_depth': True, 'depth_0': 5000.}},
    'no_virt':      {'surface_flux_nml': {'use_virtual_temp': False}},
    'tiny_q':       {'column_nml': {'initial_sphum': 1e-10}},
}

# ----------------------------------------------------------------------------
def summary():
    import xarray as xr
    print('\nfirst non-finite step per variable')
    for t in tests:
        try:
            ds = xr.open_dataset(f'{DATA}/col_nan_test_{t}/run0001/atmos_step.nc',
                                 decode_times=False)
        except FileNotFoundError:
            print(f'{t:12s} no output'); continue
        hits = {}
        for v in ds.data_vars:
            a = ds[v]
            if 'time' not in a.dims or a.dtype.kind != 'f':
                continue
            bad = (~np.isfinite(a)).any([d for d in a.dims if d != 'time'])
            if bool(bad.any()):
                hits[v] = int(bad.argmax())
        print(f'{t:12s} ' + ('FINITE' if not hits else
              ', '.join(f'{k}@{v}' for k, v in sorted(hits.items(), key=lambda kv: kv[1]))))


def step_diag(dt):
    from isca import DiagTable
    d = DiagTable()
    d.add_file('atmos_step', dt, 'seconds', time_units='seconds')
    for f in ['temp', 'ucomp', 'sphum']:
        d.add_field('column', f, time_avg=False)
    for f in ['t_surf', 'flux_t']:
        d.add_field('mixed_layer', f, time_avg=False)
    for f in ['diff_t', 'diff_m', 'z_pbl']:
        d.add_field('vert_turb', f, time_avg=False)
    for f in ['olr', 'lwdn_sfc', 'tdt_rad']:
        d.add_field('two_stream', f, time_avg=False)
    return d


def run_tests():
    from isca import Experiment, Namelist
    S = importlib.import_module(SCRIPT)
    cb, base_nml, gray_nml, NCORES = S.cb, S.base_nml, S.gray_nml, S.NCORES

    cb.compile()
    for tname, changes in tests.items():
        nml = copy.deepcopy({**base_nml, **gray_nml})
        nml['idealized_moist_phys_nml']['two_stream_gray'] = True
        for grp, kv in changes.items():
            nml.setdefault(grp, {}).update(kv)
        dt = nml['main_nml']['dt_atmos']
        nml['main_nml'].update({'days': 0, 'hours': 1, 'minutes': 0, 'seconds': 0})

        exp = Experiment(f'col_nan_test_{tname}', codebase=cb)
        exp.clear_rundir()
        exp.diag_table = step_diag(dt)
        exp.namelist = Namelist(nml)
        try:
            exp.run(1, use_restart=False, num_cores=NCORES, overwrite_data=True)
        except Exception as e:
            print(f'{tname}: run failed ({e.__class__.__name__}) - check its log')


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'summary':
        summary()
    else:
        run_tests()
        try:
            summary()
        except Exception as e:
            print(f'\nRuns done; summary failed here ({e.__class__.__name__}). '
                  f'Run "python nan_bisect.py summary" in your plotting env.')