"""
Short continuation of the Scatter_H2O_3d.py runs that writes INSTANTANEOUS snapshots
(atmos_inst.nc), so Check_scatter_H2O_3d.py can run its exact (group A) tests without the
time-averaging error of the 400-min means.

For each requested run it restarts from the newest restart archive (res%04d.tar.gz), runs
SNAP_MINUTES more with identical physics, and writes snapshots every SNAP_EVERY minutes into
run<N+1>/atmos_inst.nc. Only atmos_inst.nc is written for this segment, so the time-mean files
the checker uses for groups B-D are untouched.

  python Scatter_H2O_3d_snap.py h2o_1bar_scatter h2o_1bar_grey
  python Scatter_H2O_3d_snap.py --ps 1
"""

import glob
import os
import re
import sys

import H2O_scatter_3d as R

SNAP_EVERY = 400          # minutes between snapshots
SNAP_MINUTES = 1200       # length of the continuation (3 snapshots; the last may lack radiation)
DATA = os.environ.get('GFDL_DATA', '/data/phys-pcdgroup/phys2519/Isca_data')


def snap_diag(rad_mod):
    from isca import DiagTable
    d = DiagTable()
    d.add_file('atmos_inst', SNAP_EVERY, 'minutes', time_units='minutes')
    f = 'atmos_inst'
    d.add_field('dynamics', 'ps', time_avg=False, files=[f])
    d.add_field('dynamics', 'bk', files=[f])
    d.add_field('dynamics', 'pk', files=[f])
    d.add_field('dynamics', 'temp', time_avg=False, files=[f])
    for x in ['olr', 'swdn_toa', 'swdn_sfc', 'lwdn_sfc', 'lwup_sfc', 'tdt_rad', 'tdt_solar',
              'flux_sw', 'flux_lw']:
        d.add_field(rad_mod, x, time_avg=False, files=[f])
    if rad_mod == 'two_stream_scatter':
        for x in ['swup_toa', 'coszen', 'flux_sw_down_direct', 'flux_sw_up', 'flux_sw_down']:
            d.add_field(rad_mod, x, time_avg=False, files=[f])
    return d


def last_restart(name):
    fl = glob.glob(os.path.join(DATA, R.exp_name(name), 'restarts', 'res*.tar.gz'))
    nums = [int(re.search(r'res(\d+)\.tar\.gz', f).group(1)) for f in fl]
    return max(nums) if nums else None


if __name__ == '__main__':
    args = sys.argv[1:]
    if '--ps' in args:
        ps = float(args[args.index('--ps') + 1])
        names = [n for n, (p, _, _) in R.RUNS.items() if p == ps]
    else:
        names = args
    if not names:
        sys.exit('usage: Scatter_H2O_3d_snap.py RUN [RUN ...] | --ps PS')

    kth, kv, msg = R.get_opacities()
    print('\n'.join(msg))
    from isca import GreyCodeBase, Experiment, Namelist, GFDL_BASE
    cb = GreyCodeBase.from_directory(GFDL_BASE)
    cb.compile()
    for n in names:
        last = last_restart(n)
        if last is None:
            print(f'{n}: no restart archive found, skipped')
            continue
        rad_mod, nml = R.build(n, kth, kv)
        nml['main_nml']['minutes'] = SNAP_MINUTES
        exp = Experiment(R.exp_name(n), codebase=cb)
        exp.clear_rundir()
        exp.diag_table = snap_diag(rad_mod)
        exp.namelist = Namelist(nml)
        print(f'{n}: restarting from res{last:04d}, writing run{last+1:04d}/atmos_inst.nc')
        exp.run(last + 1, num_cores=R.NCORES, overwrite_data=True)