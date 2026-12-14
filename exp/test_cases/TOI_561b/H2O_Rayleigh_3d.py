"""Matched clear-sky 1-bar H2O Rayleigh experiment for TOI-561b.

Both runs start from h2o_1bar_AD res0091 with its original dynamics, sponge,
insolation and adding/DDA opacities. The only physics difference within the
pair is SW gas scattering. Both disable condensate clouds and rock vapour.

    python H2O_Rayleigh_3d.py --dry-run
    python H2O_Rayleigh_3d.py
    python Check_H2O_Rayleigh_3d.py

Each segment follows the baseline 4,000-model-minute protocol. Run with the
Isca environment inside an ARC allocation of 16 MPI tasks. The default 15
segments per case can be extended by resubmitting with --segments.
"""

import argparse
import os
from pathlib import Path

import H2O_scatter_3d as base
import H2O_scatter_3d_solvers as solvers
from Scatter_H2O_Rayleigh_col import RAYLEIGH_TAU_PER_BAR


SOURCE = "h2o_1bar_AD"
RESTART = "res0091.tar.gz"
RUNS = {"h2o_1bar_rayleigh_control": 0.0, "h2o_1bar_rayleigh_sw": RAYLEIGH_TAU_PER_BAR}
NSEGMENTS = 15
MEAN_FILE = "atmos_10period.nc"
SNAP_NAME = "atmos_rayleigh_snap"
SNAP_MINUTES = 2000
SNAP_FIELDS = (
    "rad_p_half", "coszen", "swdn_toa", "swup_toa", "swdn_sfc",
    "flux_sw_down_direct", "flux_sw_up", "flux_sw_down", "flux_sw", "flux_lw",
    "tdt_solar", "tdt_rad",
)


def build(name):
    module, nml = solvers.build(SOURCE)
    nml["idealized_moist_phys_nml"].update(do_sio2_tracer=False, sio2_cloud_vapour=False)
    nml["two_stream_scatter_rad_nml"].update(
        do_cld_condensation=False, do_cld_sw_opacity=False, do_cld_lw_opacity=False,
        do_test_cloud=False, g_asym=0.0, sw_sca_a=RUNS[name] * base.GRAV / 1e5,
    )
    return module, nml


def make_diag(module):
    diag = base.make_diag(module)
    diag.add_file(SNAP_NAME, SNAP_MINUTES, "minutes", time_units="minutes")
    for field in SNAP_FIELDS:
        diag.add_field(module, field, time_avg=False, files=[SNAP_NAME])
    return diag


def run_directory(data, name, segment):
    return Path(data) / base.exp_name(name) / f"run{segment:04d}"


def completed_segments(data, name):
    root = Path(data) / base.exp_name(name)
    completed = set()
    for directory in root.glob("run[0-9][0-9][0-9][0-9]"):
        segment = int(directory.name[3:])
        mean = directory / MEAN_FILE
        snapshot = directory / f"{SNAP_NAME}.nc"
        restart = root / "restarts" / f"res{segment:04d}.tar.gz"
        if not all(path.is_file() for path in (mean, snapshot, restart)):
            raise ValueError(f"Incomplete segment at {directory}; inspect it before resuming.")
        completed.add(segment)
    if completed != set(range(1, len(completed) + 1)):
        raise ValueError(f"Non-consecutive segments under {root}; inspect them before resuming.")
    return len(completed)


def run(codebase, name, start, end, restart, data, cores):
    from isca import Experiment, Namelist

    module, nml = build(name)
    exp = Experiment(base.exp_name(name), codebase=codebase)
    exp.namelist = Namelist(nml)
    exp.diag_table = make_diag(module)
    for segment in range(start, end + 1):
        print(f"{name}: running segment {segment}/{end}", flush=True)
        exp.run(segment, restart_file=str(restart) if segment == 1 else None,
                num_cores=cores, overwrite_data=False)
        output = run_directory(data, name, segment)
        if not (output / MEAN_FILE).is_file() or not (output / f"{SNAP_NAME}.nc").is_file():
            raise ValueError(f"Expected diagnostics were not written to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--segments", type=int, default=NSEGMENTS)
    parser.add_argument("--cores", type=int, default=base.NCORES)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.segments <= 9999 or args.cores < 1:
        parser.error("--segments must be 1–9999 and --cores must be positive.")
    if "GFDL_DATA" not in os.environ:
        parser.error("Set GFDL_DATA to the Isca output directory.")
    data = Path(os.environ["GFDL_DATA"])
    source = data / base.exp_name(SOURCE) / "restarts" / RESTART
    try:
        done = {name: completed_segments(data, name) for name in RUNS}
        print(f"Shared initial restart: {source}")
        for name in RUNS:
            _, nml = build(name)
            sw_sca = nml["two_stream_scatter_rad_nml"]["sw_sca_a"]
            print(f"{name}: sw_sca_a={sw_sca:.8g} m²/kg, {done[name]} completed, target {args.segments}")
        if not any(n < args.segments for n in done.values()):
            return 0
        if not all(done.values()) and not source.is_file():
            raise ValueError(f"Shared initial restart is missing: {source}")
        if args.dry_run:
            return 0

        from isca import GFDL_BASE, GreyCodeBase

        codebase = GreyCodeBase.from_directory(GFDL_BASE)
        solvers.compile_locked(codebase)
        for name, count in done.items():
            if count < args.segments:
                run(codebase, name, count + 1, args.segments, source, data, args.cores)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
