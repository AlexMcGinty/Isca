"""Isca single-column experiment for Lambertian reflection in SW adding.

    python Scatter_reflective_surface_col.py --dry-run
    python Scatter_reflective_surface_col.py
    python Check_reflective_surface_col.py

Keep the incident flux at 1000 W m^-2 and vary the slant path, surface albedo
and atmospheric SW optical depth. Use generic opacity even at zero depth, so
the transparent cases exercise SW adding's actual lower boundary.
"""

import argparse
import os
from pathlib import Path

import Column_lw_scatter_phase3 as column


LEVELS = 8
SOLAR_CONSTANT = 4000.0
INCIDENT = SOLAR_CONSTANT / 4
OUTPUT_FILE = "atmos_step"
FIELDS = (
    "swdn_toa", "swup_toa", "swdn_sfc", "coszen", "rad_p_half", "tdt_solar",
    "flux_sw_up", "flux_sw_down", "flux_sw_down_direct",
)
RUNS = {
    f"{regime}_mu{mu_code}_a{albedo_code}": (tau, mu, albedo)
    for regime, tau in (("transparent", 0.0), ("conservative", 2.0))
    for mu_code, mu in (("05", 0.5), ("10", 1.0))
    for albedo_code, albedo in (("00", 0.0), ("03", 0.3), ("10", 1.0))
}


def experiment_name(case):
    return f"toi561b_col_sw_surface_{case}"


def output_path(case, data):
    return Path(data) / experiment_name(case) / "run0001" / f"{OUTPUT_FILE}.nc"


def build_namelist(case):
    tau, mu, albedo = RUNS[case]
    # Reuse the short-step column setup and an absorbing LW band. The checker
    # uses tdt_solar only, so LW heating is outside the SW budget being tested.
    nml = column.build_nml({
        "tau": 1.0, "omega": 0.0, "g": 0.0, "delta": False,
        "nlev": LEVELS, "Ta": 250.0, "Ts": 250.0,
    })
    nml["main_nml"]["seconds"] = 4 * column.DT_ATMOS
    nml["mixed_layer_nml"]["albedo_value"] = albedo
    nml["two_stream_scatter_rad_nml"].update(
        solar_constant=SOLAR_CONSTANT,
        coszen_fixed=mu,
        sw_solver="adding",
        lw_solver="dda",
        sw_sca_a=tau * column.GRAV / column.PS_PA,
    )
    return nml


def make_diag():
    from isca import DiagTable

    diag = DiagTable()
    diag.add_file(OUTPUT_FILE, column.DT_ATMOS, "seconds", time_units="seconds")
    for field in FIELDS:
        diag.add_field("two_stream_scatter", field, time_avg=False)
    return diag


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--only", nargs="+", choices=RUNS, metavar="CASE")
    args = parser.parse_args()
    cases = args.only or list(RUNS)
    for case in cases:
        tau, mu, albedo = RUNS[case]
        print(f"{case}: tau_SW={tau:g}, mu={mu:g}, albedo={albedo:g}")
    if args.dry_run:
        return 0

    from isca import ColumnCodeBase, Experiment, GFDL_BASE, Namelist

    data = os.environ["GFDL_DATA"]
    for case in cases:
        if output_path(case, data).parent.exists():
            parser.exit(1, f"Run output already exists for {case}. Select fresh cases with --only.\n")

    codebase = ColumnCodeBase.from_directory(GFDL_BASE)
    codebase.compile()
    for case in cases:
        experiment = Experiment(experiment_name(case), codebase=codebase)
        experiment.diag_table = make_diag()
        experiment.namelist = Namelist(build_namelist(case))
        experiment.run(1, use_restart=False, num_cores=1, overwrite_data=False)
        path = output_path(case, data)
        if not path.is_file():
            parser.exit(1, f"Missing column output: {path}\n")
        print(path, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
