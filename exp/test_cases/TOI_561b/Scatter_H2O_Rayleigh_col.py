"""Single-column H2O Rayleigh scattering validation in Isca.

Use 1 and 10 bar, mu = 0.5 and 1, and three SW opacity configurations.
The grey Rayleigh scattering depth is prescribed at 0.1 per bar, with g = 0.
The absorption-only and mixed cases use the H2O GCM's fitted SW absorption.
There is no cloud opacity, no LW atmospheric opacity, and the surface is black.

    python Scatter_H2O_Rayleigh_col.py --dry-run
    python Scatter_H2O_Rayleigh_col.py
    python Check_H2O_Rayleigh_col.py
"""

import argparse
import os
from pathlib import Path

import Column_lw_scatter_phase3 as column
import H2O_scatter_3d as gcm


PRESSURES_BAR = (1, 10)
ZENITH_COSINES = (0.5, 1.0)
MODES = ("absorption", "conservative", "mixed")
RAYLEIGH_TAU_PER_BAR = 0.10
PA_PER_BAR = 1e5
LEVELS, DT = 40, 1
SOLAR_CONSTANT = 4000.0
INCIDENT = SOLAR_CONSTANT / 4
FILE = "atmos_step"
FIELDS = (
    "rad_p_half", "coszen", "swdn_toa", "swup_toa", "swdn_sfc", "flux_sw",
    "flux_sw_down_direct", "flux_sw_down", "flux_sw_up", "tdt_solar", "tdt_rad", "flux_lw",
)


def opacity(mode):
    """Return grey SW absorption and Rayleigh scattering, both in m²/kg."""
    absorption = 0.0 if mode == "conservative" else gcm.get_opacities()[1]
    scattering = 0.0 if mode == "absorption" else RAYLEIGH_TAU_PER_BAR * column.GRAV / PA_PER_BAR
    return absorption, scattering


def experiment_name(ps_bar, mu, mode):
    return f"toi561b_col_h2o_rayleigh_{ps_bar}bar_mu{round(10 * mu):02d}_{mode}"


def output_path(data, ps_bar, mu, mode):
    return Path(data) / experiment_name(ps_bar, mu, mode) / "run0001" / f"{FILE}.nc"


def build_namelist(ps_bar, mu, mode):
    nml = column.build_nml({
        "tau": 0.0, "omega": 0.0, "g": 0.0, "delta": False,
        "nlev": LEVELS, "Ta": 250.0, "Ts": 250.0,
    })
    pressure = ps_bar * PA_PER_BAR
    absorption, scattering = opacity(mode)
    nml["main_nml"].update(dt_atmos=DT, seconds=4 * DT)
    nml["constants_nml"].update(pstd=pressure, pstd_mks=10 * pressure)
    nml["column_nml"]["reference_sea_level_press"] = pressure
    nml["two_stream_scatter_rad_nml"].update(
        solar_constant=SOLAR_CONSTANT, coszen_fixed=mu,
        sw_solver="adding", lw_solver="dda",
        sw_abs_a=absorption, sw_sca_a=scattering, g_asym=0.0,
        do_cld_condensation=False, do_cld_sw_opacity=False, do_cld_lw_opacity=False,
    )
    return nml


def make_diag():
    from isca import DiagTable

    diag = DiagTable()
    diag.add_file(FILE, DT, "seconds", time_units="seconds")
    for field in FIELDS:
        diag.add_field("two_stream_scatter", field, time_avg=False)
    return diag


def select_pairs(parser):
    parser.add_argument("--pressure", type=int, choices=PRESSURES_BAR, nargs="+", default=PRESSURES_BAR)
    parser.add_argument("--mu", type=float, choices=ZENITH_COSINES, nargs="+", default=ZENITH_COSINES)
    args = parser.parse_args()
    return args, [(p, mu) for p in dict.fromkeys(args.pressure) for mu in dict.fromkeys(args.mu)]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true")
    args, pairs = select_pairs(parser)
    cases = [(pressure, mu, mode) for pressure, mu in pairs for mode in MODES]
    for pressure, mu, mode in cases:
        absorption, scattering = opacity(mode)
        print(f"{experiment_name(pressure, mu, mode)}: SW absorption {absorption:.5g}, "
              f"Rayleigh scattering {scattering:.5g} m²/kg")
    if args.dry_run:
        return 0

    from isca import ColumnCodeBase, Experiment, GFDL_BASE, Namelist

    data = os.environ["GFDL_DATA"]
    for case in cases:
        path = output_path(data, *case)
        if path.parent.exists():
            parser.exit(1, f"Run output already exists: {path.parent}\n")

    codebase = ColumnCodeBase.from_directory(GFDL_BASE)
    codebase.compile()
    for case in cases:
        experiment = Experiment(experiment_name(*case), codebase=codebase)
        experiment.diag_table = make_diag()
        experiment.namelist = Namelist(build_namelist(*case))
        experiment.run(1, use_restart=False, num_cores=1, overwrite_data=False)
        path = output_path(data, *case)
        if not path.is_file():
            parser.exit(1, f"Missing column output: {path}\n")
        print(path, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
