"""Compare legacy Frierson grey and absorbing clouds in Isca's scatter module.

Run the three radiation configurations with and without condensate opacity,
at L40 and L160. The thermal state initially has a warm black surface beneath
an isothermal atmosphere. A 200 hPa cap holds the cloud deck in the same place
across schemes. Four one-second steps provide populated radiation snapshots.

    python Scatter_absorbing_cloud_limit_col.py --dry-run
    python Scatter_absorbing_cloud_limit_col.py
    python Check_absorbing_cloud_limit_col.py
"""

import argparse
import os
from pathlib import Path

import Column_lw_scatter_phase3 as column


LEVELS = (40, 160)
REGIMES = ("clear", "cloudy")
SCHEMES = ("grey", "hemi", "dda")
SOLAR_CONSTANT = 4000.0
INCIDENT = SOLAR_CONSTANT / 4.0
TA, TS = 1500.0, 1700.0
DT = 1
FILE = "atmos_step"
TAU_SW_GAS = 0.2
TAU_LW_GAS_EFFECTIVE = 0.4
Q_SW, Q_LW_PHYSICAL = 0.4, 0.1
CLOUD = {
    "do_cld_condensation": True, "do_cld_sw_opacity": True, "do_cld_lw_opacity": True,
    "cld_species": "MgSiO3", "cld_extent": "thick", "cld_thick_ptop": 2.0e4,
    "cld_A": 13.43, "cld_B": 28665.0, "cld_p_coeff": 1.0, "cld_mh_coeff": 1.0,
    "cld_mh": 100.0, "cld_x_gas": 1e-3, "cld_mu_gas": 100.8,
    "cld_r_part": 2e-7, "cld_rho_part": 3200.0, "cld_f_cond": 1e-4,
}
SHARED_FIELDS = (
    "swdn_toa", "swdn_sfc", "olr", "lwup_sfc", "lwdn_sfc", "flux_sw", "flux_lw",
    "tdt_solar", "tdt_rad", "cld_flag", "cld_mgas", "cld_tau_sw", "cld_tau_lw",
)
SCATTER_FIELDS = ("rad_p_half", "coszen", "flux_sw_down_direct", "swup_toa")


def experiment_name(regime, scheme, levels):
    return f"toi561b_col_abscloud_{regime}_{scheme}_L{levels}"


def output_path(data, regime, scheme, levels):
    return Path(data) / experiment_name(regime, scheme, levels) / "run0001" / f"{FILE}.nc"


def cloud_optics(regime, scheme):
    # Frierson's exp(-delta_tau) uses an effective diffuse depth. The
    # centred hemi closure has diffusivity 2 for pure absorption.
    factor = 2.0 if scheme == "grey" else 1.0
    opacity = 1.0 if regime == "cloudy" else 0.0
    return dict(cld_Q_sw_eff=opacity * Q_SW, cld_Q_lw_eff=opacity * factor * Q_LW_PHYSICAL)


def build_namelist(regime, scheme, levels):
    nml = column.build_nml({
        "tau": 0.0, "omega": 0.0, "g": 0.0, "delta": False,
        "nlev": levels, "Ta": TA, "Ts": TS,
    })
    nml["main_nml"].update(dt_atmos=DT, seconds=4 * DT)
    condensate = {**CLOUD, **cloud_optics(regime, scheme)}
    if scheme == "grey":
        nml["idealized_moist_phys_nml"].update(two_stream_gray=True, two_stream_scatter=False)
        del nml["two_stream_scatter_rad_nml"]
        pressure_ratio = column.PSTD_MKS / column.PS_PA
        nml["two_stream_gray_rad_nml"] = {
            **condensate,
            "rad_scheme": "frierson", "do_normal_integration_method": True,
            "solar_constant": SOLAR_CONSTANT, "del_sol": 0.0, "del_sw": 0.0,
            "do_seasonal": False, "do_tl": False, "do_closein": False,
            "atm_abs": TAU_SW_GAS * pressure_ratio, "sw_diff": 0.0, "solar_exponent": 1.0,
            "ir_tau_eq": TAU_LW_GAS_EFFECTIVE * pressure_ratio,
            "ir_tau_pole": TAU_LW_GAS_EFFECTIVE * pressure_ratio,
            "linear_tau": 1.0, "odp": 1.0,
            "cloud_albedo": 0.0, "do_toa_albedo": False,
            "do_cld_toa_albedo": False, "do_cld_sw_reflection": False,
        }
    else:
        nml["two_stream_scatter_rad_nml"].update(
            **condensate, solar_constant=SOLAR_CONSTANT, coszen_fixed=1.0,
            sw_solver="adding", lw_solver="centred" if scheme == "hemi" else "dda",
            sw_abs_a=TAU_SW_GAS * column.GRAV / column.PS_PA,
            lw_abs_a=0.5 * TAU_LW_GAS_EFFECTIVE * column.GRAV / column.PS_PA,
            cld_ssa_sw=0.0, cld_ssa_lw=0.0, cld_g_sw=0.0, cld_g_lw=0.0,
            cld_vapour="constant",
        )
    return nml


def make_diag(scheme):
    from isca import DiagTable

    diag = DiagTable()
    diag.add_file(FILE, DT, "seconds", time_units="seconds")
    diag.add_field("column", "ps", time_avg=False)
    module = "two_stream" if scheme == "grey" else "two_stream_scatter"
    fields = SHARED_FIELDS if scheme == "grey" else SHARED_FIELDS + SCATTER_FIELDS
    for field in fields:
        diag.add_field(module, field, time_avg=False)
    return diag


def selected_cases(parser):
    parser.add_argument("--levels", nargs="+", type=int, choices=LEVELS, default=LEVELS)
    parser.add_argument("--regime", nargs="+", choices=REGIMES, default=REGIMES)
    args = parser.parse_args()
    pairs = [(r, n) for r in dict.fromkeys(args.regime) for n in dict.fromkeys(args.levels)]
    return args, pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true")
    args, pairs = selected_cases(parser)
    cases = [(regime, scheme, levels) for regime, levels in pairs for scheme in SCHEMES]
    for regime, scheme, levels in cases:
        print(experiment_name(regime, scheme, levels), cloud_optics(regime, scheme))
    if args.dry_run:
        return 0

    from isca import ColumnCodeBase, Experiment, GFDL_BASE, Namelist

    data = os.environ["GFDL_DATA"]
    for case in cases:
        path = output_path(data, *case)
        if path.parent.exists():
            parser.exit(1, f"Output already exists: {path.parent}\n")
    codebase = ColumnCodeBase.from_directory(GFDL_BASE)
    codebase.compile()
    for regime, scheme, levels in cases:
        exp = Experiment(experiment_name(regime, scheme, levels), codebase=codebase)
        exp.diag_table = make_diag(scheme)
        exp.namelist = Namelist(build_namelist(regime, scheme, levels))
        exp.run(1, use_restart=False, num_cores=1, overwrite_data=False)
        path = output_path(data, regime, scheme, levels)
        if not path.is_file():
            parser.exit(1, f"Missing column output: {path}\n")
        print(path, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
