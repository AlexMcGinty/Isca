"""Validate cloudy 3D radiative transfer from a mature 10-bar MgSiO3 restart.

Run with the Isca environment and check with a NumPy/xarray/NetCDF environment.
Apply the accompanying rad_p_half diagnostic before compiling Isca.

  python H2O_cloud_10bar_scatter_check.py --dry-run
  python H2O_cloud_10bar_scatter_check.py
  python H2O_cloud_10bar_scatter_check.py --check /path/to/atmos_cloud_rad.nc

The experiment inherits h2o_10bar_cld_rr_AD physics. The default continuation
runs for 30 model minutes and writes instantaneous diagnostics every 5 minutes.
Output goes into a separate experiment named for the source restart.
"""

import argparse
import os
from pathlib import Path

import H2O_cloud_3d as cloud
import H2O_scatter_3d as base


SOURCE = "h2o_10bar_cld_rr_AD"
FILE = "atmos_cloud_rad"
INTERVAL_MINUTES = 5
HEATING_TOL = 1e-3
FLUX_TOL = 1e-5
BEAM_TOL = 1e-4
FIELDS = (
    "rad_p_half", "flux_sw", "flux_lw", "flux_sw_down_direct", "flux_sw_down",
    "flux_sw_up", "flux_lw_up", "flux_lw_down", "tdt_rad", "tdt_solar",
    "swdn_toa", "coszen", "cld_tau_sw",
)


def run(args, module, namelist):
    data = Path(os.environ["GFDL_DATA"])
    if args.restart is None:
        restarts = (data / base.exp_name(SOURCE) / "restarts").glob("res*.tar.gz")
        latest = max(
            (path for path in restarts if path.name[3:-7].isdigit()),
            key=lambda path: int(path.name[3:-7]), default=None,
        )
        if latest is None:
            raise ValueError(f"No restart found for {SOURCE}. Supply --restart.")
        restart = latest
    else:
        restart = args.restart.resolve()
    if not restart.is_file():
        raise ValueError(f"Restart file is missing: {restart}")

    restart_name = restart.name.partition(".tar.gz")[0]
    name = base.exp_name(f"{SOURCE}_radcheck_{restart_name}")
    directory = data / name / "run0001"
    output = directory / f"{FILE}.nc"
    print(f"Source restart: {restart}")
    print(f"Snapshot output: {output}")
    print(f"{args.minutes} model minutes, snapshots every {INTERVAL_MINUTES} min")
    if args.dry_run:
        return 0
    if directory.exists():
        raise ValueError(f"{directory} already exists. Use --check {output} to analyse it.")

    from isca import DiagTable, Experiment, GFDL_BASE, GreyCodeBase, Namelist
    from H2O_scatter_3d_solvers import compile_locked

    codebase = GreyCodeBase.from_directory(GFDL_BASE)
    compile_locked(codebase)
    diag = DiagTable()
    diag.add_file(FILE, INTERVAL_MINUTES, "minutes", time_units="minutes")
    for field in FIELDS:
        diag.add_field(module, field, time_avg=False, files=[FILE])

    namelist["main_nml"]["minutes"] = args.minutes
    experiment = Experiment(name, codebase=codebase)
    experiment.namelist = Namelist(namelist)
    experiment.diag_table = diag
    experiment.run(1, restart_file=str(restart), num_cores=args.cores, overwrite_data=False)
    if not output.is_file():
        raise ValueError(f"Expected snapshot file was not written: {output}")
    print(f"Check with: python {Path(__file__).name} --check {output}")
    return 0


def reference_beam(pressure, cloud_tau, incident, mu, kv, cloud_ssa, cloud_g):
    """Adding-solver direct beam for absorbing gas plus the single cloud species."""
    import numpy as np

    gas_tau = kv * np.diff(pressure, axis=0) / base.GRAV
    tau_scaled = gas_tau + (1.0 - cloud_ssa * cloud_g**2) * cloud_tau
    lit = (incident > 0.0) & (mu > 0.0)
    slant_tau = tau_scaled / np.where(lit, mu, 1.0)
    depth = np.cumsum(np.minimum(slant_tau, 100.0), axis=0)
    below_top = incident * np.exp(-depth)
    below_top[below_top < incident * 1e-20] = 0.0
    return np.concatenate([incident[None], below_top], axis=0) * lit


def snapshot_metrics(fields, optics):
    import numpy as np

    pressure = fields["rad_p_half"]
    dp = np.diff(pressure, axis=0)
    incident = fields["swdn_toa"]
    solar_scale = incident.max()
    tau = fields["cld_tau_sw"]
    mu = fields["coszen"]
    sw, lw = fields["flux_sw"], fields["flux_lw"]
    beam = fields["flux_sw_down_direct"]
    if (dp <= 0.0).any() or (pressure < 0.0).any() or (tau < 0.0).any():
        raise ValueError("Invalid pressure ordering or negative cloud optical depth")
    if (incident < 0.0).any() or ((mu <= 0.0) & (incident > 0.0)).any():
        raise ValueError("Inconsistent incident shortwave and solar zenith cosine")

    def max_abs(x):
        return np.abs(x).max()

    sw_heat = np.diff(sw, axis=0) * base.GRAV / (base.CP_AIR * dp)
    lw_heat = np.diff(lw, axis=0) * base.GRAV / (base.CP_AIR * dp)
    solar = fields["tdt_solar"]
    total = fields["tdt_rad"]
    longwave = total - solar
    heat_scale = max(max_abs(total), max_abs(solar), max_abs(longwave))
    if heat_scale == 0.0:
        raise ValueError("All saved heating rates are zero in an illuminated snapshot")
    residuals = (
        np.abs(solar - sw_heat) / heat_scale,
        np.abs(longwave - lw_heat) / heat_scale,
        np.abs(total - (sw_heat + lw_heat)) / heat_scale,
    )
    beam_expected = reference_beam(
        pressure, tau, incident, mu, optics["sw_abs_a"], optics["cld_ssa_sw"], optics["cld_g_sw"],
    )
    beam_error = np.abs(beam - beam_expected) / solar_scale
    sw_up, sw_down = fields["flux_sw_up"], fields["flux_sw_down"]
    lw_up, lw_down = fields["flux_lw_up"], fields["flux_lw_down"]
    metrics = {
        "SW heating": (residuals[0].max(), HEATING_TOL),
        "LW heating": (residuals[1].max(), HEATING_TOL),
        "total heating": (residuals[2].max(), HEATING_TOL),
        "delta-scaled direct beam": (beam_error.max(), BEAM_TOL),
        "SW flux components": (max_abs(sw - (sw_up - sw_down - beam)) / solar_scale, FLUX_TOL),
        "LW flux components": (max_abs(lw - (lw_up - lw_down)) / solar_scale, FLUX_TOL),
        "black surface SW up": (max_abs(sw_up[-1]) / solar_scale, FLUX_TOL),
        "LW down at TOA": (max_abs(lw_down[0]) / solar_scale, FLUX_TOL),
    }
    dark = incident == 0.0
    if dark.any():
        dark_sw = max(max_abs(x[:, dark]) for x in (beam, sw_up, sw_down))
        metrics["unilluminated SW flux"] = (dark_sw / solar_scale, FLUX_TOL)
    return metrics, residuals[2], solar_scale


def check(path, optics):
    import numpy as np
    import xarray as xr

    covered = dict.fromkeys(
        ("clear lit", "cloudy lit terminator", "cloudy unilluminated", "lit cloud with SW tau >= 1"),
        False,
    )
    passed = True
    valid = 0
    reflected = 0.0
    with xr.open_dataset(path, decode_times=False) as ds:
        missing = set(FIELDS) - set(ds.data_vars)
        if missing:
            raise ValueError(f"Missing radiation diagnostics: {', '.join(sorted(missing))}")
        if set(ds.swdn_toa.dims) != {"time", "lat", "lon"}:
            raise ValueError(f"Unexpected horizontal dimensions: {ds.swdn_toa.dims}")
        # Use geometric distance from the substellar point to include grazing close-in light.
        gc = np.cos(np.deg2rad(ds.lat.values[:, None])) * np.cos(np.deg2rad(ds.lon.values - 180.0))
        terminator = np.abs(gc) <= np.cos(np.deg2rad(75.0))

        for record in range(ds.sizes["time"]):
            snap = ds.isel(time=record)
            if not (snap.swdn_toa.values > 0.0).any():
                print(f"Record {record + 1}: skipped, no positive radiation input")
                continue
            fields = {}
            for name in FIELDS:
                field = snap[name]
                vertical = [dim for dim in field.dims if dim not in ("lat", "lon")]
                values = field.transpose(*vertical, "lat", "lon").to_numpy().astype(float)
                if not np.isfinite(values).all() or (values == -999.0).any():
                    raise ValueError(f"Record {record + 1} contains missing values in {name}")
                fields[name] = values
            valid += 1
            print(f"\nRecord {record + 1} (time {snap.time.item():g})")
            metrics, heat_error, solar_scale = snapshot_metrics(fields, optics)
            for label, (value, limit) in metrics.items():
                ok = value <= limit
                passed &= ok
                print(f"  {'PASS' if ok else 'FAIL'}  {label:25s} {value:.3e} (limit {limit:.0e})")
            lit = fields["swdn_toa"] > 0.0
            tau = fields["cld_tau_sw"].sum(axis=0)
            masks = {
                "clear lit": lit & (tau == 0.0),
                "cloudy lit terminator": lit & (tau > 0.0) & terminator,
                "cloudy unilluminated": ~lit & (tau > 0.0),
                "lit cloud with SW tau >= 1": lit & (tau >= 1.0),
            }
            for label, mask in masks.items():
                if mask.any():
                    covered[label] = True
                    print(f"  {label:28s} {mask.sum():5d} columns, max total heating error "
                          f"{heat_error[:, mask].max():.3e} of snapshot peak")
            cloudy_lit = lit & (tau > 0.0)
            if cloudy_lit.any():
                reflected = max(reflected, fields["flux_sw_up"][0, cloudy_lit].max() / solar_scale)

    if valid == 0:
        print("FAIL  No usable radiation snapshots")
        return 1
    for label, seen in covered.items():
        if not seen:
            print(f"FAIL  No coverage for {label}")
    active_scattering = reflected > FLUX_TOL
    print(f"{'PASS' if active_scattering else 'FAIL'}  Cloudy lit reflection / peak incident SW: {reflected:.3e}")
    return 0 if passed and all(covered.values()) and active_scattering else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--check", type=Path, help="existing atmos_cloud_rad.nc to validate")
    parser.add_argument("--restart", type=Path, help=f"override the newest restart of {SOURCE}")
    parser.add_argument("--minutes", type=int, default=30, help="model minutes in the diagnostic segment")
    parser.add_argument("--cores", type=int, default=base.NCORES)
    args = parser.parse_args()
    if args.minutes < 2 * INTERVAL_MINUTES or args.minutes % INTERVAL_MINUTES or args.cores < 1:
        parser.error("Use positive --cores and --minutes of at least 10 in multiples of 5.")
    try:
        module, namelist = cloud.build(SOURCE)
        optics = namelist["two_stream_scatter_rad_nml"]
        if args.check:
            return check(args.check, optics)
        return run(args, module, namelist)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
