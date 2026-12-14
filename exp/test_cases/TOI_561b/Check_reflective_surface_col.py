"""Check the instantaneous Isca column SW budget and Lambertian boundary.

    python Check_reflective_surface_col.py
    python Check_reflective_surface_col.py --data /path/to/Isca_data
"""

import argparse
import os
from pathlib import Path

import numpy as np

import Scatter_reflective_surface_col as experiment


# The diagnostic file stores single-precision values. Normalise errors to
# TOA incident flux so the zero-flux tests use the same absolute error scale.
FLUX_TOL = 5e-6 * experiment.INCIDENT
ANGLE_TOL = 1e-6
PRESSURE_TOL = 1e-3 * experiment.column.PS_PA


def load_snapshot(path):
    import xarray as xr

    with xr.open_dataset(path, decode_times=False) as ds:
        missing = set(experiment.FIELDS) - set(ds.data_vars)
        if missing:
            raise ValueError(f"missing diagnostics: {', '.join(sorted(missing))}")
        # The column driver can write empty radiation records at the run edges.
        incoming = ds.swdn_toa.values.reshape(ds.sizes["time"], -1)
        usable = np.flatnonzero(np.isfinite(incoming).all(axis=1) & (incoming > 0).all(axis=1))
        if not usable.size:
            raise ValueError("no populated radiation snapshots")
        return ds[list(experiment.FIELDS)].isel(time=int(usable[-1])).load()


def check_snapshot(snapshot, tau, mu, albedo):
    def field(name, size):
        values = np.asarray(snapshot[name].values, dtype=float).squeeze()
        if values.shape != (() if size == 1 else (size,)) or not np.isfinite(values).all():
            raise ValueError(f"{name} has missing data or unexpected dimensions")
        return values

    def max_abs(values):
        return np.max(np.abs(values))

    levels = experiment.LEVELS
    pressure = field("rad_p_half", levels + 1)
    dp = np.diff(pressure)
    if pressure[0] < 0 or np.any(dp <= 0):
        raise ValueError("radiation interface pressure must increase from TOA to surface")
    beam = field("flux_sw_down_direct", levels + 1)
    down = field("flux_sw_down", levels + 1)
    up = field("flux_sw_up", levels + 1)
    incoming = field("swdn_toa", 1)
    reflected = field("swup_toa", 1)
    absorbed_surface = field("swdn_sfc", 1)  # Net SW down at the lower boundary
    absorbed_layers = field("tdt_solar", levels) * experiment.column.CP_AIR * dp / experiment.column.GRAV
    target = experiment.INCIDENT
    surface_down = beam[-1] + down[-1]
    expected_beam = target * np.exp(-tau * (pressure - pressure[0]) / (experiment.column.PS_PA * mu))
    checks = {
        "surface pressure near 1 bar": (abs(pressure[-1] - experiment.column.PS_PA), PRESSURE_TOL),
        "solar zenith cosine": (abs(field("coszen", 1) - mu), ANGLE_TOL),
        "incident TOA SW": (abs(incoming - target), FLUX_TOL),
        "direct beam through column": (max_abs(beam - expected_beam), FLUX_TOL),
        "zero incident diffuse SW": (abs(down[0]), FLUX_TOL),
        "reflected TOA diagnostic": (abs(reflected - up[0]), FLUX_TOL),
        "Lambertian surface reflection": (abs(up[-1] - albedo * surface_down), FLUX_TOL),
        "net SW absorbed at surface": (abs(absorbed_surface - (1 - albedo) * surface_down), FLUX_TOL),
        "zero SW absorption in each layer": (max_abs(absorbed_layers), FLUX_TOL),
        "column SW energy closure": (
            abs(incoming - reflected - absorbed_surface - absorbed_layers.sum()), FLUX_TOL,
        ),
    }
    if tau == 0:
        checks.update({
            "zero downward diffuse SW": (max_abs(down), FLUX_TOL),
            "upward SW equals A * F at every interface": (max_abs(up - albedo * target), FLUX_TOL),
            "surface absorbs (1 - A) * F": (abs(absorbed_surface - (1 - albedo) * target), FLUX_TOL),
        })
    if tau > 0 and down[-1] <= FLUX_TOL:
        checks["diffuse SW reaches the surface"] = (float("inf"), FLUX_TOL)
    if albedo == 1:
        checks["perfect reflector returns all SW to space"] = (abs(reflected - target), FLUX_TOL)
    return checks, (reflected, up[-1], down[-1], absorbed_surface)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=os.environ.get("GFDL_DATA"))
    parser.add_argument("--only", nargs="+", choices=experiment.RUNS, metavar="CASE")
    args = parser.parse_args()
    if args.data is None:
        parser.error("Set GFDL_DATA or pass --data.")
    cases = args.only or list(experiment.RUNS)
    n_pass = 0
    print("Fluxes in W m^-2")
    for case in cases:
        path = experiment.output_path(case, args.data)
        try:
            snapshot = load_snapshot(path)
            checks, (reflected, surface_up, surface_diffuse, absorbed) = check_snapshot(snapshot, *experiment.RUNS[case])
        except (OSError, ValueError, KeyError) as exc:
            print(f"FAIL {case}: {exc} ({path})")
            continue
        failures = [(name, value, tol) for name, (value, tol) in checks.items() if value > tol]
        print(f"{'FAIL' if failures else 'PASS'} {case:24s} "
              f"TOA up={reflected:8.3f}   surface up={surface_up:8.3f}   "
              f"surface diffuse down={surface_diffuse:8.3f}   surface absorbed={absorbed:8.3f}")
        for name, value, tol in failures:
            print(f"  {name}: error {value:.3e} (limit {tol:.3e})")
        n_pass += not failures
    print(f"{n_pass}/{len(cases)} cases passed")
    return 0 if n_pass == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
