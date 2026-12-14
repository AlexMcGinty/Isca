"""Check the H2O Rayleigh column matrix.

    python Check_H2O_Rayleigh_col.py
    python Check_H2O_Rayleigh_col.py --pressure 1 --mu 0.5 --data /path/to/Isca_data
"""

import argparse
import os
from pathlib import Path

import numpy as np

import Scatter_H2O_Rayleigh_col as experiment


FLUX_TOL = 1e-5 * experiment.INCIDENT  # W m⁻², allows for float32 diagnostics
COORD_TOL = 1e-6


def load_snapshot(path):
    import xarray as xr

    with xr.open_dataset(path, decode_times=False) as ds:
        missing = set(experiment.FIELDS) - set(ds.data_vars)
        if missing:
            raise ValueError(f"missing diagnostics: {', '.join(sorted(missing))}")
        incoming = ds.swdn_toa.values.reshape(ds.sizes["time"], -1)
        usable = np.flatnonzero(np.isfinite(incoming).all(axis=1) & (incoming > 0).all(axis=1))
        if not usable.size:
            raise ValueError("no populated radiation snapshots")
        return ds[list(experiment.FIELDS)].isel(time=int(usable[0])).load()


def field(snapshot, name, size=1):
    values = np.asarray(snapshot[name].values, dtype=float).squeeze()
    if values.shape != (() if size == 1 else (size,)) or not np.isfinite(values).all():
        raise ValueError(f"{name} has missing data or unexpected dimensions")
    return values


def max_abs(values):
    return np.max(np.abs(values))


def conservative_reflectance(tau, mu):
    """Conservative Eddington slab solution over a black surface, with g=0."""
    beam_lost = -np.expm1(-tau / mu)
    return (0.75 * tau + (0.5 - 0.75 * mu) * beam_lost) / (1 + 0.75 * tau)


def check_snapshot(snapshot, ps_bar, mu, mode):
    nlev = experiment.LEVELS + 1
    pressure = field(snapshot, "rad_p_half", nlev)
    dp = np.diff(pressure)
    if pressure[0] < 0 or np.any(dp <= 0):
        raise ValueError("interface pressure must increase from TOA to surface")
    incident = field(snapshot, "swdn_toa")
    reflected = field(snapshot, "swup_toa")
    surface_abs = field(snapshot, "swdn_sfc")
    beam = field(snapshot, "flux_sw_down_direct", nlev)
    diffuse = field(snapshot, "flux_sw_down", nlev)
    up = field(snapshot, "flux_sw_up", nlev)
    net_sw = field(snapshot, "flux_sw", nlev)
    lw = field(snapshot, "flux_lw", nlev)
    capacity = experiment.column.CP_AIR * dp / experiment.column.GRAV
    atm_abs = field(snapshot, "tdt_solar", nlev - 1) * capacity
    total_abs = field(snapshot, "tdt_rad", nlev - 1) * capacity

    absorption, scattering = experiment.opacity(mode)
    mass_above = (pressure - pressure[0]) / experiment.column.GRAV
    tau = (absorption + scattering) * mass_above
    expected_beam = experiment.INCIDENT * np.exp(-tau / mu)
    mu_error = abs(field(snapshot, "coszen") - mu)
    ps_error = abs(pressure[-1] / (ps_bar * experiment.PA_PER_BAR) - 1)
    metrics = {
        "surface pressure [relative]": (ps_error, 1e-4),
        "solar zenith cosine": (mu_error, COORD_TOL),
        "TOA incident SW": (abs(incident - experiment.INCIDENT), FLUX_TOL),
        "Beer–Lambert direct beam": (max_abs(beam - expected_beam), FLUX_TOL),
        "TOA reflected SW diagnostic": (abs(reflected - up[0]), FLUX_TOL),
        "no incoming TOA diffuse SW": (abs(diffuse[0]), FLUX_TOL),
        "no upward SW from black surface": (abs(up[-1]), FLUX_TOL),
        "surface SW absorption": (abs(surface_abs - beam[-1] - diffuse[-1]), FLUX_TOL),
        "SW flux component sum": (max_abs(net_sw - (up - diffuse - beam)), FLUX_TOL),
        "SW heating in each layer": (max_abs(atm_abs - np.diff(net_sw)), FLUX_TOL),
        "no LW flux divergence": (max_abs(np.diff(lw)), FLUX_TOL),
        "total heating equals SW heating": (max_abs(total_abs - atm_abs), FLUX_TOL),
        "SW column energy closure": (abs(incident - reflected - surface_abs - atm_abs.sum()), FLUX_TOL),
        "nonnegative SW absorption": (max(0.0, -float(atm_abs.min())), FLUX_TOL),
        "nonnegative diffuse flux": (max(0.0, -float(up.min()), -float(diffuse.min())), FLUX_TOL),
    }
    if mode == "absorption":
        metrics["zero diffuse SW in absorbing control"] = (max(max_abs(up), max_abs(diffuse)), FLUX_TOL)
    if mode == "conservative":
        expected_reflected = experiment.INCIDENT * conservative_reflectance(tau[-1], mu)
        metrics.update({
            "no SW absorption in any conservative layer": (max_abs(atm_abs), FLUX_TOL),
            "conservative slab TOA reflection": (abs(reflected - expected_reflected), FLUX_TOL),
            "conservative slab surface transmission": (
                abs(surface_abs - (experiment.INCIDENT - expected_reflected)), FLUX_TOL,
            ),
        })
    return metrics, (reflected, surface_abs, atm_abs.sum(), beam[-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=os.environ.get("GFDL_DATA"))
    args, pairs = experiment.select_pairs(parser)
    if args.data is None:
        parser.error("Set GFDL_DATA or pass --data.")
    passed = True
    for pressure, mu in pairs:
        print(f"{pressure} bar, mu = {mu:g}")
        results = {}
        for mode in experiment.MODES:
            path = experiment.output_path(args.data, pressure, mu, mode)
            try:
                metrics, results[mode] = check_snapshot(load_snapshot(path), pressure, mu, mode)
            except (OSError, ValueError, KeyError) as exc:
                print(f"  FAIL {mode}: {exc} ({path})")
                passed = False
                continue
            reflected, surface, atmosphere, direct_surface = results[mode]
            failures = [(label, error, tol) for label, (error, tol) in metrics.items() if error > tol]
            print(f"  {'FAIL' if failures else 'PASS'} {mode:12s} "
                  f"reflected={reflected:8.3f}  absorbed surface={surface:8.3f}  "
                  f"absorbed atmosphere={atmosphere:8.3f}  direct surface={direct_surface:8.3f} W m^-2")
            for label, error, tol in failures:
                print(f"    {label}: error {error:.4g} > {tol:g}")
            passed &= not failures
        if "absorption" in results and "mixed" in results:
            delta = results["mixed"][0] - results["absorption"][0]
            if delta <= FLUX_TOL:
                print(f"  FAIL Rayleigh did not increase TOA reflection: difference {delta:.4g} W m^-2")
                passed = False
            else:
                print(f"  Rayleigh change in Bond albedo: {delta / experiment.INCIDENT:+.6f}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
