"""Verify the matched SW absorbing limit and the scheme-specific LW transport.

    python Check_absorbing_cloud_limit_col.py
    python Check_absorbing_cloud_limit_col.py --data /path/to/Isca_data
"""

import argparse
import os
from pathlib import Path

import numpy as np
import xarray as xr

import Scatter_absorbing_cloud_limit_col as experiment


FLUX_TOL = 0.02  # W m^-2 for the 1000 W m^-2 incident shortwave flux
LW_ROUNDOFF = 5e-7  # relative to LW flux scale for float32 differences
LW_SOURCE_TOL = 1e-4  # relative to atmospheric blackbody flux for the isothermal reference
ANGLE_TOL = 1e-6
PRESSURE_TOL = 5.0  # Pa for matching surface pressure to the radiation grid
TAU_TOL = 2e-6
DDA_MU = np.array([0.2113248654051871, 0.7886751345948129])


def load_snapshot(path, scheme):
    fields = ("ps",) + experiment.SHARED_FIELDS
    if scheme != "grey":
        fields += experiment.SCATTER_FIELDS
    with xr.open_dataset(path, decode_times=False) as ds:
        missing = set(fields) - set(ds.data_vars)
        if missing:
            raise ValueError(f"missing diagnostics: {', '.join(sorted(missing))}")
        # Radiation uses the start-of-step timestamp. Some edge records are
        # empty. Use the earliest complete one, closest to the isothermal start.
        incoming = ds.swdn_toa.values.reshape(ds.sizes["time"], -1)
        olr = ds.olr.values.reshape(ds.sizes["time"], -1)
        usable = np.flatnonzero(np.isfinite(incoming).all(axis=1) & (incoming > 0).all(axis=1)
                                & np.isfinite(olr).all(axis=1) & (olr > 0).all(axis=1))
        if not usable.size:
            raise ValueError("no populated radiation snapshots")
        return ds[list(fields)].isel(time=int(usable[0])).load()


def field(snapshot, name, length=1):
    values = np.asarray(snapshot[name].values, dtype=float).squeeze()
    expected_shape = () if length == 1 else (length,)
    if values.shape != expected_shape or not np.isfinite(values).all():
        raise ValueError(f"missing or incorrectly shaped diagnostic {name}")
    return values


def surface_pressure(snapshot):
    units = snapshot["ps"].attrs.get("units", "Pa").lower()
    if units in {"hpa", "mb", "mbar"}:
        return 100 * field(snapshot, "ps")
    if units in {"pa", "pascal", "pascals"}:
        return field(snapshot, "ps")
    raise ValueError(f"unknown surface pressure units {units!r}")


def max_abs(values):
    return np.max(np.abs(values))


def lw_reference(scheme, layer_tau, surface_up):
    """Isothermal solution with the scheme's pure-absorption transmission."""
    if scheme == "hemi":
        # The centred hemispheric layer step is the [1/1] Pade
        # approximant to exp(-2 * delta_tau_physical).
        x = 0.5 * layer_tau
        transmit = (1 - x) / (1 + x)
        from_top = np.r_[1.0, np.cumprod(transmit)]
        from_bottom = np.r_[np.cumprod(transmit[::-1])[::-1], 1.0]
    else:
        depth = np.r_[0.0, np.cumsum(layer_tau)]
        if scheme == "grey":
            from_top = np.exp(-depth)
            from_bottom = np.exp(-(depth[-1] - depth))
        else:
            # DDA uses physical extinction and two Gauss directions per
            # hemisphere. Normalised hemispheric flux weights are mu_i.
            from_top = np.exp(-depth[:, None] / DDA_MU) @ DDA_MU
            from_bottom = np.exp(-(depth[-1] - depth[:, None]) / DDA_MU) @ DDA_MU
    source = experiment.column.STEFAN * experiment.TA**4
    down = source * (1 - from_top)
    up = source + (surface_up - source) * from_bottom
    return up - down, down[-1]


def check_snapshot(snapshot, regime, scheme, pressure):
    levels = len(pressure) - 1
    dp = np.diff(pressure)
    if not np.isfinite(pressure).all() or pressure[0] < 0 or np.any(dp <= 0):
        raise ValueError("radiation pressure must increase from TOA to surface")
    ps = experiment.column.PS_PA
    p_mid = (pressure[:-1] + pressure[1:]) / 2
    cloud_mask = p_mid >= experiment.CLOUD["cld_thick_ptop"]
    if not cloud_mask.any() or cloud_mask.all():
        raise ValueError("the pressure grid must resolve the clear region and cloudy deck")
    mass = field(snapshot, "cld_mgas", levels)
    sw_cloud = field(snapshot, "cld_tau_sw", levels)
    lw_cloud = field(snapshot, "cld_tau_lw", levels)
    q = experiment.cloud_optics(regime, scheme)
    geom = 3 * experiment.CLOUD["cld_f_cond"] / (4 * experiment.CLOUD["cld_r_part"] * experiment.CLOUD["cld_rho_part"])
    # These cloud metrics also apply to the clear control: the condensation
    # mask remains active while Q_SW and Q_LW are set to zero.
    expected_mass = dp / experiment.column.GRAV * experiment.CLOUD["cld_x_gas"] * (
        experiment.CLOUD["cld_mu_gas"] / experiment.column.MU_ATM
    ) * cloud_mask

    sw = field(snapshot, "flux_sw", levels + 1)
    lw = field(snapshot, "flux_lw", levels + 1)
    insolation = field(snapshot, "swdn_toa")
    olr = field(snapshot, "olr")
    surface_sw = field(snapshot, "swdn_sfc")
    surface_lw_up = field(snapshot, "lwup_sfc")
    surface_lw_down = field(snapshot, "lwdn_sfc")
    solar_abs = field(snapshot, "tdt_solar", levels) * experiment.column.CP_AIR * dp / experiment.column.GRAV
    total_abs = field(snapshot, "tdt_rad", levels) * experiment.column.CP_AIR * dp / experiment.column.GRAV

    # Frierson starts the gas optical depth at p=0, while adding starts at
    # the model top. Compare transmission after normalising by each TOA flux.
    top_offset = pressure[0] if scheme == "grey" else 0.0
    target_insolation = experiment.INCIDENT * np.exp(-experiment.TAU_SW_GAS * top_offset / ps)
    sw_depth = experiment.TAU_SW_GAS * (pressure - pressure[0]) / ps + np.r_[0.0, np.cumsum(sw_cloud)]
    sw_expected = -target_insolation * np.exp(-sw_depth)
    diffuse_factor = 1.0 if scheme == "dda" else 2.0
    input_cloud_factor = 2.0 if scheme == "grey" else 1.0
    lw_layer_tau = diffuse_factor * (0.5 * experiment.TAU_LW_GAS_EFFECTIVE * dp / ps
                                    + lw_cloud / input_cloud_factor)
    lw_expected, lw_down_expected = lw_reference(scheme, lw_layer_tau, surface_lw_up)
    lw_flux_tol = LW_ROUNDOFF * max(max_abs(lw), surface_lw_up, surface_lw_down)
    lw_source_tol = LW_SOURCE_TOL * experiment.column.STEFAN * experiment.TA**4

    metrics = {
        "surface pressure vs radiation grid [Pa]": (abs(surface_pressure(snapshot) - pressure[-1]), PRESSURE_TOL),
        "cloud mask at the pressure cap": (max_abs(field(snapshot, "cld_flag", levels) - cloud_mask), TAU_TOL),
        "condensible mass relative error": (
            max_abs(mass - expected_mass) / max_abs(expected_mass), 5e-4,
        ),
        "SW cloud depth formula": (max_abs(sw_cloud - q["cld_Q_sw_eff"] * geom * mass), TAU_TOL),
        "LW cloud depth formula": (max_abs(lw_cloud - q["cld_Q_lw_eff"] * geom * mass), TAU_TOL),
        "TOA incident SW": (abs(insolation - target_insolation), FLUX_TOL),
        "Beer-Lambert SW flux": (max_abs(sw - sw_expected), FLUX_TOL),
        "surface net SW": (abs(surface_sw + sw[-1]), FLUX_TOL),
        "SW layer heating": (max_abs(solar_abs - np.diff(sw)), FLUX_TOL),
        "total layer heating": (max_abs(total_abs - np.diff(sw + lw)), lw_flux_tol),
        "TOA LW flux": (abs(olr - lw[0]), lw_flux_tol),
        "surface net LW": (abs(surface_lw_up - surface_lw_down - lw[-1]), lw_flux_tol),
        "isothermal LW flux profile": (max_abs(lw - lw_expected), lw_source_tol),
        "isothermal downwelling LW at surface": (abs(surface_lw_down - lw_down_expected), lw_source_tol),
    }
    if scheme != "grey":
        metrics.update({
            "normal-incidence beam": (abs(field(snapshot, "coszen") - 1), ANGLE_TOL),
            "zero reflected SW": (abs(field(snapshot, "swup_toa")), FLUX_TOL),
            "net SW is the direct beam": (
                max_abs(sw + field(snapshot, "flux_sw_down_direct", levels + 1)), FLUX_TOL,
            ),
        })
    return metrics, (sw / insolation, sw_cloud, lw_cloud / input_cloud_factor, lw, float(olr), float(surface_lw_down))


def check_pair(data, regime, levels):
    snapshots = {
        scheme: load_snapshot(experiment.output_path(data, regime, scheme, levels), scheme)
        for scheme in experiment.SCHEMES
    }
    pressure = field(snapshots["hemi"], "rad_p_half", levels + 1)
    timings = [float(ds.time.values) for ds in snapshots.values()]
    if any(t != timings[0] for t in timings):
        raise ValueError(f"snapshot times differ across schemes: {timings}")

    passed = True
    results = {}
    for scheme, snapshot in snapshots.items():
        metrics, results[scheme] = check_snapshot(snapshot, regime, scheme, pressure)
        if scheme == "dda":
            metrics["DDA vs hemi interface pressure [Pa]"] = (
                max_abs(field(snapshot, "rad_p_half", levels + 1) - pressure), PRESSURE_TOL,
            )
        print(f"  {scheme:5s}  OLR={results[scheme][4]:9.3f}   LW down at surface={results[scheme][5]:9.3f} W m^-2")
        for label, (error, tolerance) in metrics.items():
            if error > tolerance:
                print(f"    FAIL {label}: {error:.4g} > {tolerance:g}")
                passed = False

    grey_sw, grey_stau, grey_ltau, grey_lw, _, _ = results["grey"]
    for scheme in ("hemi", "dda"):
        sw, stau, ltau, lw, _, _ = results[scheme]
        sw_difference = experiment.INCIDENT * max_abs(sw - grey_sw)
        print(f"  {scheme} vs grey: max SW difference {sw_difference:.4g} W m^-2 "
              f"(TOA-normalised); max LW difference {max_abs(lw - grey_lw):.4g} W m^-2")
        for label, error, tolerance in (
            ("matched SW flux", sw_difference, FLUX_TOL),
            ("matched SW cloud depth", max_abs(stau - grey_stau), TAU_TOL),
            ("matched physical LW cloud depth", max_abs(ltau - grey_ltau), TAU_TOL),
        ):
            if error > tolerance:
                print(f"    FAIL {label}: {error:.4g} > {tolerance:g}")
                passed = False
    return passed, max_abs(results["hemi"][3] - grey_lw)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=os.environ.get("GFDL_DATA"))
    args, pairs = experiment.selected_cases(parser)
    if args.data is None:
        parser.error("Set GFDL_DATA or pass --data.")
    passed = True
    hemi_errors = {}
    for regime, levels in pairs:
        print(f"{regime} L{levels}")
        try:
            ok, hemi_errors[regime, levels] = check_pair(args.data, regime, levels)
        except (OSError, ValueError, KeyError) as exc:
            print(f"  FAIL {exc}")
            ok = False
        print(f"  {'PASS' if ok else 'FAIL'} {regime} L{levels}")
        passed &= ok
    for regime in experiment.REGIMES:
        coarse = hemi_errors.get((regime, experiment.LEVELS[0]))
        fine = hemi_errors.get((regime, experiment.LEVELS[-1]))
        if coarse is not None and fine is not None:
            print(f"{regime}: max hemi–grey LW difference from L40 to L160: {coarse:.4g} -> {fine:.4g} W m^-2")
            # At very small errors the short spinup and output precision set
            # a floor. Require a decrease only above that floor.
            if fine > max(0.05, 0.75 * coarse):
                print("  FAIL centred LW difference did not decrease with resolution")
                passed = False
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
