"""Check a matched clear-sky H2O Rayleigh GCM pair in Isca.

    python Check_H2O_Rayleigh_3d.py
    python Check_H2O_Rayleigh_3d.py --nseg 10 --data /path/to/Isca_data

Use the plotting environment. The checker reports global mean fluxes and
spin-up over the last common segments, tests instantaneous radiative transfer
in the last common segment, and compares SW heating in pressure and mu bins.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import xarray as xr

import H2O_Rayleigh_3d as experiment
import H2O_scatter_3d_checks as checks


MEAN_FIELDS = ("swdn_toa", "swup_toa", "olr", "ps", "temp", "pk", "bk")
FLUX_TOL = 1e-5
BEAM_TOL = 1e-4
HEATING_TOL = 1e-3
TOA_TOL = 5e-3
STORAGE_TOL = 1e-4
PRESSURE_BINS = np.array([0., 100., 1000., 10000., 50000., np.inf])
MU_BINS = np.array([0., 0.25, 0.5, 0.75, 1.0])


def read_field(ds, name, vertical=False):
    value = ds[name]
    axes = tuple(dim for dim in value.dims if dim not in ("lat", "lon"))
    if len(axes) != int(vertical):
        raise ValueError(f"unexpected dimensions for {name}: {value.dims}")
    result = np.asarray(value.transpose(*axes, "lat", "lon"), dtype=float)
    if not np.isfinite(result).all() or (result == -999.0).any():
        raise ValueError(f"missing values in {name}")
    return result


def grid(ds):
    return ds.lat.values, ds.lon.values


def mean_diagnostics(data, name, segments):
    times, fluxes, energies = [], [], []
    coordinates = None
    for segment in segments:
        path = experiment.run_directory(data, name, segment) / experiment.MEAN_FILE
        with xr.open_dataset(path, decode_times=False) as ds:
            times.append(np.asarray(ds.time.values))
            m = ds[list(MEAN_FIELDS)].mean("time", skipna=False).load()
        lat, lon = grid(m)
        if coordinates is None:
            coordinates = (lat, lon)
        elif not (np.array_equal(lat, coordinates[0]) and np.array_equal(lon, coordinates[1])):
            raise ValueError(f"grid changed within {name}")
        weights = checks.area_weights(lat, len(lon))
        fluxes.append([np.sum(read_field(m, field) * weights) for field in MEAN_FIELDS[:3]])
        ps = read_field(m, "ps")
        p = m.pk.values.reshape(-1, 1, 1) + m.bk.values.reshape(-1, 1, 1) * ps
        dp = np.diff(p, axis=0)
        if not np.isfinite(dp).all() or np.any(dp <= 0):
            raise ValueError(f"invalid mean pressure grid in {path}")
        energies.append(np.sum(read_field(m, "temp", vertical=True) * dp * weights)
                        * experiment.base.CP_AIR / experiment.base.GRAV)

    incoming, reflected, olr = np.mean(fluxes, axis=0)
    if incoming <= 0:
        raise ValueError(f"non-positive global mean insolation in {name}")
    elapsed = np.array([time.mean() for time in times])
    seconds = (elapsed - elapsed[0]) * 60.0  # atmos_10period uses minutes
    storage = np.polyfit(seconds, energies, 1)[0] / incoming if len(seconds) >= 3 else None
    return {
        "grid": coordinates, "time": np.concatenate(times), "incoming": incoming,
        "reflected": reflected, "absorbed": incoming - reflected, "olr": olr,
        "albedo": reflected / incoming, "residual": (incoming - reflected - olr) / incoming,
        "storage": storage,
    }


def max_abs(x):
    return np.max(np.abs(x))


def snapshot_checks(f, sw_abs, sw_sca):
    pressure = f["rad_p_half"]
    dp = np.diff(pressure, axis=0)
    if np.any(dp <= 0) or np.any(pressure < 0):
        raise ValueError("invalid radiation interface pressure")
    incident, mu = f["swdn_toa"], f["coszen"]
    scale = incident.max()
    lit = incident > 0
    if scale <= 0 or np.any(incident < 0) or np.any(lit & (mu <= 0)) or np.any(mu > 1.0 + 1e-6):
        raise ValueError("inconsistent incidence or cosine in radiation snapshot")

    # g = 0 so the delta scaling is the identity. Apply adding's per-layer
    # exponential cap and its final negligible-direct-flux cutoff.
    tau = (sw_abs + sw_sca) * dp / experiment.base.GRAV
    slant_depth = np.cumsum(np.minimum(tau / np.where(lit, mu, 1.0), 100.0), axis=0)
    beam = np.concatenate([incident[None], incident * np.exp(-slant_depth)], axis=0)
    beam = np.where(beam < incident * 1e-20, 0.0, beam)
    sw, lw = f["flux_sw"], f["flux_lw"]
    solar, heating = f["tdt_solar"], f["tdt_rad"]
    heat_scale = max(max_abs(solar), max_abs(heating))
    if heat_scale <= 0:
        raise ValueError("all radiative tendencies are zero")
    flux_to_heat = experiment.base.GRAV / (experiment.base.CP_AIR * dp)
    metrics = {
        "direct beam": (max_abs(f["flux_sw_down_direct"] - beam) / scale, BEAM_TOL),
        "SW heating": (max_abs(solar - np.diff(sw, axis=0) * flux_to_heat) / heat_scale, HEATING_TOL),
        "total heating": (
            max_abs(heating - np.diff(sw + lw, axis=0) * flux_to_heat) / heat_scale, HEATING_TOL,
        ),
        "SW flux components": (
            max_abs(sw - (f["flux_sw_up"] - f["flux_sw_down"] - f["flux_sw_down_direct"])) / scale, FLUX_TOL,
        ),
        "black surface SW reflection": (max_abs(f["flux_sw_up"][-1]) / scale, FLUX_TOL),
        "surface SW absorption": (max_abs(f["swdn_sfc"] + sw[-1]) / scale, FLUX_TOL),
        "TOA reflected SW": (max_abs(f["swup_toa"] - f["flux_sw_up"][0]) / scale, FLUX_TOL),
    }
    if (~lit).any():
        metrics["unilluminated SW flux"] = (
            max(max_abs(f[k][:, ~lit]) for k in ("flux_sw_up", "flux_sw_down", "flux_sw_down_direct")) / scale,
            FLUX_TOL,
        )
    return metrics


def heating_bins(f, weights):
    pressure = f["rad_p_half"]
    mu = f["coszen"]
    energy, mass = np.zeros((4, 5)), np.zeros((4, 5))
    for i, (lo_mu, hi_mu) in enumerate(zip(MU_BINS[:-1], MU_BINS[1:])):
        lit = (f["swdn_toa"] > 0) & (mu > lo_mu) & (mu <= hi_mu)
        for j, (lo_p, hi_p) in enumerate(zip(PRESSURE_BINS[:-1], PRESSURE_BINS[1:])):
            overlap = np.maximum(0.0, np.minimum(pressure[1:], hi_p) - np.maximum(pressure[:-1], lo_p))
            weight = overlap * weights * lit
            mass[i, j] = weight.sum()
            energy[i, j] = (weight * f["tdt_solar"]).sum()
    return energy, mass


def snapshots(data, name, segment):
    _, nml = experiment.build(name)
    opts = nml["two_stream_scatter_rad_nml"]
    path = experiment.run_directory(data, name, segment) / f"{experiment.SNAP_NAME}.nc"
    metrics, times = {}, []
    energy, mass = np.zeros((4, 5)), np.zeros((4, 5))
    with xr.open_dataset(path, decode_times=False) as ds:
        lat, lon = grid(ds)
        weights = checks.area_weights(lat, len(lon))
        for record in range(ds.sizes["time"]):
            frame = ds.isel(time=record)
            if not (frame.swdn_toa.values > 0).any():
                continue
            times.append(float(frame.time.values))
            f = {name: read_field(frame, name, name not in ("coszen", "swdn_toa", "swup_toa", "swdn_sfc"))
                 for name in experiment.SNAP_FIELDS}
            result = snapshot_checks(f, opts["sw_abs_a"], opts["sw_sca_a"])
            for label, (error, limit) in result.items():
                metrics[label] = (max(error, metrics.get(label, (0.0, limit))[0]), limit)
            num, den = heating_bins(f, weights)
            energy += num
            mass += den
    if not times:
        raise ValueError(f"no populated radiation snapshots in {path}")
    heating = np.divide(energy * 86400.0, mass, out=np.full_like(energy, np.nan), where=mass > 0)
    return np.array(times), metrics, heating


def compare(data, nseg):
    names = list(experiment.RUNS)
    done = {name: experiment.completed_segments(data, name) for name in names}
    last = min(done.values())
    if last == 0:
        raise ValueError(f"No completed common segments: {done}")
    first = max(1, last - nseg + 1)
    print(f"Completed segments: {done}")
    print(f"Comparing common segments {first} through {last}")
    control, rayleigh = (mean_diagnostics(data, name, range(first, last + 1)) for name in names)
    if not np.array_equal(control["time"], rayleigh["time"]):
        raise ValueError("Radiation means are not sampled at identical times")
    if any(not np.array_equal(a, b) for a, b in zip(control["grid"], rayleigh["grid"])):
        raise ValueError("The two experiments use different horizontal grids")

    print("\nGlobal means (fluxes in W m^-2)")
    for name, mean in zip(names, (control, rayleigh)):
        print(f"{name}: A_B={mean['albedo']:.7f}, reflected={mean['reflected']:.3f}, "
              f"absorbed={mean['absorbed']:.3f}, OLR={mean['olr']:.3f}")
        balance = "pass" if abs(mean["residual"]) <= TOA_TOL else "above tolerance"
        print(f"  TOA residual / insolation={mean['residual']:+.3e} ({balance}; limit {TOA_TOL:g})")
        if mean["storage"] is not None:
            drift = "pass" if abs(mean["storage"]) <= STORAGE_TOL else "above tolerance"
            print(f"  Atmospheric heat storage / insolation={mean['storage']:+.3e} ({drift}; limit {STORAGE_TOL:g})")
    delta = rayleigh["albedo"] - control["albedo"]
    print(f"Rayleigh Δ Bond albedo={delta:+.7f}")
    equal_incoming = abs(rayleigh["incoming"] - control["incoming"]) <= FLUX_TOL * control["incoming"]
    passed = delta > FLUX_TOL and control["albedo"] <= FLUX_TOL and equal_incoming
    if not passed:
        print("FAIL expected positive Rayleigh reflection, black clear control and matched incident flux")

    profiles, snapshot_times = [], []
    for name in names:
        times, metrics, heating = snapshots(data, name, last)
        snapshot_times.append(times)
        profiles.append(heating)
        print(f"\n{name}, segment {last}, {len(times)} instantaneous records")
        for label, (error, limit) in metrics.items():
            ok = error <= limit
            passed &= ok
            print(f"  {'PASS' if ok else 'FAIL'} {label:28s} {error:.3e} (limit {limit:g})")
    if not np.array_equal(*snapshot_times):
        raise ValueError("The two experiments have different populated snapshot times")

    print("\nRayleigh minus control SW heating (K/day, mass- and area-weighted)")
    print("    coszen      <1 hPa     1–10 hPa   10–100 hPa  100–500 hPa    >500 hPa")
    for lo, hi, change in zip(MU_BINS[:-1], MU_BINS[1:], profiles[1] - profiles[0]):
        print(f"{lo:4.2f}–{hi:4.2f} " + " ".join(f"{value:12.3f}" for value in change))
    return 0 if passed else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=os.environ.get("GFDL_DATA"))
    parser.add_argument("--nseg", type=int, default=5)
    args = parser.parse_args()
    if args.data is None or args.nseg < 1:
        parser.error("Set GFDL_DATA or pass --data and use a positive --nseg.")
    try:
        return compare(args.data, args.nseg)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
