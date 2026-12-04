"""
Checks for the 3D clear-sky pure-H2O runs of Scatter_H2O_3d.py.

Run selection: every run in Scatter_H2O_3d.RUNS whose output exists, optionally filtered by
surface pressure. Cross-run tests (scatter vs grey, L40 vs L60) only run when both members exist.

  python Check_scatter_H2O_3d.py --ps 1            # the 1 bar pair
  python Check_scatter_H2O_3d.py --ps 1 --plot     # + summary figure check_h2o_3d_1bar.png
  python Check_scatter_H2O_3d.py                   # every run with output
Group A uses an instantaneous snapshot (atmos_inst.nc from Scatter_H2O_3d_snap.py) when one
exists; on time means it is limited by averaging nonlinear functions of ps(t) and uses loose
tolerances (a missing slant path still fails them by ~10x).
Options: --nfiles N  time-mean over the last N output files (default 1 = last 4000 min)
         --trend N   spin-up trend over the last N files (default 10)

Tests (conventions taken from the F90: fluxes positive up, flux_sw_down* positive down,
tdt = g/cp dF/dp with F at half levels; scatter mu = coszen = min(insolation/S, 1);
grey Frierson SW = insolation exp(-atm_abs p/pstd_mks) = insolation exp(-kappa_v p/g), no 1/mu)

 A  exact (float32 / time-mean precision)
   A1  scatter: swup_toa = flux_sw_up = diffuse flux_sw_down = 0           (omega = 0, black sfc)
   A2  nightside (insolation = 0): swdn_sfc = tdt_solar = direct beam = 0
   A3  scatter direct beam = swdn_toa exp(-kappa_v p/(g mu)) in every column (slant path)
   A4  grey SW down = swdn_toa exp(-kappa_v p/g)                            (no slant path)
   A5  substellar SW flux profile vs p: scatter == grey                     (mu = 1 there)
   A6  tdt_solar = heating from the analytic beam                           (both schemes)
   A7  tdt_rad = g/cp d(flux_sw + flux_lw)/dp                               (both schemes)
   A8  global-mean swdn_toa: scatter == grey (same close-in geometry); reported vs S/4
   A9  substellar longitude: scatter == grey
 B  energy / equilibrium
   B1  TOA balance  <swdn_toa - swup_toa> = <olr>
   B2  surface balance swdn_sfc + lwdn_sfc - lwup_sfc - flux_t = 0 (global mean; max reported)
   B3  atmospheric budget  <net TOA> - <net surface> = 0
   B4  spin-up over the last --trend files: heat-storage rate cp (ps/g) dT/dt and OLR trend as
       fractions of <ins> (the mass-weighted T trend itself is reported: deep, optically thick
       layers keep adjusting slowly without affecting the OLR)
 C  physics (reported)
   C1  substellar T(p) vs analytic hemi RE (mu = 1, no internal flux)
   C2  scatter - grey: OLR and T binned by angular distance from the substellar point
   C3  day/night brightness T, OLR ratio, hot-spot offset, peak zonal-mean jet
   C5  bolometric phase curve from disc-integrated OLR: amplitude and peak offset
 D  numerics
   D1  level-to-level zig-zag: max |T[k+1] - 2T[k] + T[k-1]|
   D2  L40 vs L60 (when both exist)
   D3  NaNs; 'ILL-CONDITIONED' / NaN in any log files found under the run directory
   D4  top-level |u| (time-mean fields; sponge / wind spikes)
"""

import argparse
import glob
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
import H2O_scatter_3d as R                                    # noqa: E402

DATA = os.environ.get('GFDL_DATA', '/data/phys-pcdgroup/phys2519/Isca_data')
STEFAN = 5.6734e-8           # Isca constants_mod (NOT CODATA): lwup_sfc and olr use this
GRAV, CP, S_STAR = R.GRAV, R.CP_AIR, R.S_STAR

# tolerances
TOL_EXACT = 1e-6             # A1, A2 (relative to S)
TOL_BEAM = 1e-4              # A3, A4, A5 (relative to S; time-mean of exp(-tau(ps(t))))
TOL_HEAT = 1e-3              # A6, A7 (relative to max |tdt|)
TOL_TOA = 5e-3               # B1, B3 (relative to <swdn_toa>)
TOL_SFC = 1e-3               # B2 global mean (relative to <swdn_toa>)
TOL_STORE = 1e-4             # B4: heat-storage rate cp (ps/g) dT/dt as a fraction of <ins>
TOL_OLRTR = 1e-3             # B4: OLR trend, fraction of <ins> per 100 days
# group A on TIME MEANS is limited by averaging nonlinear functions of ps(t) (beam, dF/dp):
TOL_BEAM_MEAN = 1e-2         # A3-A5 on means (a missing slant path gives ~1e-1)
TOL_HEAT_MEAN = 5e-2         # A6, A7 on means


# ----------------------------------------------------------------------------
# I/O and geometry
# ----------------------------------------------------------------------------
def files_of(name):
    return sorted(glob.glob(os.path.join(DATA, R.exp_name(name), 'run*', 'atmos_10period.nc')))


def open_mean(files):
    import xarray as xr
    ds = xr.open_mfdataset(files, decode_times=False, combine='by_coords') if len(files) > 1 \
        else xr.open_dataset(files[0], decode_times=False)
    return ds.mean('time', keep_attrs=True).load(), ds


def area_weights(lat_deg, nlon):
    """Gaussian weights if lat is a Gaussian grid, else cos(lat)."""
    n = len(lat_deg)
    x, w = np.polynomial.legendre.leggauss(n)
    lat_g = np.degrees(np.arcsin(x))
    order = np.argsort(lat_deg)
    if np.allclose(np.asarray(lat_deg)[order], lat_g, atol=0.01):
        wl = np.empty(n)
        wl[order] = w
    else:
        wl = np.cos(np.radians(lat_deg))
    W = np.repeat(wl[:, None], nlon, axis=1)
    return W / W.sum()


def gmean(f, W):
    return float((np.asarray(f) * W).sum())


def p_half_of(ds):
    """p_half [Pa] (phalf, lat, lon) = pk + bk ps."""
    pk = np.asarray(ds['pk']).reshape(-1, 1, 1)
    bk = np.asarray(ds['bk']).reshape(-1, 1, 1)
    return pk + bk * np.asarray(ds['ps'])[None]


def heating_from_flux(F_up, ph):
    """tdt [K/s] from a positive-up flux at half levels (phalf, lat, lon), as in the F90."""
    return (F_up[1:] - F_up[:-1]) * GRAV / (CP * (ph[1:] - ph[:-1]))


def angle_from(lat, lon, lon_ss):
    la, lo = np.meshgrid(np.radians(lat), np.radians(lon - lon_ss), indexing='ij')
    return np.degrees(np.arccos(np.clip(np.cos(la) * np.cos(lo), -1, 1)))


def wrap(d):
    return (d + 180.) % 360. - 180.


# ----------------------------------------------------------------------------
# Per-run analysis
# ----------------------------------------------------------------------------
class Fields:
    """Geometry and helpers for one 2D/3D state (a time mean or a single snapshot)."""
    def __init__(self, ds, W, lat, lon, scatter, kv):
        self.ds, self.W, self.lat, self.lon = ds, W, lat, lon
        self.scatter, self.kv = scatter, kv
        self.ph = p_half_of(ds)
        self.pf = 0.5 * (self.ph[1:] + self.ph[:-1])
        self.ins = ds.swdn_toa.values
        self.jss, self.iss = np.unravel_index(np.argmax(self.ins), self.ins.shape)
        self.lon_ss = float(lon[self.iss])
        self.night = self.ins <= 0.0
        # Surface pressure the RADIATION used, from the beam's attenuation down to the deepest
        # half level k where it is still measurable (F_k > 1e-6 F_toa, bk_k > 0):
        #   ps_rad = -g mu ln(F_k / F_toa) / (kappa_v bk_k)       (pk = 0 for uneven_sigma)
        # The written ps can sit one leapfrog time level away from p_half(current).
        ps = np.asarray(ds['ps'])
        pk = np.asarray(ds['pk']).reshape(-1, 1, 1)
        bk = np.asarray(ds['bk']).reshape(-1, 1, 1)
        mu = self.mu()
        F, Ft = self.sw_down(), self.ins
        Ft_safe = np.where(Ft > 0, Ft, 1.0)
        meas = (F > 1e-6 * Ft_safe[None]) & (bk > 0.05)
        kdeep = np.where(meas.any(0), meas.shape[0] - 1 - np.argmax(meas[::-1], axis=0), 0)
        Fk = np.take_along_axis(F, kdeep[None], 0)[0]
        bkk = bk[kdeep, 0, 0]
        self.valid = (Ft > 0) & (mu > 0) & meas.any(0) & (pk.max() == 0)
        with np.errstate(divide='ignore', invalid='ignore'):
            ps_rad = -GRAV * mu * np.log(Fk / Ft_safe) / (kv * bkk)
        self.ps_rad = np.where(self.valid, ps_rad, ps)
        self.ps_rel = np.where(self.valid, self.ps_rad / ps - 1, 0.0)
        self.ph_rad = pk + bk * self.ps_rad[None]

    def mu(self):
        return self.v('coszen') if self.scatter else np.where(self.ins > 0, 1.0, 0.0)

    def v(self, f):
        return self.ds[f].values

    def sw_down(self):
        """Downward SW at half levels (positive down)."""
        if self.scatter:
            return self.v('flux_sw_down_direct') + self.v('flux_sw_down')
        return -self.v('flux_sw')                        # grey: sw_up = albedo * ... = 0

    def beam_pred(self, ph=None):
        ph = self.ph if ph is None else ph
        mu = self.mu()
        with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
            pred = self.ins[None] * np.exp(-self.kv * ph / (GRAV * mu[None]))
        return np.where((mu > 0)[None], pred, 0.0)


def load_snapshot(name):
    """Last snapshot with radiation fields filled, from the newest atmos_inst.nc (or None).
    The record at the very end of a run can have zero radiation fields (radiation output is
    stamped at the start of a step), so take the last record with swdn_toa > 0."""
    import xarray as xr
    fl = sorted(glob.glob(os.path.join(DATA, R.exp_name(name), 'run*', 'atmos_inst.nc')))
    if not fl:
        return None, None
    d = xr.open_dataset(fl[-1], decode_times=False)
    for it in range(d.sizes['time'] - 1, -1, -1):
        di = d.isel(time=it)
        if float(di.swdn_toa.max()) > 0:
            return di.load(), f'{os.path.basename(os.path.dirname(fl[-1]))} t={float(di.time):.0f}'
    return None, None


class Run:
    def __init__(self, name, nfiles, ntrend, kth, kv):
        self.name = name
        self.ps_bar, self.nlev, self.scheme = R.RUNS[name]
        self.scatter = self.scheme == 'scatter'
        self.kth, self.kv = kth, kv
        fl = files_of(name)
        self.nfiles_total = len(fl)
        self.m, _ = open_mean(fl[-nfiles:])
        self.trend_files = fl[-ntrend:]
        m = self.m
        self.lat, self.lon = m.lat.values, m.lon.values
        self.W = area_weights(self.lat, len(self.lon))
        self.mean = Fields(m, self.W, self.lat, self.lon, self.scatter, kv)
        sd, self.snap_label = load_snapshot(name)
        self.snap = Fields(sd, self.W, self.lat, self.lon, self.scatter, kv) if sd is not None \
            else None
        # shortcuts used by groups B-D (time means)
        f = self.mean
        self.ph, self.pf, self.ins = f.ph, f.pf, f.ins
        self.jss, self.iss, self.lon_ss, self.night = f.jss, f.iss, f.lon_ss, f.night
        self.theta = angle_from(self.lat, self.lon, self.lon_ss)

    def v(self, f):
        return self.m[f].values

    def exact_src(self):
        """(fields, label, tol_beam, tol_heat) for group A."""
        if self.snap is not None:
            return self.snap, 'snap', TOL_BEAM, TOL_HEAT
        return self.mean, 'mean', TOL_BEAM_MEAN, TOL_HEAT_MEAN


# ----------------------------------------------------------------------------
# Reporting helpers
# ----------------------------------------------------------------------------
results = []

def report(tag, run, desc, value, tol=None, fmt='{:.2e}'):
    if tol is None:
        status = 'INFO'
    else:
        status = 'PASS' if (np.isfinite(value) and abs(value) <= tol) else 'FAIL'
    results.append(status)
    val = fmt.format(value) if isinstance(value, (float, np.floating, int)) else str(value)
    tols = '' if tol is None else f'(tol {tol:.0e})'
    print(f'  {tag:3s} {run:24s} {desc:52s} {val:>12s} {tols:>11s} {status}')


def header(t):
    print(f'\n=== {t} ===')


# ----------------------------------------------------------------------------
# Tests
# ----------------------------------------------------------------------------
def tests_A(runs, pairs):
    header('A. exact checks  [snap] = instantaneous snapshot, [mean] = time mean (loose tol)')
    print('      [snap] tests use the surface pressure the radiation used (ps_rad, from the beam);'
          ' A3b/A4b check it against the written ps')
    for r in runs:
        f, lab, tb, th = r.exact_src()
        nm = f'{r.name} [{lab}]'
        if r.scatter:
            a1 = max(np.abs(f.v('swup_toa')).max(), np.abs(f.v('flux_sw_up')).max(),
                     np.abs(f.v('flux_sw_down')).max()) / S_STAR
            report('A1', nm, 'max |swup_toa|, |flux_sw_up|, |diffuse down| / S', a1, TOL_EXACT)
        n = f.night
        a2 = [np.abs(f.v('swdn_sfc'))[n].max() if n.any() else 0.0,
              np.abs(f.v('tdt_solar'))[:, n].max() * CP * r.ps_bar * 1e5 / GRAV if n.any() else 0.0]
        if r.scatter and n.any():
            a2.append(np.abs(f.v('flux_sw_down_direct'))[:, n].max())
            report('A2', nm, 'nightside: coszen = 0 where insolation = 0',
                   float(np.abs(f.v('coszen'))[n].max()), TOL_EXACT)
        report('A2', nm, f'nightside ({n.mean()*100:.0f}% of cols): max SW quantity / S',
               max(a2) / S_STAR, TOL_EXACT)
        ph = f.ph_rad if lab == 'snap' else f.ph
        if lab == 'snap':
            report('A3b' if r.scatter else 'A4b', nm,
                   f'ps used by radiation vs written ps: max rel diff ({f.valid.mean()*100:.0f}% cols)',
                   float(np.abs(f.ps_rel).max()), 5e-3)
            j, i = np.unravel_index(np.argmax(np.abs(f.ps_rel)), f.ps_rel.shape)
            report('', nm, f'   worst column: lat {r.lat[j]:.0f}, lon {r.lon[i]:.0f}, '
                   f'angle from substellar {r.theta[j, i]:.0f} deg', float(f.ps_rel[j, i]))
        err = np.abs(f.sw_down() - f.beam_pred(ph)).max() / S_STAR
        if r.scatter:
            report('A3', nm, 'direct beam vs ins exp(-kv p/(g mu)), max err / S', err, tb)
            report('A3', nm, 'coszen at the max-insolation column (no equator point)',
                   float(f.v('coszen')[f.jss, f.iss]), fmt='{:.4f}')
        else:
            report('A4', nm, 'SW down vs ins exp(-kv p/g), max err / S', err, tb)
        ts = f.v('tdt_solar')
        tdt_pred = heating_from_flux(-f.beam_pred(ph), ph)
        report('A6', nm, 'tdt_solar vs analytic-beam heating, max err / max',
               np.abs(ts - tdt_pred).max() / np.abs(ts).max(), th)
        tr = f.v('tdt_rad')
        tr_pred = heating_from_flux(f.v('flux_sw') + f.v('flux_lw'), ph)
        ts_pred = heating_from_flux(f.v('flux_sw'), ph)
        if lab == 'snap':
            # exact only where ps_rad is known (lit columns with a measurable beam); elsewhere
            # the written ps may be a time level off, so those columns are reported only
            vm = f.valid[None]
            e_tr = np.abs(np.where(vm, tr - tr_pred, 0)).max() / np.abs(tr).max()
            e_ts = np.abs(np.where(vm, ts - ts_pred, 0)).max() / np.abs(ts).max()
            report('A7', nm, 'tdt_rad vs g/cp dF_net/dp (ps_rad columns), max err / max', e_tr, th)
            report('A7', nm, 'tdt_solar vs g/cp dF_sw/dp (ps_rad columns), max err / max', e_ts, th)
            report('', nm, '   other columns (written ps): tdt_rad max err / max',
                   np.abs(np.where(vm, 0, tr - tr_pred)).max() / np.abs(tr).max())
        else:
            report('A7', nm, 'tdt_rad vs g/cp dF_net/dp, max err / max',
                   np.abs(tr - tr_pred).max() / np.abs(tr).max(), th)
            report('A7', nm, 'tdt_solar vs g/cp dF_sw/dp, max err / max',
                   np.abs(ts - ts_pred).max() / np.abs(ts).max(), th)

    for s, g in pairs:
        (fs, ls, tbs, _), (fg, lg, tbg, _) = s.exact_src(), g.exact_src()
        tag = f'{s.ps_bar}bar pair [{ls}/{lg}]'
        # A5: substellar flux profile vs p. The grids have no equator point, so the column
        # has mu slightly < 1: scatter F(p) must equal grey F(p/mu). ln F is linear in p for
        # a beam, so interpolating ln F is exact.
        mu = float(fs.v('coszen')[fs.jss, fs.iss])
        Fs = fs.sw_down()[:, fs.jss, fs.iss]
        Fg = fg.sw_down()[:, fg.jss, fg.iss]
        phs = fs.ph_rad if ls == 'snap' else fs.ph
        phg = fg.ph_rad if lg == 'snap' else fg.ph
        ps_, pg_ = phs[:, fs.jss, fs.iss] / mu, phg[:, fg.jss, fg.iss]
        ok = (Fs > 1e-6 * Fs[0]) & (pg_.min() <= ps_) & (ps_ <= pg_.max())
        okg = Fg > 0
        lnFg = np.interp(ps_[ok], pg_[okg], np.log(Fg[okg]))
        a5 = np.abs(Fs[ok] - np.exp(lnFg)).max() / S_STAR
        report('A5', tag, f'substellar SW flux: scatter(p) vs grey(p/mu), mu={mu:.4f}', a5,
               max(tbs, tbg))
        a8 = gmean(s.ins, s.W) / gmean(g.ins, g.W) - 1
        report('A8', tag, 'global-mean insolation scatter/grey - 1', a8, TOL_EXACT)
        report('A8', tag, 'global-mean insolation / (S/4)', gmean(s.ins, s.W) / (S_STAR / 4),
               fmt='{:.5f}')
        report('A9', tag, f'substellar lon: scatter {s.lon_ss:.1f}, grey {g.lon_ss:.1f}',
               abs(wrap(s.lon_ss - g.lon_ss)), 1e-6, fmt='{:.1f}')


def tests_B(runs):
    header('B. energy and equilibrium')
    for r in runs:
        ins = gmean(r.ins, r.W)
        up = gmean(r.v('swup_toa'), r.W) if r.scatter else 0.0
        olr = gmean(r.v('olr'), r.W)
        b1 = (ins - up - olr) / ins
        report('B1', r.name, f'TOA (ASR - OLR)/<ins>, Bond albedo {up/ins:.1e}', b1, TOL_TOA)
        sfc = r.v('swdn_sfc') + r.v('lwdn_sfc') - r.v('lwup_sfc') - r.v('flux_t')
        report('B2', r.name, 'surface residual, global mean / <ins>', gmean(sfc, r.W) / ins, TOL_SFC)
        report('B2', r.name, 'surface residual, max |column| / S', np.abs(sfc).max() / S_STAR)
        b3 = ((ins - up - olr) - gmean(sfc, r.W)) / ins
        report('B3', r.name, 'atmosphere (net TOA - net sfc) / <ins>', b3, TOL_TOA)
        # B4 spin-up trend
        if len(r.trend_files) >= 3:
            import xarray as xr
            t, Tm, Om = [], [], []
            for f in r.trend_files:
                d = xr.open_dataset(f, decode_times=False)
                for it in range(d.sizes['time']):
                    di = d.isel(time=it)
                    ph = p_half_of(di)
                    dp = ph[1:] - ph[:-1]
                    Tm.append(float((di.temp.values * dp * r.W).sum() / (dp * r.W).sum()))
                    Om.append(gmean(di.olr.values, r.W))
                    t.append(float(di.time) / 1440. if 'minutes' in d.time.attrs.get('units', 'minutes')
                             else float(di.time))
            t = np.array(t)
            r.series = (t, np.array(Tm), np.array(Om) / ins)
            kT = np.polyfit(t - t[0], Tm, 1)[0] * 100          # K / 100 d
            kO = np.polyfit(t - t[0], Om, 1)[0] * 100 / ins    # fraction of <ins> / 100 d
            store = CP * gmean(r.v('ps'), r.W) / GRAV * kT / (100 * 86400.) / ins
            report('B4', r.name, f'global-mean T trend over last {t[-1]-t[0]:.0f} d [K/100 d]',
                   kT, fmt='{:+.3f}')
            report('B4', r.name, 'heat storage cp (ps/g) dT/dt / <ins>', store, TOL_STORE)
            report('B4', r.name, 'global-mean OLR trend [fraction of <ins> /100 d]', kO,
                   TOL_OLRTR, fmt='{:+.1e}')
        else:
            report('B4', r.name, f'trend skipped: only {len(r.trend_files)} files', float('nan'))


def analytic_RE(F, p, kth, kv):
    """Hemi two-stream RE, omega = 0, mu = 1, no internal flux (tau = kth p / g)."""
    tau, q = kth * p / GRAV, kv / kth
    e = np.exp(-q * tau)
    return (0.5 * F * (1 + 2 * (1 - e) / q + 0.5 * q * e) / STEFAN) ** 0.25


def tests_C(runs, pairs):
    header('C. physics (reported)')
    for r in runs:
        T = r.v('temp')[:, r.jss, r.iss]
        p = r.pf[:, r.jss, r.iss]
        Tre = analytic_RE(r.ins[r.jss, r.iss], p, r.kth, r.kv)
        dT = T - Tre
        k_sep = np.argmax(np.abs(dT) > 20.) if np.any(np.abs(dT) > 20.) else None
        sep = f'{p[k_sep]/1e5:.3g} bar' if k_sep is not None else 'none'
        report('C1', r.name, 'substellar T - T_RE: top level [K]', dT[0], fmt='{:+.1f}')
        for frac in [0.01, 0.1, 0.5, 0.9]:
            k = np.argmin(np.abs(p / p[-1] - frac))
            report('C1', r.name, f'   at {p[k]/1e5:.3g} bar [K] (T_RE = {Tre[k]:.0f} K)', dT[k],
                   fmt='{:+.1f}')
        report('C1', r.name, 'first level with |T - T_RE| > 20 K', sep)
        # C1b: the skin is set by the LOCAL upwelling LW, not by F. Local RE in the optically
        # thin top layers: sigma T^4 = OLR/2 + (q/4) I  (hemi, mu ~ 1, tau -> 0).
        # T_RE assumes OLR = I; heat export lowers the local OLR and hence the skin T.
        k = int(np.argmin(np.abs(np.log(r.kth * p / GRAV / 0.02))))     # tau_LW ~ 0.02
        I, O = r.ins[r.jss, r.iss], r.v('olr')[r.jss, r.iss]
        Tsk = ((O / 2 + 0.25 * (r.kv / r.kth) * I) / STEFAN) ** 0.25
        report('C1b', r.name, f'substellar OLR/I = {O/I:.3f}; T - T_skin(local OLR) at '
               f'{p[k]:.0f} Pa, tau_LW {r.kth*p[k]/GRAV:.2f} [K]', T[k] - Tsk, fmt='{:+.1f}')
        # C3
        olr = r.v('olr')
        day = r.theta < 90.
        Wd, Wn = r.W * day, r.W * ~day
        Od, On = (olr * Wd).sum() / Wd.sum(), (olr * Wn).sum() / Wn.sum()
        report('C3', r.name, 'dayside / nightside brightness T [K]',
               f'{(Od/STEFAN)**.25:.0f}/{(On/STEFAN)**.25:.0f}')
        report('C3', r.name, 'day/night OLR ratio', Od / On, fmt='{:.2f}')
        eq = np.abs(r.lat) < 15.
        oe = (olr[eq] * r.W[eq]).sum(0) / r.W[eq].sum(0)
        report('C3', r.name, 'hot-spot offset (equatorial OLR max - lon_ss) [deg]',
               wrap(r.lon[np.argmax(oe)] - r.lon_ss), fmt='{:+.1f}')
        u = r.v('ucomp').mean(-1)                          # zonal mean (pfull, lat)
        k, j = np.unravel_index(np.argmax(np.abs(u)), u.shape)
        report('C3', r.name, f'peak zonal-mean |u| (at {r.pf[k].mean()/1e5:.2g} bar, '
               f'lat {r.lat[j]:.0f}) [m/s]', u[k, j], fmt='{:+.0f}')
        # C5 phase curve (bolometric, isotropic emission)
        lob = np.arange(0., 360., 5.)
        la = np.radians(r.lat)[:, None]
        Fp = []
        for L in lob:
            mu = np.maximum(np.cos(la) * np.cos(np.radians(r.lon[None, :] - L)), 0.)
            Fp.append((olr * mu * r.W).sum() / (mu * r.W).sum())
        Fp = np.array(Fp)
        r.phase = (lob, Fp)
        report('C5', r.name, 'phase curve (Fmax - Fmin)/Fmax', (Fp.max() - Fp.min()) / Fp.max(),
               fmt='{:.3f}')
        report('C5', r.name, 'phase-curve peak: observer lon - lon_ss [deg]',
               wrap(lob[np.argmax(Fp)] - r.lon_ss), fmt='{:+.0f}')
    for s, g in pairs:
        tag = f'{s.ps_bar}bar s-g'
        bins = [(0, 30), (30, 60), (60, 80), (80, 100), (100, 180.1)]
        dO = s.v('olr') - g.v('olr')
        ks = {f: int(np.argmin(np.abs(s.pf[:, s.jss, s.iss] / s.ph[-1, s.jss, s.iss] - f)))
              for f in (0.1, 0.7)}
        print(f'  C2  {tag:24s} scatter - grey, binned by angle from substellar point:')
        print(f'      {"angle":>10s} {"dOLR/<ins>":>11s} {"dT(0.1 ps) K":>13s} {"dT(0.7 ps) K":>13s}')
        ins = gmean(s.ins, s.W)
        for a, b in bins:
            msk = (s.theta >= a) & (s.theta < b)
            if not msk.any():
                continue
            w = s.W * msk
            row = [(dO * w).sum() / w.sum() / ins]
            for f, k in ks.items():
                row.append(((s.v('temp')[k] - g.v('temp')[k]) * w).sum() / w.sum())
            print(f'      {a:4.0f}-{min(b,180):<5.0f} {row[0]:11.2e} {row[1]:13.2f} {row[2]:13.2f}')


def tests_D(runs):
    header('D. numerics')
    for r in runs:
        T = r.v('temp')
        zz = np.abs(T[2:] - 2 * T[1:-1] + T[:-2])
        k, j, i = np.unravel_index(np.argmax(zz), zz.shape)
        report('D1', r.name, f'max |T[k+1]-2T[k]+T[k-1]| (sigma {r.pf[k+1,j,i]/r.ph[-1,j,i]:.2f}) [K]',
               float(zz.max()), fmt='{:.2f}')
        fac = 2.0 if not r.scatter else 1.0
        zi = zz[3:]                                            # centres k = 4 .. n-2
        k2, j2, i2 = np.unravel_index(np.argmax(zi), zi.shape)
        kc = k2 + 4                                            # full-level index of the centre
        dtk = fac * r.kth * (r.ph[kc + 1, j2, i2] - r.ph[kc, j2, i2]) / GRAV
        report('D1b', r.name, f'interior zig-zag (below top 3 levels): sigma '
               f'{r.pf[kc,j2,i2]/r.ph[-1,j2,i2]:.2f}, angle {r.theta[j2,i2]:.0f} deg, '
               f'layer dtau {dtk:.2f} [K]', float(zi.max()), fmt='{:.2f}')
        dtau = r.kth * np.diff(r.ph, axis=0).max() / GRAV * fac
        report('D1', r.name, 'max layer dtau' + (' (Frierson units)' if not r.scatter else ''),
               float(dtau), fmt='{:.2f}')
        nan = sum(int(np.isnan(r.v(f)).sum()) for f in r.m.data_vars
                  if r.m[f].dtype.kind == 'f')
        report('D3', r.name, 'NaNs in time-mean output', float(nan), 0.0, fmt='{:.0f}')
        logs = [f for f in glob.glob(os.path.join(DATA, R.exp_name(r.name), '**', '*'),
                                     recursive=True)
                if os.path.isfile(f) and ('log' in os.path.basename(f).lower()
                                          or f.endswith('.out')) and not f.endswith('.nc')]
        nbad = 0
        for f in logs:
            try:
                with open(f, errors='ignore') as fh:
                    txt = fh.read()
                nbad += txt.count('ILL-CONDITIONED') + txt.count(' NaN')
            except OSError:
                pass
        report('D3', r.name, f'ILL-CONDITIONED / NaN in {len(logs)} log files',
               float(nbad) if logs else 'no logs', 0.0 if logs else None, fmt='{:.0f}')
        u0 = np.abs(r.v('ucomp')[0])
        report('D4', r.name, f'top level ({r.pf[0].mean():.1f} Pa) max |u| (time mean) [m/s]',
               float(u0.max()), fmt='{:.0f}')


def test_D2(runs):
    by = {r.name: r for r in runs}
    for a, b in [('h2o_10bar_scatter', 'h2o_10bar_scatter_L60')]:
        if a in by and b in by:
            A, B = by[a], by[b]
            ins = gmean(A.ins, A.W)
            report('D2', 'L40 vs L60', 'global OLR difference / <ins>',
                   (gmean(A.v('olr'), A.W) - gmean(B.v('olr'), B.W)) / ins)
            pA, pB = A.pf[:, A.jss, A.iss], B.pf[:, B.jss, B.iss]
            TB = np.interp(pA, pB, B.v('temp')[:, B.jss, B.iss])
            report('D2', 'L40 vs L60', 'substellar max |dT| on L40 levels [K]',
                   float(np.abs(A.v('temp')[:, A.jss, A.iss] - TB).max()), fmt='{:.2f}')


# ----------------------------------------------------------------------------
def plot(runs, ps_tag):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3 + len(runs), figsize=(5 * (3 + len(runs)), 4))
    for r in runs:
        p = r.pf[:, r.jss, r.iss] / 1e5
        ax[0].semilogy(r.v('temp')[:, r.jss, r.iss], p, label=r.name)
        ax[1].plot(*r.phase, label=r.name)
    r0 = runs[0]
    pp = np.geomspace(r0.pf[0, r0.jss, r0.iss], r0.ph[-1, r0.jss, r0.iss], 200)
    ax[0].semilogy(analytic_RE(r0.ins[r0.jss, r0.iss], pp, r0.kth, r0.kv), pp / 1e5, 'k--',
                   label='analytic RE (mu=1)')
    ax[0].invert_yaxis(); ax[0].set_xlabel('T [K]'); ax[0].set_ylabel('p [bar]')
    ax[0].set_title('substellar column'); ax[0].legend(fontsize=7)
    ax[1].set_xlabel('observer longitude [deg]'); ax[1].set_ylabel('disc-mean OLR [W/m2]')
    ax[1].set_title('bolometric phase curve'); ax[1].legend(fontsize=7)
    for r in runs:
        if hasattr(r, 'series'):
            ax[2].plot(r.series[0], r.series[1] - r.series[1].mean(), label=r.name)
    ax[2].set_xlabel('day'); ax[2].set_ylabel('global-mean T - mean [K]')
    ax[2].set_title('spin-up (B4 window)'); ax[2].legend(fontsize=7)
    for a, r in zip(ax[3:], runs):
        c = a.pcolormesh(r.lon, r.lat, r.v('olr'), shading='auto')
        a.set_title(f'OLR {r.name}'); plt.colorbar(c, ax=a)
    fig.tight_layout()
    out = os.path.join(HERE, f'check_h2o_3d_{ps_tag}.png')
    fig.savefig(out, dpi=120)
    print(f'\nfigure: {out}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ps', type=float, nargs='*', help='surface pressure(s) [bar] to check')
    ap.add_argument('--nfiles', type=int, default=1)
    ap.add_argument('--trend', type=int, default=10)
    ap.add_argument('--plot', action='store_true')
    a = ap.parse_args()

    kth, kv, msg = R.get_opacities()
    print('\n'.join(msg))
    names = [n for n, (ps, _, _) in R.RUNS.items() if a.ps is None or ps in a.ps]
    runs, missing = [], []
    for n in names:
        if files_of(n):
            runs.append(Run(n, a.nfiles, a.trend, kth, kv))
        else:
            missing.append(n)
    if not runs:
        sys.exit(f'no output found under {DATA}/{R.EXP_ROOT} for {names}')
    for r in runs:
        print(f'  {r.name}: {r.nfiles_total} files, means over last {a.nfiles}; '
              f'lon_ss = {r.lon_ss:.1f}; snapshot: {r.snap_label or "none (run Scatter_H2O_3d_snap.py)"}')
    if missing:
        print(f'  not found (skipped): {missing}')

    by = {(r.ps_bar, r.nlev, r.scheme): r for r in runs}
    pairs = [(by[k], by[(k[0], k[1], 'grey')]) for k in by
             if k[2] == 'scatter' and (k[0], k[1], 'grey') in by]

    tests_A(runs, pairs)
    tests_B(runs)
    tests_C(runs, pairs)
    tests_D(runs)
    test_D2(runs)

    if a.plot:
        plot(runs, '_'.join(f'{p:g}bar' for p in sorted({r.ps_bar for r in runs})))
    nf = results.count('FAIL')
    print(f'\n{results.count("PASS")} PASS, {nf} FAIL, {results.count("INFO")} INFO')
    print('ALL PASS' if nf == 0 else 'SOME TESTS FAILED')


if __name__ == '__main__':
    main()