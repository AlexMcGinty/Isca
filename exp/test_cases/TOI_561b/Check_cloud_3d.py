"""
Observables and sanity checks of the cloudy 3D runs (H2O_cloud_3d.py) against a clear reference.

Reads atmos_10period.nc (400-min means) from each run's segment directories, plus the
instantaneous atmos_snap3d.nc (cloud runs) or atmos_snap6h.nc (sponge-test runs) for winds.

1. Observables, time mean over the last NSEG segments (every run):
  Bond albedo            <swup_toa> / <swdn_toa> (global, area-weighted)
  dayside / nightside OLR, brightness T and the day/night OLR ratio (theta < 90 deg = day,
                         same definition as C3 in H2O_scatter_3d_checks.py)
  hot-spot offset        equatorial (|lat| < 15) OLR maximum - substellar lon
  phase curves           thermal (OLR), reflected (swup_toa) and total, disc-integrated with
                         the observer's mu weighting (isotropic emission / Lambertian
                         reflection), as C5: amplitude (Fmax - Fmin)/Fmax and peak offset
                         (observer lon - substellar lon, sign as in C5)
  cloud cover            cloudy-column fraction (any cld_flag in the column), day / night,
                         and the cloud-top pressure of cloudy columns. cld_p_ctop is 0 in
                         cloud-free columns, so its time mean is divided by the fraction of
                         time each column is cloudy

2. Steadiness (first run): per-segment albedo, day/night ratio, OLR/ins and cloud fractions.

3. Deep heat storage (every run): mass-weighted global-mean T of each of the last NTREND
   segments, linear trend, and cp (ps/g) dT/dt as a fraction of <ins> (criterion < 1e-4, as B4
   in H2O_scatter_3d_checks.py). Also split into the upper (p < 0.1 ps) and lower atmosphere.

4. Model top (every run; cloud rows for the cloudy run): for the top NTOP levels,
     time-mean cloud fraction on the dayside / nightside (cld_flag),
     time-mean T on the dayside / nightside,
     snapshot max |u| and 99th percentile over the last NSEG segments,
   and the fraction of cloudy nightside columns whose cloud top is in the top layer.
   Differences cloudy - reference are printed for T and |u|.

5. Latitude-longitude cloud maps (first run, --maps): time-mean cld_flag at the levels nearest
   to MAP_HPA in every column, with the substellar point and terminators marked, saved as
   Check_cloud_3d_<run>_maps.png. Also prints, at each map level and in the eastern sector
   EAST_SECTOR (deg from substellar), the cloud fraction of the equatorial band |lat| < 20 and
   of the high latitudes |lat| > 40: an equator much clearer than the high latitudes confirms
   the clear-equator reading of the partly cloudy eastern tail in the meridional mean.

Usage
  python Check_cloud_3d.py                                   # h2o_1bar_cld_rr_AD vs h2o_1bar_AD_sp2
  python Check_cloud_3d.py h2o_1bar_cld_rr_AD h2o_1bar_AD_sp2 --nseg 15
  python Check_cloud_3d.py --plot --maps                     # also save the PNGs
  python Check_cloud_3d.py --no-series --ntrend 20 --map-hpa 1 10 100 500
  python /path/to/Check_cloud_3d.py $GFDL_DATA/TOI_561b/scatter_h2o_3d_SiO2/h2o_1bar_cld_rr_pt10 \
      ../scatter_h2o_3d/h2o_1bar_AD_sp2 --maps --outdir figs
Runs are names (looked up under $GFDL_DATA in TOI_561b/scatter_h2o_3d/ and
TOI_561b/scatter_h2o_3d_SiO2/) or paths to experiment directories, so the script can be run from
any directory; PNGs are saved in the current directory unless --outdir is given. A copy of the
script outside the repo finds its helpers through $GFDL_BASE. The first run is the cloudy one; the others are references (clear runs have no cld_* fields).
"""

import argparse
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
# The helpers (H2O_scatter_3d*.py) live in the repo's TOI_561b directory: found next to this
# script, or via $GFDL_BASE if the script was copied somewhere else.
for _d in (HERE, os.path.join(os.environ.get('GFDL_BASE', ''), 'exp', 'test_cases', 'TOI_561b')):
    if os.path.exists(os.path.join(_d, 'H2O_scatter_3d.py')):
        sys.path.insert(0, _d)
        break
else:
    sys.exit('Check_cloud_3d.py: H2O_scatter_3d.py not found next to the script or in '
             '$GFDL_BASE/exp/test_cases/TOI_561b')
OUTDIR = os.getcwd()            # PNGs go here (--outdir)
import H2O_scatter_3d as R                    # noqa: E402
import H2O_scatter_3d_checks as K             # noqa: E402

DATA = K.DATA
STEFAN = K.STEFAN
GRAV, CP = K.GRAV, K.CP
TOL_STORE = 1e-4
NTOP = 6
MAP_HPA = [10., 100., 500.]
EAST_SECTOR = (70., 160.)       # deg east of the substellar point (lon 250-340 at lon_ss = 180)

VARS_2D = ['swdn_toa', 'swup_toa', 'olr', 'cld_flag', 'cld_p_ctop']
VARS_MEAN = VARS_2D + ['ps', 'pk', 'bk', 'temp']
VARS_TREND = ['ps', 'pk', 'bk', 'temp']
VARS_SNAP = ['ucomp']


EXP_ROOTS = [R.EXP_ROOT, 'TOI_561b/scatter_h2o_3d_SiO2']   # searched in this order


def exp_dir(name):
    """A path to an experiment directory (holding run0001, ...) is used as given; a bare run
    name is looked up under $GFDL_DATA in EXP_ROOTS."""
    if os.sep in name or os.path.isdir(name):
        return os.path.abspath(os.path.expanduser(name))
    for root in EXP_ROOTS:
        d = os.path.join(DATA, root, name)
        if glob.glob(os.path.join(d, 'run[0-9]*')):
            return d
    return os.path.join(DATA, EXP_ROOTS[0], name)


def seg_dirs(name):
    return sorted(glob.glob(os.path.join(exp_dir(name), 'run[0-9]*')))


def open_segs(segs, kind='atmos_10period', vars_=VARS_2D):
    """Open only vars_ from the segments' <kind>.nc (full loads of the 3D fields are slow)."""
    import xarray as xr
    fl = [os.path.join(d, f'{kind}.nc') for d in segs
          if os.path.exists(os.path.join(d, f'{kind}.nc'))]
    if not fl:
        return None
    ds = xr.open_mfdataset(fl, decode_times=False, combine='by_coords',
                           data_vars='minimal', coords='minimal', compat='override',
                           join='override', drop_variables=['lonb', 'latb'])
    keep = [v for v in vars_ if v in ds]
    return ds[keep] if keep else None


def p_half(m):
    """p_half [Pa] (phalf, lat, lon) from a time mean (pk, bk may or may not carry time)."""
    pk = np.asarray(m['pk']).reshape(-1, 1, 1)
    bk = np.asarray(m['bk']).reshape(-1, 1, 1)
    return pk + bk * np.asarray(m['ps'])[None]


def phase(F, lat, lon, W, lon_ss):
    """Disc-integrated phase curve of a 2D outgoing flux, observer lon every 5 deg."""
    lob = np.arange(0., 360., 5.)
    la = np.radians(lat)[:, None]
    out = []
    for L in lob:
        mu = np.maximum(np.cos(la) * np.cos(np.radians(lon[None, :] - L)), 0.)
        out.append((F * mu * W).sum() / (mu * W).sum())
    out = np.array(out)
    if out.max() <= 0:                        # e.g. no reflected light in a clear, black run
        return lob, out, np.nan, np.nan
    amp = (out.max() - out.min()) / out.max()
    return lob, out, amp, K.wrap(lob[np.argmax(out)] - lon_ss)


def wmean(f, W, mask=None):
    w = W if mask is None else W * mask
    return float((f * w).sum() / w.sum()) if w.sum() > 0 else np.nan


def cloud_cover(flag, ctop, W, day):
    """flag (pfull, lat, lon) time-mean cld_flag; ctop (lat, lon) time-mean cld_p_ctop [Pa]."""
    cloudy = flag.max(0)                      # ~ fraction of time the column has any cloud
    out = {'all': K.gmean(cloudy, W), 'day': wmean(cloudy, W, day),
           'night': wmean(cloudy, W, ~day)}
    if ctop is not None:
        msk = cloudy > 0.5
        ct = np.where(msk, ctop / np.maximum(cloudy, 1e-6), np.nan)   # mean over cloudy times
        for tag, m in (('ctop_hPa', msk), ('ctop_day_hPa', msk & day),
                       ('ctop_night_hPa', msk & ~day)):
            out[tag] = wmean(np.nan_to_num(ct), W, m) / 100. if m.any() else np.nan
    return out


class Run:
    def __init__(self, name, nseg):
        self.path = exp_dir(name)
        self.name = os.path.basename(os.path.normpath(self.path))
        self.segs = sorted(glob.glob(os.path.join(self.path, 'run[0-9]*')))
        if not self.segs and (os.sep in name or os.path.isdir(name)):
            raise SystemExit(f'{name}: no run* directories in {self.path}')
        if not self.segs:
            raise SystemExit(f'{name}: no run* directories under ' + ' or '.join(os.path.join(DATA, r, name) for r in EXP_ROOTS))
        self.nseg_total = len(self.segs)
        self.nseg = min(nseg, len(self.segs))
        self.last = self.segs[-self.nseg:]
        self.m = open_segs(self.last, vars_=VARS_MEAN).mean('time').load()
        self.lat, self.lon = self.m.lat.values, self.m.lon.values
        self.W = K.area_weights(self.lat, len(self.lon))
        ins = self.m.swdn_toa.values
        jss, iss = np.unravel_index(np.argmax(ins), ins.shape)
        self.lon_ss = float(self.lon[iss])
        self.theta = K.angle_from(self.lat, self.lon, self.lon_ss)
        self.day = self.theta < 90.
        self.cloudy = 'cld_flag' in self.m
        self.ph = p_half(self.m)
        self.pf = 0.5 * (self.ph[1:] + self.ph[:-1])

    def v(self, f, m=None):
        return (self.m if m is None else m)[f].values

    # ------------------------------------------------------------------ 1. observables
    def summary(self, m=None):
        W, day = self.W, self.day
        mm = self.m if m is None else m
        sw_in, sw_up, olr = self.v('swdn_toa', m), self.v('swup_toa', m), self.v('olr', m)
        s = {'albedo': K.gmean(sw_up, W) / K.gmean(sw_in, W)}
        dw, nw = W * day, W * ~day
        s['albedo_day'] = (sw_up * dw).sum() / (sw_in * dw).sum()
        Od, On = (olr * dw).sum() / dw.sum(), (olr * nw).sum() / nw.sum()
        s['Tb_day'], s['Tb_night'] = (Od / STEFAN) ** .25, (On / STEFAN) ** .25
        s['dn_ratio'] = Od / On
        s['olr_over_ins'] = K.gmean(olr, W) / K.gmean(sw_in, W)
        eq = np.abs(self.lat) < 15.
        oe = (olr[eq] * W[eq]).sum(0) / W[eq].sum(0)
        s['hotspot'] = K.wrap(self.lon[np.argmax(oe)] - self.lon_ss)
        for tag, F in (('th', olr), ('refl', sw_up), ('tot', olr + sw_up)):
            lob, Fp, amp, off = phase(F, self.lat, self.lon, W, self.lon_ss)
            s[f'pc_{tag}'] = (lob, Fp)
            s[f'amp_{tag}'], s[f'off_{tag}'] = amp, off
        if self.cloudy:
            ctop = self.v('cld_p_ctop', m) if 'cld_p_ctop' in mm else None
            s['cc'] = cloud_cover(self.v('cld_flag', m), ctop, W, day)
        return s

    # ------------------------------------------------------------------ 2. steadiness
    def series(self):
        out = []
        for i, d in enumerate(self.segs):
            ds = open_segs([d])
            if ds is None:
                continue
            out.append((os.path.basename(d), self.summary(ds.mean('time').load())))
            print(f'\r  reading segment {i + 1}/{len(self.segs)}', end='', flush=True)
        print('\r' + ' ' * 40 + '\r', end='')
        return out

    # ------------------------------------------------------------------ 3. heat storage
    def storage(self, ntrend):
        segs = self.segs[-ntrend:]
        if len(segs) < 3:
            return None
        t, Tm, Tu, Tl, ps_m = [], [], [], [], []
        for d in segs:
            ds = open_segs([d], vars_=VARS_TREND)
            if ds is None or 'temp' not in ds:
                continue
            tt = float(ds.time.mean())
            m = ds.mean('time').load()
            ph = p_half(m)
            dp = ph[1:] - ph[:-1]
            pf = 0.5 * (ph[1:] + ph[:-1])
            T = m.temp.values
            up = pf < 0.1 * ph[-1][None]
            mass = dp * self.W[None]
            t.append(tt / 1440.)                  # days (time in minutes)
            Tm.append((T * mass).sum() / mass.sum())
            Tu.append((T * mass * up).sum() / (mass * up).sum())
            Tl.append((T * mass * ~up).sum() / (mass * ~up).sum())
            ps_m.append(K.gmean(m.ps.values, self.W))
        if len(t) < 3:
            return None
        t = np.array(t)
        ins = K.gmean(self.v('swdn_toa'), self.W)
        ps = np.mean(ps_m)
        out = {'days': t[-1] - t[0], 'n': len(t)}
        for tag, y, frac in (('all', Tm, 1.0), ('upper', Tu, 0.1), ('lower', Tl, 0.9)):
            k = np.polyfit(t - t[0], y, 1)[0]                  # K / day
            out[f'dTdt_{tag}'] = k * 100.                       # K / 100 d
            out[f'store_{tag}'] = CP * frac * ps / GRAV * k / 86400. / ins
        return out

    # ------------------------------------------------------------------ 4. model top
    def top(self, ntop):
        W, day = self.W, self.day
        T = self.v('temp')
        out = {'p_hPa': [float(self.pf[k].mean()) / 100. for k in range(ntop)]}
        out['T_day'] = [wmean(T[k], W, day) for k in range(ntop)]
        out['T_night'] = [wmean(T[k], W, ~day) for k in range(ntop)]
        snap = None
        for kind in ('atmos_snap3d', 'atmos_snap6h'):
            snap = open_segs(self.last, kind=kind, vars_=VARS_SNAP)
            if snap is not None:
                out['snap_kind'] = kind
                break
        if snap is not None:
            u = np.abs(snap['ucomp'].isel(pfull=slice(0, ntop)).values)   # (time, k, lat, lon)
            out['umax'] = [float(u[:, k].max()) for k in range(ntop)]
            out['u99'] = [float(np.percentile(u[:, k], 99)) for k in range(ntop)]
            out['nsnap'] = u.shape[0]
        if self.cloudy:
            f = self.v('cld_flag')
            out['cf_day'] = [wmean(f[k], W, day) for k in range(ntop)]
            out['cf_night'] = [wmean(f[k], W, ~day) for k in range(ntop)]
            cloudy = f.max(0) > 0.5
            ctop = self.v('cld_p_ctop') / np.maximum(f.max(0), 1e-6)
            topl = ctop <= self.ph[1]                     # cloud top inside the top layer
            n = cloudy & ~day
            out['frac_top_night'] = wmean(topl.astype(float), W, n) if n.any() else np.nan
            n = cloudy & day
            out['frac_top_day'] = wmean(topl.astype(float), W, n) if n.any() else np.nan
        return out

    # ------------------------------------------------------------------ 5. maps
    def level_maps(self, hpa):
        """Time-mean cld_flag at the level nearest to each pressure, column by column."""
        f = self.v('cld_flag')
        out = []
        for p0 in hpa:
            k = np.argmin(np.abs(np.log(self.pf / (p0 * 100.))), axis=0)        # (lat, lon)
            fmap = np.take_along_axis(f, k[None], axis=0)[0]
            pmap = np.take_along_axis(self.pf, k[None], axis=0)[0] / 100.
            out.append((p0, fmap, pmap))
        return out


# ---------------------------------------------------------------------------- printing
def print_table(runs, S):
    rows = [
        ('Bond albedo', 'albedo', '{:.3f}'),
        ('dayside albedo', 'albedo_day', '{:.3f}'),
        ('global OLR / insolation', 'olr_over_ins', '{:.3f}'),
        ('dayside Tb [K]', 'Tb_day', '{:.0f}'),
        ('nightside Tb [K]', 'Tb_night', '{:.0f}'),
        ('day/night OLR ratio', 'dn_ratio', '{:.2f}'),
        ('hot-spot offset [deg]', 'hotspot', '{:+.1f}'),
        ('thermal PC amplitude', 'amp_th', '{:.3f}'),
        ('thermal PC peak offset [deg]', 'off_th', '{:+.0f}'),
        ('reflected PC amplitude', 'amp_refl', '{:.3f}'),
        ('reflected PC peak offset [deg]', 'off_refl', '{:+.0f}'),
        ('total PC amplitude', 'amp_tot', '{:.3f}'),
        ('total PC peak offset [deg]', 'off_tot', '{:+.0f}'),
    ]
    w = max(18, max(len(r.name) for r in runs) + 2)
    print('1. Observables')
    print(f'{"":32s}' + ''.join(f'{r.name:>{w}s}' for r in runs))
    print(f'{"segments (mean of last)":32s}' + ''.join(f'{f"{r.nseg}/{r.nseg_total}":>{w}s}'
                                                     for r in runs))
    for lab, key, fmt in rows:
        print(f'{lab:32s}' + ''.join(f'{fmt.format(s[key]):>{w}s}' for s in S))
    for lab, key, fmt in (('cloudy-column fraction', 'all', '{:.2f}'),
                          ('  dayside', 'day', '{:.2f}'), ('  nightside', 'night', '{:.2f}'),
                          ('cloud top, cloudy cols [hPa]', 'ctop_hPa', '{:.3g}'),
                          ('  dayside', 'ctop_day_hPa', '{:.3g}'),
                          ('  nightside', 'ctop_night_hPa', '{:.3g}')):
        print(f'{lab:32s}' + ''.join(
            f'{(fmt.format(s["cc"][key]) if "cc" in s and key in s["cc"] else "-"):>{w}s}'
            for s in S))
    print('Phase-curve offsets: observer longitude of the peak minus the substellar longitude '
          f'(substellar lon = {runs[0].lon_ss:.1f} deg).')


def print_series(run, ser):
    print(f'\n2. Steadiness: {run.name}, per-segment means')
    cols = '  albedo  dn_ratio  OLR/ins'
    if run.cloudy:
        cols += '  cloudy  cl_day  cl_night'
    print(f'{"segment":>10s}{cols}')
    for d, x in ser:
        line = f'{d:>10s}  {x["albedo"]:.3f}  {x["dn_ratio"]:8.2f}  {x["olr_over_ins"]:7.3f}'
        if run.cloudy:
            c = x['cc']
            line += f'  {c["all"]:6.2f}  {c["day"]:6.2f}  {c["night"]:8.2f}'
        print(line)


def print_storage(runs, ST):
    print(f'\n3. Heat storage cp (ps/g) dT/dt / <ins> (criterion < {TOL_STORE:.0e}); '
          'trend of the mass-weighted T over the last segments')
    print(f'{"run":28s}{"segs":>5s}{"days":>7s}{"dT/dt K/100d":>14s}{"storage":>10s}'
          f'{"upper p<0.1ps":>15s}{"lower":>10s}  verdict')
    for r, st in zip(runs, ST):
        if st is None:
            print(f'{r.name:28s}  too few segments')
            continue
        ok = 'pass' if abs(st['store_all']) < TOL_STORE else 'FAIL'
        print(f'{r.name:28s}{st["n"]:5d}{st["days"]:7.1f}{st["dTdt_all"]:+14.3f}'
              f'{st["store_all"]:+10.1e}{st["store_upper"]:+15.1e}{st["store_lower"]:+10.1e}  {ok}')


def print_top(runs, TP, ntop):
    print(f'\n4. Model top: top {ntop} levels (time means over the last segments; |u| from '
          'snapshots)')
    r0, t0 = runs[0], TP[0]
    for r, tp in zip(runs, TP):
        src = f'{tp["snap_kind"]}, {tp["nsnap"]} snapshots' if 'snap_kind' in tp else \
            'no snapshots: time-mean |u|'
        print(f'  {r.name} ({src})')
        hdr = f'    {"p [hPa]":>9s}{"T day":>8s}{"T night":>9s}'
        if 'umax' in tp:
            hdr += f'{"max|u| km/s":>13s}{"p99 km/s":>10s}'
        if 'cf_day' in tp:
            hdr += f'{"cld day":>9s}{"cld night":>10s}'
        print(hdr)
        for k in range(ntop):
            line = f'    {tp["p_hPa"][k]:9.3g}{tp["T_day"][k]:8.0f}{tp["T_night"][k]:9.0f}'
            if 'umax' in tp:
                line += f'{tp["umax"][k] / 1e3:13.1f}{tp["u99"][k] / 1e3:10.1f}'
            if 'cf_day' in tp:
                line += f'{tp["cf_day"][k]:9.2f}{tp["cf_night"][k]:10.2f}'
            print(line)
        if 'frac_top_night' in tp:
            print(f'    cloudy columns with the cloud top in the top layer: nightside '
                  f'{tp["frac_top_night"]:.2f}, dayside {tp["frac_top_day"]:.2f}')
    for r, tp in zip(runs[1:], TP[1:]):
        print(f'  {r0.name} - {r.name}')
        hdr = f'    {"p [hPa]":>9s}{"dT day":>8s}{"dT night":>9s}'
        both = 'umax' in t0 and 'umax' in tp
        if both:
            hdr += f'{"d max|u| km/s":>15s}{"d p99":>8s}'
        print(hdr)
        for k in range(ntop):
            line = (f'    {t0["p_hPa"][k]:9.3g}{t0["T_day"][k] - tp["T_day"][k]:+8.0f}'
                    f'{t0["T_night"][k] - tp["T_night"][k]:+9.0f}')
            if both:
                line += (f'{(t0["umax"][k] - tp["umax"][k]) / 1e3:+15.1f}'
                         f'{(t0["u99"][k] - tp["u99"][k]) / 1e3:+8.1f}')
            print(line)


def print_maps(run, maps):
    a, b = EAST_SECTOR
    print(f'\n5. Cloud maps: {run.name}, time-mean cld_flag at the nearest level per column')
    print(f'  eastern sector {a:.0f}-{b:.0f} deg east of substellar '
          f'(lon {(run.lon_ss + a) % 360:.0f}-{(run.lon_ss + b) % 360:.0f}):')
    print(f'    {"target hPa":>10s}{"level hPa":>11s}{"|lat|<20":>10s}{"|lat|>40":>10s}'
          f'{"dayside":>9s}{"nightside":>10s}')
    dlon = K.wrap(run.lon - run.lon_ss)
    sec = (dlon >= a) & (dlon <= b) if b <= 180 else (dlon >= a) | (dlon <= b - 360)
    LAT = np.repeat(np.abs(run.lat)[:, None], len(run.lon), axis=1)
    SEC = np.repeat(sec[None, :], len(run.lat), axis=0)
    for p0, fmap, pmap in maps:
        eq = wmean(fmap, run.W, SEC & (LAT < 20.))
        hi = wmean(fmap, run.W, SEC & (LAT > 40.))
        print(f'    {p0:10.3g}{pmap.mean():11.3g}{eq:10.2f}{hi:10.2f}'
              f'{wmean(fmap, run.W, run.day):9.2f}{wmean(fmap, run.W, ~run.day):10.2f}')


# ---------------------------------------------------------------------------- plots
def plot(run, s, ser, refs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for r, sr, ls in [(run, s, '-')] + [(rr, ss, '--') for rr, ss in refs]:
        for tag, c in (('th', 'C3'), ('refl', 'C0'), ('tot', 'k')):
            lob, Fp = sr[f'pc_{tag}']
            ax[0].plot(K.wrap(lob - r.lon_ss), Fp, ls, color=c, lw=1.2,
                       label=f'{r.name} {tag}')
    ax[0].set_xlabel('observer lon - substellar lon [deg]')
    ax[0].set_ylabel('disc-mean outgoing flux [W m$^{-2}$]')
    ax[0].set_title('phase curves'); ax[0].legend(fontsize=6)
    ax[0].set_xlim(-180, 180)
    if ser:
        i = np.arange(len(ser))
        ax[1].plot(i, [x['albedo'] for _, x in ser], label='Bond albedo')
        if run.cloudy:
            ax[1].plot(i, [x['cc']['all'] for _, x in ser], label='cloudy-column fraction')
            ax[1].plot(i, [x['cc']['day'] for _, x in ser], label='  dayside')
        ax[2].plot(i, [x['dn_ratio'] for _, x in ser], label='day/night OLR ratio')
        ax[1].legend(fontsize=7); ax[2].legend(fontsize=7)
    ax[1].set_xlabel('segment'); ax[1].set_title('steadiness (needs the per-segment table)')
    ax[2].set_xlabel('segment')
    fig.suptitle(run.name)
    fig.tight_layout()
    out = os.path.join(OUTDIR, f'Check_cloud_3d_{run.name}.png')
    fig.savefig(out, dpi=120)
    print(f'saved {out}')


def plot_maps(run, maps):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    n = len(maps)
    fig, ax = plt.subplots(1, n, figsize=(5 * n, 3.4), squeeze=False)
    ax = ax[0]
    lev = np.linspace(0, 1, 11)
    for a, (p0, fmap, pmap) in zip(ax, maps):
        cs = a.contourf(run.lon, run.lat, fmap, levels=lev, cmap='viridis', extend='neither')
        a.contour(run.lon, run.lat, run.theta, levels=[90.], colors='w', linewidths=1,
                  linestyles='--')
        a.plot(run.lon_ss, 0., 'r*', ms=10)
        a.set_title(f'cld_flag at ~{pmap.mean():.3g} hPa (target {p0:g})')
        a.set_xlabel('longitude [deg]')
        a.set_xlim(0, 360)
    ax[0].set_ylabel('latitude [deg]')
    fig.colorbar(cs, ax=list(ax), label='time-mean cloud fraction', shrink=0.9)
    fig.suptitle(f'{run.name}: star = substellar point, dashed = terminator', y=1.05)
    out = os.path.join(OUTDIR, f'Check_cloud_3d_{run.name}_maps.png')
    fig.savefig(out, dpi=120, bbox_inches='tight')
    print(f'saved {out}')


# ---------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('runs', nargs='*', default=['h2o_1bar_cld_rr_AD', 'h2o_1bar_AD_sp2'],
                    help='run names (looked up under $GFDL_DATA) or paths to experiment '
                         'directories holding run0001, run0002, ...')
    ap.add_argument('--nseg', type=int, default=10, help='segments in the time mean (default 10)')
    ap.add_argument('--ntrend', type=int, default=10,
                    help='segments in the heat-storage trend (default 10)')
    ap.add_argument('--ntop', type=int, default=NTOP, help=f'model-top levels (default {NTOP})')
    ap.add_argument('--map-hpa', type=float, nargs='+', default=MAP_HPA,
                    help='map levels [hPa] (default 10 100 500)')
    ap.add_argument('--plot', action='store_true', help='phase curves + steadiness PNG')
    ap.add_argument('--maps', action='store_true', help='latitude-longitude cloud-map PNG')
    ap.add_argument('--no-series', action='store_true', help='skip the per-segment table')
    ap.add_argument('--outdir', default=None, help='where to save PNGs (default: current dir)')
    a = ap.parse_args()
    global OUTDIR
    if a.outdir:
        OUTDIR = os.path.abspath(a.outdir)
        os.makedirs(OUTDIR, exist_ok=True)

    runs = [Run(n, a.nseg) for n in a.runs]
    S = [r.summary() for r in runs]
    print_table(runs, S)

    ser = []
    if not a.no_series:
        ser = runs[0].series()
        print_series(runs[0], ser)

    ST = [r.storage(a.ntrend) for r in runs]
    print_storage(runs, ST)

    TP = [r.top(a.ntop) for r in runs]
    print_top(runs, TP, a.ntop)

    if runs[0].cloudy:
        maps = runs[0].level_maps(a.map_hpa)
        print_maps(runs[0], maps)
        if a.maps:
            plot_maps(runs[0], maps)
    if a.plot:
        plot(runs[0], S[0], ser, list(zip(runs[1:], S[1:])))


if __name__ == '__main__':
    main()
