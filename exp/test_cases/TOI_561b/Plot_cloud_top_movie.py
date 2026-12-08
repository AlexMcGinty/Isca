"""
Movies and a summary of the cloud top in the H2O_cloud_3d.py runs.

  cloud_top_<run>.mp4 (or .gif)   from atmos_movie (instantaneous, every 60 min):
      top left   cloud-top pressure map (log scale; grey = cloud-free column)
      top right  OLR map
      bottom     cloud cover (area fraction) and the area-mean cloud-top height
                 ln(ps / p_top) on the dayside and nightside, with a cursor at the frame
  cloud_xsec_<run>.mp4 (--xsec)   from atmos_snap3d (instantaneous, every 400 min):
      equatorial longitude-pressure section of cld_flag (shaded) with temp contours
  cloud_top_summary_<run>.png     over the frames used: fraction of time each column is
      cloudy, median cloud-top pressure, and its spread (16-84% range in scale heights)

Maps are centred on the substellar point. With do_closein the substellar point is at
lon = 180 (see the to-do list findings); terminators at lon = 90 and 270.

Usage
  python Plot_cloud_top_movie.py                          # h2o_1bar_cld_rr_AD, all segments
  python Plot_cloud_top_movie.py --runs 20 40             # segments 20-40 only
  python Plot_cloud_top_movie.py --every 2 --fps 12       # every 2nd frame
  python Plot_cloud_top_movie.py --xsec                   # also the cross-section movie
  python Plot_cloud_top_movie.py h2o_10bar_cld_AD --outdir movies
MP4 needs ffmpeg on the PATH (module load ffmpeg on most clusters); otherwise a GIF is
written instead.
"""

import argparse
import glob
import os
import re
import numpy as np
import xarray as xr

EXP_ROOT = 'TOI_561b/scatter_h2o_3d'
DATA = os.environ.get('GFDL_DATA', '/data/phys-pcdgroup/phys2519/Isca_data')
SUBSTELLAR_LON = 180.0


def segment_files(run, kind, first=None, last=None):
    files = []
    for f in glob.glob(os.path.join(DATA, EXP_ROOT, run, 'run*', f'{kind}.nc')):
        n = int(re.search(r'run(\d+)', f).group(1))
        if (first is None or n >= first) and (last is None or n <= last):
            files.append((n, f))
    return [f for _, f in sorted(files)]


def load(run, kind, first, last):
    files = segment_files(run, kind, first, last)
    if not files:
        raise SystemExit(f'no {kind}.nc for {run} in {os.path.join(DATA, EXP_ROOT, run)}'
                         + (f' (segments {first}-{last})' if first or last else ''))
    ds = xr.open_mfdataset(files, combine='by_coords', decode_times=False,
                           data_vars='minimal', coords='minimal', compat='override')
    return ds, len(files)


def centre_lon(da):
    """Roll so the substellar longitude sits in the middle; returns lon relative to it."""
    lon = da['lon'].values
    shift = int(np.argmin(np.abs(lon - SUBSTELLAR_LON))) - lon.size // 2
    da = da.roll(lon=-shift, roll_coords=True)
    rel = (da['lon'].values - SUBSTELLAR_LON + 180.0) % 360.0 - 180.0
    return da.assign_coords(lon=rel)


def area_weights(lat):
    w = np.cos(np.deg2rad(lat))
    return w / w.sum()


def writer_for(path_noext, fps):
    from matplotlib import animation
    if animation.writers.is_available('ffmpeg'):
        return animation.FFMpegWriter(fps=fps, bitrate=2400), path_noext + '.mp4'
    print('  ffmpeg not found: writing a GIF instead (module load ffmpeg for MP4)')
    return animation.PillowWriter(fps=fps), path_noext + '.gif'


def cloud_top_movie(run, ds, outdir, every, fps):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    ptop = centre_lon(ds['cld_p_ctop']).load()
    olr = centre_lon(ds['olr']).load()
    ps = centre_lon(ds['ps']).load() if 'ps' in ds else None
    lon, lat = ptop['lon'].values, ptop['lat'].values
    t_days = ds['time'].values / 1440.0                     # time in minutes
    P = np.where(ptop.values > 0, ptop.values / 1e5, np.nan)  # bar, NaN = cloud-free
    nt = P.shape[0]
    frames = list(range(0, nt, every))

    # time series: cloud cover and mean cloud-top height (scale heights above the surface)
    w2 = area_weights(lat)[:, None] * np.ones(lon.size)[None, :] / lon.size
    day = np.abs(lon) < 90.0
    psurf = (ps.values / 1e5) if ps is not None else np.nanmax(P) * np.ones_like(P)
    if psurf.ndim == 2:
        psurf = np.broadcast_to(psurf, P.shape)
    H = np.log(psurf / P)                                   # NaN where clear
    cloudy = np.isfinite(P)
    cover = (cloudy * w2).sum(axis=(1, 2))

    def mean_height(mask):
        ww = w2 * mask[None, :]
        num = np.nansum(np.where(cloudy, H, 0.0) * ww, axis=(1, 2))
        den = (cloudy * ww).sum(axis=(1, 2))
        return np.where(den > 0, num / np.maximum(den, 1e-30), np.nan)

    h_day = mean_height(day[None, :].repeat(lat.size, 0))
    h_night = mean_height(~day[None, :].repeat(lat.size, 0))

    pmin = np.nanmin(P) if np.isfinite(P).any() else 1e-4
    pmax = np.nanmax(P) if np.isfinite(P).any() else 1.0
    norm = LogNorm(vmin=max(pmin, 1e-6), vmax=pmax)
    olr_lim = (float(np.nanpercentile(olr.values, 1)), float(np.nanpercentile(olr.values, 99)))

    fig = plt.figure(figsize=(13, 7.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.5, 1.0], hspace=0.35, wspace=0.18)
    a0, a1, a2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])
    cmap = matplotlib.colormaps['viridis_r'].copy()
    cmap.set_bad('0.8')
    m0 = a0.pcolormesh(lon, lat, np.ma.masked_invalid(P[0]), cmap=cmap, norm=norm, shading='nearest')
    m1 = a1.pcolormesh(lon, lat, olr.values[0], cmap='inferno', vmin=olr_lim[0], vmax=olr_lim[1],
                       shading='nearest')
    c0 = fig.colorbar(m0, ax=a0, label='cloud-top pressure (bar)')
    c0.ax.invert_yaxis()                                    # high clouds (low p) at the top
    fig.colorbar(m1, ax=a1, label='OLR (W m$^{-2}$)')
    for a, title in [(a0, 'Cloud top (grey: cloud-free)'), (a1, 'OLR')]:
        a.set_title(title)
        a.set_xlabel('longitude from substellar (deg)')
        a.set_ylabel('latitude (deg)')
        for x in (-90, 90):
            a.axvline(x, color='w', lw=0.8, ls='--')
        a.plot(0, 0, marker='*', color='gold', ms=11, mec='k')
        a.set_xlim(-180, 180)
        a.set_ylim(-90, 90)
    a2.plot(t_days, cover, color='k', lw=1.0, label='cloud cover (area fraction)')
    a2.set_ylim(0, 1)
    a2.set_ylabel('cloud cover')
    a2.set_xlabel('time (days)')
    a3 = a2.twinx()
    a3.plot(t_days, h_day, color='tab:orange', lw=1.0, label='mean cloud-top height, dayside')
    a3.plot(t_days, h_night, color='tab:blue', lw=1.0, label='mean cloud-top height, nightside')
    a3.set_ylabel('ln(ps / p_top) (scale heights)')
    lines = a2.get_lines() + a3.get_lines()
    a2.legend(lines, [l.get_label() for l in lines], fontsize=8, loc='upper left')
    cursor = a2.axvline(t_days[0], color='r', lw=1.0)
    title = fig.suptitle('')

    def draw(i):
        m0.set_array(np.ma.masked_invalid(P[i]).ravel())
        m1.set_array(olr.values[i].ravel())
        cursor.set_xdata([t_days[i], t_days[i]])
        title.set_text(f'{run}: day {t_days[i]:.2f}  (cloud cover {cover[i]:.2f})')
        return m0, m1, cursor, title

    writer, out = writer_for(os.path.join(outdir, f'cloud_top_{run}'), fps)
    with writer.saving(fig, out, dpi=110):
        for k, i in enumerate(frames):
            draw(i)
            writer.grab_frame()
            if k % 200 == 0:
                print(f'  frame {k + 1}/{len(frames)}', flush=True)
    plt.close(fig)
    return out, P, H, lon, lat


def summary(run, P, H, lon, lat, outdir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    frac = np.isfinite(P).mean(axis=0)
    with np.errstate(all='ignore'):
        med = np.nanmedian(P, axis=0)
        spread = np.nanpercentile(H, 84, axis=0) - np.nanpercentile(H, 16, axis=0)
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    cmap = matplotlib.colormaps['viridis_r'].copy()
    cmap.set_bad('0.8')
    panels = [
        (frac, dict(cmap='Greys_r', vmin=0, vmax=1), 'fraction of time cloudy'),
        (np.ma.masked_invalid(med), dict(cmap=cmap, norm=LogNorm()), 'median cloud-top pressure (bar)'),
        (np.ma.masked_invalid(spread), dict(cmap='magma'), 'cloud-top spread, 16-84% (scale heights)'),
    ]
    for a, (z, kw, lab) in zip(ax, panels):
        m = a.pcolormesh(lon, lat, z, shading='nearest', **kw)
        cb = fig.colorbar(m, ax=a, label=lab)
        if 'pressure' in lab:
            cb.ax.invert_yaxis()
        for x in (-90, 90):
            a.axvline(x, color='r', lw=0.8, ls='--')
        a.plot(0, 0, marker='*', color='gold', ms=11, mec='k')
        a.set_xlabel('longitude from substellar (deg)')
        a.set_title(lab)
    ax[0].set_ylabel('latitude (deg)')
    fig.suptitle(f'{run}: cloud top over {P.shape[0]} instantaneous frames')
    fig.tight_layout()
    f = os.path.join(outdir, f'cloud_top_summary_{run}.png')
    fig.savefig(f, dpi=130)
    plt.close(fig)
    return f


def xsec_movie(run, first, last, outdir, fps):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ds, _ = load(run, 'atmos_snap3d', first, last)
    flag = centre_lon(ds['cld_flag']).load()
    temp = centre_lon(ds['temp']).load()
    lat = flag['lat'].values
    j = np.argsort(np.abs(lat))[:2]                        # the two rows nearest the equator
    f_eq = flag.isel(lat=j).mean('lat').values             # (time, pfull, lon)
    t_eq = temp.isel(lat=j).mean('lat').values
    lon = flag['lon'].values
    pf = ds['pfull'].values / 1e3                           # hPa -> bar
    t_days = ds['time'].values / 1440.0
    levels = np.arange(np.floor(np.nanmin(t_eq) / 100) * 100, np.nanmax(t_eq) + 100, 100)

    fig, a = plt.subplots(figsize=(10, 5.5))
    writer, out = writer_for(os.path.join(outdir, f'cloud_xsec_{run}'), fps)
    with writer.saving(fig, out, dpi=110):
        for i in range(f_eq.shape[0]):
            a.clear()
            a.pcolormesh(lon, pf, f_eq[i], cmap='Blues', vmin=0, vmax=1, shading='nearest')
            cs = a.contour(lon, pf, t_eq[i], levels=levels, colors='k', linewidths=0.6)
            a.clabel(cs, fmt='%d', fontsize=6)
            for x in (-90, 90):
                a.axvline(x, color='r', lw=0.8, ls='--')
            a.set_yscale('log')
            a.set_ylim(pf.max(), pf.min())
            a.set_xlabel('longitude from substellar (deg)')
            a.set_ylabel('p (bar)')
            a.set_title(f'{run}: equatorial cloud (blue) and T (K), day {t_days[i]:.2f}')
            writer.grab_frame()
    plt.close(fig)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Cloud-top movies for H2O_cloud_3d.py runs')
    ap.add_argument('run', nargs='?', default='h2o_1bar_cld_rr_AD')
    ap.add_argument('--runs', type=int, nargs=2, metavar=('FIRST', 'LAST'), default=(None, None),
                    help='segment range to use')
    ap.add_argument('--every', type=int, default=1, help='use every N-th frame')
    ap.add_argument('--fps', type=int, default=15)
    ap.add_argument('--xsec', action='store_true', help='also the equatorial cross-section movie')
    ap.add_argument('--outdir', default=os.path.dirname(os.path.abspath(__file__)))
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)

    first, last = a.runs
    ds, nfiles = load(a.run, 'atmos_movie', first, last)
    print(f'{a.run}: {nfiles} segments, {ds.sizes["time"]} frames '
          f'({ds.sizes["time"] // a.every} used)')
    out, P, H, lon, lat = cloud_top_movie(a.run, ds, a.outdir, a.every, a.fps)
    print('wrote', out)
    print('wrote', summary(a.run, P, H, lon, lat, a.outdir))
    if a.xsec:
        print('wrote', xsec_movie(a.run, first, last, a.outdir, max(2, a.fps // 3)))
