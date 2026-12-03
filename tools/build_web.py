"""Step 2: 1° cubes -> small static files the browser reads directly.

For every published variable:
    v1/<var>/<year>.bin.gz   12 monthly maps, int16 [12][181][360]
    v1/<var>/clim.bin.gz     1991-2020 climatology: 12 means then 12 standard
                             deviations (year-to-year spread), int16 [24][181][360]
    v1/index.json            variables, units, scale/offset, colour maps, ranges

Encoding (decoded in the browser by era5.js):
    value = q * step + offset, q = -32768 means "no data" (e.g. SST over land);
    each 360-point row is delta-coded along longitude (int16 wrap-around),
    then the low and high bytes are split into two planes ("byte shuffle"),
    then gzip -9. Smooth fields compress ~4-6x this way.

    python build_web.py --cubes /glade/derecho/scratch/$USER/era5_web/cubes --out /glade/derecho/scratch/$USER/era5_web/site
"""
import argparse
import gzip
import json
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)   # all-NaN cells (SST over land)

YEARS = list(range(1979, 2023))
CLIM = (1991, 2020)

# id: (source cubes, label_en, label_es, group, units, step, offset, cmap, anom_cmap, diverging)
VARS = {
    "precip":  ("mtpr", "Precipitation", "Precipitación", "Surface", "mm/day", 0.05, 0, "rain", "BrBG", False),
    "olr":     ("mtnlwrf", "Outgoing longwave radiation (OLR)", "Radiación de onda larga saliente (OLR)", "Surface", "W m⁻²", 0.2, 200, "olr", "BrBG_r", False),
    "sst":     ("sst", "Sea-surface temperature", "Temperatura superficial del mar", "Surface", "°C", 0.05, 0, "thermal", "RdBu_r", False),
    "t2m":     ("t2m", "2-m temperature", "Temperatura a 2 m", "Surface", "°C", 0.05, 0, "thermal", "RdBu_r", False),
    "msl":     ("msl", "Mean sea-level pressure", "Presión a nivel del mar", "Surface", "hPa", 0.1, 1000, "cividis", "RdBu_r", False),
    "tcwv":    ("tcwv", "Total column water vapour", "Vapor de agua en la columna", "Surface", "mm", 0.1, 0, "YlGnBu", "BrBG", False),
    "cape":    ("cape", "CAPE", "CAPE", "Surface", "J kg⁻¹", 5, 0, "magma", "PuOr_r", False),
    "wspd10":  ("si10", "10-m wind speed", "Rapidez del viento a 10 m", "Surface", "m s⁻¹", 0.1, 0, "speed", "RdBu_r", False),
    "u10":     ("u10", "10-m zonal wind", "Viento zonal a 10 m", "Surface", "m s⁻¹", 0.1, 0, "RdBu_r", "RdBu_r", True),
    "v10":     ("v10", "10-m meridional wind", "Viento meridional a 10 m", "Surface", "m s⁻¹", 0.1, 0, "RdBu_r", "RdBu_r", True),
    "u850":    ("u850", "850-hPa zonal wind", "Viento zonal en 850 hPa", "850 hPa", "m s⁻¹", 0.1, 0, "RdBu_r", "RdBu_r", True),
    "v850":    ("v850", "850-hPa meridional wind", "Viento meridional en 850 hPa", "850 hPa", "m s⁻¹", 0.1, 0, "RdBu_r", "RdBu_r", True),
    "wspd850": (("u850", "v850"), "850-hPa wind speed", "Rapidez del viento en 850 hPa", "850 hPa", "m s⁻¹", 0.1, 0, "speed", "RdBu_r", False),
    "vo850":   ("vo850", "850-hPa relative vorticity", "Vorticidad relativa en 850 hPa", "850 hPa", "10⁻⁵ s⁻¹", 0.02, 0, "RdBu_r", "RdBu_r", True),
    "r600":    ("r600", "600-hPa relative humidity", "Humedad relativa en 600 hPa", "Mid levels", "%", 0.2, 50, "BrBG", "BrBG", False),
    "w500":    ("w500", "500-hPa vertical velocity (ω, + = sinking)", "Velocidad vertical en 500 hPa (ω, + = descenso)", "Mid levels", "hPa/day", 0.5, 0, "RdBu_r", "RdBu_r", True),
    "z500":    ("z500", "500-hPa geopotential height", "Altura geopotencial en 500 hPa", "Mid levels", "m", 1, 5500, "viridis", "RdBu_r", False),
    "u200":    ("u200", "200-hPa zonal wind", "Viento zonal en 200 hPa", "200 hPa", "m s⁻¹", 0.1, 0, "RdBu_r", "RdBu_r", True),
    "v200":    ("v200", "200-hPa meridional wind", "Viento meridional en 200 hPa", "200 hPa", "m s⁻¹", 0.1, 0, "RdBu_r", "RdBu_r", True),
    "wspd200": (("u200", "v200"), "200-hPa wind speed", "Rapidez del viento en 200 hPa", "200 hPa", "m s⁻¹", 0.1, 0, "speed", "RdBu_r", False),
    "shear":   (("u850", "v850", "u200", "v200"), "Vertical wind shear (200−850 hPa)", "Cizalladura vertical del viento (200−850 hPa)", "200 hPa", "m s⁻¹", 0.1, 0, "YlOrRd", "RdBu_r", False),
}
# Pairs drawn as arrows over any map ("wind overlay"): label -> (u var, v var)
VECTORS = {"10m": ("u10", "v10"), "850": ("u850", "v850"), "200": ("u200", "v200")}


def encode(x, step, offset):
    """float [..., 181, 360] -> gzip(byte-shuffled, row-delta int16)."""
    q = np.round((x - offset) / step)
    q = np.where(np.isfinite(q), np.clip(q, -32767, 32767), -32768).astype(np.int32)
    q = q.reshape(-1, 360)
    d = q.copy()
    d[:, 1:] = q[:, 1:] - q[:, :-1]                    # row delta
    d = (d & 0xFFFF).astype(np.uint16)                  # int16 wrap-around
    b = d.view(np.uint8).reshape(-1, 2)                 # little-endian (low, high)
    shuffled = np.concatenate([b[:, 0], b[:, 1]])
    return gzip.compress(shuffled.tobytes(), compresslevel=9, mtime=0)


def decode(blob, step, offset, shape):
    """Reference decoder (mirrors era5.js) used to self-test every file."""
    raw = np.frombuffer(gzip.decompress(blob), np.uint8)
    n = raw.size // 2
    d = (raw[:n].astype(np.uint16) | (raw[n:].astype(np.uint16) << 8)).view(np.int16).reshape(-1, 360)
    q = np.cumsum(d.astype(np.int64), axis=1)
    q = ((q + 32768) % 65536 - 32768).astype(np.int16)  # undo wrap-around
    return np.where(q == -32768, np.nan, q * step + offset).reshape(shape)


def build_var(args):
    vid, cubes, out = args
    src, en, es, group, units, step, offset, cmap, acmap, div = VARS[vid]
    load = lambda n: np.load(Path(cubes) / f"{n}.npy", mmap_mode="r")
    i0, i1 = YEARS.index(CLIM[0]), YEARS.index(CLIM[1]) + 1
    lat = np.linspace(90, -90, 181)
    wlat = np.cos(np.deg2rad(lat))[None, :, None]
    if isinstance(src, tuple):
        c = [np.asarray(load(s)) for s in src]
        cube = np.hypot(c[0], c[1]) if len(c) == 2 else np.hypot(c[2] - c[0], c[3] - c[1])
    else:
        cube = np.asarray(load(src))
    cube = cube.astype(np.float32)
    vdir = out / vid
    vdir.mkdir(exist_ok=True)
    size = 0
    for k, y in enumerate(YEARS):
        blob = encode(cube[k], step, offset)
        back = decode(blob, step, offset, cube[k].shape)
        err = np.nanmax(np.abs(back - np.clip(cube[k], offset - 32767 * step, offset + 32767 * step)))
        assert err <= step * 0.51 + 1e-6, f"{vid} {y}: round-trip error {err}"
        (vdir / f"{y}.bin.gz").write_bytes(blob)
        size += len(blob)
    base = cube[i0:i1]                                   # [30, 12, 181, 360]
    mean = np.nanmean(base, axis=0)
    std = np.nanstd(base, axis=0, ddof=1)
    # two independently shuffled halves (means keep the offset, stds use 0),
    # one gzip stream: the browser splits the raw bytes in half
    clim_blob = gzip.compress(
        gzip.decompress(encode(mean, step, offset)) + gzip.decompress(encode(std, step, 0)),
        compresslevel=9, mtime=0)
    raw = gzip.decompress(clim_blob)
    h = len(raw) // 2
    m_back = decode(gzip.compress(raw[:h]), step, offset, mean.shape)
    s_back = decode(gzip.compress(raw[h:]), step, 0, std.shape)
    assert np.nanmax(np.abs(m_back - mean)) <= step * 0.51 + 1e-6, f"{vid} clim mean round-trip"
    assert np.nanmax(np.abs(s_back - np.clip(std, 0, 32767 * step))) <= step * 0.51 + 1e-6, f"{vid} clim std round-trip"
    (vdir / "clim.bin.gz").write_bytes(clim_blob)
    size += len(clim_blob)
    # default colour ranges: 2-98 % of the climatology (area-weighted sample),
    # anomalies: 98 % of |year - clim| over all years
    mw = np.broadcast_to(wlat, mean.shape)
    ok = np.isfinite(mean)
    vals, wts = mean[ok], mw[ok]
    order = np.argsort(vals)
    cw = np.cumsum(wts[order]) / wts.sum()
    lo, hi = float(vals[order][np.searchsorted(cw, 0.02)]), float(vals[order][np.searchsorted(cw, 0.98)])
    if div:
        m = max(abs(lo), abs(hi))
        lo, hi = -m, m
    anom = np.abs(cube[:, :, ::2, ::2] - mean[None, :, ::2, ::2])
    amax = float(np.nanpercentile(anom, 98))
    meta = {
        "label": {"en": en, "es": es}, "group": group, "units": units,
        "step": step, "offset": offset, "climStdOffset": 0,
        "cmap": cmap, "anomCmap": acmap, "diverging": div,
        "range": [round(lo, 3), round(hi, 3)], "anomRange": [-round(amax, 3), round(amax, 3)],
    }
    print(f"{vid:8s} {size/1e6:6.1f} MB  range {lo:.3g}..{hi:.3g}  anom ±{amax:.3g}", flush=True)
    return vid, meta, size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cubes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    cubes, out = Path(a.cubes), Path(a.out) / "v1"
    out.mkdir(parents=True, exist_ok=True)
    load = lambda n: np.load(cubes / f"{n}.npy", mmap_mode="r")
    i0, i1 = YEARS.index(CLIM[0]), YEARS.index(CLIM[1]) + 1
    lat = np.linspace(90, -90, 181)
    wlat = np.cos(np.deg2rad(lat))[None, :, None]
    index = {
        "version": 1,
        "title": "ERA5 monthly means, 1° box averages",
        "source": "ERA5 (Hersbach et al. 2020) monthly means, NSF NCAR GDEX dataset d633001; contains modified Copernicus Climate Change Service information",
        "grid": {"nlat": 181, "nlon": 360, "lat0": 90, "dlat": -1, "lon0": 0, "dlon": 1},
        "years": [YEARS[0], YEARS[-1]],
        "clim": list(CLIM),
        "encoding": "int16, row-delta along longitude, byte-shuffled, gzip; value = q*step + offset; q=-32768 missing",
        "vectors": VECTORS,
        "vars": {},
    }
    total = 0
    with Pool(min(len(VARS), a.workers)) as pool:
        for vid, meta, size in pool.imap_unordered(build_var, [(v, str(cubes), out) for v in VARS]):
            index["vars"][vid] = meta
            total += size
    index["vars"] = {v: index["vars"][v] for v in VARS}      # keep the catalogue order
    (out / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1))
    print(f"total {total/1e6:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
