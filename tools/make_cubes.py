"""Step 1 (runs on NCAR Casper): ERA5 monthly means -> 1° cubes.

Reads the 0.25° ERA5 monthly-mean files of GDEX dataset d633001 straight from
GLADE, averages them onto a 1° grid (box mean over ±0.5°, NaN-aware so coasts
keep their ocean values) and writes one float32 cube per variable:

    <out>/cubes/<var>.npy      shape [nyears, 12, 181, 360]
                               lat 90 -> -90, lon 0 -> 359, display units

Usage (inside a Casper job, conda env npl-2025b):
    python make_cubes.py --out /glade/derecho/scratch/$USER/era5_web --workers 32
"""
import argparse
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import netCDF4

D = "/glade/campaign/collections/gdex/data/d633001"
YEARS = list(range(1979, 2023))

# source id -> (stream, file stem, level or None)
SRC = {
    "sst":     ("e5.moda.an.sfc", "e5.moda.an.sfc.128_034_sstk.ll025sc", None),
    "t2m":     ("e5.moda.an.sfc", "e5.moda.an.sfc.128_167_2t.ll025sc", None),
    "msl":     ("e5.moda.an.sfc", "e5.moda.an.sfc.128_151_msl.ll025sc", None),
    "u10":     ("e5.moda.an.sfc", "e5.moda.an.sfc.128_165_10u.ll025sc", None),
    "v10":     ("e5.moda.an.sfc", "e5.moda.an.sfc.128_166_10v.ll025sc", None),
    "si10":    ("e5.moda.an.sfc", "e5.moda.an.sfc.128_207_10si.ll025sc", None),
    "cape":    ("e5.moda.an.sfc", "e5.moda.an.sfc.128_059_cape.ll025sc", None),
    "tcwv":    ("e5.moda.an.sfc", "e5.moda.an.sfc.128_137_tcwv.ll025sc", None),
    "mtpr":    ("e5.moda.fc.sfc.meanflux", "e5.moda.fc.sfc.meanflux.235_055_mtpr.ll025sc", None),
    "mtnlwrf": ("e5.moda.fc.sfc.meanflux", "e5.moda.fc.sfc.meanflux.235_040_mtnlwrf.ll025sc", None),
    "u850":    ("e5.moda.an.pl", "e5.moda.an.pl.128_131_u.ll025uv", 850),
    "u200":    ("e5.moda.an.pl", "e5.moda.an.pl.128_131_u.ll025uv", 200),
    "v850":    ("e5.moda.an.pl", "e5.moda.an.pl.128_132_v.ll025uv", 850),
    "v200":    ("e5.moda.an.pl", "e5.moda.an.pl.128_132_v.ll025uv", 200),
    "z500":    ("e5.moda.an.pl", "e5.moda.an.pl.128_129_z.ll025sc", 500),
    "r600":    ("e5.moda.an.pl", "e5.moda.an.pl.128_157_r.ll025sc", 600),
    "w500":    ("e5.moda.an.pl", "e5.moda.an.pl.128_135_w.ll025sc", 500),
    "vo850":   ("e5.moda.an.pl", "e5.moda.an.pl.128_138_vo.ll025sc", 850),
}

# source -> display units
CONVERT = {
    "sst": lambda a: a - 273.15,                 # K -> °C
    "t2m": lambda a: a - 273.15,
    "msl": lambda a: a / 100.0,                  # Pa -> hPa
    "mtpr": lambda a: a * 86400.0,               # kg m-2 s-1 -> mm/day
    "mtnlwrf": lambda a: -a,                     # net LW at TOA (negative up) -> OLR (W m-2)
    "z500": lambda a: a / 9.80665,               # m2 s-2 -> geopotential metres
    "w500": lambda a: a * 864.0,                 # Pa s-1 -> hPa/day (+ = descent)
    "vo850": lambda a: a * 1e5,                  # s-1 -> 1e-5 s-1
}

W5 = np.array([0.5, 1.0, 1.0, 1.0, 0.5], dtype=np.float64)   # ±0.5° box on a 0.25° grid


def box_mean_1deg(a):
    """[t, 721, 1440] 0.25° -> [t, 181, 360] 1° box means (NaN-aware)."""
    valid = np.isfinite(a)
    x = np.where(valid, a, 0.0).astype(np.float64)
    v = valid.astype(np.float64)
    # longitude: periodic, centred on every 4th column
    xs = sum(w * np.roll(x, -k, axis=2) for w, k in zip(W5, range(-2, 3)))[:, :, ::4]
    vs = sum(w * np.roll(v, -k, axis=2) for w, k in zip(W5, range(-2, 3)))[:, :, ::4]
    # latitude: pad with zero weight beyond the poles, centred on every 4th row
    xp = np.pad(xs, ((0, 0), (2, 2), (0, 0)))
    vp = np.pad(vs, ((0, 0), (2, 2), (0, 0)))
    n = xs.shape[1]
    xs = sum(w * xp[:, 2 + k: 2 + k + n] for w, k in zip(W5, range(-2, 3)))[:, ::4]
    vs = sum(w * vp[:, 2 + k: 2 + k + n] for w, k in zip(W5, range(-2, 3)))[:, ::4]
    # full box weight is 16 (4 x 4); keep a cell if at least a third of it is valid
    out = np.where(vs >= 16 / 3, xs / np.maximum(vs, 1e-12), np.nan)
    return out.astype(np.float32)


def read_one(task):
    var, year = task
    stream, stem, level = SRC[var]
    path = f"{D}/{stream}/{year}/{stem}.{year}010100_{year}120100.nc"
    t0 = time.time()
    with netCDF4.Dataset(path) as ds:
        v = [ds.variables[n] for n in ds.variables if ds.variables[n].ndim >= 3][0]
        v.set_auto_maskandscale(True)
        if level is None:
            a = v[:]
        else:
            lev = np.asarray(ds.variables["level"][:])
            a = v[:, int(np.where(np.isclose(lev, level))[0][0])]
        a = np.ma.filled(np.ma.asarray(a, dtype=np.float32), np.nan)
    if a.shape != (12, 721, 1440):
        raise ValueError(f"{var} {year}: unexpected shape {a.shape}")
    out = box_mean_1deg(a)
    if var in CONVERT:
        out = CONVERT[var](out).astype(np.float32)
    return var, year, out, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--vars", default=",".join(SRC))
    a = ap.parse_args()
    cubes_dir = Path(a.out) / "cubes"
    cubes_dir.mkdir(parents=True, exist_ok=True)
    names = [v for v in a.vars.split(",") if not (cubes_dir / f"{v}.npy").exists()]
    print(f"variables to build: {names}", flush=True)
    cubes = {v: np.full((len(YEARS), 12, 181, 360), np.nan, np.float32) for v in names}
    left = {v: len(YEARS) for v in names}
    tasks = [(v, y) for v in names for y in YEARS]
    t0 = time.time()
    with Pool(a.workers) as pool:
        for i, (var, year, arr, dt) in enumerate(pool.imap_unordered(read_one, tasks), 1):
            cubes[var][YEARS.index(year)] = arr
            left[var] -= 1
            if left[var] == 0:            # write each cube as soon as it is complete
                tmp = cubes_dir / f"{var}.part.npy"
                np.save(tmp, cubes.pop(var))
                os.replace(tmp, cubes_dir / f"{var}.npy")
                print(f"  wrote {var}.npy", flush=True)
            if i % 20 == 0 or i == len(tasks):
                print(f"[{i}/{len(tasks)}] last {var} {year} {dt:.0f}s | {(time.time()-t0)/60:.1f} min", flush=True)
    print("cubes done", flush=True)


if __name__ == "__main__":
    main()
