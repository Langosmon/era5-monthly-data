"""Download ERA5 monthly means, subsampled to 1° on the server, from NCAR GDEX.

Source: NSF NCAR GDEX dataset d633001 (ERA5 monthly means, 0.25°), read over
OPeNDAP so only every 4th grid point crosses the network (one request ≈ 3 MB
instead of 50 MB). Output is a local cache of float32 arrays, one file per
(field, year): raw/<field>/<year>.npy with shape [12, 181, 360]
(months, lat 90 → -90, lon 0 → 359), NaN where ERA5 has no value (SST over land).

Resumable: files already on disk are skipped, so just run it again after an
interruption. netCDF-C is not thread-safe, hence processes, not threads.

    python tools/download.py              # all fields, 1979-2022, 6 workers
    python tools/download.py --years 2020-2022 --workers 4
"""
import argparse
import concurrent.futures as cf
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "raw"
BASE = "https://tds.gdex.ucar.edu/thredds/dodsC/files/d633001/"

# field id -> (stream directory, file stem, pressure levels to extract or None)
FIELDS = {
    "sst":     ("e5.moda.an.sfc", "e5.moda.an.sfc.128_034_sstk.ll025sc", None),
    "t2m":     ("e5.moda.an.sfc", "e5.moda.an.sfc.128_167_2t.ll025sc", None),
    "msl":     ("e5.moda.an.sfc", "e5.moda.an.sfc.128_151_msl.ll025sc", None),
    "u10":     ("e5.moda.an.sfc", "e5.moda.an.sfc.128_165_10u.ll025sc", None),
    "v10":     ("e5.moda.an.sfc", "e5.moda.an.sfc.128_166_10v.ll025sc", None),
    "cape":    ("e5.moda.an.sfc", "e5.moda.an.sfc.128_059_cape.ll025sc", None),
    "tcwv":    ("e5.moda.an.sfc", "e5.moda.an.sfc.128_137_tcwv.ll025sc", None),
    "mtpr":    ("e5.moda.fc.sfc.meanflux", "e5.moda.fc.sfc.meanflux.235_055_mtpr.ll025sc", None),
    "mtnlwrf": ("e5.moda.fc.sfc.meanflux", "e5.moda.fc.sfc.meanflux.235_040_mtnlwrf.ll025sc", None),
    "u":       ("e5.moda.an.pl", "e5.moda.an.pl.128_131_u.ll025uv", [850, 200]),
    "v":       ("e5.moda.an.pl", "e5.moda.an.pl.128_132_v.ll025uv", [850, 200]),
    "z":       ("e5.moda.an.pl", "e5.moda.an.pl.128_129_z.ll025sc", [500]),
    "r":       ("e5.moda.an.pl", "e5.moda.an.pl.128_157_r.ll025sc", [600]),
    "w":       ("e5.moda.an.pl", "e5.moda.an.pl.128_135_w.ll025sc", [500]),
    "vo":      ("e5.moda.an.pl", "e5.moda.an.pl.128_138_vo.ll025sc", [850]),
}


def out_paths(field, year):
    stream, stem, levels = FIELDS[field]
    if levels is None:
        return {None: RAW / field / f"{year}.npy"}
    return {lv: RAW / f"{field}{lv}" / f"{year}.npy" for lv in levels}


def fetch(field, year, attempts=5):
    """Download one (field, year). Returns a short status string."""
    import netCDF4  # imported in the worker process
    paths = out_paths(field, year)
    todo = {lv: p for lv, p in paths.items() if not p.exists()}
    if not todo:
        return f"skip {field} {year}"
    stream, stem, levels = FIELDS[field]
    url = f"{BASE}{stream}/{year}/{stem}.{year}010100_{year}120100.nc"
    for k in range(attempts):
        try:
            t0 = time.time()
            ds = netCDF4.Dataset(url)
            var = [ds.variables[n] for n in ds.variables if ds.variables[n].ndim >= 3][0]
            var.set_auto_maskandscale(True)
            for lv, path in todo.items():
                if lv is None:
                    a = var[:, ::4, ::4]
                else:
                    lev = np.asarray(ds.variables["level"][:])
                    i = int(np.where(np.isclose(lev, lv))[0][0])
                    a = var[:, i, ::4, ::4]
                a = np.ma.filled(np.ma.asarray(a, dtype=np.float32), np.nan)
                if a.shape != (12, 181, 360):
                    raise ValueError(f"unexpected shape {a.shape}")
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_name(path.stem + ".part.npy")
                np.save(tmp, a)
                os.replace(tmp, path)
            ds.close()
            return f"ok   {field} {year} ({time.time() - t0:.0f}s)"
        except Exception as e:  # network hiccups: back off and retry
            err = e
            time.sleep(10 * (k + 1))
    return f"FAIL {field} {year}: {err}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", default="1979-2022")
    ap.add_argument("--fields", default=",".join(FIELDS))
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    y0, y1 = (int(x) for x in a.years.split("-"))
    tasks = [(f, y) for y in range(y0, y1 + 1) for f in a.fields.split(",")]
    print(f"{len(tasks)} downloads, {a.workers} workers", flush=True)
    done = fails = 0
    t0 = time.time()
    with cf.ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(fetch, f, y) for f, y in tasks]
        for fut in cf.as_completed(futs):
            msg = fut.result()
            done += 1
            fails += msg.startswith("FAIL")
            el = time.time() - t0
            eta = el / done * (len(tasks) - done)
            print(f"[{done}/{len(tasks)}] {msg}  | elapsed {el/60:.0f} min, eta {eta/60:.0f} min", flush=True)
    print(f"finished: {done - fails} ok, {fails} failed", flush=True)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
