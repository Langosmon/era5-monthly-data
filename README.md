# era5-monthly-data

Precomputed ERA5 monthly-mean maps for the **ERA5 monthly explorer** at
<https://langosmon.github.io/era5.html>. Everything here is a static file served
by GitHub Pages; the explorer downloads and draws them in the browser, so there
is no server to wait for.

## What's inside

`v1/index.json` lists the variables, units, encodings, colour maps and default
colour ranges. Then, for each variable:

| file | contents |
|---|---|
| `v1/<var>/<year>.bin.gz` | the 12 monthly means of that year, 1° grid (181 × 360) |
| `v1/<var>/clim.bin.gz`   | 1991–2020 climatology: 12 monthly means, then 12 year-to-year standard deviations |

21 variables, 1979–2022: precipitation, OLR, SST, 2-m temperature, MSLP,
column water vapour, CAPE, 10-m / 850 / 200 hPa winds (components and speed),
850–200 hPa vertical wind shear, 850-hPa relative vorticity, 600-hPa relative
humidity, 500-hPa ω and 500-hPa geopotential height.

**Grid:** latitude 90 → −90, longitude 0 → 359, 1° spacing. Each value is the
mean of the 0.25° ERA5 cells within ±0.5° (NaN-aware, so coastal cells keep
their ocean values).

**Encoding:** `value = q × step + offset` with int16 `q` (−32768 = no data),
each 360-point row delta-coded along longitude (int16 wrap-around), low and
high bytes split into two planes, then gzip. A climatology file is two such
blocks back to back (means with the variable's offset, standard deviations with
offset 0). Decoders: `decode()` in `tools/build_web.py` and in
`era5-viewer.js` on the website.

## Rebuilding

The build runs on NCAR Casper, reading ERA5 straight from GLADE
(`/glade/campaign/collections/gdex/data/d633001`):

```bash
# on casper, in /glade/work/$USER/era5_web (copy tools/ there)
qsub tools/run_casper.pbs        # ~5 min: make_cubes.py then build_web.py
# then, from your laptop
rsync -a casper:/glade/derecho/scratch/$USER/era5_web/site/v1/ v1/
```

`make_cubes.py` writes one float32 cube per variable `[years, 12, 181, 360]`;
`build_web.py` turns cubes into the files above (and self-checks every file by
decoding it). To add a variable, add it to `SRC` in `make_cubes.py` and `VARS`
in `build_web.py`. `tools/download.py` is a slower fallback that pulls the same
data from NCAR's public THREDDS server when Casper isn't available.

## Credit and license

Contains modified Copernicus Climate Change Service information (1979–2022).
ERA5: Hersbach, H., et al. (2020), *The ERA5 global reanalysis*, Q. J. R.
Meteorol. Soc., 146, 1999–2049, doi:10.1002/qj.3803. Monthly means obtained
from NSF NCAR's Geoscience Data Exchange, dataset d633001
(doi:10.5065/P8GT-0R61). Neither the European Commission nor ECMWF is
responsible for any use of this information.

Build scripts: Jose A. Ocegueda Sanchez, Purdue EAPS.
