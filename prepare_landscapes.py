"""Build real-landscape banks for the robustness check from public geospatial data.

For each region (one county), this script:
  1. lays an 800 m parcel grid (EPSG:5070, Conus Albers) over the county,
  2. computes per-parcel values from the USDA Cropland Data Layer (CDL), gNATSGO/gSSURGO
     rasters and Soil Data Access horizon data, and the Rangeland Analysis Platform (RAP),
  3. queries the author-hosted Invasive Species API (cheatgrass percent cover and habitat
     suitability rasters) for every eligible natural-class parcel, caching every response,
  4. maps them onto the model's state (spec: results/real_landscapes/PROVENANCE.md),
  5. samples ~500 non-overlapping 2 x 3 blocks of eligible parcels (the landscapes),
  6. builds a 40-season drought-severity series from NASA POWER precipitation and checks it
     against the US Drought Monitor's DSCI,
and writes results/real_landscapes/<region>_bank.npz, <region>_meta.json and PROVENANCE.md.
Both regions are always built together: the productivity multiplier is normalized over the
pooled range of both regions.

The API endpoint is read from the environment variable INVASIVE_API_URL and is never written
to code, logs or outputs. With a complete cheatgrass_cache.json the build runs offline.

Pixels are assigned to parcels by their centre point (no resampling of categorical data).
Raw downloads are cached in results/real_landscapes/raw/. Deterministic given the cache
(sampling seed 0). Public data only.

    INVASIVE_API_URL=... python prepare_landscapes.py
"""
import datetime as dt
import json
import math
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.windows import from_bounds
from scipy.stats import rankdata, spearmanr

OUT = Path("results/real_landscapes")
RAW = OUT / "raw"
PARCEL_M = 800.0            # parcel edge, metres (about 64 ha)
BLOCK = (2, 3)              # landscape = 2 rows x 3 columns of parcels = 6 parcels
N_LANDSCAPES = 500
SEED = 0
CDL_YEAR = 2025             # most recent full CDL year (released 2026)
RAP_COVER_YEAR = 2025       # most recent RAP cover release (2026-02-24)
RAP_TREND_YEARS = list(range(2016, 2026))   # 10 most recent cover years, for the annual-cover trend
RAP_NPP_YEARS = list(range(2015, 2025))     # 10 most recent NPP years listed in the NPP README changelog
WEATHER_YEARS = list(range(1984, 2024))     # 40 seasons, 1984-2023 (spec)
DSCI_YEARS = list(range(2000, 2024))
RAP_DECIMATE = 2            # read RAP at ~60 m (nearest) to keep downloads small; ~180 pixels per parcel
SOIL_DECIMATE = 3           # read 10 m gNATSGO rasters at ~30 m (nearest)

REGIONS = {
    "plains_real": dict(fips="31041", name="Custer County, Nebraska", role="training (stands in for plains)",
                        areasymbol_state="NE"),
    "rangeland_real": dict(fips="08081", name="Moffat County, Colorado", role="transfer (stands in for rangeland)",
                           areasymbol_state="CO"),
}

# CDL class groups (2025 legend; legacy codes 62-65, 82, 83, 87 included for completeness).
CROP = set(range(1, 61)) | set(range(66, 81)) | set(range(204, 255))
GRASS = {176, 62}
SHRUB = {152, 64}
FOREST = {141, 142, 143, 63}
WETLAND = {190, 195, 87}
WATER = {111, 83}
DEVELOPED = {121, 122, 123, 124, 82}
FALLOW = {61}
BARREN = {131, 65}
NATURAL = GRASS | SHRUB | FOREST | WETLAND      # native cover (spec)
RANGELAND_PIX = GRASS | SHRUB                   # pixels where RAP estimates are intended to be valid
GROUPS = {"crop": CROP, "grass": GRASS, "shrub": SHRUB, "fallow": FALLOW, "developed": DEVELOPED,
          "forest": FOREST, "wetland": WETLAND, "water": WATER, "barren": BARREN}
# Model managements (env.py): REST=0, GRAZE_LIGHT=1, CROP=3, DEVELOP=6. Nothing starts as regen.
# Revision 2: shrubland starts as light grazing (Moffat's sagebrush rangeland is grazed).
GROUP_TO_MGMT = {"crop": 3, "grass": 1, "shrub": 1, "fallow": 0, "developed": 6,
                 "forest": 0, "wetland": 0, "water": 0, "barren": 0, "other": 0}

RAP_COVER_URL = "https://rangeland.ntsg.umt.edu/data/rap/rap-vegetation-cover/v3/vegetation-cover-v3-{y}.tif"
RAP_NPP_URL = "https://rangeland.ntsg.umt.edu/data/rap/rap-vegetation-npp/v3/vegetation-npp-v3-{y}.tif"
CDL_SERVICE = "https://nassgeodata.gmu.edu/axis2/services/CDLService/GetCDLFile?year={y}&fips={f}"
POWER_URL = ("https://power.larc.nasa.gov/api/temporal/daily/point?parameters=PRECTOTCORR&community=AG"
             "&longitude={lon:.4f}&latitude={lat:.4f}&start={s}&end={e}&format=JSON")
DSCI_URL = ("https://usdmdataservices.unl.edu/api/CountyStatistics/GetDSCI?aoi={f}"
            "&startdate=1/1/{y0}&enddate=12/31/{y1}&statisticsType=1")
SDA_URL = "https://sdmdataaccess.sc.egov.usda.gov/Tabular/post.rest"
STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
ACCESS = {}   # source -> access date, recorded in PROVENANCE.md
NATURAL_GROUPS = ("grass", "shrub", "forest", "wetland")   # natural-class parcels (majority CDL group)
CG_CACHE = OUT / "cheatgrass_cache.json"
CG_CACHE_PREFIX = OUT / "cheatgrass_cache_prefix.json"   # responses from before the API's nodata fix (archived)
CG_WORKERS = 6
CG_RULE_SHARE = 0.90       # pre-stated: cheatgrass becomes primary only if >= 90% coverage in BOTH regions


def log(msg):
    print(f"[{dt.datetime.now():%H:%M:%S}] {msg}", flush=True)


def fetch(url, path=None, data=None, headers=None, tries=4):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, data=data, headers=headers or {"User-Agent": "ecovalues-prepare/1.0"})
            with urllib.request.urlopen(req, timeout=300) as r:
                body = r.read()
            if path:
                Path(path).write_bytes(body)
            return body
        except Exception as e:  # network hiccups: retry with backoff
            if k == tries - 1:
                raise
            log(f"  retry {k + 1} for {url[:90]}: {e}")
            time.sleep(5 * (k + 1))


# ----------------------------------------------------------------------------- parcel grid
class Grid:
    """800 m parcel grid snapped to multiples of 800 m in EPSG:5070."""

    def __init__(self, left, bottom, right, top):
        self.x0 = math.floor(left / PARCEL_M) * PARCEL_M
        self.y0 = math.ceil(top / PARCEL_M) * PARCEL_M
        self.ncols = int(math.ceil((right - self.x0) / PARCEL_M))
        self.nrows = int(math.ceil((self.y0 - bottom) / PARCEL_M))
        self.n = self.ncols * self.nrows

    def ids(self, x, y):
        col = np.floor((x - self.x0) / PARCEL_M).astype(np.int64)
        row = np.floor((self.y0 - y) / PARCEL_M).astype(np.int64)
        ok = (col >= 0) & (col < self.ncols) & (row >= 0) & (row < self.nrows)
        return np.where(ok, row * self.ncols + col, -1)

    def centres(self):
        r, c = np.divmod(np.arange(self.n), self.ncols)
        return self.x0 + (c + 0.5) * PARCEL_M, self.y0 - (r + 0.5) * PARCEL_M


def same_as_5070(crs):
    """True if `crs` is the NAD83 Conus Albers projection (e.g. ESRI:102039), to within 1 mm."""
    if crs.to_string() == "EPSG:5070":
        return True
    t = Transformer.from_crs(crs, "EPSG:5070", always_xy=True)
    pts = [(-1.0e6, 1.5e6), (-3.0e5, 2.0e6), (5.0e5, 2.5e6)]
    return all(abs(X - x) + abs(Y - y) < 1e-3 for (x, y), (X, Y) in zip(pts, (t.transform(*q) for q in pts)))


def pixel_centres(transform, shape):
    """1-D x and y centre coordinates for a north-up raster window."""
    h, w = shape
    xs = transform.c + (np.arange(w) + 0.5) * transform.a
    ys = transform.f + (np.arange(h) + 0.5) * transform.e
    return xs, ys


# ----------------------------------------------------------------------------- CDL
def cdl_layer(region, fips):
    path = RAW / f"CDL_{CDL_YEAR}_{fips}.tif"
    if not path.exists():
        resp = fetch(CDL_SERVICE.format(y=CDL_YEAR, f=fips)).decode()
        url = resp.split("<returnURL>")[1].split("</returnURL>")[0]
        fetch(url, path)
    ACCESS.setdefault("CDL", dt.date.fromtimestamp(path.stat().st_mtime).isoformat())
    with rasterio.open(path) as r:
        a = r.read(1)
        T, crs, res = r.transform, r.crs.to_string(), r.res
        bounds = r.bounds
    assert crs == "EPSG:5070", crs
    grid = Grid(*bounds)
    xs, ys = pixel_centres(T, a.shape)
    col = np.floor((xs - grid.x0) / PARCEL_M).astype(np.int64)
    row = np.floor((grid.y0 - ys) / PARCEL_M).astype(np.int64)
    pid = row[:, None] * grid.ncols + col[None, :]
    counts = np.bincount((pid * 256 + a.astype(np.int64)).ravel(), minlength=grid.n * 256).reshape(grid.n, 256)
    return dict(path=path, array=a, transform=T, res=res, grid=grid, counts=counts)


def cdl_parcels(c):
    counts = c["counts"]
    total = counts.sum(1)
    valid = total - counts[:, 0]                     # class 0 = outside the county
    full = (PARCEL_M / c["res"][0]) ** 2
    share = lambda codes: counts[:, sorted(codes)].sum(1) / np.maximum(valid, 1)
    g = {name: share(codes) for name, codes in GROUPS.items()}
    g["other"] = 1.0 - sum(g.values())
    names = list(g)
    major = np.array(names)[np.argmax(np.stack([g[k] for k in names], 1), 1)]
    return dict(valid=valid, inside=valid >= 0.95 * full, natural=share(NATURAL), groups=g, majority=major,
                mgmt=np.array([GROUP_TO_MGMT[m] for m in major], dtype=np.int32))


# ----------------------------------------------------------------------------- soils (gNATSGO + SDA)
def soil_layers(grid, lonlat_bbox):
    import planetary_computer as pc
    import pystac_client
    cat = pystac_client.Client.open(STAC_URL, modifier=pc.sign_inplace)
    items = list(cat.search(collections=["gnatsgo-rasters"], bbox=lonlat_bbox).items())
    ACCESS.setdefault("gNATSGO", dt.date.today().isoformat())
    log(f"  gNATSGO tiles: {[it.id for it in items]}")
    nccpi_sum = np.zeros(grid.n); nccpi_n = np.zeros(grid.n)
    mk_pairs = {}
    gl, gt = grid.x0, grid.y0
    gr, gb = grid.x0 + grid.ncols * PARCEL_M, grid.y0 - grid.nrows * PARCEL_M
    vintage = {it.id: it.properties.get("datetime") for it in items}
    for it in items:
        for asset in ("mukey", "nccpi3all"):
            with rasterio.open(it.assets[asset].href) as r:
                assert same_as_5070(r.crs), r.crs   # gNATSGO is labelled ESRI:102039: same projection
                L, B, R, T = max(gl, r.bounds.left), max(gb, r.bounds.bottom), min(gr, r.bounds.right), min(gt, r.bounds.top)
                if L >= R or B >= T:
                    continue
                win = from_bounds(L, B, R, T, r.transform).round_offsets().round_lengths()
                h, w = int(win.height), int(win.width)
                oh, ow = max(1, h // SOIL_DECIMATE), max(1, w // SOIL_DECIMATE)
                a = r.read(1, window=win, out_shape=(oh, ow), resampling=Resampling.nearest)
                wt = r.window_transform(win) * rasterio.Affine.scale(w / ow, h / oh)
                nod = r.nodata
            xs, ys = pixel_centres(wt, a.shape)
            pid = grid.ids(np.broadcast_to(xs[None, :], a.shape), np.broadcast_to(ys[:, None], a.shape)).ravel()
            v = a.ravel()
            ok = pid >= 0
            if nod is not None:
                ok &= v != nod
            if asset == "nccpi3all":
                ok &= np.isfinite(v) & (v >= 0)
                np.add.at(nccpi_sum, pid[ok], v[ok]); np.add.at(nccpi_n, pid[ok], 1)
            else:
                ok &= v > 0
                key, cnt = np.unique(pid[ok].astype(np.int64) * 10_000_000_000 + v[ok].astype(np.int64), return_counts=True)
                for k, n in zip(key, cnt):
                    mk_pairs[(int(k // 10_000_000_000), int(k % 10_000_000_000))] = mk_pairs.get(
                        (int(k // 10_000_000_000), int(k % 10_000_000_000)), 0) + int(n)
    return nccpi_sum, nccpi_n, mk_pairs, vintage


def sda_om(mukeys):
    """Area-weighted soil organic matter (%) over 0-30 cm per mukey, from SSURGO horizons via SDA."""
    ACCESS.setdefault("SDA", dt.date.today().isoformat())
    out = {}
    mk = sorted(mukeys)
    for i in range(0, len(mk), 400):
        chunk = ",".join(str(m) for m in mk[i:i + 400])
        q = ("SELECT c.mukey, c.cokey, c.comppct_r, ch.hzdept_r, ch.hzdepb_r, ch.om_r "
             "FROM component c INNER JOIN chorizon ch ON ch.cokey = c.cokey "
             f"WHERE c.mukey IN ({chunk}) AND ch.hzdept_r < 30")
        body = json.dumps({"query": q, "format": "JSON"}).encode()
        resp = json.loads(fetch(SDA_URL, data=body, headers={"Content-Type": "application/json",
                                                             "User-Agent": "ecovalues-prepare/1.0"}))
        comp = {}
        for mukey, cokey, pct, top, bot, om in resp.get("Table", []):
            if om is None or top is None or bot is None or pct is None:
                continue
            top, bot, om, pct = float(top), float(bot), float(om), float(pct)
            ov = max(0.0, min(bot, 30.0) - max(top, 0.0))
            if ov <= 0:
                continue
            d = comp.setdefault((int(mukey), cokey), [pct, 0.0, 0.0])
            d[1] += om * ov; d[2] += ov
        acc = {}
        for (mukey, _), (pct, s, t) in comp.items():
            a = acc.setdefault(mukey, [0.0, 0.0])
            a[0] += pct * (s / t); a[1] += pct
        for mukey, (s, w) in acc.items():
            if w > 0:
                out[mukey] = s / w
    return out


# ----------------------------------------------------------------------------- RAP
def rap_layers(grid, lonlat_bbox, cdl):
    """Per-parcel RAP sums over rangeland pixels (grass/shrub in CDL) and over all valid pixels."""
    ACCESS.setdefault("RAP", dt.date.today().isoformat())
    to5070 = Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True)
    cache = {}

    def locate(transform, shape):
        key = (tuple(transform)[:6], shape)
        if key not in cache:
            xs, ys = pixel_centres(transform, shape)
            lon, lat = np.meshgrid(xs, ys)
            x, y = to5070.transform(lon.ravel(), lat.ravel())
            pid = grid.ids(x, y)
            cT = cdl["transform"]
            cc = np.floor((x - cT.c) / cT.a).astype(np.int64)
            cr = np.floor((cT.f - y) / -cT.e).astype(np.int64)
            inr = (cc >= 0) & (cc < cdl["array"].shape[1]) & (cr >= 0) & (cr < cdl["array"].shape[0])
            cls = np.zeros(pid.shape, dtype=np.int64)
            cls[inr] = cdl["array"][cr[inr], cc[inr]]
            rng = np.isin(cls, sorted(RANGELAND_PIX))
            nat = np.isin(cls, sorted(NATURAL))
            cache[key] = (pid, rng, nat)
        return cache[key]

    def read(url, bands):
        with rasterio.open("/vsicurl/" + url) as r:
            win = from_bounds(*lonlat_bbox, r.transform).round_offsets().round_lengths()
            h, w = int(win.height), int(win.width)
            oh, ow = h // RAP_DECIMATE, w // RAP_DECIMATE
            a = r.read(bands, window=win, out_shape=(len(bands), oh, ow), resampling=Resampling.nearest)
            wt = r.window_transform(win) * rasterio.Affine.scale(w / ow, h / oh)
            return a, wt, r.nodata

    def accumulate(vals, pid, mask):
        s = np.zeros(grid.n); n = np.zeros(grid.n)
        ok = mask & (pid >= 0)
        np.add.at(s, pid[ok], vals[ok]); np.add.at(n, pid[ok], 1)
        return s, n

    res = {}
    # Most recent year. Bands (RAP cover v3 README): 1 annual forb/grass (AFG), 2 bare ground (BGR),
    # 3 litter, 4 perennial forb/grass (PFG), 5 shrub (SHR), 6 tree (TRE); nodata 255.
    a, wt, nod = read(RAP_COVER_URL.format(y=RAP_COVER_YEAR), [1, 2, 4, 5, 6])
    pid, rng, nat = locate(wt, a.shape[1:])
    afg, bgr, pfg, shr, tre = (a[i].ravel().astype(float) for i in range(5))
    valid = np.all(a.reshape(5, -1) != nod, axis=0)
    # Invasive fraction: annual / (annual + perennial) herbaceous cover.
    for tag, m in (("rng", valid & rng), ("all", valid)):
        res[f"afg_{tag}"], res[f"n_{tag}"] = accumulate(afg, pid, m)
        res[f"pfg_{tag}"], _ = accumulate(pfg, pid, m)
    # Native fraction of a natural-class pixel (revision 2): (PFG + SHR + TRE) / (PFG + SHR + TRE + AFG + BGR).
    perennial = pfg + shr + tre
    denom = perennial + afg + bgr
    frac = np.where(denom > 0, perennial / np.maximum(denom, 1e-9), np.nan)
    okf = valid & (denom > 0)
    res["natfrac_nat"], res["n_natfrac_nat"] = accumulate(np.nan_to_num(frac), pid, okf & nat)
    res["natfrac_all"], res["n_natfrac_all"] = accumulate(np.nan_to_num(frac), pid, okf)
    log(f"  RAP cover {RAP_COVER_YEAR} read ({a.shape[1]}x{a.shape[2]} at ~{30 * RAP_DECIMATE} m)")
    # Annual-cover trend: per-parcel mean annual cover per year, then OLS slope over the years.
    series_rng, series_all = [], []
    for y in RAP_TREND_YEARS:
        a, wt, nod = read(RAP_COVER_URL.format(y=y), [1])
        pid, rng, _ = locate(wt, a.shape[1:])
        v = a[0].ravel(); ok = v != nod
        s1, n1 = accumulate(v.astype(float), pid, ok & rng); s2, n2 = accumulate(v.astype(float), pid, ok)
        series_rng.append(s1 / np.where(n1 > 0, n1, np.nan)); series_all.append(s2 / np.where(n2 > 0, n2, np.nan))
        log(f"  RAP annual cover {y}")
    yrs = np.array(RAP_TREND_YEARS, float)
    for tag, ser in (("rng", series_rng), ("all", series_all)):
        Y = np.stack(ser, 1)                                    # [n parcels, years]
        xm = yrs - yrs.mean()
        res[f"trend_{tag}"] = np.nansum((Y - np.nanmean(Y, 1, keepdims=True)) * xm, 1) / (xm ** 2).sum()
        res[f"trend_{tag}"][np.isnan(Y).any(1)] = np.nan
    # Perennial herbaceous NPP, 10-year mean.
    npp_rng, npp_all = [], []
    for y in RAP_NPP_YEARS:
        a, wt, nod = read(RAP_NPP_URL.format(y=y), [2])
        pid, rng, _ = locate(wt, a.shape[1:])
        v = a[0].ravel(); ok = v != nod
        s1, n1 = accumulate(v.astype(float), pid, ok & rng); s2, n2 = accumulate(v.astype(float), pid, ok)
        npp_rng.append(s1 / np.where(n1 > 0, n1, np.nan)); npp_all.append(s2 / np.where(n2 > 0, n2, np.nan))
        log(f"  RAP perennial NPP {y}")
    res["npp_rng"] = np.nanmean(np.stack(npp_rng, 1), 1)
    res["npp_all"] = np.nanmean(np.stack(npp_all, 1), 1)
    return res


# ----------------------------------------------------------------------------- weather
def weather(lon, lat, fips):
    cache = RAW / f"power_{fips}.json"
    if not cache.exists():
        url = POWER_URL.format(lon=lon, lat=lat, s=f"{WEATHER_YEARS[0]}0101", e=f"{WEATHER_YEARS[-1]}1231")
        fetch(url, cache)
    ACCESS.setdefault("NASA POWER", dt.date.fromtimestamp(cache.stat().st_mtime).isoformat())
    d = json.loads(cache.read_text())
    pr = d["properties"]["parameter"]["PRECTOTCORR"]
    fill = d.get("header", {}).get("fill_value", -999)
    gs = []
    for y in WEATHER_YEARS:
        vals = [v for k, v in pr.items() if k[:4] == str(y) and 4 <= int(k[4:6]) <= 9]
        if any(v == fill for v in vals) or len(vals) < 183:
            raise ValueError(f"incomplete POWER growing season {y}: {len(vals)} days")
        gs.append(sum(vals))
    gs = np.array(gs)
    z = (gs - gs.mean()) / gs.std(ddof=1)
    sev = np.clip(-z / 2.0, 0.0, 1.0)
    # US Drought Monitor DSCI (county), growing-season (Apr-Sep) mean per year.
    dcache = RAW / f"dsci_{fips}.json"
    if not dcache.exists():
        fetch(DSCI_URL.format(f=fips, y0=DSCI_YEARS[0], y1=DSCI_YEARS[-1]), dcache,
              headers={"Accept": "application/json", "User-Agent": "ecovalues-prepare/1.0"})
    ACCESS.setdefault("USDM DSCI", dt.date.fromtimestamp(dcache.stat().st_mtime).isoformat())
    rows = json.loads(dcache.read_text())
    dsci = {}
    for r in rows:
        md = r["mapDate"][:10]
        y, m = int(md[:4]), int(md[5:7])
        if y in DSCI_YEARS and 4 <= m <= 9:
            dsci.setdefault(y, []).append(float(r["dsci"]))
    dsci_gs = np.array([np.mean(dsci[y]) for y in DSCI_YEARS])
    idx = [WEATHER_YEARS.index(y) for y in DSCI_YEARS]
    r_sev = float(np.corrcoef(sev[idx], dsci_gs)[0, 1])
    r_negz = float(np.corrcoef(-z[idx], dsci_gs)[0, 1])
    return dict(precip_gs_mm=gs, z=z, severity=sev, dsci_gs=dsci_gs, r_severity_dsci=r_sev, r_negz_dsci=r_negz,
                share_severe=float((sev > 0.5).mean()), point=(lon, lat))


# ----------------------------------------------------------------------------- cheatgrass (Invasive Species API)
# An author-developed service (hosted by Austin Arrington; thanks to MillPont Inc.) that
# serves two public USGS rasters. The endpoint comes from $INVASIVE_API_URL and is never written anywhere:
# error messages are scrubbed of it, and the cache holds responses only.
def _api_base():
    return os.environ.get("INVASIVE_API_URL", "").strip().rstrip("/")


def _scrub(msg, base):
    msg = msg.decode(errors="replace") if isinstance(msg, bytes) else str(msg)
    return msg.replace(base, "<INVASIVE_API_URL>") if base else msg


def _api(base, path, payload=None, tries=6):
    body = None if payload is None else json.dumps(payload).encode()
    for k in range(tries):
        try:
            req = urllib.request.Request(base + path, data=body, headers={
                "Content-Type": "application/json", "User-Agent": "ecovalues-prepare/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code < 500 and e.code != 429:          # client error: retrying will not help
                raise RuntimeError(f"API HTTP {e.code} on {path}: {_scrub(e.read()[:300], base)}") from None
            err = f"HTTP {e.code}"
        except Exception as e:                           # timeouts, resets: back off and retry
            err = _scrub(f"{type(e).__name__}: {e}", base)
        if k == tries - 1:
            raise RuntimeError(f"API query on {path} failed after {tries} tries: {err}") from None
        time.sleep(min(60, 2 ** (k + 1)))


def _cg_load():
    if CG_CACHE.exists():
        return json.loads(CG_CACHE.read_text())
    return {"about": "Raw /query/geojson responses of the Invasive Species API, keyed '<region>:<parcel id>' "
                     "(parcel id = row * ncols + col on the 800 m grid of prepare_landscapes.py). Not for public "
                     "release without Austin's approval.", "service": [], "schema": None, "entries": {}}


def _cg_save(cache):
    tmp = CG_CACHE.with_name(CG_CACHE.name + ".tmp")
    tmp.write_text(json.dumps(cache, separators=(",", ":"), sort_keys=True))
    tmp.replace(CG_CACHE)


def parcel_polygon(grid, pid, to_ll):
    """Parcel square in WGS84, GeoJSON [lon, lat] order, counter-clockwise exterior ring."""
    r, c = divmod(int(pid), grid.ncols)
    x0, y1 = grid.x0 + c * PARCEL_M, grid.y0 - r * PARCEL_M
    x1, y0 = x0 + PARCEL_M, y1 - PARCEL_M
    lon, lat = to_ll.transform([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0])
    return [[[round(a, 7), round(b, 7)] for a, b in zip(lon, lat)]]


def cheatgrass_query(region, grid, pids):
    """One /query/geojson request per parcel in `pids`, skipping parcels already in the cache."""
    cache = _cg_load()
    ent = cache["entries"]
    todo = [int(p) for p in pids if f"{region}:{int(p)}" not in ent]
    if todo:
        base = _api_base()
        if not base:
            raise SystemExit(f"{len(todo)} {region} parcels are missing from {CG_CACHE}; set INVASIVE_API_URL.")
        today = dt.date.today().isoformat()
        if not any(s.get("date") == today for s in cache["service"]):
            cache["service"].append({"date": today, "root": _api(base, "/"), "health": _api(base, "/health")})
        to_ll = Transformer.from_crs("EPSG:5070", "EPSG:4326", always_xy=True)
        polys = {p: parcel_polygon(grid, p, to_ll) for p in todo}      # built here: Transformer is not thread-safe
        log(f"  cheatgrass API: {len(todo)} {region} parcels to query ({len(pids) - len(todo)} cached), "
            f"{CG_WORKERS} workers")

        def one(p):
            resp = _api(base, "/query/geojson", {"geometry": {"type": "Polygon", "coordinates": polys[p]}})
            return p, resp, dt.datetime.now().isoformat(timespec="seconds")

        t0, done = time.time(), 0
        try:
            with ThreadPoolExecutor(CG_WORKERS) as ex:
                for f in as_completed([ex.submit(one, p) for p in todo]):
                    p, resp, when = f.result()
                    if cache["schema"] is None:
                        cache["schema"] = {k: (sorted(v) if isinstance(v, dict) else type(v).__name__)
                                           for k, v in resp.items()}
                    ent[f"{region}:{p}"] = {"queried": when, "response": resp}
                    done += 1
                    if done % 1000 == 0:
                        _cg_save(cache)
                        log(f"    {done}/{len(todo)} ({(time.time() - t0) / done:.2f} s per parcel)")
        finally:
            _cg_save(cache)
    dates = sorted(ent[f"{region}:{int(p)}"]["queried"][:10] for p in pids)
    if dates:
        ACCESS[f"Invasive Species API ({region})"] = dates[0] if dates[0] == dates[-1] else f"{dates[0]} to {dates[-1]}"
    return cache


def cheatgrass_values(cache, region, n):
    """Per-parcel arrays (length n, NaN where not queried) from the cached responses.

    The percent-cover raster (USGS EAG fractional cover) uses 255 for masked pixels (not NLCD
    grassland/herbaceous, or above 2,350 m). Since the API's fix of 2026-11-30 it reports nodata 255,
    so masked pixels are excluded from the statistics and from valid_count. (Before the fix they were
    counted as data; those responses are archived in cheatgrass_cache_prefix.json.) The checks on
    min/max below still hold either way."""
    out = {k: np.full(n, np.nan) for k in ("cg_min", "cg_max", "cg_mean", "cg_median", "cg_count", "cg_valid",
                                           "suit_mean", "suit_valid")}
    pre = f"{region}:"
    for key, e in cache["entries"].items():
        if not key.startswith(pre):
            continue
        p = int(key[len(pre):])
        c = e["response"].get("cheatgrass_percent_cover") or {}
        s = e["response"].get("cheatgrass_suitability") or {}
        out["cg_count"][p] = c.get("count") or 0
        out["cg_valid"][p] = c.get("valid_count") or 0
        for k in ("min", "max", "mean", "median"):
            out[f"cg_{k}"][p] = np.nan if c.get(k) is None else float(c[k])
        out["suit_valid"][p] = s.get("valid_count") or 0
        out["suit_mean"][p] = np.nan if s.get("mean") is None else float(s["mean"])
    return out


def rank_map(x, mask):
    """Regional rank of x over `mask` mapped linearly onto 0.5-1.5 (ties: average rank); 1.0 elsewhere."""
    out = np.full(x.shape, 1.0)
    if mask.sum() > 1:
        r = rankdata(x[mask]); out[mask] = 0.5 + (r - 1) / (mask.sum() - 1)
    return out


# ----------------------------------------------------------------------------- build
def measure(region):
    """Everything per parcel that does not depend on the other region."""
    cfg = REGIONS[region]
    RAW.mkdir(parents=True, exist_ok=True)
    log(f"{region}: {cfg['name']} (FIPS {cfg['fips']})")
    c = cdl_layer(region, cfg["fips"])
    grid = c["grid"]
    cp = cdl_parcels(c)
    to_ll = Transformer.from_crs("EPSG:5070", "EPSG:4326", always_xy=True)
    corners = [(grid.x0, grid.y0), (grid.x0 + grid.ncols * PARCEL_M, grid.y0 - grid.nrows * PARCEL_M),
               (grid.x0, grid.y0 - grid.nrows * PARCEL_M), (grid.x0 + grid.ncols * PARCEL_M, grid.y0)]
    lon, lat = to_ll.transform(*zip(*corners))
    bbox = (min(lon) - 0.01, min(lat) - 0.01, max(lon) + 0.01, max(lat) + 0.01)
    log(f"  grid {grid.nrows} x {grid.ncols} parcels; {int(cp['inside'].sum())} inside the county")

    # Soils.
    nccpi_sum, nccpi_n, mk_pairs, soil_vintage = soil_layers(grid, bbox)
    mukeys = sorted({m for (_, m) in mk_pairs})
    om_mu = sda_om(mukeys)
    om_s = np.zeros(grid.n); om_w = np.zeros(grid.n); mu_px = np.zeros(grid.n)
    for (p, m), n in mk_pairs.items():
        mu_px[p] += n
        if m in om_mu:
            om_s[p] += n * om_mu[m]; om_w[p] += n
    om = np.where(om_w > 0, om_s / np.maximum(om_w, 1), np.nan)
    om_cover = om_w / np.maximum(mu_px, 1)
    nccpi = np.where(nccpi_n > 0, nccpi_sum / np.maximum(nccpi_n, 1), np.nan)
    log(f"  soils: {len(mukeys)} map units, {len(om_mu)} with 0-30 cm OM from SDA "
        f"({100 * len(om_mu) / max(1, len(mukeys)):.1f}%)")

    # RAP.
    rap = rap_layers(grid, bbox, c)

    # Eligibility (spec): inside the county; no parcel more than 50% open water or forest; soil data present.
    g = cp["groups"]
    E = cp["inside"] & (g["water"] <= 0.5) & (g["forest"] <= 0.5) & np.isfinite(om) & np.isfinite(nccpi)

    # RAP-derived values: rangeland pixels if they cover >= 10% of the parcel's RAP pixels; otherwise
    # crop-majority parcels get the spec's fallback (invasive 0.05, neutral growth and trend multipliers),
    # and other parcels use all valid RAP pixels.
    use_rng = rap["n_rng"] >= np.maximum(20, 0.10 * rap["n_all"])
    is_crop = cp["majority"] == "crop"
    afg = np.where(use_rng, rap["afg_rng"], rap["afg_all"]); pfg = np.where(use_rng, rap["pfg_rng"], rap["pfg_all"])
    nrap = np.where(use_rng, rap["n_rng"], rap["n_all"])
    herb = afg + pfg
    inv_rap = np.where(herb > 0, afg / np.maximum(herb, 1e-9), np.nan)     # before any fallback
    pfg_pct = np.where(nrap > 0, pfg / np.maximum(nrap, 1), np.nan)        # mean perennial forb/grass cover, %
    npp = np.where(use_rng, rap["npp_rng"], rap["npp_all"]); npp = np.where(~use_rng & is_crop, np.nan, npp)
    trend = np.where(use_rng, rap["trend_rng"], rap["trend_all"]); trend = np.where(~use_rng & is_crop, np.nan, trend)

    # Native cover (revision 2): natural-class pixels count by their RAP native fraction, all other pixels 0;
    # parcel cover = mean over its pixels = CDL natural share (30 m) x mean native fraction of its natural-class
    # RAP pixels. Fallbacks (counted in the metadata): all valid RAP pixels, then 1.0 (revision-1 behaviour).
    nf_nat = np.where(rap["n_natfrac_nat"] > 0, rap["natfrac_nat"] / np.maximum(rap["n_natfrac_nat"], 1), np.nan)
    nf_all = np.where(rap["n_natfrac_all"] > 0, rap["natfrac_all"] / np.maximum(rap["n_natfrac_all"], 1), np.nan)
    natfrac = np.where(np.isfinite(nf_nat), nf_nat, np.where(np.isfinite(nf_all), nf_all, 1.0))
    cover = cp["natural"] * natfrac
    cover_fallback = dict(all_pixels=int((E & (cp["natural"] > 0) & ~np.isfinite(nf_nat) & np.isfinite(nf_all)).sum()),
                          one=int((E & (cp["natural"] > 0) & ~np.isfinite(nf_nat) & ~np.isfinite(nf_all)).sum()))

    # Landscapes: non-overlapping 2 x 3 blocks of eligible parcels, sampled at random (unchanged from revision 1).
    br, bc = BLOCK
    blocks = []
    for r0 in range(0, grid.nrows - br + 1, br):
        for c0 in range(0, grid.ncols - bc + 1, bc):
            ids = [(r0 + i) * grid.ncols + (c0 + j) for i in range(br) for j in range(bc)]
            if all(E[k] for k in ids):
                blocks.append(ids)
    rng = np.random.default_rng(SEED)
    pick = rng.choice(len(blocks), size=min(N_LANDSCAPES, len(blocks)), replace=False)
    B = np.array([blocks[i] for i in sorted(pick)])          # [N, 6] parcel ids, row-major in the block
    log(f"  {len(blocks)} eligible 2x3 blocks; sampled {len(B)}")

    # Weather at the centroid of the eligible parcels.
    cx, cy = grid.centres()
    wlon, wlat = to_ll.transform(cx[E].mean(), cy[E].mean())
    w = weather(wlon, wlat, cfg["fips"])
    log(f"  weather: share of seasons with severity > 0.5 = {w['share_severe']:.3f}; "
        f"r(severity, DSCI) = {w['r_severity_dsci']:.2f}")

    natural_parcel = E & np.isin(cp["majority"], NATURAL_GROUPS)
    return dict(region=region, cfg=cfg, grid=grid, cp=cp, g=g, E=E, om=om, om_cover=om_cover, nccpi=nccpi,
                mukeys=mukeys, om_mu=om_mu, soil_vintage=soil_vintage, use_rng=use_rng, is_crop=is_crop,
                inv_rap=inv_rap, pfg_pct=pfg_pct, npp=npp, trend=trend, natfrac=natfrac, nf_nat=nf_nat,
                cover=cover, cover_fallback=cover_fallback, blocks=blocks, B=B, cx=cx, cy=cy, wlon=wlon, wlat=wlat,
                w=w, natural_parcel=natural_parcel)


def cheatgrass_coverage(M, cg):
    """Share of eligible natural-class parcels with a valid cheatgrass percent-cover value."""
    nat = M["natural_parcel"]
    n = int(nat.sum())
    queried = nat & np.isfinite(cg["cg_count"])
    any_px = nat & (cg["cg_valid"] > 0) & (cg["cg_min"] <= 100)        # at least one unmasked pixel
    clean = any_px & (cg["cg_max"] <= 100)                               # mean free of masked (255) pixels
    in_ext = nat & (cg["cg_count"] > 0)                                  # inside the raster's extent
    odd = nat & (cg["cg_count"] > 0) & (((cg["cg_max"] > 100) & (cg["cg_max"] != 255)) | (cg["cg_min"] < 0))
    suit = nat & (cg["suit_valid"] > 0)
    return dict(natural_parcels=n, queried=int(queried.sum()), in_extent=int(in_ext.sum()),
                with_unmasked_pixel=int(any_px.sum()), share_with_unmasked_pixel=float(any_px.sum() / max(n, 1)),
                with_clean_mean=int(clean.sum()), share_with_clean_mean=float(clean.sum() / max(n, 1)),
                with_suitability=int(suit.sum()), share_with_suitability=float(suit.sum() / max(n, 1)),
                unexpected_cover_values=int(odd.sum()),
                masked_in_stats=int((any_px & ~clean).sum()),            # 0 once the API excludes 255
                masks=dict(any=any_px, clean=clean))


def finalize(M, pooled_nccpi, branch, cg, cov):
    """Map measured values onto the model and write the bank and metadata."""
    region, cfg, grid, cp, g, E = M["region"], M["cfg"], M["grid"], M["cp"], M["g"], M["E"]
    om, nccpi, B, w = M["om"], M["nccpi"], M["B"], M["w"]
    # Soil: regional rank (eligible parcels) onto 0.3-0.9 (unchanged).
    soil = np.full(grid.n, np.nan)
    rk = rankdata(om[E]); soil[E] = 0.3 + 0.6 * (rk - 1) / max(1, E.sum() - 1)
    # Productivity multiplier (revision 2): NCCPI onto 0.5-1.5 using the pooled min-max over both regions.
    lo, hi = pooled_nccpi
    price_mult = 0.5 + (nccpi - lo) / max(hi - lo, 1e-9)
    # Growth multiplier (revision 2): regional rank of perennial NPP onto 0.5-1.5; parcels without a value 1.0.
    growth_mult = rank_map(M["npp"], E & np.isfinite(M["npp"]))
    if branch == "cheatgrass":
        # Pre-stated rule, branch 1: cheatgrass / (cheatgrass + RAP perennial forb/grass) for natural-class
        # parcels; crop-majority parcels keep 0.05; invasion multiplier from suitability rank.
        clean = cov["masks"]["clean"]
        inv = np.where(np.isfinite(M["inv_rap"]), M["inv_rap"], 0.05)
        cgv = cg["cg_mean"]
        inv = np.where(clean, cgv / np.maximum(cgv + M["pfg_pct"], 1e-9), inv)
        inv = np.where(~M["use_rng"] & M["is_crop"], 0.05, inv)
        inv_mult = rank_map(cg["suit_mean"], E & np.isfinite(cg["suit_mean"]) & (cg["suit_valid"] > 0))
    else:
        # Branch 2: RAP stays primary in both regions (unchanged from revision 1).
        inv = np.where(~M["use_rng"] & M["is_crop"], 0.05, M["inv_rap"])
        inv = np.where(np.isnan(inv), 0.05, inv)
        inv_mult = rank_map(M["trend"], E & np.isfinite(M["trend"]))

    take = lambda a: np.asarray(a)[B]
    bank = dict(
        cover=take(M["cover"]), soil=take(soil), invasive=take(np.clip(inv, 0, 1)),
        developed=take((cp["mgmt"] == 6).astype(np.float32)), mgmt=take(cp["mgmt"]),
        growth_mult=take(growth_mult), price_mult=take(price_mult), inv_mult=take(inv_mult),
        severity=w["severity"].astype(np.float32), years=np.array(WEATHER_YEARS),
        # Raw per-parcel values, for validation and provenance (no cheatgrass values: see the release note).
        raw_om_pct=take(om), raw_nccpi=take(nccpi), raw_afg_share=take(M["inv_rap"]), raw_npp_pfg=take(M["npp"]),
        raw_afg_trend=take(M["trend"]), raw_rap_rangeland=take(M["use_rng"]), raw_majority=take(cp["majority"]),
        raw_cdl_natural=take(cp["natural"]), raw_native_frac=take(M["natfrac"]),
        parcel_x=take(M["cx"]), parcel_y=take(M["cy"]), parcel_id=B,
        precip_gs_mm=w["precip_gs_mm"], z=w["z"], dsci_gs=w["dsci_gs"], dsci_years=np.array(DSCI_YEARS),
    )
    for k in ("cover", "soil", "invasive", "growth_mult", "price_mult", "inv_mult"):
        assert np.isfinite(bank[k]).all(), k
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{region}_bank.npz", **bank)

    # Cheatgrass cross-check data (eligible natural-class parcels inside the raster's extent). Kept out of the
    # bank: parcel-level cheatgrass values are not released without Austin's approval.
    nat = M["natural_parcel"] & (cg["cg_count"] > 0)
    cross = None
    if nat.any():
        np.savez_compressed(OUT / f"{region}_cheatgrass.npz", parcel_id=np.flatnonzero(nat),
                            cg_min=cg["cg_min"][nat], cg_max=cg["cg_max"][nat], cg_mean_api=cg["cg_mean"][nat],
                            cg_median_api=cg["cg_median"][nat], cg_count=cg["cg_count"][nat],
                            cg_valid=cg["cg_valid"][nat],
                            suit_mean=cg["suit_mean"][nat], rap_invasive=M["inv_rap"][nat],
                            majority=cp["majority"][nat], clean=cov["masks"]["clean"][nat],
                            unmasked=cov["masks"]["any"][nat], in_bank=np.isin(np.flatnonzero(nat), B.ravel()))
        cl = cov["masks"]["clean"] & np.isfinite(M["inv_rap"])
        if cl.sum() >= 10:
            rho, pval = spearmanr(cg["cg_mean"][cl], M["inv_rap"][cl])
            maj = cp["majority"][cl]
            share = cg["cg_valid"] / np.maximum(cg["cg_count"], 1)
            half = cl & (share >= 0.5)                     # sensitivity: at least half the parcel's pixels unmasked
            rho_h, _ = spearmanr(cg["cg_mean"][half], M["inv_rap"][half]) if half.sum() >= 10 else (np.nan, None)
            cross = dict(n=int(cl.sum()), spearman=float(rho), p=float(pval),
                         subset_majority={k: int((maj == k).sum()) for k in sorted(set(maj))},
                         median_valid_pixel_share=float(np.median(share[cl])),
                         n_half_valid=int(half.sum()), spearman_half_valid=float(rho_h),
                         basis="eligible natural-class parcels with at least one unmasked pixel (API nodata fixed)")

    major_E = cp["majority"][E]
    meta = dict(
        region=region, county=cfg["name"], fips=cfg["fips"], role=cfg["role"], revision=2,
        grid=dict(rows=grid.nrows, cols=grid.ncols, parcel_m=PARCEL_M, crs="EPSG:5070"),
        parcels_inside=int(cp["inside"].sum()), parcels_eligible=int(E.sum()),
        excluded_water=int((cp["inside"] & (g["water"] > 0.5)).sum()),
        excluded_forest=int((cp["inside"] & (g["forest"] > 0.5)).sum()),
        excluded_no_soil=int((cp["inside"] & (g["water"] <= 0.5) & (g["forest"] <= 0.5)
                              & ~(np.isfinite(om) & np.isfinite(nccpi))).sum()),
        blocks_eligible=len(M["blocks"]), landscapes=len(B),
        majority_groups_eligible={k: int((major_E == k).sum()) for k in sorted(set(major_E))},
        soil=dict(map_units=len(M["mukeys"]), map_units_with_om=len(M["om_mu"]),
                  om_area_coverage_eligible=float(np.mean(M["om_cover"][E])), gnatsgo_items=M["soil_vintage"],
                  om_range_pct=[float(np.nanmin(om[E])), float(np.nanmax(om[E]))],
                  nccpi_range=[float(np.nanmin(nccpi[E])), float(np.nanmax(nccpi[E]))],
                  nccpi_pooled_range=[float(lo), float(hi)]),
        rap=dict(parcels_using_rangeland_pixels=float(np.mean(M["use_rng"][E])),
                 crop_fallback_parcels=int((E & ~M["use_rng"] & M["is_crop"]).sum()),
                 cover_year=RAP_COVER_YEAR, trend_years=RAP_TREND_YEARS, npp_years=RAP_NPP_YEARS,
                 native_frac_median_natural=float(np.nanmedian(M["nf_nat"][E & (cp["natural"] > 0.5)])),
                 cover_fallback_parcels=M["cover_fallback"]),
        cheatgrass=dict(branch=branch, coverage={k: v for k, v in cov.items() if k != "masks"}, crosscheck=cross),
        weather=dict(point_lon=M["wlon"], point_lat=M["wlat"], years=[WEATHER_YEARS[0], WEATHER_YEARS[-1]],
                     share_severe=w["share_severe"], mean_severity=float(w["severity"].mean()),
                     r_severity_dsci=w["r_severity_dsci"], r_negz_dsci=w["r_negz_dsci"],
                     dsci_years=[DSCI_YEARS[0], DSCI_YEARS[-1]]),
        access=dict(ACCESS), built=dt.datetime.now().isoformat(timespec="seconds"),
    )
    (OUT / f"{region}_meta.json").write_text(json.dumps(meta, indent=1, default=float))
    log(f"  wrote {OUT / f'{region}_bank.npz'}")
    return meta


# ----------------------------------------------------------------------------- provenance
def provenance(metas, cache):
    m = {x["region"]: x for x in metas}

    def reg(r):
        x = m[r]
        return (f"{x['county']} (FIPS {x['fips']}), {x['role']}. Grid {x['grid']['rows']} x {x['grid']['cols']} "
                f"parcels of 800 m; {x['parcels_inside']} inside the county, {x['parcels_eligible']} eligible "
                f"(excluded: {x['excluded_water']} >50% water, {x['excluded_forest']} >50% forest, "
                f"{x['excluded_no_soil']} without soil data); {x['blocks_eligible']} eligible 2 x 3 blocks, "
                f"{x['landscapes']} sampled. Weather point {x['weather']['point_lon']:.3f}, {x['weather']['point_lat']:.3f}.")

    def cov(r):
        c = m[r]["cheatgrass"]["coverage"]
        return (f"| `{r}` | {c['natural_parcels']} | {c['queried']} | {c['in_extent']} | "
                f"{c['with_unmasked_pixel']} ({c['share_with_unmasked_pixel']:.3f}) | "
                f"{c['with_clean_mean']} ({c['share_with_clean_mean']:.3f}) | "
                f"{c['with_suitability']} ({c['share_with_suitability']:.3f}) | {c['unexpected_cover_values']} |")

    acc = {}
    for x in metas:
        acc.update(x["access"])
    api_dates = "; ".join(f"{k.split('(')[1].rstrip(')')}: {v}" for k, v in sorted(acc.items())
                          if k.startswith("Invasive Species API"))
    branch = metas[0]["cheatgrass"]["branch"]
    lo, hi = metas[0]["soil"]["nccpi_pooled_range"]
    svc = cache.get("service") or []
    health = svc[-1]["health"] if svc else {}
    rasters = health.get("rasters", {})
    rinfo = "; ".join(f"`{k}`: CRS {v.get('crs')}, nodata {v.get('nodata')}"
                      + (f", note \"{v['note']}\"" if v.get("note") else "") for k, v in rasters.items())
    schema = cache.get("schema") or {}
    schema_txt = "; ".join(f"`{k}`: " + (", ".join(f"`{f}`" for f in v) if isinstance(v, list) else v)
                           for k, v in schema.items())
    cross = m.get("rangeland_real", {}).get("cheatgrass", {}).get("crosscheck")
    text = f"""# Provenance: real-landscape banks

Generated by `prepare_landscapes.py` ({dt.date.today().isoformat()}), revision 2. Public data, plus two public USGS
rasters served through an author-developed API (below). No client parcels. Revision 1 (the first validation) is
archived in `v1/`.

## Regions

| Region | County | Why |
| --- | --- | --- |
| `plains_real` (training; stands in for `plains`) | Custer County, Nebraska (FIPS 31041) | Central Nebraska mix of row crops (corn, soybean, alfalfa; much under center pivots) and grassland/pasture, with little forest or open water. Grassland-dominated, which matches the synthetic plains preset's high starting cover. |
| `rangeland_real` (transfer; stands in for `rangeland`) | Moffat County, Colorado (FIPS 08081) | Northwest Colorado, mostly sagebrush shrubland rangeland with some dryland wheat and pinyon-juniper; drier than Custer, with annual-grass (cheatgrass) invasion documented in the region. RAP annual-grass shares for the bank are reported in VALIDATION.md. |

- {reg('plains_real')}
- {reg('rangeland_real')}

## Layers

| Layer | Version / year | Resolution | Access | Citation |
| --- | --- | --- | --- | --- |
| USDA NASS Cropland Data Layer (county clip via CropScape `GetCDLFile`) | {CDL_YEAR} | 30 m, EPSG:5070 | {acc.get('CDL', '-')} | USDA National Agricultural Statistics Service Cropland Data Layer. {CDL_YEAR}. Published crop-specific data layer. USDA-NASS, Washington, DC. https://nassgeodata.gmu.edu/CropScape/ |
| gNATSGO rasters (`mukey`, `nccpi3all`; Microsoft Planetary Computer `gnatsgo-rasters`) | {sorted(set(v for x in metas for v in x['soil']['gnatsgo_items'].values()))} (gSSURGO-based in both states) | 10 m read at ~{10 * SOIL_DECIMATE} m (nearest), EPSG:5070 | {acc.get('gNATSGO', '-')} | Soil Survey Staff. Gridded National Soil Survey Geographic (gNATSGO) Database for the Conterminous United States. USDA NRCS. Accessed via Microsoft Planetary Computer, https://planetarycomputer.microsoft.com/dataset/gnatsgo-rasters. NCCPI: National Commodity Crop Productivity Index v3 (`nccpi3all`, Valu1 table). |
| SSURGO component and horizon tables via Soil Data Access (`om_r`, `comppct_r`, horizon depths) | current SDA release at access date | per map unit | {acc.get('SDA', '-')} | Soil Survey Staff, Natural Resources Conservation Service, USDA. Soil Survey Geographic (SSURGO) Database. Soil Data Access, https://sdmdataaccess.sc.egov.usda.gov |
| Rangeland Analysis Platform vegetation cover v3 (bands 1 annual forb and grass, 2 bare ground, 4 perennial forb and grass, 5 shrub, 6 tree; band order from the v3 README) | {RAP_COVER_YEAR} (invasive fraction, native fraction); {RAP_TREND_YEARS[0]}-{RAP_TREND_YEARS[-1]} (annual-cover trend) | ~30 m, read at ~{30 * RAP_DECIMATE} m (nearest), EPSG:4326 | {acc.get('RAP', '-')} | Allred, B.W., et al. 2021. Improving Landsat predictions of rangeland fractional cover with multitask learning and uncertainty. Methods in Ecology and Evolution. https://doi.org/10.1111/2041-210x.13564. Data: http://rangeland.ntsg.umt.edu/data/rap/rap-vegetation-cover/v3/ (CC0) |
| RAP net primary production v3 (band 2, perennial forb and grass, kg C/m2) | {RAP_NPP_YEARS[0]}-{RAP_NPP_YEARS[-1]} | ~30 m, read at ~{30 * RAP_DECIMATE} m | {acc.get('RAP', '-')} | Robinson, N.P., et al. 2019. Rangeland productivity partitioned to sub-pixel plant functional types. Remote Sensing 11:1427. https://doi.org/10.3390/rs11121427; and Allred et al. 2021 |
| Cheatgrass percent cover (`Cheatgrass_2023Hist_PercentCover.tif`; values 0-100 %, 255 = masked) via the Invasive Species API (`cheatgrass_percent_cover`) | 2023 (data release ver. 4.0, July 2024) | 30 m, EPSG:5070; sagebrush biome only | {api_dates or '-'} | **Confirmed by Austin (2026-11-30).** USGS ScienceBase item USGS:66a167dad34ec831f2c2c352, "Fractional Estimates of Multiple Exotic Annual Grass (EAG) Species in the Sagebrush Biome, USA - 2023" (metadata updated July 2024), part of Dahal, D., Boyte, S.P., Postma, K., Pastick, N.J., and Megard, L., 2021, Fractional Estimates of Multiple Exotic Annual Grass (EAG) Species in the Sagebrush Biome, USA, 2016-2023 (ver. 4.0, July 2024): U.S. Geological Survey data release, https://doi.org/10.5066/P9GC5JVG. |
| Cheatgrass habitat suitability via the Invasive Species API (`cheatgrass_suitability`; configured file `medium-cbi-weighted-ensemble-masked.tif`) | INHABIT ver. 4.0 (June 2024; cited as 2023), confirmed by Austin (2026-11-30); the configured name matches ver. 4.0's CBI-weighted continuous 0-100 ensembles; exact layer (probably the abundance tier) not named | CONUS, ESRI:102008 | {api_dates or '-'} | Second link in the API README: ScienceBase item 66a14c62d34ec831f2c2b1cc = "Bromus tectorum (Cheatgrass)", INHABIT ver. 4.0: Jarnevich, C.S., Engelstad, P., Williams, D.A., Shadwell, K.S., Reimer, C.J., Henderson, G.C., Prevéy, J.S., and Pearse, I.S., 2023, INHABIT species potential distribution across the contiguous United States (ver. 4.0, June 2024): U.S. Geological Survey data release, https://doi.org/10.5066/P14HNEJF. Not used in the bank or the paper (decision rule branch: {branch}). |
| NASA POWER daily precipitation (`PRECTOTCORR`, community AG), one point per region | {WEATHER_YEARS[0]}-{WEATHER_YEARS[-1]} | 0.5 x 0.625 degree (MERRA-2) | {acc.get('NASA POWER', '-')} | NASA Langley Research Center POWER Project, funded through the NASA Earth Science Directorate Applied Science Program. https://power.larc.nasa.gov |
| US Drought Monitor, Drought Severity and Coverage Index (county, weekly) | {DSCI_YEARS[0]}-{DSCI_YEARS[-1]} | county | {acc.get('USDM DSCI', '-')} | National Drought Mitigation Center, University of Nebraska-Lincoln; USDA; NOAA. U.S. Drought Monitor. https://droughtmonitor.unl.edu. DSCI: Akyuz, F.A. 2017, Drought Severity and Coverage Index. |

Fields of The World field boundaries were not used: parcels are 800 m grid cells.

## Invasive Species API (cheatgrass)

- **What it is:** an author-developed web service, written and hosted by Austin Arrington, that serves the two USGS
  rasters above (percent cover and habitat suitability). Thanks to MillPont Inc. The paper cites the rasters, not the API. The endpoint is read from the environment variable
  `INVASIVE_API_URL` and is not recorded in code, logs, outputs or the paper.
- **Query:** `POST /query/geojson`, one request per eligible natural-class parcel (majority CDL group grassland,
  shrubland, forest or wetland), body `{{"geometry": {{"type": "Polygon", "coordinates": [ring]}}}}` with the parcel's
  800 m square in WGS84, [lon, lat] order, counter-clockwise. {CG_WORKERS} concurrent requests, up to 6 tries with
  exponential backoff. Every raw response is cached in `cheatgrass_cache.json` keyed `<region>:<parcel id>`, so the
  build is reproducible offline and nothing is queried twice.
- **Query dates:** {api_dates or '-'}. **Version identifier:** none exposed by the service (root and `/health`
  responses are stored in the cache's `service` field).
- **Response schema** (recorded from the first parcel): {schema_txt}. Point and polygon responses also carry
  `*_scaled` fields (value x 100 / 255 for percent cover).
- **Rasters as reported by `/health`:** {rinfo}.
- **Which layer is which:** the configuration note lists PercentCover = `medium-cbi-weighted-ensemble-masked.tif` and
  Suitability = `Cheatgrass_2023Hist_PercentCover.tif`. Those file names are swapped relative to their content, but
  the API's fields are not: `cheatgrass_percent_cover` comes from a raster limited to the sagebrush biome, in
  EPSG:5070, with integer values 0-100 plus 255, which matches the USGS EAG percent-cover release
  (`Cheatgrass_2023Hist_PercentCover.tif`: 0-100 %, 255 = masked, sagebrush biome); `cheatgrass_suitability` comes
  from a CONUS raster in ESRI:102008 with nodata 255, which matches the INHABIT suitability models. Only
  `cheatgrass_percent_cover` is used as cover.
- **Nodata fix (2026-11-30):** the first round of queries found that the API reported the percent-cover raster's
  nodata as `None`, so masked pixels (255: not NLCD grassland/herbaceous, or above 2,350 m) were counted as data
  and entered `min`, `max`, `mean`, `median`, `valid_count` and the scaled values (`*_scaled` = value x 100 / 255).
  Austin fixed the API the same day (`/health` now reports nodata 255; masked pixels are excluded and `valid_count`
  counts unmasked pixels only). Every parcel was re-queried after the fix; the pre-fix responses are archived in
  `cheatgrass_cache_prefix.json` and the pre-fix outputs in `prefix_api/`. The pre-fix cross-check, restricted to
  parcels without masked pixels, gave Spearman rho = 0.59 (n = 5,557). The bank does not depend on these values
  (RAP branch).

- **`count` after the fix:** pixels whose centre lies inside the parcel polygon (676-729; 711 expected for an 800 m
  square at 30 m), matching the raster read directly. Before the fix `count` was 729-784, i.e. every pixel the
  polygon touched, which is why pre-fix coverage (0.997) exceeded post-fix coverage (0.970).
- **Published cross-check:** computed from the public raster read directly (`crosscheck_cheatgrass.py`;
  `raw/usgs_eag/Cheatgrass_2023Hist_PercentCover.tif`, 1,017,864,124 bytes, SHA-256 8e1950a6b87b71fc..., downloaded
  2026-11-30 from ScienceBase item 66a167dad34ec831f2c2c352; the file carries no nodata tag, so 255 is applied as
  the mask explicitly). Results and the agreement with the fixed API are in `cheatgrass_crosscheck.json` and
  VALIDATION.md.

### Coverage check (eligible natural-class parcels)

| Region | Natural-class parcels | Queried | Inside the cover raster's extent | With at least one unmasked pixel | With a mean free of masked pixels | With suitability | Unexpected cover values |
| --- | --- | --- | --- | --- | --- | --- | --- |
{cov('plains_real')}
{cov('rangeland_real')}

**Pre-stated decision rule** (set before any training results): cheatgrass becomes the primary invasive measure in
both regions only if at least {int(100 * CG_RULE_SHARE)}% of natural-class parcels have a valid percent-cover value in
BOTH regions (tested on the most generous definition, at least one unmasked pixel). **Branch applied: {branch}.**
{"RAP stays the primary invasive measure in both regions, so the regions are measured the same way; cheatgrass percent cover is an independent cross-check where it has coverage." if branch == "rap" else "Cheatgrass is the primary invasive measure; the invasion multiplier comes from the suitability rank."}
{f"Cross-check (Moffat, eligible natural-class parcels with at least one unmasked pixel, n = {cross['n']}): Spearman rho = {cross['spearman']:.2f} (p = {cross['p']:.2g}) between parcel cheatgrass cover and the RAP-based invasive fraction; restricted to parcels with at least half their pixels unmasked (n = {cross['n_half_valid']}), rho = {cross['spearman_half_valid']:.2f}." if cross else ""}

**Release:** parcel-level cheatgrass values (`cheatgrass_cache.json`, `<region>_cheatgrass.npz`) are not released in the
public repository. The banks contain no cheatgrass values.

## Mapping onto the model (as implemented, revision 2)

- **Parcel:** an 800 m cell of a grid snapped to multiples of 800 m in EPSG:5070. Pixels belong to the parcel containing their centre.
- **Eligible parcel:** at least 95% of its CDL pixels inside the county; at most 50% open water (CDL 111) and at most 50% forest (141-143); soil data present.
- **Landscape:** a 2 x 3 block of eligible parcels on a fixed, non-overlapping lattice; {N_LANDSCAPES} blocks sampled at random (seed {SEED}) per region. Parcel order within a block is row-major. Eligibility did not change in revision 2, so the landscapes are the same blocks as in revision 1.
- **Initial management:** majority CDL group per parcel. Cultivated crops (CDL 1-60, 66-80, 204-254) to conventional crop; grassland/pasture (176) and shrubland (152) to light grazing; fallow/idle (61) to rest; developed (121-124) to developed (irreversible). Parcels whose majority is forest, wetland, open water or barren start as rest. Nothing starts as regenerative.
- **Native cover:** pixels in natural CDL classes (grassland/pasture, shrubland, wetland 190/195, forest 141-143) count by their RAP {RAP_COVER_YEAR} native fraction (perennial forb/grass + shrub + tree) / (perennial forb/grass + shrub + tree + annual forb/grass + bare ground); all other pixels (crops, fallow, developed, water, barren) count 0; parcel cover is the mean over all its pixels, computed as the CDL natural share (30 m) times the mean native fraction of the parcel's natural-class RAP pixels (~60 m). Fallbacks (counts in the metadata): all valid RAP pixels of the parcel, then 1.0.
- **Soil condition:** soil organic matter (%) 0-30 cm per map unit = horizon `om_r` weighted by thickness within 0-30 cm, then by component percentage (components without data dropped); per parcel, weighted by each map unit's pixel count. Ranked within the region (eligible parcels) and mapped linearly onto 0.3-0.9.
- **Productivity multiplier (`price_mult`):** parcel mean of gNATSGO `nccpi3all`, mapped onto 0.5-1.5 using the pooled minimum-maximum over both regions' eligible parcels ({lo:.4f}-{hi:.4f}).
- **Invasive fraction:** {"RAP annual / (annual + perennial) herbaceous cover, " + str(RAP_COVER_YEAR) + ". RAP is intended for rangeland, so values are computed from the parcel's grassland/shrubland pixels (by CDL) when these are at least 10% of its RAP pixels; crop-majority parcels without enough such pixels get the spec's 0.05; other parcels use all valid RAP pixels." if branch == "rap" else "cheatgrass cover / (cheatgrass cover + RAP perennial forb/grass cover) for natural-class parcels; crop-majority parcels 0.05."}
- **Growth multiplier:** mean RAP perennial herbaceous NPP {RAP_NPP_YEARS[0]}-{RAP_NPP_YEARS[-1]} (same pixel rule), regional rank (eligible parcels with a value) mapped onto 0.5-1.5; parcels without a value (crop fallback) get 1.0.
- **Invasion multiplier:** {"regional rank of the OLS slope of mean annual cover over " + f"{RAP_TREND_YEARS[0]}-{RAP_TREND_YEARS[-1]}" + " (same pixel rule), mapped onto 0.5-1.5; parcels without a value get 1.0 (the median rank)." if branch == "rap" else "regional rank of cheatgrass habitat suitability, mapped onto 0.5-1.5."}
- **Weather:** growing-season (April-September) precipitation at the eligible parcels' centroid, standardized over {WEATHER_YEARS[0]}-{WEATHER_YEARS[-1]} (sample standard deviation); severity = clip(-z/2, 0, 1). One season = one year. Episodes start at a random year and wrap around. Severity > 0.5 corresponds to SPI <= -1 (moderate drought).
- **Unchanged:** every dynamic equation and parameter (growth, invasion, revenue, drought damage, regen, health index, band, greenwash, coupling), and the stochastic crop price.

## Decisions (pre-stated before any training results)

Revision 2 (instructions after the first validation; all decided before any real-landscape training run):

1. **Drought mapping kept** (severity = clip(-z/2, 0, 1)). Severity > 0.5 is SPI <= -1 (moderate drought); the
   real frequencies are reported as they are, not tuned to the synthetic 0.25/0.40. Plains' 0.150 lies inside the
   sensitivity analysis's drought-frequency range (0.15-0.35); Moffat's 0.125 lies below it.
2. **Real starting heterogeneity kept**, including landscapes that start below the band: reported, not corrected.
3. **Shrubland (CDL 152) starts as light grazing**, not rest: Austin confirmed Moffat's sagebrush rangeland is
   grazed. Fallow/idle (61) and unmapped majorities (forest, wetland, water, barren) stay rest.
4. **Native cover from RAP fractional cover** for natural-class pixels (formula above), replacing "natural class =
   fully native": CDL alone made cover close to 0 or 1 and counted degraded shrubland as fully native.
5. **Growth multiplier by regional rank** onto 0.5-1.5 (as the invasion multiplier), replacing the median ratio,
   which clipped 33% of Moffat parcels.
6. **Productivity multiplier from the pooled NCCPI range** of both regions, so a given soil earns the same
   multiplier in either region (per-region normalization had made Moffat's mean 0.73 relative to its own best soil).
7. **Cheatgrass from the Invasive Species API**, under the pre-stated coverage rule above; branch applied: {branch}.
"""
    (OUT / "PROVENANCE.md").write_text(text)


def main():
    Ms = {r: measure(r) for r in REGIONS}
    cgs, covs, cache = {}, {}, None
    for r, M in Ms.items():
        cache = cheatgrass_query(r, M["grid"], np.flatnonzero(M["natural_parcel"]))
        cgs[r] = cheatgrass_values(cache, r, M["grid"].n)
        covs[r] = cheatgrass_coverage(M, cgs[r])
        c = covs[r]
        log(f"  {r} cheatgrass coverage: {c['with_unmasked_pixel']}/{c['natural_parcels']} natural-class parcels "
            f"with an unmasked pixel ({c['share_with_unmasked_pixel']:.3f}); clean mean {c['share_with_clean_mean']:.3f}")
    # Pre-stated decision rule: cheatgrass primary only with >= 90% coverage in BOTH regions.
    ok_any = all(covs[r]["share_with_unmasked_pixel"] >= CG_RULE_SHARE for r in REGIONS)
    ok_clean = all(covs[r]["share_with_clean_mean"] >= CG_RULE_SHARE for r in REGIONS)
    if ok_any and not ok_clean:
        raise SystemExit("Cheatgrass coverage passes the rule only if parcels with masked (255) pixels count; their "
                         "API means are contaminated. Stop and ask Austin (fix the raster's nodata in the API).")
    branch = "cheatgrass" if ok_any else "rap"
    log(f"decision rule: branch = {branch}")
    nc = [M["nccpi"][M["E"]] for M in Ms.values()]
    pooled = (float(min(np.nanmin(a) for a in nc)), float(max(np.nanmax(a) for a in nc)))
    metas = [finalize(Ms[r], pooled, branch, cgs[r], covs[r]) for r in REGIONS]
    provenance(metas, cache)
    log(f"wrote {OUT / 'PROVENANCE.md'}")


if __name__ == "__main__":
    main()
