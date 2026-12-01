"""Build real-landscape banks for the robustness check from public geospatial data.

For each region (one county), this script:
  1. lays an 800 m parcel grid (EPSG:5070, Conus Albers) over the county,
  2. computes per-parcel values from the USDA Cropland Data Layer (CDL), gNATSGO/gSSURGO
     rasters and Soil Data Access horizon data, and the Rangeland Analysis Platform (RAP),
  3. maps them onto the model's state (spec: results/real_landscapes/PROVENANCE.md),
  4. samples ~500 non-overlapping 2 x 3 blocks of eligible parcels (the landscapes),
  5. builds a 40-season drought-severity series from NASA POWER precipitation and checks it
     against the US Drought Monitor's DSCI,
and writes results/real_landscapes/<region>_bank.npz, <region>_meta.json and PROVENANCE.md.

Pixels are assigned to parcels by their centre point (no resampling of categorical data).
Raw downloads are cached in results/real_landscapes/raw/. Deterministic given the cache
(sampling seed 0). Public data only.

    python prepare_landscapes.py              # both regions
    python prepare_landscapes.py --region plains_real
"""
import argparse
import datetime as dt
import json
import math
import time
import urllib.request
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.windows import from_bounds
from scipy.stats import rankdata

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
GROUP_TO_MGMT = {"crop": 3, "grass": 1, "shrub": 0, "fallow": 0, "developed": 6,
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
            cache[key] = (pid, rng)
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
    # Current invasive fraction: annual / (annual + perennial) herbaceous cover, most recent year.
    a, wt, nod = read(RAP_COVER_URL.format(y=RAP_COVER_YEAR), [1, 4])
    pid, rng = locate(wt, a.shape[1:])
    afg, pfg = a[0].ravel().astype(float), a[1].ravel().astype(float)
    valid = (a[0].ravel() != nod) & (a[1].ravel() != nod)
    for tag, m in (("rng", valid & rng), ("all", valid)):
        res[f"afg_{tag}"], res[f"n_{tag}"] = accumulate(afg, pid, m)
        res[f"pfg_{tag}"], _ = accumulate(pfg, pid, m)
    log(f"  RAP cover {RAP_COVER_YEAR} read ({a.shape[1]}x{a.shape[2]} at ~{30 * RAP_DECIMATE} m)")
    # Annual-cover trend: per-parcel mean annual cover per year, then OLS slope over the years.
    series_rng, series_all = [], []
    for y in RAP_TREND_YEARS:
        a, wt, nod = read(RAP_COVER_URL.format(y=y), [1])
        pid, rng = locate(wt, a.shape[1:])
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
        pid, rng = locate(wt, a.shape[1:])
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


# ----------------------------------------------------------------------------- build
def build(region):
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
    elig = cp["inside"] & (g["water"] <= 0.5) & (g["forest"] <= 0.5) & np.isfinite(om) & np.isfinite(nccpi)

    # RAP-derived values: rangeland pixels if they cover >= 10% of the parcel's RAP pixels; otherwise
    # crop-majority parcels get the spec's fallback (invasive 0.05, regional-median growth and trend),
    # and other parcels use all valid RAP pixels.
    use_rng = rap["n_rng"] >= np.maximum(20, 0.10 * rap["n_all"])
    is_crop = cp["majority"] == "crop"
    afg = np.where(use_rng, rap["afg_rng"], rap["afg_all"]); pfg = np.where(use_rng, rap["pfg_rng"], rap["pfg_all"])
    herb = afg + pfg
    inv = np.where(herb > 0, afg / np.maximum(herb, 1e-9), np.nan)
    inv = np.where(~use_rng & is_crop, 0.05, inv)
    inv = np.where(np.isnan(inv), 0.05, inv)
    npp = np.where(use_rng, rap["npp_rng"], rap["npp_all"]); npp = np.where(~use_rng & is_crop, np.nan, npp)
    trend = np.where(use_rng, rap["trend_rng"], rap["trend_all"]); trend = np.where(~use_rng & is_crop, np.nan, trend)

    # Regional normalisation over all eligible parcels in the county.
    E = elig
    soil = np.full(grid.n, np.nan)
    rk = rankdata(om[E]); soil[E] = 0.3 + 0.6 * (rk - 1) / max(1, E.sum() - 1)
    lo, hi = np.nanmin(nccpi[E]), np.nanmax(nccpi[E])
    price_mult = 0.5 + (nccpi - lo) / max(hi - lo, 1e-9)
    med = np.nanmedian(npp[E])
    growth_mult = np.clip(npp / med, 0.5, 1.5); growth_mult = np.where(np.isnan(growth_mult), 1.0, growth_mult)
    inv_mult = np.full(grid.n, 1.0)
    tv = E & np.isfinite(trend)
    rt = rankdata(trend[tv]); inv_mult[tv] = 0.5 + (rt - 1) / max(1, tv.sum() - 1)

    # Landscapes: non-overlapping 2 x 3 blocks of eligible parcels, sampled at random.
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

    take = lambda a: np.asarray(a)[B]
    bank = dict(
        cover=take(cp["natural"]), soil=take(soil), invasive=take(np.clip(inv, 0, 1)),
        developed=take((cp["mgmt"] == 6).astype(np.float32)), mgmt=take(cp["mgmt"]),
        growth_mult=take(growth_mult), price_mult=take(price_mult), inv_mult=take(inv_mult),
        severity=w["severity"].astype(np.float32), years=np.array(WEATHER_YEARS),
        # Raw per-parcel values, for validation and provenance.
        raw_om_pct=take(om), raw_nccpi=take(nccpi), raw_afg_share=take(inv), raw_npp_pfg=take(npp),
        raw_afg_trend=take(trend), raw_rap_rangeland=take(use_rng), raw_majority=take(cp["majority"]),
        parcel_x=take(cx), parcel_y=take(cy), parcel_id=B,
        precip_gs_mm=w["precip_gs_mm"], z=w["z"], dsci_gs=w["dsci_gs"], dsci_years=np.array(DSCI_YEARS),
    )
    for k in ("cover", "soil", "invasive", "growth_mult", "price_mult", "inv_mult"):
        assert np.isfinite(bank[k]).all(), k
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{region}_bank.npz", **bank)

    major_E = cp["majority"][E]
    meta = dict(
        region=region, county=cfg["name"], fips=cfg["fips"], role=cfg["role"],
        grid=dict(rows=grid.nrows, cols=grid.ncols, parcel_m=PARCEL_M, crs="EPSG:5070"),
        parcels_inside=int(cp["inside"].sum()), parcels_eligible=int(E.sum()),
        excluded_water=int((cp["inside"] & (g["water"] > 0.5)).sum()),
        excluded_forest=int((cp["inside"] & (g["forest"] > 0.5)).sum()),
        excluded_no_soil=int((cp["inside"] & (g["water"] <= 0.5) & (g["forest"] <= 0.5)
                              & ~(np.isfinite(om) & np.isfinite(nccpi))).sum()),
        blocks_eligible=len(blocks), landscapes=len(B),
        majority_groups_eligible={k: int((major_E == k).sum()) for k in sorted(set(major_E))},
        soil=dict(map_units=len(mukeys), map_units_with_om=len(om_mu),
                  om_area_coverage_eligible=float(np.mean(om_cover[E])), gnatsgo_items=soil_vintage,
                  om_range_pct=[float(np.nanmin(om[E])), float(np.nanmax(om[E]))],
                  nccpi_range=[float(lo), float(hi)]),
        rap=dict(parcels_using_rangeland_pixels=float(np.mean(use_rng[E])),
                 crop_fallback_parcels=int((E & ~use_rng & is_crop).sum()),
                 npp_median=float(med), cover_year=RAP_COVER_YEAR, trend_years=RAP_TREND_YEARS,
                 npp_years=RAP_NPP_YEARS),
        weather=dict(point_lon=wlon, point_lat=wlat, years=[WEATHER_YEARS[0], WEATHER_YEARS[-1]],
                     share_severe=w["share_severe"], mean_severity=float(w["severity"].mean()),
                     r_severity_dsci=w["r_severity_dsci"], r_negz_dsci=w["r_negz_dsci"],
                     dsci_years=[DSCI_YEARS[0], DSCI_YEARS[-1]]),
        access=dict(ACCESS), built=dt.datetime.now().isoformat(timespec="seconds"),
    )
    (OUT / f"{region}_meta.json").write_text(json.dumps(meta, indent=1, default=float))
    log(f"  wrote {OUT / f'{region}_bank.npz'}")
    return meta


# ----------------------------------------------------------------------------- provenance
def provenance(metas):
    m = {x["region"]: x for x in metas}
    def reg(r):
        x = m.get(r)
        if not x:
            return f"(not built in this run)"
        return (f"{x['county']} (FIPS {x['fips']}), {x['role']}. Grid {x['grid']['rows']} x {x['grid']['cols']} "
                f"parcels of 800 m; {x['parcels_inside']} inside the county, {x['parcels_eligible']} eligible "
                f"(excluded: {x['excluded_water']} >50% water, {x['excluded_forest']} >50% forest, "
                f"{x['excluded_no_soil']} without soil data); {x['blocks_eligible']} eligible 2 x 3 blocks, "
                f"{x['landscapes']} sampled. Weather point {x['weather']['point_lon']:.3f}, {x['weather']['point_lat']:.3f}.")
    acc = {}
    for x in metas:
        acc.update(x["access"])
    text = f"""# Provenance: real-landscape banks

Generated by `prepare_landscapes.py` ({dt.date.today().isoformat()}). Public data only; no client parcels.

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
| Rangeland Analysis Platform vegetation cover v3 (bands 1 annual forb and grass, 4 perennial forb and grass) | {RAP_COVER_YEAR} (invasive fraction); {RAP_TREND_YEARS[0]}-{RAP_TREND_YEARS[-1]} (annual-cover trend) | ~30 m, read at ~{30 * RAP_DECIMATE} m (nearest), EPSG:4326 | {acc.get('RAP', '-')} | Allred, B.W., et al. 2021. Improving Landsat predictions of rangeland fractional cover with multitask learning and uncertainty. Methods in Ecology and Evolution. https://doi.org/10.1111/2041-210x.13564. Data: http://rangeland.ntsg.umt.edu/data/rap/rap-vegetation-cover/v3/ (CC0) |
| RAP net primary production v3 (band 2, perennial forb and grass, kg C/m2) | {RAP_NPP_YEARS[0]}-{RAP_NPP_YEARS[-1]} | ~30 m, read at ~{30 * RAP_DECIMATE} m | {acc.get('RAP', '-')} | Robinson, N.P., et al. 2019. Rangeland productivity partitioned to sub-pixel plant functional types. Remote Sensing 11:1427. https://doi.org/10.3390/rs11121427; and Allred et al. 2021 |
| NASA POWER daily precipitation (`PRECTOTCORR`, community AG), one point per region | {WEATHER_YEARS[0]}-{WEATHER_YEARS[-1]} | 0.5 x 0.625 degree (MERRA-2) | {acc.get('NASA POWER', '-')} | NASA Langley Research Center POWER Project, funded through the NASA Earth Science Directorate Applied Science Program. https://power.larc.nasa.gov |
| US Drought Monitor, Drought Severity and Coverage Index (county, weekly) | {DSCI_YEARS[0]}-{DSCI_YEARS[-1]} | county | {acc.get('USDM DSCI', '-')} | National Drought Mitigation Center, University of Nebraska-Lincoln; USDA; NOAA. U.S. Drought Monitor. https://droughtmonitor.unl.edu. DSCI: Akyuz, F.A. 2017, Drought Severity and Coverage Index. |

Fields of The World field boundaries were not used: parcels are 800 m grid cells.

## Mapping onto the model (as implemented)

- **Parcel:** an 800 m cell of a grid snapped to multiples of 800 m in EPSG:5070. Pixels belong to the parcel containing their centre.
- **Eligible parcel:** at least 95% of its CDL pixels inside the county; at most 50% open water (CDL 111) and at most 50% forest (141-143); soil data present.
- **Landscape:** a 2 x 3 block of eligible parcels on a fixed, non-overlapping lattice; {N_LANDSCAPES} blocks sampled at random (seed {SEED}) per region. Parcel order within a block is row-major.
- **Initial management:** majority CDL group per parcel. Cultivated crops (CDL 1-60, 66-80, 204-254) to conventional crop; grassland/pasture (176) to light grazing; shrubland (152) and fallow/idle (61) to rest; developed (121-124) to developed (irreversible). **Interpretation:** parcels whose majority is forest, wetland, open water or barren (the spec does not map these) start as rest. Nothing starts as regenerative.
- **Native cover:** share of the parcel's CDL pixels in grassland/pasture, shrubland, wetland (190, 195) or forest.
- **Soil condition:** soil organic matter (%) 0-30 cm per map unit = horizon `om_r` weighted by thickness within 0-30 cm, then by component percentage (components without data dropped); per parcel, weighted by each map unit's pixel count. Ranked within the region (eligible parcels) and mapped linearly onto 0.3-0.9.
- **Productivity multiplier (`price_mult`):** parcel mean of gNATSGO `nccpi3all`, mapped from the region's (eligible parcels) minimum-maximum onto 0.5-1.5.
- **Invasive fraction:** RAP annual / (annual + perennial) herbaceous cover, {RAP_COVER_YEAR}. **Interpretation of "use RAP where valid":** RAP is intended for rangeland, so values are computed from the parcel's grassland/shrubland pixels (by CDL) when these are at least 10% of its RAP pixels; crop-majority parcels without enough such pixels get the spec's 0.05; other parcels use all valid RAP pixels.
- **Growth multiplier:** mean RAP perennial herbaceous NPP {RAP_NPP_YEARS[0]}-{RAP_NPP_YEARS[-1]} (same pixel rule) divided by the regional median, clipped to 0.5-1.5; parcels without a value (crop fallback) get 1.0.
- **Invasion multiplier:** regional rank of the OLS slope of mean annual cover over {RAP_TREND_YEARS[0]}-{RAP_TREND_YEARS[-1]} (same pixel rule), mapped onto 0.5-1.5; parcels without a value get 1.0 (the median rank).
- **Weather:** growing-season (April-September) precipitation at the eligible parcels' centroid, standardized over {WEATHER_YEARS[0]}-{WEATHER_YEARS[-1]} (sample standard deviation); severity = clip(-z/2, 0, 1). One season = one year. Episodes start at a random year and wrap around.
- **Unchanged:** every dynamic equation and parameter (growth, invasion, revenue, drought damage, regen, health index, band, greenwash, coupling), and the stochastic crop price.
"""
    (OUT / "PROVENANCE.md").write_text(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", choices=list(REGIONS), default=None)
    args = ap.parse_args()
    regions = [args.region] if args.region else list(REGIONS)
    metas = [build(r) for r in regions]
    # Keep metadata of regions not rebuilt in this run, so PROVENANCE.md always covers both.
    for r in REGIONS:
        if r not in regions and (OUT / f"{r}_meta.json").exists():
            metas.append(json.loads((OUT / f"{r}_meta.json").read_text()))
    provenance(metas)
    log(f"wrote {OUT / 'PROVENANCE.md'}")


if __name__ == "__main__":
    main()
