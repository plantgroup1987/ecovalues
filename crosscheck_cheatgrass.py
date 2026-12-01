"""Cheatgrass cross-check from the public USGS raster, read directly (no API).

Reads Cheatgrass_2023Hist_PercentCover.tif (Dahal et al., USGS EAG fractional cover, ver. 4.0,
2023 layer; 0-100 %, 255 = masked) for Moffat County, assigns 30 m pixels to the 800 m parcels of
prepare_landscapes.py by their centre, and for every eligible natural-class parcel with at least one
unmasked pixel computes the mean percent cover over unmasked pixels. Then:
  - Spearman rho between that cover and the parcel's RAP-based invasive fraction;
  - agreement between the raster-derived values and the fixed API's cached responses
    (mean, valid_count, count).
Writes results/real_landscapes/cheatgrass_crosscheck.json and cheatgrass_crosscheck.png/pdf, and
cheatgrass_crosscheck_parcels.csv: per-parcel values derived ONLY from the public raster and RAP (no API values),
for release. The API-agreement block is computed only when the private API cache is present; the API's
parcel-level values stay local (not for release without Austin's approval).
Input: <region>_cheatgrass.npz from prepare_landscapes.py (only its parcel_id and rap_invasive columns are used here).

    python crosscheck_cheatgrass.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.windows import from_bounds
from scipy.stats import pearsonr, spearmanr

import prepare_landscapes as P

OUT = P.OUT
RASTER = P.RAW / "usgs_eag" / "Cheatgrass_2023Hist_PercentCover.tif"
REGION, FIPS = "rangeland_real", "08081"
MASK = 255


def main():
    c = P.cdl_layer(REGION, FIPS)          # cached CDL clip; defines the parcel grid
    grid = c["grid"]
    nat = np.load(OUT / f"{REGION}_cheatgrass.npz", allow_pickle=False)
    pids, rap_inv = nat["parcel_id"], nat["rap_invasive"]   # eligible natural-class parcels, RAP invasive fraction

    with rasterio.open(RASTER) as r:
        assert P.same_as_5070(r.crs), r.crs
        L, T = grid.x0, grid.y0
        R, B = grid.x0 + grid.ncols * P.PARCEL_M, grid.y0 - grid.nrows * P.PARCEL_M
        win = from_bounds(L, B, R, T, r.transform).round_offsets().round_lengths()
        a = r.read(1, window=win, boundless=True, fill_value=MASK)
        wt = r.window_transform(win)
        info = dict(crs=r.crs.to_string(), res=list(r.res), dtype=r.dtypes[0], nodata_tag=r.nodata,
                    transform=list(wt)[:6])
    xs, ys = P.pixel_centres(wt, a.shape)
    pid = grid.ids(np.broadcast_to(xs[None, :], a.shape), np.broadcast_to(ys[:, None], a.shape)).ravel()
    v = a.ravel().astype(np.int64)
    inside = pid >= 0
    odd = inside & (v != MASK) & (v > 100)
    valid = inside & (v <= 100)
    n_all = np.bincount(pid[inside], minlength=grid.n)
    n_val = np.bincount(pid[valid], minlength=grid.n)
    s_val = np.bincount(pid[valid], weights=v[valid], minlength=grid.n)
    mean = np.where(n_val > 0, s_val / np.maximum(n_val, 1), np.nan)

    m, nv, na = mean[pids], n_val[pids], n_all[pids]
    has = nv > 0
    ok = has & np.isfinite(rap_inv)
    rho, pval = spearmanr(m[ok], rap_inv[ok])
    half = ok & (nv >= 0.5 * na)
    rho_h = spearmanr(m[half], rap_inv[half])[0]

    # Raster- and RAP-derived parcel values (public data only), for release.
    import csv
    with open(OUT / "cheatgrass_crosscheck_parcels.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["parcel_id", "raster_cheatgrass_cover_pct_mean", "raster_unmasked_pixels", "parcel_pixels",
                    "rap_invasive_fraction"])
        for i in np.where(has)[0]:
            w.writerow([int(pids[i]), f"{m[i]:.4f}", int(nv[i]), int(na[i]),
                        "" if not np.isfinite(rap_inv[i]) else f"{rap_inv[i]:.6f}"])

    # Agreement with the fixed API (cached responses; private, so skipped when the cache is absent).
    if not P.CG_CACHE.exists():
        agree = None
    else:
        cache = json.loads(P.CG_CACHE.read_text())
        api = {k: np.full(len(pids), np.nan) for k in ("mean", "valid_count", "count")}
        for i, p in enumerate(pids):
            e = cache["entries"].get(f"{REGION}:{int(p)}")
            if e:
                cc = e["response"].get("cheatgrass_percent_cover") or {}
                for k in api:
                    api[k][i] = np.nan if cc.get(k) is None else float(cc[k])
        both = has & np.isfinite(api["mean"])
        d = np.abs(m[both] - api["mean"][both])
        agree = dict(
            parcels_compared=int(both.sum()),
            parcels_raster_valid_api_missing=int((has & ~np.isfinite(api["mean"])).sum()),
            parcels_api_valid_raster_missing=int((~has & np.isfinite(api["mean"])).sum()),
            mean_max_abs_diff=float(d.max()), mean_median_abs_diff=float(np.median(d)),
            mean_share_within_0_5=float((d <= 0.5).mean()),
            mean_pearson=float(pearsonr(m[both], api["mean"][both])[0]),
            mean_spearman=float(spearmanr(m[both], api["mean"][both])[0]),
            valid_count_exact_share=float((nv[both] == api["valid_count"][both]).mean()),
            valid_count_median_ratio_api_to_raster=float(np.median(api["valid_count"][both] / nv[both])),
            count_api_median=float(np.nanmedian(api["count"])), count_api_range=[float(np.nanmin(api["count"])), float(np.nanmax(api["count"]))],
            count_raster_pixels_in_parcel_median=float(np.median(na)),
            count_raster_pixels_in_parcel_range=[int(na.min()), int(na.max())],
            count_expected_800m_at_30m=round((P.PARCEL_M / 30.0) ** 2, 1),
        )
    res = dict(
        source="USGS EAG fractional cover, Cheatgrass_2023Hist_PercentCover.tif (Dahal et al., ver. 4.0, July 2024), "
               "read directly; 255 = masked",
        raster=info, region=REGION, natural_class_parcels=int(len(pids)),
        with_unmasked_pixel=int(has.sum()), unexpected_values_101_254=int(odd.sum()),
        median_unmasked_pixel_share=float(np.median(nv[has] / na[has])),
        crosscheck=dict(n=int(ok.sum()), spearman=float(rho), p=float(pval),
                        n_half_unmasked=int(half.sum()), spearman_half_unmasked=float(rho_h),
                        median_cover_pct=float(np.median(m[ok]))),
        api_agreement=agree,
    )
    (OUT / "cheatgrass_crosscheck.json").write_text(json.dumps(res, indent=1))

    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    ax.scatter(rap_inv[ok], m[ok], s=4, color="#0072B2", alpha=0.2, lw=0)
    ax.set_xlabel("RAP invasive fraction (annual / herbaceous)", fontsize=7)
    ax.set_ylabel("Cheatgrass cover, USGS raster (%)", fontsize=7)
    ax.set_title(f"Moffat County, CO: Spearman ρ = {rho:.2f}, n = {int(ok.sum())}", fontsize=7, loc="left")
    ax.set_xlim(0, 1); ax.set_ylim(bottom=0)
    ax.tick_params(labelsize=6); ax.grid(color="#dddddd", lw=0.4)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "cheatgrass_crosscheck.png", dpi=200); fig.savefig(OUT / "cheatgrass_crosscheck.pdf")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
