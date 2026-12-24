"""Sensitivity of shoreline rates to pooled vs per-year Otsu MNDWI thresholds.

Re-runs the shoreline + transect step in memory twice (pooled threshold as in
the tracked pipeline, and an independent Otsu per year). Reads inputs only and
writes a single new table: report/tables/t_otsu_sensitivity.csv.
Tracked outputs (data/*.geojson, data/water_masks, report/*.md) are not touched.

Usage: .venv/bin/python scripts/otsu_sensitivity.py
"""
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_coringa_baseline as rcb  # noqa: E402  (module-level code is constants only)
from src import mangrove, shoreline  # noqa: E402

OUT = ROOT / "report" / "tables" / "t_otsu_sensitivity.csv"


def water_masks_for(rasters, thr_by_year):
    """Return {year: (ocean_mask, transform, crs, valid)} exactly as run_shorelines_and_transects does."""
    out, thr_used = {}, {}
    for yr, (bands, tr, crs) in rasters.items():
        w, thr = mangrove.compute_water_mask(bands["MNDWI"], valid=bands["valid"], threshold=thr_by_year[yr])
        ocean = rcb._clean_ocean_for_shoreline(w, bands["valid"])
        out[yr] = (ocean, tr, crs, bands["valid"])
        thr_used[yr] = thr
    return out, thr_used


def shorelines_and_rates(masks, baseline):
    ref_crs = next(iter(masks.values()))[2]
    sh_rows = []
    for yr in sorted(masks):
        ocean, tr, crs, valid = masks[yr]
        mls = shoreline.extract_shoreline(ocean, tr, min_length=rcb.SHORELINE_MIN_LEN_M, valid_mask=valid)
        sh_rows.append({"year": yr, "geometry": mls.simplify(5.0, preserve_topology=False)})
    shorelines = gpd.GeoDataFrame(sh_rows, geometry="geometry", crs=ref_crs)
    frames, tid = [], 0
    for _, row in baseline.iterrows():
        seg_gdf = gpd.GeoDataFrame([row], geometry="geometry", crs=baseline.crs)
        res = shoreline.shoreline_change(masks, seg_gdf, spacing=rcb.TRANSECT_SPACING_M,
                                         half_length=float(row["half_length_m"]))
        res["transect_id"] = np.arange(tid, tid + len(res), dtype=int)
        res["segment"] = row["segment"]
        res["rate_m_yr"] = res["lrr"]
        tid += len(res)
        frames.append(res)
    return shorelines, pd.concat(frames, ignore_index=True)


def main():
    s2_paths = rcb.find_yearly_files("s2_l2a_44QPD_*.tif")
    rasters = {}
    for yr in rcb.YEARS:
        bands, tr, crs = rcb.load_s2_harmonized(s2_paths[yr])
        rasters[yr] = (bands, tr, crs)

    pooled = mangrove._shared_otsu_threshold([(rasters[y][0]["MNDWI"], rasters[y][0]["valid"]) for y in rcb.YEARS])
    per_year = {y: mangrove.compute_water_mask(rasters[y][0]["MNDWI"], valid=rasters[y][0]["valid"], threshold=None)[1]
                for y in rcb.YEARS}

    baseline = gpd.read_file(ROOT / "data" / "baseline_coringa.geojson")
    scen = {}
    for name, thr_map in (("pooled", {y: pooled for y in rcb.YEARS}), ("per_year", per_year)):
        masks, _ = water_masks_for(rasters, thr_map)
        scen[name] = shorelines_and_rates(masks, baseline)

    # Reproduction check: pooled run must match the tracked transects.geojson rates.
    tracked = gpd.read_file(ROOT / "data" / "transects.geojson")
    p_rates = scen["pooled"][1]["rate_m_yr"].to_numpy(float)
    t_rates = tracked["rate_m_yr"].to_numpy(float)
    if p_rates.shape == t_rates.shape:
        repro = np.nanmax(np.abs(p_rates - t_rates)) if np.isfinite(p_rates).any() else np.nan
    else:
        repro = np.nan
    print(f"pooled vs tracked transects: n={len(p_rates)} vs {len(t_rates)}, max |diff| = {repro}")

    rows = []
    for y in rcb.YEARS:
        rows.append({"scope": "threshold", "segment": "", "metric": f"otsu_mndwi_{y}",
                     "pooled": pooled, "per_year": per_year[y], "delta": per_year[y] - pooled})
    pr, yr_ = scen["pooled"][1], scen["per_year"][1]
    m = pr[["transect_id", "segment", "rate_m_yr"]].merge(
        yr_[["transect_id", "rate_m_yr"]], on="transect_id", suffixes=("_pooled", "_per_year"))
    m["diff"] = m["rate_m_yr_per_year"] - m["rate_m_yr_pooled"]
    for seg, d in [(s, g) for s, g in m.groupby("segment")] + [("ALL", m)]:
        p, q, dd = d["rate_m_yr_pooled"].dropna(), d["rate_m_yr_per_year"].dropna(), d["diff"].dropna()
        for metric, a, b in (("n_finite", len(p), len(q)),
                             ("median_rate_m_yr", p.median(), q.median()),
                             ("mean_rate_m_yr", p.mean(), q.mean())):
            rows.append({"scope": "rate", "segment": seg, "metric": metric,
                         "pooled": float(a), "per_year": float(b), "delta": float(b) - float(a)})
        # Leave delta=NaN on pairwise-diff metrics so delta never duplicates per_year when pooled is NaN.
        rows.append({"scope": "rate", "segment": seg, "metric": "median_abs_transect_diff_m_yr",
                     "pooled": np.nan, "per_year": float(dd.abs().median()), "delta": np.nan})
        rows.append({"scope": "rate", "segment": seg, "metric": "max_abs_transect_diff_m_yr",
                     "pooled": np.nan, "per_year": float(dd.abs().max()), "delta": np.nan})
        rows.append({"scope": "rate", "segment": seg, "metric": "n_transects_changed_gt_0.5_m_yr",
                     "pooled": np.nan, "per_year": float((dd.abs() > 0.5).sum()), "delta": np.nan})
    out = pd.DataFrame(rows)
    out.round(4).to_csv(OUT, index=False)
    print(out.round(3).to_string(index=False))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
