"""Tune the spectral mangrove baseline on 2018-2024 against GMW v4.1.12; score 2025 once.

Grid over NDVI threshold, NDMI floor, distance-to-water cap, 3x3 opening and minimum patch size.
Selection uses only 2018-2024 GMW (mean per-year IoU). The 2025 GMW labels are read only after the
config is chosen, for the chosen config and the default (NDVI 0.35) baseline.

Water threshold: pooled Otsu over 2018-2024 MNDWI (label-free). Coastal strip: same OSM-derived
6 km strip as scripts/run_coringa_baseline.py. Scoring: class-1 IoU/F1 over the S2 valid mask, with
GMW pixels outside the strip counted as false negatives (same as run_validation_and_tables).

Outputs: report/tables/t_baseline_tuned.csv (sweep, chosen config, 2025 result).

Usage:
  .venv/bin/python scripts/tune_mangrove_baseline.py
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import run_coringa_baseline as rcb  # noqa: E402
from src import mangrove  # noqa: E402

TRAIN_YEARS = list(range(2018, 2025))
TEST_YEAR = 2025
DEFAULT_NDVI = mangrove.DEFAULT_NDVI_THRESHOLD

NDVI_GRID = [0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
NDMI_GRID = [None, 0.0, 0.1, 0.2]
DIST_GRID = [None, 500.0, 1000.0, 2000.0]
OPEN_GRID = [0, 1]
MINPATCH_GRID = [1, 100]

OUT_CSV = ROOT / "report" / "tables" / "t_baseline_tuned.csv"
T4_CSV = ROOT / "report" / "tables" / "t4_mangrove_yearly.csv"


def load_features():
    """Per-year float32 NDVI/MNDWI/NDMI, valid mask, transform and CRS (full grid)."""
    paths = rcb.find_yearly_files("s2_l2a_44QPD_*.tif")
    feats = {}
    for yr in rcb.YEARS:
        bands, tr, crs = rcb.load_s2_harmonized(paths[yr])
        feats[yr] = {
            "ndvi": bands["NDVI"],
            "mndwi": bands["MNDWI"],
            "ndmi": mangrove._norm_diff(bands["B8"], bands["B11"]),
            "valid": bands["valid"],
            "tr": tr,
            "crs": crs,
        }
    return feats


def build_context(feats):
    """Water masks (pooled 2018-2024 Otsu), coastal strip, GMW labels, distance-to-water, crop box."""
    thr = mangrove._shared_otsu_threshold([(feats[y]["mndwi"], feats[y]["valid"]) for y in TRAIN_YEARS])
    tr0, crs0 = feats[rcb.YEARS[0]]["tr"], feats[rcb.YEARS[0]]["crs"]
    shape = feats[rcb.YEARS[0]]["ndvi"].shape

    for y in rcb.YEARS:
        f = feats[y]
        f["water"], _ = mangrove.compute_water_mask(f["mndwi"], valid=f["valid"], threshold=thr)

    osm = gpd.read_file(rcb.SHORE_DIR / "osm_coringa_coastlines_utm44n.geojson")
    strip = mangrove.make_coastal_strip(feats[2018]["water"], tr0, crs=crs0,
                                        width_m=rcb.COASTAL_STRIP_WIDTH_M, shoreline=osm,
                                        exclude_water=False)
    rows, cols = np.nonzero(strip)
    r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1

    for y in rcb.YEARS:
        f = feats[y]
        f["gmw_full"] = rcb._reproject_nearest(rcb.LABELS_DIR / f"gmw_v4112_{y}_godavari.tif",
                                               shape, f["tr"], f["crs"]) == 1
        f["n_gmw_valid"] = int(np.count_nonzero(f["gmw_full"] & f["valid"]))
        f["px_ha"] = mangrove._pixel_area_ha(f["tr"], f["crs"])
        f["dist_full"] = mangrove.water_distance_m(f["water"], f["tr"], f["crs"])

    crop = (slice(r0, r1), slice(c0, c1))
    for y in rcb.YEARS:
        f = feats[y]
        for k in ("ndvi", "mndwi", "ndmi", "valid", "water"):
            f[k + "_c"] = f[k][crop]
        f["gmw_c"] = f["gmw_full"][crop]
        f["dist_c"] = f["dist_full"][crop]
        f["strip_c"] = strip[crop]
    return {"thr": thr, "crop": crop}


def run_config(f, ndvi_thr, ndmi_thr, dist_max, open_iter, min_patch):
    """Mask for one year and one config on the crop; returns (pred_crop, metrics dict)."""
    pred = mangrove.extract_mangrove_mask_tuned(
        f["ndvi_c"], f["mndwi_c"], f["strip_c"], valid=f["valid_c"], water_mask=f["water_c"],
        ndvi_threshold=ndvi_thr, ndmi=f["ndmi_c"], ndmi_threshold=ndmi_thr,
        water_distance=f["dist_c"], dist_max_m=dist_max,
        open_iter=open_iter, min_patch_pixels=min_patch)
    gmw_v = f["gmw_c"] & f["valid_c"]
    tp = int(np.count_nonzero(pred & gmw_v))
    fp = int(np.count_nonzero(pred & ~f["gmw_c"]))
    fn = f["n_gmw_valid"] - tp  # GMW pixels outside the crop/strip are all false negatives
    px = f["px_ha"]
    return pred, {
        "iou": tp / (tp + fp + fn) if (tp + fp + fn) else np.nan,
        "f1": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan,
        "precision": tp / (tp + fp) if (tp + fp) else np.nan,
        "recall": tp / (tp + fn) if (tp + fn) else np.nan,
        "pred_area_ha": float(np.count_nonzero(pred) * px),
        "gmw_area_ha": float(f["n_gmw_valid"] * px),
    }


def complexity(cfg):
    ndvi, ndmi, dist, open_iter, minp = cfg
    return int(ndvi != DEFAULT_NDVI) + int(ndmi is not None) + int(dist is not None) \
        + int(open_iter > 0) + int(minp > 1)


def sweep(feats):
    results = []
    grid = list(itertools.product(NDVI_GRID, NDMI_GRID, DIST_GRID, OPEN_GRID, MINPATCH_GRID))
    for i, cfg in enumerate(grid, 1):
        row = {"ndvi_thr": cfg[0], "ndmi_thr": cfg[1], "dist_max_m": cfg[2],
               "open_iter": cfg[3], "min_patch_px": cfg[4], "complexity": complexity(cfg)}
        ious = []
        for y in TRAIN_YEARS:
            _, m = run_config(feats[y], *cfg)
            row[f"iou_{y}"] = m["iou"]
            ious.append(m["iou"])
        row["mean_iou_2018_2024"] = float(np.mean(ious))
        results.append(row)
        if i % 48 == 0:
            print(f"  sweep {i}/{len(grid)}")
    return pd.DataFrame(results)


def check_default_against_headline(feats):
    """Default config on the 2018-2024 pooled threshold vs t4 (headline) per-year IoU."""
    t4 = pd.read_csv(T4_CSV).set_index("year")
    cfg = (DEFAULT_NDVI, None, None, 0, 1)
    diffs = {}
    for y in rcb.YEARS:
        _, m = run_config(feats[y], *cfg)
        diffs[y] = m["iou"] - float(t4.loc[y, "gmw_iou"])
    worst = max(abs(d) for d in diffs.values())
    print("  default vs t4 per-year IoU diff (max abs): " + f"{worst:.4f}")
    return diffs


def main():
    print("Loading 2018-2025 Sentinel-2 features...")
    feats = load_features()
    ctx = build_context(feats)
    print(f"  water threshold (pooled 2018-2024 Otsu on MNDWI): {ctx['thr']:.4f}")
    print("Reproducing default baseline against headline t4 table...")
    check_default_against_headline(feats)

    print(f"Sweeping {len(NDVI_GRID) * len(NDMI_GRID) * len(DIST_GRID) * len(OPEN_GRID) * len(MINPATCH_GRID)} configs on 2018-2024...")
    sw = sweep(feats)
    sw = sw.sort_values(["mean_iou_2018_2024", "complexity"], ascending=[False, True]).reset_index(drop=True)
    best = sw.iloc[0]
    chosen = (float(best.ndvi_thr), None if pd.isna(best.ndmi_thr) else float(best.ndmi_thr),
              None if pd.isna(best.dist_max_m) else float(best.dist_max_m),
              int(best.open_iter), int(best.min_patch_px))
    print(f"Chosen (max 2018-2024 mean IoU, simplest tie-break): {chosen}, "
          f"mean IoU {best.mean_iou_2018_2024:.4f}")

    print("Scoring 2025 once: default and chosen config...")
    default_cfg = (DEFAULT_NDVI, None, None, 0, 1)
    test_rows = []
    for role, cfg in (("default", default_cfg), ("chosen", chosen)):
        _, m = run_config(feats[TEST_YEAR], *cfg)
        test_rows.append({"role": role, "ndvi_thr": cfg[0], "ndmi_thr": cfg[1], "dist_max_m": cfg[2],
                          "open_iter": cfg[3], "min_patch_px": cfg[4],
                          "iou_2025": m["iou"], "f1_2025": m["f1"], "precision_2025": m["precision"],
                          "recall_2025": m["recall"], "pred_area_ha_2025": m["pred_area_ha"],
                          "gmw_area_ha_2025": m["gmw_area_ha"]})
        print(f"  {role:7s} {cfg}: IoU {m['iou']:.4f}, F1 {m['f1']:.4f}, "
              f"area {m['pred_area_ha']:,.0f} ha vs GMW {m['gmw_area_ha']:,.0f} ha")

    sw["chosen"] = [False] * len(sw)
    sw.loc[0, "chosen"] = True
    sw.insert(0, "split", "train_2018_2024")
    out = sw.copy()
    out["role"] = np.where(out["chosen"], "chosen", "sweep")
    for k in ("iou_2025", "f1_2025", "precision_2025", "recall_2025",
              "pred_area_ha_2025", "gmw_area_ha_2025"):
        out[k] = np.nan
    test = pd.DataFrame(test_rows)
    test["split"] = "test_2025"
    test["chosen"] = test["role"].eq("chosen")
    test["complexity"] = [complexity(default_cfg), complexity(chosen)]
    for y in TRAIN_YEARS:
        test[f"iou_{y}"] = np.nan
    test["mean_iou_2018_2024"] = np.nan
    out = pd.concat([out, test], ignore_index=True)

    cols = ["split", "role", "chosen", "ndvi_thr", "ndmi_thr", "dist_max_m", "open_iter", "min_patch_px",
            "complexity"] + [f"iou_{y}" for y in TRAIN_YEARS] + ["mean_iou_2018_2024",
            "iou_2025", "f1_2025", "precision_2025", "recall_2025", "pred_area_ha_2025", "gmw_area_ha_2025"]
    out = out[cols]
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False, float_format="%.4f")
    print(f"Saved {OUT_CSV.relative_to(ROOT)} ({len(out)} rows)")


if __name__ == "__main__":
    main()
