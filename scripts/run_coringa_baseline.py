"""End-to-end 2018-2025 Coringa / Godavari delta baseline pipeline (no ML).

Reuses src/mangrove.py, src/shoreline.py, and src/metrics.py on the real
Sentinel-2 L2A, Sentinel-1 RTC, GMW v4.1.12, ESA WorldCover 2020/2021,
GMW v4.0 accuracy points, and OpenStreetMap coastline archive in
data/coringa_sources/.

Usage:
  .venv/bin/python scripts/run_coringa_baseline.py --stage water_rgb
  .venv/bin/python scripts/run_coringa_baseline.py --stage all
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import rasterio
from PIL import Image
from rasterio.warp import Resampling, reproject
from scipy.ndimage import label
from shapely.geometry import LineString
from shapely.ops import linemerge

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import rate_summary
from src import mangrove, metrics, shoreline

YEARS = list(range(2018, 2026))
SCL_KEEP = (2, 4, 5, 6, 7)  # keep SCL=2 (PB 02.12 2018-2021 dark-area class: ~43-54% cropland, 13-28% water, ~10-11% trees, ~5% mangrove in WorldCover 2020/2021)
COASTAL_STRIP_WIDTH_M = 6000.0
MIN_PATCH_PIXELS = 100  # 1.0 ha minimum connected patch in 2018-2025 union mask
TRANSECT_SPACING_M = 100.0
SHORELINE_MIN_LEN_M = 1500.0
WATER_NODATA = 255

SRC_DIR = ROOT / "data" / "coringa_sources"
IMAGERY_DIR = SRC_DIR / "imagery"
LABELS_DIR = SRC_DIR / "labels"
SHORE_DIR = SRC_DIR / "shorelines_and_tides"
BENCH_DIR = SRC_DIR / "benchmarks"

DATA_DIR = ROOT / "data"
WATER_DIR = DATA_DIR / "water_masks"
FIG_DIR = ROOT / "report" / "figures"
TABLE_DIR = ROOT / "report" / "tables"


def ensure_dirs() -> None:
    WATER_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)


def find_yearly_files(pattern: str) -> dict[int, Path]:
    out: dict[int, Path] = {}
    for p in sorted(IMAGERY_DIR.glob(pattern)):
        m = re.search(r"_(20\d{2})_", p.name)
        if m:
            out[int(m.group(1))] = p
    if sorted(out) != YEARS:
        raise FileNotFoundError(f"Expected years {YEARS} for {pattern}, got {sorted(out)}")
    return out


def load_s2_harmonized(path: Path) -> tuple[dict[str, np.ndarray], rasterio.Affine, rasterio.CRS]:
    """Load uint16 S2 L2A cutout, mask 0 and invalid SCL, divide by 10000, add indices."""
    with rasterio.open(path) as src:
        b2 = src.read(1).astype(np.float32)
        b3 = src.read(2).astype(np.float32)
        b4 = src.read(3).astype(np.float32)
        b8 = src.read(4).astype(np.float32)
        b11 = src.read(5).astype(np.float32)
        scl = src.read(6)
        transform, crs = src.transform, src.crs

    valid = (b2 > 0) & (b3 > 0) & (b4 > 0) & (b8 > 0) & (b11 > 0) & np.isin(scl, SCL_KEEP)
    for arr in (b2, b3, b4, b8, b11):
        arr[~valid] = np.nan
        arr /= 10000.0

    ndvi = mangrove._norm_diff(b8, b4)
    ndwi = mangrove._norm_diff(b3, b8)
    mndwi = mangrove._norm_diff(b3, b11)
    valid &= np.isfinite(ndvi) & np.isfinite(ndwi) & np.isfinite(mndwi)

    bands = {
        "B2": b2,
        "B3": b3,
        "B4": b4,
        "B8": b8,
        "B11": b11,
        "SCL": scl,
        "NDVI": ndvi,
        "NDWI": ndwi,
        "MNDWI": mndwi,
        "valid": valid,
    }
    return bands, transform, crs


def save_rgb_png(bands: dict[str, np.ndarray], out_path: Path, max_dim: int = 2400) -> Path:
    """Save 2018-2025 RGB preview PNG stretched to [0, 0.25] reflectance with mild gamma."""
    rgb = np.stack([bands["B4"], bands["B3"], bands["B2"]], axis=-1)
    rgb = np.where(np.isfinite(rgb), rgb, 0.0)
    rgb = np.clip(rgb / 0.25, 0.0, 1.0)
    rgb = np.power(rgb, 1.0 / 1.15)
    u8 = (rgb * 255.0 + 0.5).astype(np.uint8)
    img = Image.fromarray(u8, mode="RGB")
    h, w = u8.shape[:2]
    scale = max_dim / max(h, w)
    if scale < 1.0:
        img = img.resize((int(round(w * scale)), int(round(h * scale))), Image.Resampling.LANCZOS)
    img.save(out_path, optimize=True)
    return out_path


def write_water_mask_tif(
    water: np.ndarray,
    valid: np.ndarray,
    transform: rasterio.Affine,
    crs: rasterio.CRS,
    out_path: Path,
) -> Path:
    arr = np.full(water.shape, WATER_NODATA, dtype=np.uint8)
    arr[valid] = np.where(water[valid], 1, 0).astype(np.uint8)
    with rasterio.open(
        out_path,
        "w",
        driver="GTiff",
        height=arr.shape[0],
        width=arr.shape[1],
        count=1,
        dtype="uint8",
        nodata=WATER_NODATA,
        transform=transform,
        crs=crs,
        compress="DEFLATE",
    ) as dst:
        dst.write(arr, 1)
        dst.set_band_description(1, "water")
    return out_path


def run_water_and_rgb() -> tuple[dict[int, tuple], float]:
    """Load S2 scenes, compute pooled Otsu MNDWI, save yearly RGB PNGs and water GeoTIFFs."""
    s2_paths = find_yearly_files("s2_l2a_44QPD_*.tif")
    rasters: dict[int, tuple] = {}
    for yr, path in s2_paths.items():
        bands, tr, crs = load_s2_harmonized(path)
        rasters[yr] = (bands, tr, crs)
        save_rgb_png(bands, DATA_DIR / f"rgb_{yr}.png")

    thr = mangrove._shared_otsu_threshold(
        [(rasters[y][0]["MNDWI"], rasters[y][0]["valid"]) for y in YEARS]
    )
    print(f"[water_rgb] Pooled Otsu MNDWI threshold = {thr:.6f}")

    for yr in YEARS:
        bands, tr, crs = rasters[yr]
        px_ha = mangrove._pixel_area_ha(tr, crs)
        wmask, _ = mangrove.compute_water_mask(bands["MNDWI"], valid=bands["valid"], threshold=thr)
        out_tif = WATER_DIR / f"water_{yr}.tif"
        write_water_mask_tif(wmask, bands["valid"], tr, crs, out_tif)
        water_ha = float(np.count_nonzero(wmask) * px_ha)
        valid_pct = float(100.0 * np.mean(bands["valid"]))
        print(f"  {yr}: valid={valid_pct:.2f}%, water={water_ha:,.1f} ha -> {out_tif.name}")

    return rasters, thr


def _smooth_line(line: LineString, step_m: float = 50.0, win: int = 9, simplify_tol: float = 80.0) -> LineString:
    s = line.simplify(simplify_tol, preserve_topology=False)
    n = max(int(np.ceil(s.length / step_m)), 10)
    ds = np.linspace(0.0, s.length, n)
    pts = np.array([[p.x, p.y] for p in [s.interpolate(d) for d in ds]])
    pad = win // 2
    px = np.pad(pts[:, 0], pad, mode="edge")
    py = np.pad(pts[:, 1], pad, mode="edge")
    k = np.ones(win) / win
    sx = np.convolve(px, k, mode="valid")
    sy = np.convolve(py, k, mode="valid")
    sx[0], sy[0] = pts[0, 0], pts[0, 1]
    sx[-1], sy[-1] = pts[-1, 0], pts[-1, 1]
    return LineString(np.column_stack([sx, sy]))


def _shift_seaward_right(line: LineString, dist_m: float) -> LineString:
    coords = np.array(line.coords)
    tang = np.zeros_like(coords)
    tang[1:-1] = coords[2:] - coords[:-2]
    tang[0] = coords[1] - coords[0]
    tang[-1] = coords[-1] - coords[-2]
    norms = np.hypot(tang[:, 0], tang[:, 1])
    norms = np.where(norms == 0, 1.0, norms)
    nx = tang[:, 1] / norms
    ny = -tang[:, 0] / norms
    shifted = LineString(np.column_stack([coords[:, 0] + dist_m * nx, coords[:, 1] + dist_m * ny]))
    return _smooth_line(shifted, step_m=50.0, win=9, simplify_tol=60.0)


def build_coastal_baseline() -> gpd.GeoDataFrame:
    """Build clean smoothed EPSG:32644 seaward-right coastal baseline from OSM coastlines."""
    osm = gpd.read_file(SHORE_DIR / "osm_coringa_coastlines_utm44n.geojson")
    merged = linemerge(osm.geometry.tolist())
    parts = sorted(list(merged.geoms), key=lambda g: g.length, reverse=True)
    p_main = parts[0]  # 93.4 km continuous mainland + Kakinada Bay coastline
    p_hope = parts[1]  # 34.7 km closed Hope Island PGS loop

    c0 = np.array(p_main.coords)
    # Index 605 is the eastern spit mouth before turning west into Coringa / Kakinada Bay (idx 625+)
    main_outer = _shift_seaward_right(_smooth_line(LineString(c0[:605]), simplify_tol=100.0), 550.0)
    bay_coast = _shift_seaward_right(_smooth_line(LineString(c0[625:]), simplify_tol=100.0), 350.0)

    # Split Hope Island closed CCW loop cleanly at south tip (min y) and north tip (max y),
    # trimming 500 m from tips to eliminate PGS tight-wrap turnaround artifacts.
    c5 = np.array(p_hope.coords)
    min_y_idx = int(np.argmin(c5[:, 1]))
    max_y_idx = int(np.argmax(c5[:, 1]))
    hope_outer_raw = LineString(c5[min_y_idx : max_y_idx + 1])
    hope_bay_raw = LineString(np.vstack([c5[max_y_idx:], c5[1 : min_y_idx + 1]]))

    def _trim(line: LineString, trim_m: float = 500.0) -> LineString:
        if line.length <= 2.5 * trim_m:
            return line
        ds = np.linspace(trim_m, line.length - trim_m, max(int(line.length / 50.0), 10))
        return LineString([(p.x, p.y) for p in [line.interpolate(d) for d in ds]])

    hope_outer = _shift_seaward_right(
        _smooth_line(_trim(hope_outer_raw, 500.0), step_m=50.0, win=7, simplify_tol=50.0), 500.0
    )
    hope_bay = _shift_seaward_right(
        _smooth_line(_trim(hope_bay_raw, 500.0), step_m=50.0, win=7, simplify_tol=50.0), 400.0
    )

    records = [
        {
            "segment_id": 0,
            "segment": "gautami_outer",
            "name": "Gautami-Nilarevu Outer Coast (Bay of Bengal)",
            "orientation": "seaward_right",
            "shift_seaward_m": 550.0,
            "half_length_m": 1600.0,
            "geometry": main_outer,
        },
        {
            "segment_id": 1,
            "segment": "coringa_kakinada_bay",
            "name": "Coringa Mangroves & Kakinada Bay Coast",
            "orientation": "seaward_right",
            "shift_seaward_m": 350.0,
            "half_length_m": 900.0,
            "geometry": bay_coast,
        },
        {
            "segment_id": 2,
            "segment": "hope_island_outer",
            "name": "Hope Island Spit Outer Coast (Bay of Bengal)",
            "orientation": "seaward_right",
            "shift_seaward_m": 500.0,
            "half_length_m": 1400.0,
            "geometry": hope_outer,
        },
        {
            "segment_id": 3,
            "segment": "hope_island_bay",
            "name": "Hope Island Inner Coast (Kakinada Bay)",
            "orientation": "seaward_right",
            "shift_seaward_m": 400.0,
            "half_length_m": 1000.0,
            "geometry": hope_bay,
        },
    ]
    gdf = gpd.GeoDataFrame(records, geometry="geometry", crs="EPSG:32644")
    gdf["length_m"] = gdf.geometry.length.round(2)
    gdf.to_file(DATA_DIR / "baseline_coringa.geojson", driver="GeoJSON")
    print(f"[baseline] Saved {len(gdf)} segments ({gdf['length_m'].sum()/1000:.2f} km) -> data/baseline_coringa.geojson")
    return gdf


def _clean_ocean_for_shoreline(water: np.ndarray, valid: np.ndarray, max_hole_px: int = 2000) -> np.ndarray:
    """Keep ocean-connected water and drop open-ocean sun-glint holes touching east boundary."""
    lbl, _ = label(water & valid)
    cnt = np.bincount(lbl.ravel())
    cnt[0] = 0
    ocean = lbl == int(np.argmax(cnt))

    hlbl, _ = label(~ocean)
    hcnt = np.bincount(hlbl.ravel())
    hcnt[0] = 0
    east_edge_ids = set(np.unique(hlbl[:, -1]).tolist()) - {0}
    small_or_east_glint = ((hcnt > 0) & (hcnt <= max_hole_px))
    for eid in east_edge_ids:
        # Easternmost Coringa land is x <= 646029 m (~3.4 km west of x=649440 east edge);
        # non-water blobs touching the east ocean edge are open-sea sun glint (e.g. 2020/2024).
        small_or_east_glint[eid] = True
    return (ocean | small_or_east_glint[hlbl]) & valid


def run_shorelines_and_transects() -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Run src/shoreline.shoreline_change across 2018-2025 water masks and export GeoJSONs."""
    baseline_gdf = build_coastal_baseline()

    clean_water_masks: dict[int, tuple] = {}
    shoreline_rows = []
    ref_tr = ref_crs = None
    for yr in YEARS:
        w, valid, tr, crs = shoreline.load_water_mask(WATER_DIR / f"water_{yr}.tif", return_valid=True)
        ref_tr, ref_crs = tr, crs
        ocean = _clean_ocean_for_shoreline(w, valid)
        clean_water_masks[yr] = (ocean, tr, crs, valid)

        mls = shoreline.extract_shoreline(ocean, tr, min_length=SHORELINE_MIN_LEN_M, valid_mask=valid)
        mls_simp = mls.simplify(5.0, preserve_topology=False)
        shoreline_rows.append({"year": int(yr), "geometry": mls_simp})

    shorelines_utm = gpd.GeoDataFrame(shoreline_rows, geometry="geometry", crs=ref_crs)
    shorelines_wgs = shorelines_utm.to_crs("EPSG:4326")
    shorelines_wgs.to_file(DATA_DIR / "shorelines.geojson", driver="GeoJSON")
    print(f"[shorelines] Saved {len(shorelines_wgs)} yearly shorelines -> data/shorelines.geojson")

    # Run src/shoreline.shoreline_change per continuous baseline segment to avoid MultiLineString jump artifacts
    seg_frames = []
    tid_offset = 0
    for _, row in baseline_gdf.iterrows():
        seg_gdf = gpd.GeoDataFrame([row], geometry="geometry", crs=baseline_gdf.crs)
        res = shoreline.shoreline_change(
            clean_water_masks,
            seg_gdf,
            spacing=TRANSECT_SPACING_M,
            half_length=float(row["half_length_m"]),
        )
        res["transect_id"] = np.arange(tid_offset, tid_offset + len(res), dtype=int)
        res["transect"] = res["transect_id"]
        res["segment"] = row["segment"]
        res["rate_m_yr"] = res["lrr"]
        tid_offset += len(res)
        seg_frames.append(res)

    transects_utm = pd.concat(seg_frames, ignore_index=True)
    transects_utm = gpd.GeoDataFrame(transects_utm, geometry="geometry", crs=ref_crs)

    keep_cols = ["transect", "transect_id", "segment", "baseline_dist", "n_years", "epr", "lrr", "rate_m_yr", "geometry"]
    transects_wgs = transects_utm[keep_cols].to_crs("EPSG:4326")
    transects_wgs, _ = rate_summary.summarize_rates(
        gdf=transects_wgs,
        transects_path=DATA_DIR / "transects.geojson",
        out_csv=TABLE_DIR / "t3b_rate_robust.csv",
        write_outputs=True,
    )
    transects_utm["rate_outlier"] = transects_wgs["rate_outlier"].to_numpy()
    print(
        f"[transects] Saved {len(transects_wgs)} transects "
        f"({transects_wgs['rate_m_yr'].notna().sum()} finite rates, "
        f"{int(transects_wgs['rate_outlier'].sum())} outliers) -> data/transects.geojson & report/tables/t3b_rate_robust.csv"
    )
    return baseline_gdf, transects_utm, shorelines_utm


def _build_or_load_coastal_strip(ref_water: np.ndarray, tr: rasterio.Affine, crs: rasterio.CRS) -> np.ndarray:
    strip_path = WATER_DIR / "coastal_strip.tif"
    osm = gpd.read_file(SHORE_DIR / "osm_coringa_coastlines_utm44n.geojson")
    strip = mangrove.make_coastal_strip(
        ref_water, tr, crs=crs, width_m=COASTAL_STRIP_WIDTH_M, shoreline=osm, exclude_water=False
    )
    with rasterio.open(
        strip_path,
        "w",
        driver="GTiff",
        height=strip.shape[0],
        width=strip.shape[1],
        count=1,
        dtype="uint8",
        nodata=0,
        transform=tr,
        crs=crs,
        compress="DEFLATE",
    ) as dst:
        dst.write(strip.astype(np.uint8), 1)
        dst.set_band_description(1, "coastal_strip_6km")
    return strip


def run_mangrove_and_s1(
    rasters: dict[int, tuple] | None = None, pooled_thr: float | None = None
) -> tuple[mangrove.MangroveAnalysis, pd.DataFrame]:
    """Run src/mangrove.analyze_mangroves across 2018-2025 and summarize S1 dB backscatter."""
    if rasters is None:
        s2_paths = find_yearly_files("s2_l2a_44QPD_*.tif")
        rasters = {yr: load_s2_harmonized(p) for yr, p in s2_paths.items()}

    if pooled_thr is None:
        pooled_thr = mangrove._shared_otsu_threshold(
            [(rasters[y][0]["MNDWI"], rasters[y][0]["valid"]) for y in YEARS]
        )

    b0, tr0, crs0 = rasters[YEARS[0]]
    w2018, _ = mangrove.compute_water_mask(b0["MNDWI"], valid=b0["valid"], threshold=pooled_thr)
    strip = _build_or_load_coastal_strip(w2018, tr0, crs0)

    analysis = mangrove.analyze_mangroves(
        rasters,
        coastal_strip=strip,
        strip_width_m=COASTAL_STRIP_WIDTH_M,
        ndvi_threshold=mangrove.DEFAULT_NDVI_THRESHOLD,
        mndwi_threshold=pooled_thr,
        min_patch_pixels=MIN_PATCH_PIXELS,
        shared_water_threshold=True,
    )

    analysis.yearly.to_csv(DATA_DIR / "mangrove.csv", index=False)
    analysis.patches.to_csv(DATA_DIR / "mangrove_patches.csv", index=False)
    print(f"[mangrove] Saved data/mangrove.csv ({len(analysis.yearly)} yrs) & data/mangrove_patches.csv ({len(analysis.patches)} rows, {int(analysis.patch_labels.max())} patches)")

    # Sentinel-1 dB backscatter summary per class (water, mangrove, other, plus GMW mangrove)
    s1_paths = find_yearly_files("s1_rtc_orb19_*.tif")
    s1_rows = []
    agg_acc: dict[str, dict[str, list[np.ndarray]]] = {}

    for yr in YEARS:
        with rasterio.open(s1_paths[yr]) as s1_src:
            vv_lin = s1_src.read(1).astype(np.float32)
            vh_lin = s1_src.read(2).astype(np.float32)
        s1_ok = (vv_lin != -32768.0) & (vh_lin != -32768.0) & (vv_lin > 0.0) & (vh_lin > 0.0)
        vv_db = np.full(vv_lin.shape, np.nan, dtype=np.float32)
        vh_db = np.full(vh_lin.shape, np.nan, dtype=np.float32)
        vv_db[s1_ok] = 10.0 * np.log10(vv_lin[s1_ok])
        vh_db[s1_ok] = 10.0 * np.log10(vh_lin[s1_ok])

        bands, _, _ = rasters[yr]
        s2_ok = bands["valid"]
        wmask, _, _, _ = shoreline.load_water_mask(WATER_DIR / f"water_{yr}.tif", return_valid=True)
        mmask = analysis.masks[yr]
        omask = s2_ok & (~wmask) & (~mmask)

        gmw_arr = np.zeros(vv_lin.shape, dtype=np.uint8)
        with rasterio.open(LABELS_DIR / f"gmw_v4112_{yr}_godavari.tif") as gsrc:
            reproject(
                rasterio.band(gsrc, 1),
                gmw_arr,
                dst_transform=tr0,
                dst_crs=crs0,
                resampling=Resampling.nearest,
            )
        gmw_mask = gmw_arr == 1

        class_masks = {
            "water": wmask & s1_ok & s2_ok,
            "mangrove_baseline": mmask & s1_ok & s2_ok,
            "other_land": omask & s1_ok,
            "mangrove_gmw": gmw_mask & s1_ok & s2_ok,
        }
        for cname, cmask in class_masks.items():
            vv_vals = vv_db[cmask]
            vh_vals = vh_db[cmask]
            ratio_vals = vh_vals - vv_vals
            s1_rows.append(
                {
                    "year": str(yr),
                    "class": cname,
                    "n_pixels": int(vv_vals.size),
                    "vv_mean_db": float(np.mean(vv_vals)),
                    "vv_std_db": float(np.std(vv_vals)),
                    "vv_median_db": float(np.median(vv_vals)),
                    "vv_p10_db": float(np.percentile(vv_vals, 10)),
                    "vv_p90_db": float(np.percentile(vv_vals, 90)),
                    "vh_mean_db": float(np.mean(vh_vals)),
                    "vh_std_db": float(np.std(vh_vals)),
                    "vh_median_db": float(np.median(vh_vals)),
                    "vh_p10_db": float(np.percentile(vh_vals, 10)),
                    "vh_p90_db": float(np.percentile(vh_vals, 90)),
                    "vh_vv_mean_db": float(np.mean(ratio_vals)),
                }
            )
            agg_acc.setdefault(cname, {"vv": [], "vh": [], "n_pixels": 0})
            agg_acc[cname]["n_pixels"] += int(vv_vals.size)
            # Sample deterministically (stride 4) for memory-lean 8-year aggregate quantiles
            agg_acc[cname]["vv"].append(vv_vals[::4])
            agg_acc[cname]["vh"].append(vh_vals[::4])

    for cname, d in agg_acc.items():
        vv_all = np.concatenate(d["vv"])
        vh_all = np.concatenate(d["vh"])
        ratio_all = vh_all - vv_all
        s1_rows.append(
            {
                "year": "2018-2025",
                "class": cname,
                "n_pixels": int(d["n_pixels"]),
                "vv_mean_db": float(np.mean(vv_all)),
                "vv_std_db": float(np.std(vv_all)),
                "vv_median_db": float(np.median(vv_all)),
                "vv_p10_db": float(np.percentile(vv_all, 10)),
                "vv_p90_db": float(np.percentile(vv_all, 90)),
                "vh_mean_db": float(np.mean(vh_all)),
                "vh_std_db": float(np.std(vh_all)),
                "vh_median_db": float(np.median(vh_all)),
                "vh_p10_db": float(np.percentile(vh_all, 10)),
                "vh_p90_db": float(np.percentile(vh_all, 90)),
                "vh_vv_mean_db": float(np.mean(ratio_all)),
            }
        )

    s1_df = pd.DataFrame(s1_rows)
    s1_df.to_csv(TABLE_DIR / "s1_backscatter_summary.csv", index=False)
    print(f"[s1] Saved report/tables/s1_backscatter_summary.csv ({len(s1_df)} rows)")
    return analysis, s1_df


def _reproject_nearest(src_path: Path, shape: tuple[int, int], dst_tr: rasterio.Affine, dst_crs: rasterio.CRS) -> np.ndarray:
    out = np.zeros(shape, dtype=np.uint8)
    with rasterio.open(src_path) as src:
        reproject(
            rasterio.band(src, 1),
            out,
            dst_transform=dst_tr,
            dst_crs=dst_crs,
            resampling=Resampling.nearest,
        )
    return out


def _cm_dict(rep: dict) -> dict:
    per = []
    for r in rep["per_class"].itertuples():
        per.append(
            {
                "class_id": int(r.class_id) if isinstance(r.class_id, (int, np.integer)) else bool(r.class_id),
                "class_name": str(r.class_name),
                "support": int(r.support),
                "tp": int(r.tp),
                "fp": int(r.fp),
                "fn": int(r.fn),
                "precision": float(r.precision),
                "recall": float(r.recall),
                "f1": float(r.f1),
                "iou": float(r.iou),
            }
        )
    return {
        "overall_accuracy": float(rep["overall_accuracy"]),
        "mean_iou": float(rep["mean_iou"]),
        "macro_f1": float(rep["macro_f1"]),
        "confusion_matrix": rep["confusion_array"].tolist(),
        "per_class": per,
    }


def run_validation_and_tables(
    rasters: dict[int, tuple] | None = None,
    analysis: mangrove.MangroveAnalysis | None = None,
    baseline_gdf: gpd.GeoDataFrame | None = None,
    transects_utm: gpd.GeoDataFrame | None = None,
    shorelines_utm: gpd.GeoDataFrame | None = None,
) -> dict:
    """Evaluate baseline masks against GMW v4.1.12, WorldCover, GMW v4.0 pts, and OSM coastlines."""
    if rasters is None:
        s2_paths = find_yearly_files("s2_l2a_44QPD_*.tif")
        rasters = {yr: load_s2_harmonized(p) for yr, p in s2_paths.items()}
    b0, tr, crs = rasters[YEARS[0]]
    shape = b0["NDVI"].shape
    px_ha = mangrove._pixel_area_ha(tr, crs)

    pooled_thr = mangrove._shared_otsu_threshold([(rasters[y][0]["MNDWI"], rasters[y][0]["valid"]) for y in YEARS])
    if analysis is None:
        w2018, _, _, _ = shoreline.load_water_mask(WATER_DIR / "water_2018.tif", return_valid=True)
        strip = _build_or_load_coastal_strip(w2018, tr, crs)
        analysis = mangrove.analyze_mangroves(
            rasters,
            coastal_strip=strip,
            strip_width_m=COASTAL_STRIP_WIDTH_M,
            ndvi_threshold=mangrove.DEFAULT_NDVI_THRESHOLD,
            mndwi_threshold=pooled_thr,
            min_patch_pixels=MIN_PATCH_PIXELS,
            shared_water_threshold=True,
        )

    if baseline_gdf is None:
        baseline_gdf = gpd.read_file(DATA_DIR / "baseline_coringa.geojson")
    if transects_utm is None:
        transects_utm = gpd.read_file(DATA_DIR / "transects.geojson").to_crs("EPSG:32644")
    if shorelines_utm is None:
        shorelines_utm = gpd.read_file(DATA_DIR / "shorelines.geojson").to_crs("EPSG:32644")

    # 1. GMW v4.1.12 (2018-2025)
    gmw_yearly = {}
    for yr in YEARS:
        gmw_arr = _reproject_nearest(LABELS_DIR / f"gmw_v4112_{yr}_godavari.tif", shape, tr, crs)
        gmw_true = gmw_arr == 1
        valid = rasters[yr][0]["valid"]
        pred = analysis.masks[yr]
        rep = metrics.classification_metrics(
            gmw_true.astype(np.int64),
            pred.astype(np.int64),
            labels=[0, 1],
            class_names={0: "non_mangrove", 1: "mangrove"},
            valid=valid,
        )
        gmw_yearly[str(yr)] = {
            "gmw_area_ha": float(np.count_nonzero(gmw_true & valid) * px_ha),
            "baseline_area_ha": float(np.count_nonzero(pred & valid) * px_ha),
            **_cm_dict(rep),
        }

    # 2. WorldCover 2020 (v100) and 2021 (v200): mangrove (95), water (80), 3-class
    wc_eval = {}
    for yr, wc_file in ((2020, "worldcover_2020_v100_godavari.tif"), (2021, "worldcover_2021_v200_godavari.tif")):
        wc = _reproject_nearest(LABELS_DIR / wc_file, shape, tr, crs)
        valid = rasters[yr][0]["valid"]
        w_pool, _, _, _ = shoreline.load_water_mask(WATER_DIR / f"water_{yr}.tif", return_valid=True)
        w_yr, thr_yr = mangrove.compute_water_mask(rasters[yr][0]["MNDWI"], valid=valid, threshold=None)
        m_pred = analysis.masks[yr]

        rep_m = metrics.classification_metrics(
            (wc == 95).astype(np.int64),
            m_pred.astype(np.int64),
            labels=[0, 1],
            class_names={0: "non_mangrove", 1: "mangrove"},
            valid=valid,
        )
        rep_w_pool = metrics.classification_metrics(
            (wc == 80).astype(np.int64),
            w_pool.astype(np.int64),
            labels=[0, 1],
            class_names={0: "land", 1: "water"},
            valid=valid,
        )
        rep_w_yr = metrics.classification_metrics(
            (wc == 80).astype(np.int64),
            w_yr.astype(np.int64),
            labels=[0, 1],
            class_names={0: "land", 1: "water"},
            valid=valid,
        )
        y_true_3 = np.zeros(shape, dtype=np.int64)
        y_true_3[wc == 80] = 1
        y_true_3[wc == 95] = 2
        y_pred_3 = np.zeros(shape, dtype=np.int64)
        y_pred_3[w_pool] = 1
        y_pred_3[m_pred] = 2
        rep_3 = metrics.classification_metrics(
            y_true_3,
            y_pred_3,
            labels=[0, 1, 2],
            class_names={0: "other", 1: "water", 2: "mangrove"},
            valid=valid,
        )
        wc_eval[str(yr)] = {
            "wc_mangrove_ha": float(np.count_nonzero((wc == 95) & valid) * px_ha),
            "wc_water_ha": float(np.count_nonzero((wc == 80) & valid) * px_ha),
            "per_year_otsu_threshold": float(thr_yr),
            "mangrove_binary": _cm_dict(rep_m),
            "water_pooled_otsu": _cm_dict(rep_w_pool),
            "water_per_year_otsu": _cm_dict(rep_w_yr),
            "three_class": _cm_dict(rep_3),
        }

    # 3. GMW v4.0 accuracy points (1,000 points total; 958 inside S2 grid)
    pts = gpd.read_file(LABELS_DIR / "gmw_v40_acc_pts_godavari.geojson").to_crs(crs)
    px = ((pts.geometry.x - tr.c) / tr.a).astype(int)
    py = ((pts.geometry.y - tr.f) / tr.e).astype(int)
    in_grid = (px >= 0) & (px < shape[1]) & (py >= 0) & (py < shape[0])
    px_in, py_in = px[in_grid], py[in_grid]
    y_true_pts = (pts.loc[in_grid, "ref_col"] == "Mangrove").astype(np.int64).to_numpy()
    acc_pts_eval = {
        "total_points_file": int(len(pts)),
        "points_in_s2_grid": int(in_grid.sum()),
        "points_outside_s2_grid": int((~in_grid).sum()),
        "in_grid_mangrove_count": int(y_true_pts.sum()),
        "in_grid_other_count": int((y_true_pts == 0).sum()),
        "by_year": {},
    }
    for yr in YEARS:
        valid_pts = rasters[yr][0]["valid"][py_in, px_in]
        y_pred_pts = analysis.masks[yr][py_in, px_in].astype(np.int64)
        rep_pts = metrics.classification_metrics(
            y_true_pts,
            y_pred_pts,
            labels=[0, 1],
            class_names={0: "other", 1: "mangrove"},
            valid=valid_pts,
        )
        acc_pts_eval["by_year"][str(yr)] = _cm_dict(rep_pts)

    # 4. Shoreline error vs OSM coastlines
    osm = gpd.read_file(SHORE_DIR / "osm_coringa_coastlines_utm44n.geojson")
    shore_osm_eval = {}
    for _, srow in shorelines_utm.iterrows():
        yr = int(srow["year"])
        err = metrics.shoreline_error(srow.geometry, osm, sample_spacing=20.0, crs=crs)
        shore_osm_eval[str(yr)] = err

    # Segment-level transect error vs OSM coastlines for 2018 & 2025
    osm_transect_err = {}
    for _, brow in baseline_gdf.iterrows():
        seg = brow["segment"]
        seg_base = gpd.GeoDataFrame([brow], geometry="geometry", crs=baseline_gdf.crs)
        osm_transect_err[seg] = {}
        for yr in (2018, 2025):
            sh_yr_geom = shorelines_utm.loc[shorelines_utm["year"] == yr, "geometry"].iloc[0]
            try:
                te = metrics.transect_shoreline_error(
                    sh_yr_geom,
                    osm,
                    seg_base,
                    spacing=TRANSECT_SPACING_M,
                    half_length=float(brow["half_length_m"]),
                    crs=crs,
                )
            except Exception as exc:
                te = {"error": str(exc)}
            osm_transect_err[seg][str(yr)] = te

    all_2018_maes, all_2025_maes = [], []
    all_2018_rmses, all_2025_rmses = [], []
    all_2018_n, all_2025_n = [], []
    for seg_name in baseline_gdf["segment"]:
        d18 = osm_transect_err[seg_name].get("2018", {})
        d25 = osm_transect_err[seg_name].get("2025", {})
        if "mae_m" in d18 and "n_matched" in d18:
            all_2018_maes.append(d18["mae_m"] * d18["n_matched"])
            all_2018_rmses.append((d18["rmse_m"] ** 2) * d18["n_matched"])
            all_2018_n.append(d18["n_matched"])
        if "mae_m" in d25 and "n_matched" in d25:
            all_2025_maes.append(d25["mae_m"] * d25["n_matched"])
            all_2025_rmses.append((d25["rmse_m"] ** 2) * d25["n_matched"])
            all_2025_n.append(d25["n_matched"])
    n_tot_18 = sum(all_2018_n)
    n_tot_25 = sum(all_2025_n)
    osm_transect_err["overall_pooled"] = {
        "2018": {
            "mae_m": float(sum(all_2018_maes) / n_tot_18) if n_tot_18 else np.nan,
            "rmse_m": float(np.sqrt(sum(all_2018_rmses) / n_tot_18)) if n_tot_18 else np.nan,
            "n_matched": int(n_tot_18),
        },
        "2025": {
            "mae_m": float(sum(all_2025_maes) / n_tot_25) if n_tot_25 else np.nan,
            "rmse_m": float(np.sqrt(sum(all_2025_rmses) / n_tot_25)) if n_tot_25 else np.nan,
            "n_matched": int(n_tot_25),
        },
    }

    payload = {
        "config": {
            "years": YEARS,
            "pooled_otsu_mndwi_threshold": float(pooled_thr),
            "ndvi_threshold": float(mangrove.DEFAULT_NDVI_THRESHOLD),
            "coastal_strip_source": "osm_coringa_coastlines_utm44n.geojson",
            "coastal_strip_width_m": float(COASTAL_STRIP_WIDTH_M),
            "min_patch_pixels": int(MIN_PATCH_PIXELS),
            "scl_keep": list(SCL_KEEP),
        },
        "gmw_v4112_yearly": gmw_yearly,
        "worldcover": wc_eval,
        "gmw_v40_accuracy_points": acc_pts_eval,
        "shoreline_vs_osm": shore_osm_eval,
        "shoreline_transect_vs_osm": osm_transect_err,
    }
    with open(TABLE_DIR / "baseline_validation.json", "w") as f:
        json.dump(payload, f, indent=2)
    print("[validate] Saved report/tables/baseline_validation.json")

    # Save report tables T1..T4
    with open(IMAGERY_DIR / "manifest.json") as f:
        im_manifest = json.load(f)
    s2_meta = {item["year"]: item for item in im_manifest["sentinel2_l2a_cutouts"]}
    s1_meta = {item["year"]: item for item in im_manifest["sentinel1_rtc_cutouts"]}

    t1_rows = []
    for yr in YEARS:
        s2i = s2_meta[yr]
        s1i = s1_meta[yr]
        t1_rows.append(
            {
                "year": yr,
                "s2_file": s2i["file"],
                "s2_datetime_utc": s2i["tags"]["DATETIME"],
                "s2_processing_baseline": s2i["tags"]["PROCESSING_BASELINE"],
                "s2_boa_offset_sub": int(s2i["tags"]["BOA_OFFSET_SUBTRACTED"]),
                "s2_scene_cloud_pct": round(float(s2i["tags"]["EO_CLOUD_COVER"]), 4),
                "s2_aoi_valid_scl_24567_pct": round(float(100.0 * np.mean(rasters[yr][0]["valid"])), 3),
                "s1_file": s1i["file"],
                "s1_datetime_utc": s1i["tags"]["DATETIME"],
                "s1_relative_orbit": int(s1i["tags"]["RELATIVE_ORBIT"]),
                "s1_valid_pct": float(s1i["bands"]["VV"]["valid_pct"]),
            }
        )
    pd.DataFrame(t1_rows).to_csv(TABLE_DIR / "t1_study_area.csv", index=False)

    t2_rows = [
        {
            "index_or_band": "NDVI",
            "formula": "(B8 - B4) / (B8 + B4)",
            "inputs": "B8 (842 nm, 10 m), B4 (665 nm, 10 m)",
            "native_res_m": 10,
            "role": "Mangrove vegetation separation (>= 0.35 inside coastal strip) & patch health",
        },
        {
            "index_or_band": "NDWI",
            "formula": "(B3 - B8) / (B3 + B8)",
            "inputs": "B3 (560 nm, 10 m), B8 (842 nm, 10 m)",
            "native_res_m": 10,
            "role": "Open-water contrast & 7th U-Net input channel",
        },
        {
            "index_or_band": "MNDWI",
            "formula": "(B3 - B11) / (B3 + B11)",
            "inputs": "B3 (560 nm, 10 m), B11 (1610 nm, 20 m -> 10 m)",
            "native_res_m": "10/20",
            "role": f"Pooled Otsu water masking (thr = {pooled_thr:.6f}) & shoreline extraction",
        },
        {
            "index_or_band": "S1_VV_VH_dB",
            "formula": "10 * log10(gamma0)",
            "inputs": "Sentinel-1 IW RTC VV, VH (C-band 5.405 GHz)",
            "native_res_m": 10,
            "role": "Cloud-free backscatter summary across water, mangrove, and land classes",
        },
        {
            "index_or_band": "SCL",
            "formula": "Keep classes {2, 4, 5, 6, 7}",
            "inputs": "Sen2Cor Scene Classification (20 m -> 10 m)",
            "native_res_m": 20,
            "role": "Masks clouds/shadows/cirrus while preserving PB 02.12 dark water (SCL=2)",
        },
    ]
    pd.DataFrame(t2_rows).to_csv(TABLE_DIR / "t2_indices_bands.csv", index=False)

    # T3: Shoreline rates per segment & overall
    t3_rows = []
    for seg_name in list(baseline_gdf["segment"]) + ["overall"]:
        if seg_name == "overall":
            sub = transects_utm
            b_len_km = float(baseline_gdf["length_m"].sum() / 1000.0)
            ov = osm_transect_err["overall_pooled"]
            osm_mae = float(np.mean([ov["2018"]["mae_m"], ov["2025"]["mae_m"]]))
            osm_rmse = float(np.mean([ov["2018"]["rmse_m"], ov["2025"]["rmse_m"]]))
        else:
            sub = transects_utm[transects_utm["segment"] == seg_name]
            b_len_km = float(baseline_gdf.loc[baseline_gdf["segment"] == seg_name, "length_m"].iloc[0] / 1000.0)
            errs = [osm_transect_err[seg_name][str(y)]["rmse_m"] for y in (2018, 2025) if "rmse_m" in osm_transect_err[seg_name][str(y)]]
            maes = [osm_transect_err[seg_name][str(y)]["mae_m"] for y in (2018, 2025) if "mae_m" in osm_transect_err[seg_name][str(y)]]
            osm_rmse = float(np.mean(errs)) if errs else np.nan
            osm_mae = float(np.mean(maes)) if maes else np.nan
        valid_sub = sub.dropna(subset=["lrr"])
        t3_rows.append(
            {
                "segment": seg_name,
                "baseline_length_km": round(b_len_km, 2),
                "n_transects": int(len(sub)),
                "n_valid_rates": int(len(valid_sub)),
                "n_full_8yr": int((sub["n_years"] == 8).sum()),
                "mean_epr_m_yr": round(float(valid_sub["epr"].mean()), 3),
                "median_epr_m_yr": round(float(valid_sub["epr"].median()), 3),
                "mean_lrr_m_yr": round(float(valid_sub["lrr"].mean()), 3),
                "median_lrr_m_yr": round(float(valid_sub["lrr"].median()), 3),
                "p05_lrr_m_yr": round(float(valid_sub["lrr"].quantile(0.05)), 3),
                "p95_lrr_m_yr": round(float(valid_sub["lrr"].quantile(0.95)), 3),
                "min_lrr_m_yr": round(float(valid_sub["lrr"].min()), 3),
                "max_lrr_m_yr": round(float(valid_sub["lrr"].max()), 3),
                "pct_eroding": round(float(100.0 * (valid_sub["lrr"] < 0).mean()), 2),
                "pct_hotspot_le_minus2": round(float(100.0 * (valid_sub["lrr"] <= -2.0).mean()), 2),
                "osm_ref_mae_m": round(osm_mae, 2) if np.isfinite(osm_mae) else np.nan,
                "osm_ref_rmse_m": round(osm_rmse, 2) if np.isfinite(osm_rmse) else np.nan,
            }
        )
    pd.DataFrame(t3_rows).to_csv(TABLE_DIR / "t3_shoreline_rates.csv", index=False)

    # T4: Mangrove yearly table with GMW comparison
    t4_df = analysis.yearly.copy()
    t4_df["gmw_v4112_ha"] = [round(gmw_yearly[str(int(y))]["gmw_area_ha"], 2) for y in t4_df["year"]]
    t4_df["gmw_iou"] = [round(gmw_yearly[str(int(y))]["per_class"][1]["iou"], 4) for y in t4_df["year"]]
    t4_df["gmw_f1"] = [round(gmw_yearly[str(int(y))]["per_class"][1]["f1"], 4) for y in t4_df["year"]]
    t4_df.to_csv(TABLE_DIR / "t4_mangrove_yearly.csv", index=False)
    print("[tables] Saved report/tables/t1_study_area.csv .. t4_mangrove_yearly.csv")
    return payload


def _extent_from_transform(tr: rasterio.Affine, shape: tuple[int, int]) -> list[float]:
    h, w = shape
    xmin = tr.c
    xmax = tr.c + w * tr.a
    ymax = tr.f
    ymin = tr.f + h * tr.e
    return [xmin, xmax, ymin, ymax]


def generate_figures(
    rasters: dict[int, tuple] | None = None,
    analysis: mangrove.MangroveAnalysis | None = None,
    baseline_gdf: gpd.GeoDataFrame | None = None,
    transects_utm: gpd.GeoDataFrame | None = None,
    shorelines_utm: gpd.GeoDataFrame | None = None,
    s1_df: pd.DataFrame | None = None,
    val_payload: dict | None = None,
) -> None:
    """Generate static publication figures F1, F3-F8 in report/figures/."""
    plt.rcParams.update({"figure.dpi": 220, "font.size": 9, "axes.titlesize": 10})

    if rasters is None:
        s2_paths = find_yearly_files("s2_l2a_44QPD_*.tif")
        rasters = {yr: load_s2_harmonized(p) for yr, p in s2_paths.items()}
    b0, tr, crs = rasters[YEARS[0]]
    shape = b0["NDVI"].shape
    px_ha = mangrove._pixel_area_ha(tr, crs)
    extent = _extent_from_transform(tr, shape)

    if baseline_gdf is None:
        baseline_gdf = gpd.read_file(DATA_DIR / "baseline_coringa.geojson")
    if transects_utm is None:
        transects_utm = gpd.read_file(DATA_DIR / "transects.geojson").to_crs("EPSG:32644")
    if shorelines_utm is None:
        shorelines_utm = gpd.read_file(DATA_DIR / "shorelines.geojson").to_crs("EPSG:32644")
    if s1_df is None:
        s1_df = pd.read_csv(TABLE_DIR / "s1_backscatter_summary.csv")
    if val_payload is None:
        with open(TABLE_DIR / "baseline_validation.json") as f:
            val_payload = json.load(f)

    # F1: Study Area map (2025 RGB + AOI polygons + OSM CWS/Hope Island + GMW 2025 + Coastal Baseline)
    fig, ax = plt.subplots(figsize=(7.5, 11.5))
    rgb25 = Image.open(DATA_DIR / "rgb_2025.png")
    ax.imshow(rgb25, extent=extent, origin="upper")

    gmw25 = _reproject_nearest(LABELS_DIR / "gmw_v4112_2025_godavari.tif", shape, tr, crs)
    gmw_ds = gmw25[::4, ::4] == 1
    gmw_rgba = np.zeros((*gmw_ds.shape, 4), dtype=np.float32)
    gmw_rgba[gmw_ds] = [0.06, 0.72, 0.51, 0.42]
    ax.imshow(gmw_rgba, extent=extent, origin="upper")

    aoi = gpd.read_file(LABELS_DIR / "aoi_bounds.geojson").to_crs("EPSG:32644")
    cur_aoi = aoi[aoi["id"] == "current_aoi_bounds"]
    exp_aoi = aoi[aoi["id"] == "coringa_expanded_aoi"]
    cur_aoi.boundary.plot(ax=ax, color="#F59E0B", lw=1.8, ls="--", label="Legacy AOI (471.7 km²)")
    exp_aoi.boundary.plot(ax=ax, color="#FFFFFF", lw=1.8, ls="-", label="Expanded Study AOI (1,533.4 km²)")

    bounds_osm = gpd.read_file(SHORE_DIR / "osm_coringa_boundaries.geojson").to_crs("EPSG:32644")
    cws = bounds_osm[bounds_osm["name"] == "Coringa WLS"]
    hope = bounds_osm[bounds_osm["name"] == "Hope island"]
    cws.boundary.plot(ax=ax, color="#38BDF8", lw=1.5, label="Coringa WLS (OSM)")
    hope.boundary.plot(ax=ax, color="#F43F5E", lw=1.5, label="Hope Island (OSM)")

    baseline_gdf.plot(ax=ax, color="#A855F7", lw=1.6, label="Smoothed Baseline (4 segs)")
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_xlabel("Easting (m, EPSG:32644)")
    ax.set_ylabel("Northing (m, EPSG:32644)")
    ax.set_title("F1: Coringa Wildlife Sanctuary & Godavari Delta Study Area (2025 S2 + GMW v4.1.12)")
    handles, _ = ax.get_legend_handles_labels()
    gmw_patch = Patch(
        facecolor=(0.06, 0.72, 0.51, 0.55),
        edgecolor="#059669",
        linewidth=0.8,
        label="GMW v4.1.12 Mangrove (2025)",
    )
    ax.legend(handles=[gmw_patch, *handles], loc="upper left", framealpha=0.90, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "f1_study_area.png", dpi=220)
    plt.close(fig)

    # F3: Yearly RGB grid (2x4)
    fig, axes = plt.subplots(2, 4, figsize=(13.5, 11.0), sharex=True, sharey=True)
    with open(IMAGERY_DIR / "manifest.json") as f:
        s2_meta = {it["year"]: it for it in json.load(f)["sentinel2_l2a_cutouts"]}
    for ax_i, yr in zip(axes.ravel(), YEARS):
        im = Image.open(DATA_DIR / f"rgb_{yr}.png")
        ax_i.imshow(im, extent=extent, origin="upper")
        dt = s2_meta[yr]["tags"]["DATETIME"][:10]
        pb = s2_meta[yr]["tags"]["PROCESSING_BASELINE"]
        ax_i.set_title(f"{yr} ({dt}, PB {pb})")
        ax_i.set_xticks([])
        ax_i.set_yticks([])
    fig.suptitle("F3: Annual Dry-Season Sentinel-2 L2A RGB Composites (Coringa / Godavari Delta, 2018-2025)", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "f3_rgb_grid.png", dpi=200)
    plt.close(fig)

    # F4: Yearly Water Masks grid (2x4)
    fig, axes = plt.subplots(2, 4, figsize=(13.5, 11.2), sharex=True, sharey=True)
    thr = val_payload["config"]["pooled_otsu_mndwi_threshold"]
    px_ha = mangrove._pixel_area_ha(tr, crs)
    cmap_w = mcolors.ListedColormap(["#E2E8F0", "#0284C7", "#94A3B8"])  # 0=land, 1=water, 2=nodata
    for ax_i, yr in zip(axes.ravel(), YEARS):
        w, valid, _, _ = shoreline.load_water_mask(WATER_DIR / f"water_{yr}.tif", return_valid=True)
        w_ds = w[::4, ::4]
        v_ds = valid[::4, ::4]
        vis = np.zeros(w_ds.shape, dtype=np.uint8)
        vis[w_ds & v_ds] = 1
        vis[~v_ds] = 2
        ax_i.imshow(vis, cmap=cmap_w, vmin=0, vmax=2, extent=extent, origin="upper", interpolation="nearest")
        w_ha = np.count_nonzero(w & valid) * px_ha
        ax_i.set_title(f"{yr}: Water {w_ha:,.0f} ha")
        ax_i.set_xticks([])
        ax_i.set_yticks([])
    legend_handles = [
        Patch(facecolor="#E2E8F0", edgecolor="#64748B", label="Land / Non-water (0)"),
        Patch(facecolor="#0284C7", edgecolor="#0369A1", label="Water (1, MNDWI > t*)"),
        Patch(facecolor="#94A3B8", edgecolor="#475569", label="NoData / Cloud Masked (255)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.962),
        ncol=3,
        frameon=True,
        framealpha=0.92,
        fontsize=9,
    )
    fig.suptitle(f"F4: Pooled Otsu MNDWI Water Masks (threshold = {thr:.4f}; 2020/2024 show late-March ocean sun-glint)", fontsize=11.5)
    fig.tight_layout(rect=[0, 0, 1, 0.925])
    fig.savefig(FIG_DIR / "f4_water_masks.png", dpi=200)
    plt.close(fig)

    # F5: Multi-year shorelines overlay (with zoom panels on Hope Island & Gautami/Coringa)
    fig = plt.figure(figsize=(14.0, 9.5))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1.0])
    ax_main = fig.add_subplot(gs[:, 0])
    ax_hope = fig.add_subplot(gs[0, 1])
    ax_gaut = fig.add_subplot(gs[1, 1])

    yr_cmap = plt.cm.plasma(np.linspace(0.05, 0.92, len(YEARS)))
    for ax_p in (ax_main, ax_hope, ax_gaut):
        ax_p.imshow(rgb25, extent=extent, origin="upper", alpha=0.88)
        for c, yr in zip(yr_cmap, YEARS):
            sub = shorelines_utm[shorelines_utm["year"] == yr]
            sub.plot(ax=ax_p, color=c, lw=1.2 if ax_p is ax_main else 1.7, label=str(yr))

    ax_main.set_xlim(extent[0], extent[1])
    ax_main.set_ylim(extent[2], extent[3])
    ax_main.set_title("Full AOI Shorelines (2018-2025)")
    ax_main.set_xlabel("Easting (m)")
    ax_main.set_ylabel("Northing (m)")
    ax_main.legend(loc="upper left", ncol=2, fontsize=7.5, framealpha=0.88)

    import matplotlib.ticker as mticker
    km_fmt = mticker.FuncFormatter(lambda v, _: f"{v/1000:.0f}k")
    ax_hope.set_xlim(640000, 646500)
    ax_hope.set_ylim(1863500, 1880500)
    ax_hope.xaxis.set_major_formatter(km_fmt)
    ax_hope.yaxis.set_major_formatter(km_fmt)
    ax_hope.locator_params(axis="x", nbins=4)
    ax_hope.set_xlabel("Easting (m)")
    ax_hope.set_ylabel("Northing (m)")
    ax_hope.set_title("Zoom: Hope Island Spit Migration (2018-2025)")

    ax_gaut.set_xlim(628000, 646000)
    ax_gaut.set_ylim(1826000, 1846000)
    ax_gaut.xaxis.set_major_formatter(km_fmt)
    ax_gaut.yaxis.set_major_formatter(km_fmt)
    ax_gaut.locator_params(axis="x", nbins=4)
    ax_gaut.set_xlabel("Easting (m)")
    ax_gaut.set_ylabel("Northing (m)")
    ax_gaut.set_title("Zoom: Gautami River Mouth Dynamic Spit & Retreat")
    fig.suptitle("F5: Multi-Year Sentinel-2 MNDWI Shoreline Evolution (2018-2025)", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "f5_shorelines_overlay.png", dpi=220)
    plt.close(fig)

    # F6: Erosion hotspots map + rate histogram
    fig, (ax_map, ax_hist) = plt.subplots(1, 2, figsize=(13.5, 9.0), gridspec_kw={"width_ratios": [1.3, 1.0]})
    ax_map.imshow(rgb25, extent=extent, origin="upper", alpha=0.72)
    valid_tr = transects_utm.dropna(subset=["rate_m_yr"]).copy()
    miss_tr = transects_utm[transects_utm["rate_m_yr"].isna()]
    if not miss_tr.empty:
        miss_tr.plot(ax=ax_map, color="#94A3B8", lw=0.8, alpha=0.5, label="Missing (<2 yrs)")
    norm = mcolors.TwoSlopeNorm(vmin=-30.0, vcenter=0.0, vmax=20.0)
    valid_tr.plot(ax=ax_map, column="rate_m_yr", cmap="RdYlGn", norm=norm, lw=1.6, legend=True,
                  legend_kwds={"label": "Shoreline LRR (m/yr; - erosion, + accretion)", "shrink": 0.6})
    ax_map.set_xlim(extent[0], extent[1])
    ax_map.set_ylim(extent[2], extent[3])
    ax_map.set_title("Transect Linear Regression Rates (EPSG:32644)")
    ax_map.set_xlabel("Easting (m)")
    ax_map.set_ylabel("Northing (m)")

    rates = valid_tr["rate_m_yr"].to_numpy(float)
    clipped = np.clip(rates, -60, 40)
    ax_hist.hist(clipped[clipped < 0], bins=30, range=(-60, 40), color="#DC2626", alpha=0.85, label="Erosion (< 0 m/yr)")
    ax_hist.hist(clipped[clipped >= 0], bins=30, range=(-60, 40), color="#16A34A", alpha=0.85, label="Accretion (>= 0 m/yr)")
    ax_hist.axvline(0.0, color="#0F172A", ls="--", lw=1.3)
    ax_hist.axvline(np.median(rates), color="#0284C7", ls=":", lw=2.0, label=f"Median: {np.median(rates):+.2f} m/yr")
    ax_hist.axvline(np.mean(rates), color="#7C3AED", ls="-.", lw=1.8, label=f"Mean: {np.mean(rates):+.2f} m/yr")
    ax_hist.set_xlabel("LRR (m/yr, clipped at [-60, +40] for display)")
    ax_hist.set_ylabel("Transect Count")
    ax_hist.set_title(f"Rate Distribution (n={len(rates)} valid / {len(transects_utm)} total)")
    ax_hist.legend(fontsize=8)
    ax_hist.grid(axis="y", alpha=0.3)
    fig.suptitle("F6: Shoreline Erosion Hotspots & Rate Distribution (2018-2025)", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "f6_erosion_hotspots.png", dpi=220)
    plt.close(fig)

    # F7: Mangrove area vs GMW/WorldCover + loss/gain/net + S1 dB backscatter
    t4 = pd.read_csv(TABLE_DIR / "t4_mangrove_yearly.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    ax1, ax2, ax3 = axes

    ax1.plot(t4["year"], t4["area_ha"], "o-", color="#0E7490", lw=2.2, label="Index Baseline (6 km OSM strip)")
    ax1.plot(t4["year"], t4["gmw_v4112_ha"], "s--", color="#059669", lw=2.0, label="GMW v4.1.12 (grid)")
    wc20_ha = val_payload["worldcover"]["2020"]["wc_mangrove_ha"]
    wc21_ha = val_payload["worldcover"]["2021"]["wc_mangrove_ha"]
    ax1.scatter([2020, 2021], [wc20_ha, wc21_ha], marker="D", s=65, color="#D97706", zorder=5, label="ESA WorldCover (Class 95)")
    ax1.set_title("Mangrove Extent Comparison (ha)")
    ax1.set_xlabel("Year")
    ax1.set_ylabel("Area (ha)")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=7.5)

    sub_chg = t4.dropna(subset=["net_change_ha"])
    ax2.bar(sub_chg["year"], sub_chg["gain_ha"], color="#16A34A", alpha=0.85, label="Gain (ha)")
    ax2.bar(sub_chg["year"], -sub_chg["loss_ha"], color="#DC2626", alpha=0.85, label="Loss (ha)")
    ax2.plot(sub_chg["year"], sub_chg["net_change_ha"], "ko-", lw=1.8, label="Net change (ha)")
    ax2.axhline(0, color="#475569", lw=1)
    ax2.set_title("Annual Baseline Turnover (ha)")
    ax2.set_xlabel("Year")
    ax2.set_ylabel("Area Change (ha)")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=7.5)

    s1_agg = s1_df[s1_df["year"] == "2018-2025"].set_index("class")
    cls_order = ["water", "other_land", "mangrove_baseline", "mangrove_gmw"]
    cls_lbls = ["Water", "Other Land", "Mangrove\n(Baseline)", "Mangrove\n(GMW)"]
    x = np.arange(len(cls_order))
    w_bar = 0.35
    ax3.bar(x - w_bar / 2, [s1_agg.loc[c, "vv_mean_db"] for c in cls_order], w_bar,
            yerr=[s1_agg.loc[c, "vv_std_db"] for c in cls_order], capsize=3, color="#2563EB", alpha=0.85, label="VV (dB)")
    ax3.bar(x + w_bar / 2, [s1_agg.loc[c, "vh_mean_db"] for c in cls_order], w_bar,
            yerr=[s1_agg.loc[c, "vh_std_db"] for c in cls_order], capsize=3, color="#0D9488", alpha=0.85, label="VH (dB)")
    ax3.set_xticks(x)
    ax3.set_xticklabels(cls_lbls, fontsize=8)
    ax3.set_title("Sentinel-1 RTC Backscatter (2018-2025)")
    ax3.set_ylabel("Backscatter gamma0 (dB)")
    ax3.grid(axis="y", alpha=0.3)
    ax3.legend(fontsize=8)
    fig.suptitle("F7: Mangrove Extent, Annual Turnover & Sentinel-1 SAR Class Backscatter (2018-2025)", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "f7_mangrove_area.png", dpi=220)
    plt.close(fig)

    # F8: NDVI patch health map + yearly NDVI trend
    if analysis is None:
        patches_df = pd.read_csv(DATA_DIR / "mangrove_patches.csv")
        patch_trends = mangrove._summarize_patch_trends(patches_df)
    else:
        patches_df = analysis.patches
        patch_trends = analysis.patch_trends

    fig, (ax_p, ax_t) = plt.subplots(1, 2, figsize=(13.5, 8.0), gridspec_kw={"width_ratios": [1.2, 1.0]})
    ax_p.imshow(rgb25, extent=extent, origin="upper", alpha=0.55)
    sc = ax_p.scatter(
        patch_trends["centroid_x"],
        patch_trends["centroid_y"],
        c=patch_trends["ndvi_slope_yr"],
        s=np.clip(np.sqrt(patch_trends["area_end_ha"].fillna(1.0)) * 9.0, 18, 420),
        cmap="RdYlGn",
        vmin=-0.025,
        vmax=0.025,
        edgecolors="#0F172A",
        linewidths=0.6,
        alpha=0.9,
    )
    cbar = fig.colorbar(sc, ax=ax_p, shrink=0.65)
    cbar.set_label("Patch NDVI Slope (yr⁻¹)")
    ax_p.set_xlim(extent[0], extent[1])
    ax_p.set_ylim(extent[2], extent[3])
    ax_p.set_title("Per-Patch NDVI Trend & Area (2018-2025)")
    ax_p.set_xlabel("Easting (m)")
    ax_p.set_ylabel("Northing (m)")

    # Yearly mean NDVI + top-6 largest patches trajectories
    top6 = patches_df.groupby("patch_id")["area_ha"].mean().sort_values(ascending=False).head(6).index.tolist()
    for pid in top6:
        sub = patches_df[patches_df["patch_id"] == pid].sort_values("year")
        a_m = sub["area_ha"].mean()
        ax_t.plot(sub["year"], sub["mean_ndvi"], "o-", lw=1.4, alpha=0.8, label=f"Patch {pid} ({a_m:.0f} ha)")
    ax_t.plot(t4["year"], t4["mean_ndvi"], "k--", lw=2.4, label="All Mangrove Mean NDVI")
    ax_t.set_title("Mean Canopy NDVI Trajectory (Overall & Top 6 Patches)")
    ax_t.set_xlabel("Year")
    ax_t.set_ylabel("Mean NDVI")
    ax_t.grid(alpha=0.3)
    ax_t.legend(fontsize=7.5, loc="lower left")
    fig.suptitle("F8: Mangrove Canopy NDVI Health & Per-Patch Trends (2018-2025)", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "f8_ndvi_patch_health.png", dpi=220)
    plt.close(fig)
    print("[figures] Saved f1_study_area.png, f3_rgb_grid.png, f4_water_masks.png, f5_shorelines_overlay.png, f6_erosion_hotspots.png, f7_mangrove_area.png, f8_ndvi_patch_health.png")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--stage",
        choices=("all", "water_rgb", "shoreline", "mangrove", "validate", "figures"),
        default="all",
    )
    args = p.parse_args()
    ensure_dirs()

    rasters = None
    thr = None
    baseline_gdf = transects_utm = shorelines_utm = None
    analysis = s1_df = val_payload = None

    if args.stage in ("all", "water_rgb"):
        rasters, thr = run_water_and_rgb()
    if args.stage in ("all", "shoreline"):
        baseline_gdf, transects_utm, shorelines_utm = run_shorelines_and_transects()
    if args.stage in ("all", "mangrove"):
        analysis, s1_df = run_mangrove_and_s1(rasters, thr)
    if args.stage in ("all", "validate"):
        val_payload = run_validation_and_tables(rasters, analysis, baseline_gdf, transects_utm, shorelines_utm)
    if args.stage in ("all", "figures"):
        generate_figures(rasters, analysis, baseline_gdf, transects_utm, shorelines_utm, s1_df, val_payload)


if __name__ == "__main__":
    main()
