"""Evaluate 2018-2025 shorelines against high-resolution reference shorelines (EPSG:32644)
and manage compact Esri World Imagery Wayback starter GeoTIFF chips.

Modes:
  .venv/bin/python scripts/eval_reference_shorelines.py --self-check
  .venv/bin/python scripts/eval_reference_shorelines.py --fetch-chips
  .venv/bin/python scripts/eval_reference_shorelines.py --eval
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
import math
import sys
import tempfile
import threading
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
import rasterio
import requests
from PIL import Image
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from requests.adapters import HTTPAdapter
from shapely.geometry import LineString
from shapely.ops import unary_union
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import metrics

DATA_DIR = ROOT / "data"
SHORE_DIR = DATA_DIR / "coringa_sources" / "shorelines_and_tides"
CHIPS_DIR = DATA_DIR / "wayback_chips"
TABLE_DIR = ROOT / "report" / "tables"

DEFAULT_REF_PATH = DATA_DIR / "reference_shorelines_utm44n.geojson"
DEFAULT_BASELINE_PATH = DATA_DIR / "baseline_coringa.geojson"
DEFAULT_PRED_PATH = DATA_DIR / "shorelines.geojson"

WEBMERC_HALF = 20037508.342789244
WAYBACK_TILE_URL = (
    "https://wayback.maptiles.arcgis.com/arcgis/rest/services/"
    "World_Imagery/WMTS/1.0.0/default028mm/MapServer/tile/{rel}/{z}/{row}/{col}"
)

# 5 starter reference chips covering Gautami mouth and Hope Island outer spit
# across Esri Wayback releases verified in esri_wayback_config.json / coringa_dates.json.
STARTER_CHIPS = [
    {
        "filename": "wayback_rel4756_20170322_gautami_mouth.tif",
        "release_id": "4756",
        "release_date": "2019-12-12",
        "src_date": "2017-03-22",
        "site": "gautami_mouth",
        "bounds_utm44n": (637500.0, 1831500.0, 642500.0, 1836500.0),
        "zoom": 16,
        "res_m": 2.5,
    },
    {
        "filename": "wayback_rel44710_20201109_hope_spit.tif",
        "release_id": "44710",
        "release_date": "2022-06-08",
        "src_date": "2020-11-09",
        "site": "hope_island_spit",
        "bounds_utm44n": (641000.0, 1872000.0, 645800.0, 1879800.0),
        "zoom": 16,
        "res_m": 2.5,
    },
    {
        "filename": "wayback_rel44988_20211202_hope_spit.tif",
        "release_id": "44988",
        "release_date": "2022-10-12",
        "src_date": "2021-12-02",
        "site": "hope_island_spit",
        "bounds_utm44n": (641000.0, 1872000.0, 645800.0, 1879800.0),
        "zoom": 16,
        "res_m": 2.5,
    },
    {
        "filename": "wayback_rel32553_20240330_hope_spit.tif",
        "release_id": "32553",
        "release_date": "2024-08-15",
        "src_date": "2024-03-30",
        "site": "hope_island_spit",
        "bounds_utm44n": (641000.0, 1872000.0, 645800.0, 1879800.0),
        "zoom": 16,
        "res_m": 2.5,
    },
    {
        "filename": "wayback_rel52304_20250422_gautami_mouth.tif",
        "release_id": "52304",
        "release_date": "2025-09-04",
        "src_date": "2025-04-22",
        "site": "gautami_mouth",
        "bounds_utm44n": (637500.0, 1831500.0, 642500.0, 1836500.0),
        "zoom": 16,
        "res_m": 2.5,
    },
]


_THREAD_LOCAL = threading.local()


def _get_session() -> requests.Session:
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        retry = Retry(
            total=4,
            backoff_factor=0.5,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET",),
        )
        adapter = HTTPAdapter(pool_connections=4, pool_maxsize=4, max_retries=retry)
        sess.mount("https://", adapter)
        sess.headers.update({"User-Agent": "IOMP203-CEMT/1.0"})
        _THREAD_LOCAL.session = sess
    return sess


def _fetch_single_tile(args: tuple[str, int, int, int]) -> tuple[int, int, np.ndarray]:
    rel, z, row, col = args
    url = WAYBACK_TILE_URL.format(rel=rel, z=z, row=row, col=col)
    sess = _get_session()
    last_err: Exception | None = None
    for attempt in range(5):
        try:
            resp = sess.get(url, timeout=20)
            resp.raise_for_status()
            arr = np.asarray(Image.open(io.BytesIO(resp.content)).convert("RGB"), dtype=np.uint8)
            return row, col, arr
        except Exception as exc:  # retry transient TLS/reset/timeout errors
            last_err = exc
            time.sleep(0.4 * (2**attempt))
    raise RuntimeError(f"Failed to fetch Wayback tile {url}") from last_err


def fetch_wayback_rgb_utm44n(
    release_id: str,
    bounds_utm44n: tuple[float, float, float, float],
    res_m: float = 2.0,
    zoom: int = 17,
) -> tuple[np.ndarray, rasterio.Affine, str]:
    """Download public Esri Wayback WMTS tiles for `bounds_utm44n` and reproject to EPSG:32644.

    Returns (rgb_uint8_hwc, transform, crs_str).
    """
    xmin, ymin, xmax, ymax = bounds_utm44n
    # Transform UTM44N corner bbox -> EPSG:3857 with modest padding to avoid edge artifacts
    tf_3857 = pyproj.Transformer.from_crs("EPSG:32644", "EPSG:3857", always_xy=True)
    xs = [xmin - 200.0, xmax + 200.0, xmin - 200.0, xmax + 200.0]
    ys = [ymin - 200.0, ymin - 200.0, ymax + 200.0, ymax + 200.0]
    mx, my = tf_3857.transform(xs, ys)
    mx0, mx1 = min(mx), max(mx)
    my0, my1 = min(my), max(my)

    n_tiles = 2 ** zoom
    tile_m = (2.0 * WEBMERC_HALF) / n_tiles
    px_m = tile_m / 256.0

    c_min = int(math.floor((mx0 + WEBMERC_HALF) / tile_m))
    c_max = int(math.floor((mx1 + WEBMERC_HALF) / tile_m))
    r_min = int(math.floor((WEBMERC_HALF - my1) / tile_m))
    r_max = int(math.floor((WEBMERC_HALF - my0) / tile_m))

    tasks = [
        (release_id, zoom, r, c)
        for r in range(r_min, r_max + 1)
        for c in range(c_min, c_max + 1)
    ]
    mosaic = np.zeros(((r_max - r_min + 1) * 256, (c_max - c_min + 1) * 256, 3), dtype=np.uint8)
    with ThreadPoolExecutor(max_workers=6) as pool:
        for r, c, tile_arr in pool.map(_fetch_single_tile, tasks):
            ry = (r - r_min) * 256
            cx = (c - c_min) * 256
            mosaic[ry : ry + 256, cx : cx + 256] = tile_arr

    src_tr = from_origin(-WEBMERC_HALF + c_min * tile_m, WEBMERC_HALF - r_min * tile_m, px_m, px_m)
    src_chw = np.moveaxis(mosaic, -1, 0)

    dst_w = int(round((xmax - xmin) / res_m))
    dst_h = int(round((ymax - ymin) / res_m))
    dst_tr = from_origin(xmin, ymax, res_m, res_m)
    dst_chw = np.zeros((3, dst_h, dst_w), dtype=np.uint8)

    reproject(
        source=src_chw,
        destination=dst_chw,
        src_transform=src_tr,
        src_crs="EPSG:3857",
        dst_transform=dst_tr,
        dst_crs="EPSG:32644",
        resampling=Resampling.bilinear,
    )
    return np.moveaxis(dst_chw, 0, -1), dst_tr, "EPSG:32644"


def fetch_starter_chips(chips_dir: Path = CHIPS_DIR) -> list[dict]:
    """Fetch 5 compact EPSG:32644 Esri Wayback starter GeoTIFFs into data/wayback_chips/."""
    chips_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for spec in STARTER_CHIPS:
        out_path = chips_dir / spec["filename"]
        rgb_hwc, tr, crs = fetch_wayback_rgb_utm44n(
            spec["release_id"],
            spec["bounds_utm44n"],
            res_m=spec["res_m"],
            zoom=spec["zoom"],
        )
        chw = np.moveaxis(rgb_hwc, -1, 0)
        with rasterio.open(
            out_path,
            "w",
            driver="GTiff",
            height=chw.shape[1],
            width=chw.shape[2],
            count=3,
            dtype="uint8",
            transform=tr,
            crs=crs,
            compress="JPEG",
            photometric="YCBCR",
            tiled=True,
        ) as dst:
            dst.write(chw)
            dst.update_tags(
                WAYBACK_RELEASE_ID=spec["release_id"],
                WAYBACK_RELEASE_DATE=spec["release_date"],
                SRC_DATE=spec["src_date"],
                SITE=spec["site"],
                ATTRIBUTION="Esri, Vantor, Earthstar Geographics, and the GIS User Community",
            )
        entry = {
            **spec,
            "bounds_utm44n": list(spec["bounds_utm44n"]),
            "shape_hw": [int(chw.shape[1]), int(chw.shape[2])],
            "bytes": int(out_path.stat().st_size),
        }
        manifest.append(entry)
        print(f"[wayback] Saved {out_path.name} ({chw.shape[1]}x{chw.shape[2]}, {entry['bytes']/1e6:.2f} MB)")

    with open(chips_dir / "chips_manifest.json", "w") as f:
        json.dump({"attribution": "Esri, Vantor, Earthstar Geographics, and the GIS User Community", "chips": manifest}, f, indent=2)
    return manifest


def evaluate_against_reference(
    ref_gdf: gpd.GeoDataFrame,
    pred_gdf: gpd.GeoDataFrame,
    baseline_gdf: gpd.GeoDataFrame,
    corridor_m: float = 1000.0,
    spacing_m: float = 100.0,
    sample_spacing_m: float = 10.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate predicted shorelines against EPSG:32644 reference shorelines.

    Computes both:
      1. Per-year 1 km-corridor `metrics.shoreline_error` (pred clipped to `corridor_m` around ref),
      2. Per-segment `metrics.transect_shoreline_error` along `baseline_gdf`.
    """
    if ref_gdf.crs is None or pyproj.CRS.from_user_input(ref_gdf.crs).is_geographic:
        raise ValueError(f"Reference shorelines must be in projected EPSG:32644 metres, got {ref_gdf.crs!r}")
    crs = ref_gdf.crs
    if pred_gdf.crs != crs:
        pred_gdf = pred_gdf.to_crs(crs)
    if baseline_gdf.crs != crs:
        baseline_gdf = baseline_gdf.to_crs(crs)

    if "year" not in ref_gdf.columns or "year" not in pred_gdf.columns:
        raise ValueError("Both reference and predicted shoreline GeoDataFrames must include a 'year' column")

    corridor_rows = []
    transect_rows = []
    common_years = sorted(set(ref_gdf["year"].astype(int)) & set(pred_gdf["year"].astype(int)))
    if not common_years:
        raise ValueError("No overlapping years between reference and predicted shorelines")

    for yr in common_years:
        ref_geom = unary_union(ref_gdf[ref_gdf["year"].astype(int) == yr].geometry.tolist())
        pred_geom = unary_union(pred_gdf[pred_gdf["year"].astype(int) == yr].geometry.tolist())

        # Restrict predicted shoreline to 1 km corridor around the hand-digitised reference segment
        corridor = ref_geom.buffer(corridor_m)
        pred_clip = pred_geom.intersection(corridor)
        if not pred_clip.is_empty:
            err = metrics.shoreline_error(pred_clip, ref_geom, sample_spacing=sample_spacing_m, crs=crs)
            corridor_rows.append({"year": yr, "corridor_m": corridor_m, **err})

        for _, brow in baseline_gdf.iterrows():
            seg = brow.get("segment", f"seg_{brow.get('segment_id', 0)}")
            hl = float(brow.get("half_length_m", 1000.0))
            seg_base = gpd.GeoDataFrame([brow], geometry="geometry", crs=crs)
            try:
                terr = metrics.transect_shoreline_error(
                    pred_geom,
                    ref_geom,
                    seg_base,
                    spacing=spacing_m,
                    half_length=hl,
                    crs=crs,
                )
                transect_rows.append({"year": yr, "segment": seg, **terr})
            except ValueError:
                continue

    return pd.DataFrame(corridor_rows), pd.DataFrame(transect_rows)


def run_self_check() -> None:
    """Synthetic EPSG:32644 end-to-end test recovering known shoreline shifts."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        # Straight N-S segment: ref at x=640000 (2020) and x=640000 (2025);
        # pred shifted +15.0 m seaward in 2020 and -25.0 m landward in 2025;
        # plus an inland creek line 3000 m west (outside 1 km corridor).
        ref_line = LineString([(640000.0, 1850000.0), (640000.0, 1851000.0)])
        inland_creek = LineString([(637000.0, 1850000.0), (637000.0, 1851000.0)])
        base_line = LineString([(640500.0, 1850050.0), (640500.0, 1850950.0)])

        ref_gdf = gpd.GeoDataFrame(
            {"year": [2020, 2025], "src_date": ["2020-11-09", "2025-04-22"]},
            geometry=[ref_line, ref_line],
            crs="EPSG:32644",
        )
        pred_gdf = gpd.GeoDataFrame(
            {"year": [2020, 2020, 2025, 2025]},
            geometry=[
                LineString([(640015.0, 1850000.0), (640015.0, 1851000.0)]),
                inland_creek,
                LineString([(639975.0, 1850000.0), (639975.0, 1851000.0)]),
                inland_creek,
            ],
            crs="EPSG:32644",
        )
        base_gdf = gpd.GeoDataFrame(
            [{"segment_id": 0, "segment": "synthetic_outer", "half_length_m": 1000.0, "geometry": base_line}],
            geometry="geometry",
            crs="EPSG:32644",
        )
        ref_path = tmp_dir / "ref.geojson"
        ref_gdf.to_file(ref_path, driver="GeoJSON")
        loaded_ref = gpd.read_file(ref_path)

        corr_df, tr_df = evaluate_against_reference(loaded_ref, pred_gdf, base_gdf, corridor_m=1000.0, spacing_m=100.0)
        c20 = corr_df[corr_df["year"] == 2020].iloc[0]
        c25 = corr_df[corr_df["year"] == 2025].iloc[0]
        assert abs(c20["mae_m"] - 15.0) < 1e-6, c20
        assert abs(c25["mae_m"] - 25.0) < 1e-6, c25

        t20 = tr_df[(tr_df["year"] == 2020) & (tr_df["segment"] == "synthetic_outer")].iloc[0]
        t25 = tr_df[(tr_df["year"] == 2025) & (tr_df["segment"] == "synthetic_outer")].iloc[0]
        assert abs(t20["bias_m"] - 15.0) < 1e-6 and abs(t20["mae_m"] - 15.0) < 1e-6, t20
        assert abs(t25["bias_m"] - (-25.0)) < 1e-6 and abs(t25["mae_m"] - 25.0) < 1e-6, t25

    print("eval_reference_shorelines.py --self-check PASSED (2020: +15.0 m, 2025: -25.0 m)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--self-check", action="store_true", help="Run synthetic EPSG:32644 validation test")
    p.add_argument("--fetch-chips", action="store_true", help="Fetch 5 Esri Wayback starter chips into data/wayback_chips/")
    p.add_argument("--eval", action="store_true", help="Evaluate against data/reference_shorelines_utm44n.geojson")
    p.add_argument("--ref", type=Path, default=DEFAULT_REF_PATH)
    p.add_argument("--pred", type=Path, default=DEFAULT_PRED_PATH)
    p.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE_PATH)
    args = p.parse_args()

    ran = False
    if args.self_check:
        run_self_check()
        ran = True
    if args.fetch_chips:
        fetch_starter_chips()
        ran = True
    if args.eval or not ran:
        if not args.ref.exists():
            print(
                f"[eval] {args.ref} not found (human hand-digitised shorelines are never fabricated). "
                f"Digitise 3-5 shorelines in QGIS from {CHIPS_DIR} into {args.ref} (EPSG:32644, 'year' col) and re-run --eval."
            )
            return
        ref_gdf = gpd.read_file(args.ref)
        pred_gdf = gpd.read_file(args.pred)
        base_gdf = gpd.read_file(args.baseline)
        corr_df, tr_df = evaluate_against_reference(ref_gdf, pred_gdf, base_gdf)
        TABLE_DIR.mkdir(parents=True, exist_ok=True)
        corr_df.to_csv(TABLE_DIR / "reference_shoreline_corridor.csv", index=False)
        tr_df.to_csv(TABLE_DIR / "reference_shoreline_transects.csv", index=False)
        print("[eval] Saved report/tables/reference_shoreline_corridor.csv & reference_shoreline_transects.csv")


if __name__ == "__main__":
    main()
