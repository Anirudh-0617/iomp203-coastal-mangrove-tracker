"""Build the hand-digitising kit and the per-year acquisition-time table (offline, no network).

Outputs:
  data/digitising_kit/reference_template.gpkg  layers: 'sites' (chip extents), 'reference' (empty, EPSG:32644)
  data/digitising_kit/chips/*.tif              3-band uint8 RGB Sentinel-2 chips, EPSG:32644
  report/tables/t_acquisition_times.csv        chosen S2 scene acquisition time per year (UTC and IST)

Run: .venv/bin/python scripts/prepare_digitising_and_tide_inputs.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import from_bounds
from shapely.geometry import box

ROOT = Path(__file__).resolve().parent.parent
KIT_DIR = ROOT / "data" / "digitising_kit"
CHIP_DIR = KIT_DIR / "chips"
IMG_DIR = ROOT / "data" / "coringa_sources" / "imagery"
STAC_S2 = IMG_DIR / "stac_sentinel2_l2a_44QPD_2018_2025_jan_apr.json"
TRANSECTS = ROOT / "data" / "transects.geojson"
TABLE_DIR = ROOT / "report" / "tables"
CRS = "EPSG:32644"
CHIP_HALF_M = 1200.0  # 2.4 km square chip, 240 px at 10 m
IST_OFFSET = pd.Timedelta(hours=5, minutes=30)

# Two sites per segment, at 30% and 70% along the baseline; years chosen so 2018-2025 are covered
# and 2024/2025 are included. Rule-based, not hand-picked.
SITE_PLAN = [
    ("gautami_outer", 0.30, 2018),
    ("gautami_outer", 0.70, 2025),
    ("coringa_kakinada_bay", 0.30, 2019),
    ("coringa_kakinada_bay", 0.70, 2023),
    ("hope_island_outer", 0.30, 2020),
    ("hope_island_outer", 0.70, 2024),
    ("hope_island_bay", 0.30, 2021),
    ("hope_island_bay", 0.70, 2022),
]


def chosen_scene_files() -> dict[int, Path]:
    """Map year -> the local S2 cutout actually used (one per year, name carries the date)."""
    out = {}
    for p in sorted(IMG_DIR.glob("s2_l2a_44QPD_*.tif")):
        out[int(p.stem.split("_")[3])] = p
    return out


def pick_sites(transects: gpd.GeoDataFrame) -> list[dict]:
    rows = []
    for k, (seg, frac, year) in enumerate(SITE_PLAN, start=1):
        sub = transects[transects["segment"] == seg].sort_values("baseline_dist")
        target = frac * sub["baseline_dist"].max()
        tr = sub.iloc[(sub["baseline_dist"] - target).abs().argmin()]
        mid = tr.geometry.interpolate(0.5, normalized=True)
        rows.append({"site_id": f"S{k:02d}", "segment": seg, "year": year, "frac": frac,
                     "transect_id": int(tr["transect_id"]), "mid_x": mid.x, "mid_y": mid.y})
    return rows


def rgb_chip(s2_path: Path, cx: float, cy: float, out_path: Path) -> None:
    with rasterio.open(s2_path) as src:
        win = from_bounds(cx - CHIP_HALF_M, cy - CHIP_HALF_M, cx + CHIP_HALF_M, cy + CHIP_HALF_M, src.transform)
        win = win.round_offsets().round_lengths()
        # B4 (band 3) = red, B3 (band 2) = green, B2 (band 1) = blue
        arr = src.read([3, 2, 1], window=win).astype("float64")
        tr = src.window_transform(win)
    valid = arr[0] > 0
    stretched = np.zeros(arr.shape, dtype="uint8")
    for b in range(3):
        v = arr[b][valid]
        lo, hi = (np.percentile(v, [2, 98]) if v.size else (0, 1))
        hi = hi if hi > lo else lo + 1
        stretched[b] = np.clip((arr[b] - lo) / (hi - lo) * 255, 0, 255).astype("uint8")
    stretched[:, ~valid] = 0
    with rasterio.open(out_path, "w", driver="GTiff", height=stretched.shape[1], width=stretched.shape[2],
                       count=3, dtype="uint8", crs=CRS, transform=tr, nodata=None,
                       photometric="RGB", compress="deflate") as dst:
        dst.write(stretched)


def build_kit(transects: gpd.GeoDataFrame) -> pd.DataFrame:
    KIT_DIR.mkdir(parents=True, exist_ok=True)
    CHIP_DIR.mkdir(parents=True, exist_ok=True)
    scenes = chosen_scene_files()
    sites = pick_sites(transects)
    polys, recs = [], []
    for s in sites:
        scene = scenes[s["year"]]
        date = scene.stem.split("_")[4]
        chip_name = f"{s['site_id']}_{s['segment']}_{s['year']}_s2_{date}.tif"
        rgb_chip(scene, s["mid_x"], s["mid_y"], CHIP_DIR / chip_name)
        polys.append(box(s["mid_x"] - CHIP_HALF_M, s["mid_y"] - CHIP_HALF_M,
                         s["mid_x"] + CHIP_HALF_M, s["mid_y"] + CHIP_HALF_M))
        recs.append({"site_id": s["site_id"], "segment": s["segment"], "year": s["year"],
                     "transect_id": s["transect_id"], "s2_date": f"{date[:4]}-{date[4:6]}-{date[6:]}",
                     "chip_file": f"chips/{chip_name}"})
    sites_gdf = gpd.GeoDataFrame(recs, geometry=polys, crs=CRS)
    ref_template = gpd.GeoDataFrame(
        {"year": pd.Series(dtype="int64"), "segment": pd.Series(dtype="str"),
         "digitiser": pd.Series(dtype="str"), "date": pd.Series(dtype="str")},
        geometry=gpd.GeoSeries([], crs=CRS, dtype="geometry"),
        crs=CRS,
    )
    gpkg = KIT_DIR / "reference_template.gpkg"
    if gpkg.exists():
        gpkg.unlink()
    sites_gdf.to_file(gpkg, layer="sites", driver="GPKG")
    ref_template.to_file(gpkg, layer="reference", driver="GPKG", geometry_type="LineString")
    sites_gdf.drop(columns="geometry").to_csv(KIT_DIR / "sites.csv", index=False)
    return sites_gdf


def acquisition_times() -> pd.DataFrame:
    feats = json.loads(STAC_S2.read_text())["features"]
    manifest_path = IMG_DIR / "manifest.json"
    manifest_s2 = {}
    if manifest_path.exists():
        manifest_data = json.loads(manifest_path.read_text())
        manifest_s2 = {int(item["year"]): item.get("tags", {}) for item in manifest_data.get("sentinel2_l2a_cutouts", [])}
    scenes = chosen_scene_files()
    rows = []
    for year, path in sorted(scenes.items()):
        date = path.stem.split("_")[4]  # YYYYMMDD from the cutout filename
        matches = [f for f in feats if f["properties"]["datetime"][:10] == f"{date[:4]}-{date[4:6]}-{date[6:]}"]
        if not matches:
            raise RuntimeError(f"No STAC item for {path.name}")
        tags = manifest_s2.get(year, {})
        item_id = tags.get("ITEM_ID")
        pb_target = tags.get("PROCESSING_BASELINE")
        exact = [f for f in matches if item_id and f["id"] == item_id]
        if not exact and pb_target:
            exact = [f for f in matches if f["properties"].get("s2:processing_baseline") == pb_target]
        f = exact[0] if exact else max(matches, key=lambda item: item["properties"].get("s2:processing_baseline", ""))
        utc = pd.Timestamp(f["properties"]["datetime"]).tz_convert("UTC")
        pb = f["properties"].get("s2:processing_baseline", "")
        note = f"{len(matches)} STAC items share this date; matched PB {pb}" if len(matches) > 1 else ""
        rows.append({
            "year": year,
            "scene_id": f["id"],
            "datetime_utc": utc.strftime("%Y-%m-%d %H:%M:%S"),
            "datetime_ist": (utc + IST_OFFSET).strftime("%Y-%m-%d %H:%M:%S"),
            "processing_baseline": f["properties"].get("s2:processing_baseline", ""),
            "local_file": f"data/coringa_sources/imagery/{path.name}",
            "tide_m": "",
            "note": note,
        })
    return pd.DataFrame(rows)


def main() -> None:
    transects = gpd.read_file(TRANSECTS).to_crs(CRS)
    sites = build_kit(transects)
    print(f"[kit] {len(sites)} sites -> {KIT_DIR} (chips in {CHIP_DIR.name}/)")
    times = acquisition_times()
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    times.to_csv(TABLE_DIR / "t_acquisition_times.csv", index=False)
    print(f"[times] {len(times)} years -> report/tables/t_acquisition_times.csv")


if __name__ == "__main__":
    sys.exit(main())
