"""Shoreline extraction and transect-based change rates.

Pipeline:
  1. extract_shoreline(water_mask, transform) -> MultiLineString in CRS coords
  2. make_transects(baseline, spacing) -> GeoDataFrame of perpendicular transects
  3. transect_intersections(transects, shorelines) -> per-transect, per-year offsets
  4. compute_rates(...) -> GeoDataFrame with EPR and linear-regression rate (m/yr)
"""

import numpy as np
import geopandas as gpd
import shapely
from shapely.geometry import LineString, MultiLineString, Point
from skimage import measure


def load_water_mask(path):
    """Read band 1 of a single-band raster as a bool water mask. Returns (mask, transform, crs)."""
    import rasterio

    with rasterio.open(path) as src:
        return src.read(1).astype(bool), src.transform, src.crs


def extract_shoreline(water_mask, transform, level=0.5, min_length=0.0):
    """Water/land boundary as a MultiLineString in CRS coordinates.

    water_mask: 2D array, truthy = water. transform: rasterio Affine of the grid.
    Contour vertices sit on pixel centres (col+0.5, row+0.5) in CRS units.
    """
    arr = np.asarray(water_mask, dtype=float)
    lines = []
    for c in measure.find_contours(arr, level):
        rows, cols = c[:, 0] + 0.5, c[:, 1] + 0.5
        x = transform.c + cols * transform.a + rows * transform.b
        y = transform.f + cols * transform.d + rows * transform.e
        ls = LineString(np.column_stack([x, y]))
        if ls.length >= min_length and not ls.is_empty:
            lines.append(ls)
    return MultiLineString(lines) if lines else MultiLineString()


def make_transects(baseline, spacing=50.0, half_length=500.0, crs=None):
    """Perpendicular transects every `spacing` units along `baseline` (a LineString).

    Each transect is centred on its baseline point and extends `half_length` either side.
    """
    total = baseline.length
    dists = np.arange(0.0, total + 1e-9, spacing)
    rows = []
    for i, d in enumerate(dists):
        p = baseline.interpolate(d)
        a = baseline.interpolate(max(d - 0.5, 0.0))
        b = baseline.interpolate(min(d + 0.5, total))
        tx, ty = b.x - a.x, b.y - a.y
        norm = np.hypot(tx, ty)
        if norm == 0:
            continue
        nx, ny = ty / norm, -tx / norm  # unit normal, right of baseline direction (sea side if sea is to the right)
        line = LineString([(p.x - nx * half_length, p.y - ny * half_length),
                           (p.x + nx * half_length, p.y + ny * half_length)])
        rows.append({"transect_id": i, "baseline_dist": float(d),
                     "origin_x": p.x, "origin_y": p.y, "nx": nx, "ny": ny,
                     "geometry": line})
    return gpd.GeoDataFrame(rows, geometry="geometry", crs=crs)


def transect_intersections(transects, shorelines):
    """Signed offset (m) of each shoreline from the transect origin, per year.

    shorelines: dict {year: geometry}. Returns a DataFrame with columns
    transect_id, year, offset (NaN if the transect misses that shoreline).
    Where a transect crosses a shoreline several times, the crossing nearest the origin is used.
    """
    out = []
    for _, t in transects.iterrows():
        origin = Point(t.origin_x, t.origin_y)
        for year in sorted(shorelines):
            geom = shorelines[year]
            offset = np.nan
            if geom is not None and not geom.is_empty:
                hit = t.geometry.intersection(geom)
                if not hit.is_empty:
                    pts = [g for g in getattr(hit, "geoms", [hit])]
                    coords = []
                    for g in pts:
                        if g.geom_type == "Point":
                            coords.append((g.x, g.y))
                        else:  # overlapping segment: use its endpoints
                            coords.extend(shapely.get_coordinates(g).tolist())
                    if coords:
                        cx, cy = min(coords, key=lambda c: origin.distance(Point(c)))
                        offset = (cx - t.origin_x) * t.nx + (cy - t.origin_y) * t.ny
            out.append({"transect_id": t.transect_id, "year": year, "offset": offset})
    import pandas as pd
    return pd.DataFrame(out)


def compute_rates(transects, intersections):
    """EPR and linear-regression rate (m/yr) per transect. Returns a GeoDataFrame."""
    rows = []
    for tid, grp in intersections.groupby("transect_id"):
        g = grp.dropna(subset=["offset"]).sort_values("year")
        n = len(g)
        epr = lrr = np.nan
        if n >= 2:
            years = g.year.to_numpy(float)
            offs = g.offset.to_numpy(float)
            epr = (offs[-1] - offs[0]) / (years[-1] - years[0])
            lrr = np.polyfit(years, offs, 1)[0]
        rows.append({"transect_id": tid, "n_years": n, "epr": epr, "lrr": lrr})
    stats = gpd.GeoDataFrame(rows)
    return transects.merge(stats, on="transect_id", how="left")


def shoreline_change(water_masks, baseline, spacing=50.0, half_length=500.0):
    """Convenience driver.

    water_masks: {year: (mask_array, rasterio_transform, crs)}. All years must share one grid/CRS.
    Returns the transect GeoDataFrame with epr, lrr and n_years columns.
    """
    shorelines, crs = {}, None
    for year, (mask, tr, c) in water_masks.items():
        shorelines[year] = extract_shoreline(mask, tr)
        crs = crs or c
    transects = make_transects(baseline, spacing, half_length, crs=crs)
    inter = transect_intersections(transects, shorelines)
    return compute_rates(transects, inter)


if __name__ == "__main__":
    import tempfile
    import os
    from rasterio.transform import Affine

    # Synthetic self-test: straight N-S shoreline moving 2 m/yr seaward (+x), 1 m pixels.
    RATE, BASE_X, Y0 = 2.0, 100.0, 2000
    SIZE = 400
    tr = Affine(1.0, 0.0, 0.0, 0.0, -1.0, SIZE)  # top-left origin, 1 m pixels, EPSG-free
    cols = np.arange(SIZE) + 0.5
    xs = cols  # pixel-centre x in CRS coords
    masks = {}
    for year in range(Y0, Y0 + 11):
        shore_x = BASE_X + 10.0 + RATE * (year - Y0)
        mask = np.tile((xs > shore_x).astype(np.uint8), (SIZE, 1))
        masks[year] = mask

    with tempfile.TemporaryDirectory() as tmp:
        import rasterio
        loaded = {}
        for year, m in masks.items():  # round-trip through GeoTIFF to exercise rasterio IO
            p = os.path.join(tmp, f"w{year}.tif")
            with rasterio.open(p, "w", driver="GTiff", height=SIZE, width=SIZE, count=1,
                               dtype="uint8", transform=tr, crs=None) as dst:
                dst.write(m, 1)
            arr, t, c = load_water_mask(p)
            loaded[year] = (arr, t, c)

    baseline = LineString([(BASE_X, 20.0), (BASE_X, 380.0)])
    result = shoreline_change(loaded, baseline, spacing=50.0, half_length=60.0)

    assert len(result) == 8, len(result)
    assert (result.n_years == 11).all(), result.n_years.tolist()
    for lrr, epr in zip(result.lrr, result.epr):
        assert abs(lrr - RATE) < 0.05, lrr
        assert abs(epr - RATE) < 0.05, epr
    print(result[["transect_id", "n_years", "epr", "lrr"]].to_string(index=False))
    print("SELF-TEST PASSED: recovered rate", round(float(result.lrr.mean()), 4), "m/yr (true 2.0)")
