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


def load_water_mask(path, return_valid=False):
    """Read band 1 of a single-band raster as a bool water mask.

    Returns (mask, transform, crs), or (mask, valid, transform, crs) when return_valid=True.
    When any pixel is NaN/nodata and return_valid=False, returns a MaskedArray so
    extract_shoreline skips invalid gaps instead of treating them as land.
    """
    import rasterio

    with rasterio.open(path) as src:
        arr = src.read(1)
        valid = np.ones(arr.shape, dtype=bool)
        if np.issubdtype(arr.dtype, np.floating):
            valid &= np.isfinite(arr)
        if src.nodata is not None and not (isinstance(src.nodata, float) and np.isnan(src.nodata)):
            valid &= arr != src.nodata
        mask = np.where(valid, arr != 0, False)
        if return_valid:
            return mask, valid, src.transform, src.crs
        if not np.all(valid):
            mask = np.ma.masked_array(mask, mask=~valid)
        return mask, src.transform, src.crs


def extract_shoreline(water_mask, transform, level=0.5, min_length=0.0, valid_mask=None):
    """Water/land boundary as a MultiLineString in CRS coordinates.

    water_mask: 2D array (or MaskedArray), truthy = water. transform: rasterio Affine of the grid.
    Invalid/masked/NaN pixels are skipped by find_contours so clouds/gaps do not draw fake lines.
    Contour vertices sit on pixel centres (col+0.5, row+0.5) in CRS units.
    """
    if np.ma.isMaskedArray(water_mask):
        arr = np.where(np.ma.getmaskarray(water_mask), np.nan, np.asarray(water_mask.data, dtype=float))
    else:
        arr = np.asarray(water_mask, dtype=float)
    if valid_mask is not None:
        arr = np.where(np.asarray(valid_mask, dtype=bool), arr, np.nan)
    lines = []
    for c in measure.find_contours(arr, level):
        rows, cols = c[:, 0] + 0.5, c[:, 1] + 0.5
        x = transform.c + cols * transform.a + rows * transform.b
        y = transform.f + cols * transform.d + rows * transform.e
        ls = LineString(np.column_stack([x, y]))
        if ls.length >= min_length and not ls.is_empty:
            lines.append(ls)
    return MultiLineString(lines) if lines else MultiLineString()


def _check_projected_crs(crs, label="CRS"):
    if crs is None:
        return None
    from pyproj import CRS as PyprojCRS

    crs_obj = PyprojCRS.from_user_input(crs)
    if crs_obj.is_geographic:
        raise ValueError(f"{label} must be projected in metres (e.g. EPSG:32644), got geographic CRS: {crs}")
    return crs_obj


def make_transects(baseline, spacing=50.0, half_length=500.0, crs=None):
    """Perpendicular transects every `spacing` units along `baseline` (a LineString).

    Each transect is centred on its baseline point and extends `half_length` either side.
    """
    _check_projected_crs(crs, label="Transect CRS")
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError(f"spacing must be finite and > 0, got {spacing!r}")
    if not np.isfinite(half_length) or half_length <= 0:
        raise ValueError(f"half_length must be finite and > 0, got {half_length!r}")
    if baseline is None or baseline.is_empty or baseline.length <= 0:
        raise ValueError("baseline must be a non-empty LineString with length > 0")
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
    if not rows:
        raise ValueError("baseline produced no valid transects")
    return gpd.GeoDataFrame(rows, geometry="geometry", crs=crs)


def _iter_atomic_geoms(geom):
    if geom is None or geom.is_empty:
        return
    if hasattr(geom, "geoms"):
        for g in geom.geoms:
            yield from _iter_atomic_geoms(g)
    else:
        yield geom


def transect_intersections(transects, shorelines):
    """Signed offset (m) of each shoreline from the transect origin, per year.

    shorelines: dict {year: geometry}. Returns a DataFrame with columns
    transect_id, year, offset (NaN if the transect misses that shoreline).
    Where a transect crosses a shoreline several times, the crossing nearest the origin is used.
    """
    import pandas as pd

    out = []
    for _, t in transects.iterrows():
        origin = Point(t.origin_x, t.origin_y)
        for year in sorted(shorelines):
            geom = shorelines[year]
            offset = np.nan
            if geom is not None and not geom.is_empty:
                hit = t.geometry.intersection(geom)
                if not hit.is_empty:
                    coords = []
                    for g in _iter_atomic_geoms(hit):
                        if g.geom_type == "Point":
                            coords.append((g.x, g.y))
                        elif g.geom_type in ("LineString", "LinearRing"):
                            pt = g.interpolate(g.project(origin))
                            coords.append((pt.x, pt.y))
                        else:
                            coords.extend(shapely.get_coordinates(g).tolist())
                    if coords:
                        cx, cy = min(coords, key=lambda c: origin.distance(Point(c)))
                        offset = (cx - t.origin_x) * t.nx + (cy - t.origin_y) * t.ny
            out.append({"transect_id": t.transect_id, "year": year, "offset": offset})
    return pd.DataFrame(out, columns=["transect_id", "year", "offset"])


def compute_rates(transects, intersections):
    """EPR and linear-regression rate (m/yr) per transect. Returns a GeoDataFrame."""
    import pandas as pd

    if intersections.empty:
        out = transects.copy()
        out["n_years"] = 0
        out["epr"] = np.nan
        out["lrr"] = np.nan
        return out

    rows = []
    for tid, grp in intersections.groupby("transect_id"):
        g = grp.dropna(subset=["offset"]).sort_values("year")
        n = len(g)
        epr = lrr = np.nan
        if n >= 2:
            years = g.year.to_numpy(float)
            offs = g.offset.to_numpy(float)
            if years[-1] != years[0]:
                epr = (offs[-1] - offs[0]) / (years[-1] - years[0])
                lrr = np.polyfit(years, offs, 1)[0]
        rows.append({"transect_id": tid, "n_years": n, "epr": epr, "lrr": lrr})
    stats = pd.DataFrame(rows, columns=["transect_id", "n_years", "epr", "lrr"])
    out = transects.merge(stats, on="transect_id", how="left")
    out["n_years"] = out["n_years"].fillna(0).astype(int)
    return out


def shoreline_change(water_masks, baseline, spacing=50.0, half_length=500.0):
    """Convenience driver.

    water_masks: {year: (mask_array, rasterio_transform, crs[, valid_mask])}.
    All years and baseline must share one projected (non-geographic) CRS.
    Returns the transect GeoDataFrame with epr, lrr and n_years columns.
    """
    from shapely.ops import unary_union

    base_crs = getattr(baseline, "crs", None)
    base_crs_obj = _check_projected_crs(base_crs, label="Baseline CRS")
    if hasattr(baseline, "geometry"):
        geoms = [g for g in baseline.geometry if g is not None and not g.is_empty]
        base_geom = unary_union(geoms) if geoms else LineString()
    else:
        base_geom = baseline

    shorelines, crs, ref_crs_obj, first_year = {}, None, None, None
    for year, item in water_masks.items():
        if len(item) == 3:
            mask, tr, c = item
            valid = None
        elif len(item) == 4:
            mask, tr, c, valid = item
        else:
            raise ValueError(f"Year {year}: expected 3 or 4 items (mask, transform, crs[, valid]), got {len(item)}")
        c_obj = _check_projected_crs(c, label=f"Year {year} CRS")
        if first_year is None:
            first_year, crs, ref_crs_obj = year, c, c_obj
        elif c_obj != ref_crs_obj:
            raise ValueError(f"Year {year} CRS ({c!r}) does not match {first_year} CRS ({crs!r})")
        shorelines[year] = extract_shoreline(mask, tr, valid_mask=valid)

    if base_crs_obj is not None and ref_crs_obj is not None and base_crs_obj != ref_crs_obj:
        raise ValueError(f"Baseline CRS ({base_crs!r}) does not match raster CRS ({crs!r})")
    transects = make_transects(base_geom, spacing, half_length, crs=crs or base_crs)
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
