"""Mangrove extent, yearly change (loss/gain/net), and per-patch NDVI health.

Pipeline:
  1. load_s2_raster(path) -> (bands_dict, transform, crs)
  2. compute_water_mask(mndwi, ...) -> Otsu water mask reusing gee_composites.otsu_threshold
  3. make_coastal_strip(water_mask, transform, crs, width_m) -> coastal buffer mask
  4. extract_mangrove_mask(ndvi, mndwi, coastal_strip, ...) -> boolean mangrove mask
  5. compare_masks(...) / patch_stats(...) / analyze_mangroves(...) -> ha, loss, gain, net, patch NDVI
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyproj
import rasterio
from rasterio import features
from scipy import ndimage
from scipy.ndimage import distance_transform_edt
from skimage import measure

try:
    from src.gee_composites import EXPORT_BANDS, RAW_BANDS, otsu_threshold
except ImportError:
    from gee_composites import EXPORT_BANDS, RAW_BANDS, otsu_threshold

DEFAULT_NDVI_THRESHOLD = 0.35
DEFAULT_STRIP_WIDTH_M = 2000.0
LEGACY_RAW_BANDS = ("B3", "B4", "B8", "B11")


@dataclass
class MangroveAnalysis:
    """Yearly mangrove metrics, start-to-end summary, per-patch stats, and masks."""

    yearly: pd.DataFrame
    summary: dict
    patches: pd.DataFrame
    patch_trends: pd.DataFrame
    masks: dict
    patch_labels: np.ndarray


def _parse_crs(crs):
    return pyproj.CRS.from_user_input(crs) if crs is not None else None


def _unit_scale_m(crs):
    crs_obj = _parse_crs(crs)
    if crs_obj is None:
        return 1.0
    if crs_obj.is_geographic:
        raise ValueError("Raster CRS must be projected in metres (e.g. EPSG:32644), not geographic.")
    return float(crs_obj.axis_info[0].unit_conversion_factor) if crs_obj.axis_info else 1.0


def _pixel_area_ha(transform, crs=None):
    scale = _unit_scale_m(crs)
    area_m2 = abs(transform.a * transform.e - transform.b * transform.d) * (scale ** 2)
    return float(area_m2 / 10_000.0)


def _pixel_size_m(transform, crs=None):
    scale = _unit_scale_m(crs)
    dx = float(np.hypot(transform.a, transform.d) * scale)
    dy = float(np.hypot(transform.b, transform.e) * scale)
    return dy, dx


def _norm_diff(a, b):
    denom = a + b
    out = np.full(a.shape, np.nan, dtype=np.float32)
    ok = np.isfinite(a) & np.isfinite(b) & (denom != 0)
    out[ok] = (a[ok] - b[ok]) / denom[ok]
    return out


def load_s2_raster(path):
    """Load a Sentinel-2 GeoTIFF exported by gee_composites (or 4/5-band raw reflectance).

    Returns (bands_dict, transform, crs) with float32 NDVI/NDWI/MNDWI and boolean 'valid'.
    """
    with rasterio.open(path) as src:
        names = [d.strip() if d else "" for d in (src.descriptions or ())]
        if any(n in ("NDVI", "MNDWI", "B8") for n in names):
            band_map = {n: i for i, n in enumerate(names, start=1) if n}
        elif src.count == len(EXPORT_BANDS):
            band_map = {n: i for i, n in enumerate(EXPORT_BANDS, start=1)}
        elif src.count == len(RAW_BANDS):
            band_map = {n: i for i, n in enumerate(RAW_BANDS, start=1)}
        elif src.count == len(LEGACY_RAW_BANDS):
            band_map = {n: i for i, n in enumerate(LEGACY_RAW_BANDS, start=1)}
        else:
            raise ValueError(
                f"{path}: cannot infer bands from count={src.count} and descriptions={src.descriptions}"
            )

        bands = {}
        nodata = src.nodata
        for name, idx in band_map.items():
            arr = src.read(idx).astype(np.float32)
            if nodata is not None and not np.isnan(nodata):
                arr[arr == nodata] = np.nan
            bands[name] = arr
        transform, crs = src.transform, src.crs

    if "NDVI" not in bands and {"B8", "B4"}.issubset(bands):
        bands["NDVI"] = _norm_diff(bands["B8"], bands["B4"])
    if "NDWI" not in bands and {"B3", "B8"}.issubset(bands):
        bands["NDWI"] = _norm_diff(bands["B3"], bands["B8"])
    if "MNDWI" not in bands and {"B3", "B11"}.issubset(bands):
        bands["MNDWI"] = _norm_diff(bands["B3"], bands["B11"])
    if "NDVI" not in bands or "MNDWI" not in bands:
        raise ValueError(f"{path}: raster must provide NDVI and MNDWI (or B3/B4/B8/B11)")

    bands["valid"] = np.isfinite(bands["NDVI"]) & np.isfinite(bands["MNDWI"])
    return bands, transform, crs


def _shared_otsu_threshold(mndwi_valid_pairs, bins=256):
    """Single Otsu threshold pooled across all years' finite MNDWI values."""
    mins, maxs = [], []
    for mndwi, valid in mndwi_valid_pairs:
        vals = mndwi[np.asarray(valid, dtype=bool) & np.isfinite(mndwi)]
        if vals.size:
            mins.append(float(vals.min()))
            maxs.append(float(vals.max()))
    if not mins:
        raise ValueError("No valid MNDWI pixels for shared Otsu thresholding")
    vmin, vmax = min(mins), max(maxs)
    if vmin == vmax:
        return vmin
    total_counts = np.zeros(bins, dtype=np.int64)
    edges = None
    for mndwi, valid in mndwi_valid_pairs:
        vals = mndwi[np.asarray(valid, dtype=bool) & np.isfinite(mndwi)]
        if vals.size:
            c, e = np.histogram(vals, bins=bins, range=(vmin, vmax))
            total_counts += c
            edges = e
    centers = 0.5 * (edges[:-1] + edges[1:])
    return float(otsu_threshold(total_counts.tolist(), centers.tolist()))


def compute_water_mask(mndwi, valid=None, threshold=None, bins=256):
    """Threshold MNDWI (Otsu via gee_composites when threshold is None). Returns (mask, threshold)."""
    valid_mask = np.isfinite(mndwi) if valid is None else (np.asarray(valid, dtype=bool) & np.isfinite(mndwi))
    if threshold is None:
        vals = mndwi[valid_mask]
        if vals.size == 0:
            raise ValueError("No valid MNDWI pixels for Otsu thresholding")
        vmin, vmax = float(vals.min()), float(vals.max())
        if vmin == vmax:
            threshold = vmin
        else:
            counts, edges = np.histogram(vals, bins=bins)
            centers = 0.5 * (edges[:-1] + edges[1:])
            threshold = otsu_threshold(counts.tolist(), centers.tolist())
    thr = float(threshold)
    return valid_mask & (mndwi > thr), thr


def _rasterize_geoms(geoms, shape, transform):
    pairs = [(g, 1) for g in geoms if g is not None and not g.is_empty]
    if not pairs:
        return np.zeros(shape, dtype=bool)
    return features.rasterize(pairs, out_shape=shape, transform=transform,
                              fill=0, dtype="uint8").astype(bool)


def _check_geom_crs(geom_crs, raster_crs, label="geometry"):
    if geom_crs is None:
        return
    if raster_crs is not None:
        if _parse_crs(geom_crs) != _parse_crs(raster_crs):
            raise ValueError(f"{label} CRS ({geom_crs}) does not match raster CRS ({raster_crs})")
    else:
        _unit_scale_m(geom_crs)


def make_coastal_strip(water_mask, transform, crs=None, width_m=DEFAULT_STRIP_WIDTH_M,
                       shoreline=None, exclude_water=True):
    """Boolean mask within `width_m` metres of water (or a supplied shoreline geometry)."""
    unit_m = _unit_scale_m(crs)
    water = np.asarray(water_mask, dtype=bool)
    if shoreline is not None:
        _check_geom_crs(getattr(shoreline, "crs", None), crs, label="shoreline")
        buf_dist = width_m / unit_m
        if hasattr(shoreline, "geometry"):
            geoms = [g.buffer(buf_dist) for g in shoreline.geometry if g is not None and not g.is_empty]
        elif hasattr(shoreline, "geom_type"):
            geoms = [] if shoreline.is_empty else [shoreline.buffer(buf_dist)]
        else:
            raise TypeError(f"Unsupported shoreline type: {type(shoreline).__name__}")
        strip = _rasterize_geoms(geoms, water.shape, transform)
    elif not np.any(water):
        return np.zeros_like(water, dtype=bool)
    else:
        dy, dx = _pixel_size_m(transform, crs)
        strip = distance_transform_edt(~water, sampling=(dy, dx)) <= width_m
    return (strip & ~water) if exclude_water else strip


def _coerce_strip(coastal_strip, ref_water, transform, crs, width_m):
    if coastal_strip is None:
        # Keep the inland limit anchored to baseline water while still permitting seaward accretion.
        return make_coastal_strip(ref_water, transform, crs=crs, width_m=width_m, exclude_water=False)
    if hasattr(coastal_strip, "geometry"):
        _check_geom_crs(getattr(coastal_strip, "crs", None), crs, label="coastal_strip")
        return _rasterize_geoms(coastal_strip.geometry, ref_water.shape, transform)
    if hasattr(coastal_strip, "geom_type"):
        return _rasterize_geoms([coastal_strip], ref_water.shape, transform)
    arr = np.asarray(coastal_strip, dtype=bool)
    if arr.shape != ref_water.shape:
        raise ValueError(f"coastal_strip shape {arr.shape} != raster shape {ref_water.shape}")
    return arr


def extract_mangrove_mask(ndvi, mndwi, coastal_strip, valid=None, water_mask=None,
                          ndvi_threshold=DEFAULT_NDVI_THRESHOLD, mndwi_threshold=None):
    """Identify mangrove pixels as vegetated non-water inside `coastal_strip`."""
    valid_mask = np.isfinite(ndvi) & np.isfinite(mndwi)
    if valid is not None:
        valid_mask &= np.asarray(valid, dtype=bool)
    if water_mask is None:
        water_mask, _ = compute_water_mask(mndwi, valid=valid_mask, threshold=mndwi_threshold)
    strip = np.asarray(coastal_strip, dtype=bool)
    return valid_mask & strip & (~np.asarray(water_mask, dtype=bool)) & (ndvi >= ndvi_threshold)


def mangrove_area_ha(mask, transform, crs=None):
    """Total area in hectares of truthy pixels in `mask`."""
    return float(np.count_nonzero(mask) * _pixel_area_ha(transform, crs))


def compare_masks(mask_before, mask_after, transform, crs=None, valid_before=None, valid_after=None):
    """Compute area_before_ha, area_after_ha, loss_ha, gain_ha, net_change_ha, persisting_ha.

    All counts are restricted to the mutually valid pixel mask `both` so
    `area_after_ha - area_before_ha == gain_ha - loss_ha == net_change_ha`.
    """
    px_ha = _pixel_area_ha(transform, crs)
    mb = np.asarray(mask_before, dtype=bool)
    ma = np.asarray(mask_after, dtype=bool)
    if mb.shape != ma.shape:
        raise ValueError(f"mask_before shape {mb.shape} != mask_after shape {ma.shape}")
    both = np.ones_like(mb, dtype=bool)
    if valid_before is not None:
        vb = np.asarray(valid_before, dtype=bool)
        if vb.shape != mb.shape:
            raise ValueError(f"valid_before shape {vb.shape} != mask shape {mb.shape}")
        both &= vb
    if valid_after is not None:
        va = np.asarray(valid_after, dtype=bool)
        if va.shape != mb.shape:
            raise ValueError(f"valid_after shape {va.shape} != mask shape {mb.shape}")
        both &= va
    mb_v = mb & both
    ma_v = ma & both
    loss = int(np.count_nonzero(mb_v & ~ma_v))
    gain = int(np.count_nonzero(~mb_v & ma_v))
    persisting = int(np.count_nonzero(mb_v & ma_v))
    return {
        "area_before_ha": float(np.count_nonzero(mb_v) * px_ha),
        "area_after_ha": float(np.count_nonzero(ma_v) * px_ha),
        "loss_ha": float(loss * px_ha),
        "gain_ha": float(gain * px_ha),
        "net_change_ha": float((gain - loss) * px_ha),
        "persisting_ha": float(persisting * px_ha),
    }


def label_patches(mask, min_pixels=1, connectivity=2):
    """Label 2D connected mangrove patches (1..N), dropping patches smaller than `min_pixels`."""
    labels = measure.label(np.asarray(mask, dtype=bool), connectivity=connectivity)
    if min_pixels <= 1 or labels.max() == 0:
        return labels
    counts = np.bincount(labels.ravel())
    keep = counts >= min_pixels
    keep[0] = False
    remap = np.zeros_like(counts, dtype=labels.dtype)
    remap[keep] = np.arange(1, int(keep.sum()) + 1, dtype=labels.dtype)
    return remap[labels]


def patch_stats(ndvi, mask, transform, crs=None, patch_labels=None, min_pixels=1):
    """Per-patch pixel count, area (ha), mean NDVI, and CRS centroid."""
    cols = ["patch_id", "pixel_count", "area_ha", "mean_ndvi", "centroid_x", "centroid_y"]
    if patch_labels is None:
        patch_labels = label_patches(mask, min_pixels=min_pixels)
    max_id = int(patch_labels.max())
    if max_id == 0:
        return pd.DataFrame(columns=cols)

    px_ha = _pixel_area_ha(transform, crs)
    fp_r, fp_c = np.nonzero(patch_labels > 0)
    fp_ids = patch_labels[fp_r, fp_c]
    fp_cnt = np.bincount(fp_ids, minlength=max_id + 1)[1:]
    valid_fp = fp_cnt > 0
    mean_r = np.zeros(max_id, dtype=float)
    mean_c = np.zeros(max_id, dtype=float)
    mean_r[valid_fp] = np.bincount(fp_ids, weights=fp_r + 0.5, minlength=max_id + 1)[1:][valid_fp] / fp_cnt[valid_fp]
    mean_c[valid_fp] = np.bincount(fp_ids, weights=fp_c + 0.5, minlength=max_id + 1)[1:][valid_fp] / fp_cnt[valid_fp]
    cx = transform.c + mean_c * transform.a + mean_r * transform.b
    cy = transform.f + mean_c * transform.d + mean_r * transform.e

    active = np.asarray(mask, dtype=bool) & (patch_labels > 0)
    px_cnt = np.bincount(patch_labels[active], minlength=max_id + 1)[1:]
    valid_ndvi = active & np.isfinite(ndvi)
    ndvi_cnt = np.bincount(patch_labels[valid_ndvi], minlength=max_id + 1)[1:]
    ndvi_sum = np.bincount(patch_labels[valid_ndvi], weights=ndvi[valid_ndvi], minlength=max_id + 1)[1:]
    mean_ndvi = np.where(ndvi_cnt > 0, ndvi_sum / np.where(ndvi_cnt > 0, ndvi_cnt, 1), np.nan)

    df = pd.DataFrame({
        "patch_id": np.arange(1, max_id + 1, dtype=int),
        "pixel_count": px_cnt.astype(int),
        "area_ha": px_cnt * px_ha,
        "mean_ndvi": mean_ndvi,
        "centroid_x": cx,
        "centroid_y": cy,
    })
    return df[valid_fp].reset_index(drop=True)


def _summarize_patch_trends(patches_df):
    cols = ["patch_id", "centroid_x", "centroid_y", "area_start_ha", "area_end_ha",
            "net_area_change_ha", "mean_ndvi_overall", "ndvi_slope_yr"]
    if patches_df.empty:
        return pd.DataFrame(columns=cols)
    rows = []
    for pid, grp in patches_df.groupby("patch_id"):
        g = grp.sort_values("year")
        ok = g.dropna(subset=["mean_ndvi"])
        slope = float(np.polyfit(ok.year.to_numpy(float), ok.mean_ndvi.to_numpy(float), 1)[0]) if len(ok) >= 2 else np.nan
        a0, a1 = float(g.area_ha.iloc[0]), float(g.area_ha.iloc[-1])
        rows.append({
            "patch_id": int(pid),
            "centroid_x": float(g.centroid_x.iloc[0]),
            "centroid_y": float(g.centroid_y.iloc[0]),
            "area_start_ha": a0,
            "area_end_ha": a1,
            "net_area_change_ha": a1 - a0,
            "mean_ndvi_overall": float(ok.mean_ndvi.mean()) if len(ok) else np.nan,
            "ndvi_slope_yr": slope,
        })
    return pd.DataFrame(rows)


def water_distance_m(water_mask, transform, crs=None):
    """Distance in metres from each pixel to the nearest water pixel (0 on water)."""
    dy, dx = _pixel_size_m(transform, crs)
    return distance_transform_edt(~np.asarray(water_mask, dtype=bool), sampling=(dy, dx)).astype(np.float32)


def extract_mangrove_mask_tuned(ndvi, mndwi, coastal_strip, valid=None, water_mask=None,
                                ndvi_threshold=DEFAULT_NDVI_THRESHOLD, ndmi=None, ndmi_threshold=None,
                                water_distance=None, dist_max_m=None, open_iter=0, min_patch_pixels=1):
    """Default NDVI mask plus optional NDMI floor, water-distance cap, opening and patch-size filter.

    All extra constraints default to off, so with defaults this equals extract_mangrove_mask.
    Opening and patch filtering are applied to this year's mask only (not the multi-year union).
    """
    base = extract_mangrove_mask(ndvi, mndwi, coastal_strip, valid=valid, water_mask=water_mask,
                                 ndvi_threshold=ndvi_threshold)
    if ndmi_threshold is not None:
        if ndmi is None:
            raise ValueError("ndmi_threshold given but ndmi array not supplied")
        base &= np.isfinite(ndmi) & (ndmi >= ndmi_threshold)
    if dist_max_m is not None:
        if water_distance is None:
            raise ValueError("dist_max_m given but water_distance array not supplied")
        base &= water_distance <= dist_max_m
    if open_iter > 0:
        base = ndimage.binary_opening(base, structure=np.ones((3, 3), dtype=bool), iterations=open_iter)
    if min_patch_pixels > 1:
        base = label_patches(base, min_pixels=min_patch_pixels) > 0
    return base


def analyze_mangroves(rasters, coastal_strip=None, strip_width_m=DEFAULT_STRIP_WIDTH_M,
                      ndvi_threshold=DEFAULT_NDVI_THRESHOLD, mndwi_threshold=None,
                      min_patch_pixels=1, shared_water_threshold=True):
    """Run yearly mangrove masking, area/loss/gain/net change, and per-patch NDVI analysis.

    rasters: dict {year: path | (bands_dict, transform, crs)}. All years must share grid/CRS.
    When `mndwi_threshold is None` and `shared_water_threshold=True`, one pooled Otsu threshold is
    applied across all years to avoid inter-annual threshold drift.
    """
    if not rasters:
        raise ValueError("rasters must contain at least one year")

    years = sorted(rasters)
    loaded, water_masks, water_thrs = {}, {}, {}
    ref_transform = ref_crs = ref_crs_obj = ref_shape = None

    for y in years:
        item = rasters[y]
        bands, tr, crs = load_s2_raster(item) if isinstance(item, (str, Path)) else item
        crs_obj = _parse_crs(crs)
        shape = bands["NDVI"].shape
        if ref_transform is None:
            ref_transform, ref_crs, ref_crs_obj, ref_shape = tr, crs, crs_obj, shape
        elif shape != ref_shape or tr != ref_transform or crs_obj != ref_crs_obj:
            raise ValueError(f"Year {y} grid/transform/CRS does not match {years[0]}")
        valid = bands.get("valid", np.isfinite(bands["NDVI"]) & np.isfinite(bands["MNDWI"]))
        loaded[y] = (bands, valid)

    thr_arg = mndwi_threshold
    if thr_arg is None and shared_water_threshold:
        thr_arg = _shared_otsu_threshold([(loaded[y][0]["MNDWI"], loaded[y][1]) for y in years])

    for y in years:
        wmask, thr = compute_water_mask(loaded[y][0]["MNDWI"], valid=loaded[y][1], threshold=thr_arg)
        water_masks[y] = wmask
        water_thrs[y] = thr

    strip = _coerce_strip(coastal_strip, water_masks[years[0]], ref_transform, ref_crs, strip_width_m)
    masks = {
        y: extract_mangrove_mask(loaded[y][0]["NDVI"], loaded[y][0]["MNDWI"], strip,
                                 valid=loaded[y][1], water_mask=water_masks[y],
                                 ndvi_threshold=ndvi_threshold)
        for y in years
    }

    union_mask = np.logical_or.reduce(list(masks.values()))
    patch_labels = label_patches(union_mask, min_pixels=min_patch_pixels)

    # Cloud-independent comparison: every year counted on the pixels valid in ALL years.
    # The per-pair columns (area_ha, net_change_ha, summary) use each pair's own valid mask,
    # so their year-to-year differences need not equal the sum of net changes.
    common_valid = np.logical_and.reduce([loaded[y][1] for y in years])
    px_ha = _pixel_area_ha(ref_transform, ref_crs)

    yearly_rows, patch_frames = [], []
    for i, y in enumerate(years):
        area = mangrove_area_ha(masks[y], ref_transform, ref_crs)
        area_common = float(np.count_nonzero(masks[y] & common_valid) * px_ha)
        if i == 0:
            loss_c = gain_c = net_c = np.nan
        else:
            cmp_c = compare_masks(masks[years[i - 1]], masks[y], ref_transform, ref_crs,
                                  valid_before=common_valid, valid_after=common_valid)
            loss_c, gain_c, net_c = cmp_c["loss_ha"], cmp_c["gain_ha"], cmp_c["net_change_ha"]
        active = masks[y] & loaded[y][1]
        mean_ndvi = float(loaded[y][0]["NDVI"][active].mean()) if np.any(active) else np.nan
        if i == 0:
            loss_ha = gain_ha = net_ha = np.nan
        else:
            py = years[i - 1]
            cmp = compare_masks(masks[py], masks[y], ref_transform, ref_crs,
                                valid_before=loaded[py][1], valid_after=loaded[y][1])
            loss_ha, gain_ha, net_ha = cmp["loss_ha"], cmp["gain_ha"], cmp["net_change_ha"]
        yearly_rows.append({
            "year": y,
            "area_ha": area,
            "loss_ha": loss_ha,
            "gain_ha": gain_ha,
            "net_change_ha": net_ha,
            "area_common_ha": area_common,
            "loss_common_ha": loss_c,
            "gain_common_ha": gain_c,
            "net_change_common_ha": net_c,
            "mean_ndvi": mean_ndvi,
            "water_threshold": water_thrs[y],
        })
        p_df = patch_stats(loaded[y][0]["NDVI"], masks[y], ref_transform, ref_crs, patch_labels=patch_labels)
        p_df.insert(0, "year", y)
        patch_frames.append(p_df)

    y0, y1 = years[0], years[-1]
    summary = compare_masks(masks[y0], masks[y1], ref_transform, ref_crs,
                            valid_before=loaded[y0][1], valid_after=loaded[y1][1])
    summary["first_year"] = y0
    summary["last_year"] = y1
    summary_common = compare_masks(masks[y0], masks[y1], ref_transform, ref_crs,
                                   valid_before=common_valid, valid_after=common_valid)
    summary["net_change_common_ha"] = summary_common["net_change_ha"]
    summary["area_before_common_ha"] = summary_common["area_before_ha"]
    summary["area_after_common_ha"] = summary_common["area_after_ha"]

    patches_df = pd.concat(patch_frames, ignore_index=True) if patch_frames else pd.DataFrame()
    return MangroveAnalysis(
        yearly=pd.DataFrame(yearly_rows),
        summary=summary,
        patches=patches_df,
        patch_trends=_summarize_patch_trends(patches_df),
        masks=masks,
        patch_labels=patch_labels,
    )


def _synth_bands(ndvi_arr, mndwi_arr):
    b2 = np.full(ndvi_arr.shape, 0.15, dtype=np.float32)
    b8 = np.full(ndvi_arr.shape, 0.4, dtype=np.float32)
    b3 = np.full(ndvi_arr.shape, 0.2, dtype=np.float32)
    b4 = b8 * (1.0 - ndvi_arr) / (1.0 + ndvi_arr)
    b11 = b3 * (1.0 - mndwi_arr) / (1.0 + mndwi_arr)
    ndwi = _norm_diff(b3, b8)
    return {"B2": b2, "B3": b3, "B4": b4, "B8": b8, "B11": b11,
            "NDVI": ndvi_arr.astype(np.float32), "NDWI": ndwi, "MNDWI": mndwi_arr.astype(np.float32)}


if __name__ == "__main__":
    import os
    import tempfile
    from rasterio.transform import Affine

    # Synthetic test: 200x200 grid, 10 m pixels (1 px = 0.01 ha), EPSG:32644.
    # Water at col >= 160; coastal strip = 1000 m from water (cols >= 60).
    # Inland crops at col < 40 (NDVI=0.75) lie outside the strip and must be excluded.
    H, W = 200, 200
    tr = Affine(10.0, 0.0, 600000.0, 0.0, -10.0, 1860000.0)
    crs = "EPSG:32644"

    scenes = {}
    for year in (2020, 2021, 2022):
        ndvi = np.full((H, W), 0.10, dtype=np.float32)
        mndwi = np.full((H, W), -0.15, dtype=np.float32)
        ndvi[:, :40] = 0.75  # inland green vegetation outside 1000 m strip
        mndwi[:, :40] = -0.35
        ndvi[:, 160:] = -0.30  # ocean
        mndwi[:, 160:] = 0.55

        if year == 2020:
            ndvi[20:60, 100:150], mndwi[20:60, 100:150] = 0.70, -0.35    # Patch 1: 20.00 ha
            ndvi[120:160, 100:140], mndwi[120:160, 100:140] = 0.70, -0.35  # Patch 2: 16.00 ha
        elif year == 2021:
            ndvi[20:60, 100:140], mndwi[20:60, 100:140] = 0.70, -0.35    # Patch 1: 16.00 ha (-4 ha eroded)
            ndvi[20:60, 140:150], mndwi[20:60, 140:150] = -0.30, 0.55
            ndvi[120:160, 80:140], mndwi[120:160, 80:140] = 0.50, -0.35  # Patch 2: 24.00 ha (+8 ha gain, NDVI=0.50)
        else:
            ndvi[20:60, 100:140], mndwi[20:60, 100:140] = 0.70, -0.35    # Patch 1: 16.00 ha
            ndvi[20:60, 140:150], mndwi[20:60, 140:150] = -0.30, 0.55
            ndvi[120:150, 80:140], mndwi[120:150, 80:140] = 0.40, -0.35  # Patch 2: 18.00 ha (-6 ha loss, NDVI=0.40)

        scenes[year] = _synth_bands(ndvi, mndwi)

    with tempfile.TemporaryDirectory() as tmp:
        paths = {}
        for year, b in scenes.items():
            p = os.path.join(tmp, f"s2_{year}.tif")
            with rasterio.open(p, "w", driver="GTiff", height=H, width=W,
                               count=len(EXPORT_BANDS), dtype="float32", transform=tr, crs=crs) as dst:
                for idx, name in enumerate(EXPORT_BANDS, start=1):
                    dst.write(b[name], idx)
                    dst.set_band_description(idx, name)
            paths[year] = p

        # Also check legacy 4-band and 5-band raw reflectance loading without band descriptions.
        legacy_bands = ("B3", "B4", "B8", "B11")
        raw4_p = os.path.join(tmp, "raw4_2020.tif")
        with rasterio.open(raw4_p, "w", driver="GTiff", height=H, width=W,
                           count=len(legacy_bands), dtype="float32", transform=tr, crs=crs) as dst:
            for idx, name in enumerate(legacy_bands, start=1):
                dst.write(scenes[2020][name], idx)
        raw4_bands, _, _ = load_s2_raster(raw4_p)
        assert np.allclose(raw4_bands["NDVI"], scenes[2020]["NDVI"], atol=1e-5)
        assert np.allclose(raw4_bands["MNDWI"], scenes[2020]["MNDWI"], atol=1e-5)

        raw_p = os.path.join(tmp, "raw_2020.tif")
        with rasterio.open(raw_p, "w", driver="GTiff", height=H, width=W,
                           count=len(RAW_BANDS), dtype="float32", transform=tr, crs=crs) as dst:
            for idx, name in enumerate(RAW_BANDS, start=1):
                dst.write(scenes[2020][name], idx)
        raw_bands, _, _ = load_s2_raster(raw_p)
        assert np.allclose(raw_bands["NDVI"], scenes[2020]["NDVI"], atol=1e-5)
        assert np.allclose(raw_bands["MNDWI"], scenes[2020]["MNDWI"], atol=1e-5)

        res = analyze_mangroves(paths, strip_width_m=1000.0, ndvi_threshold=0.35)

    yr = res.yearly.set_index("year")
    assert abs(yr.loc[2020, "area_ha"] - 36.0) < 1e-6, yr
    assert abs(yr.loc[2021, "area_ha"] - 40.0) < 1e-6, yr
    assert abs(yr.loc[2021, "loss_ha"] - 4.0) < 1e-6, yr
    assert abs(yr.loc[2021, "gain_ha"] - 8.0) < 1e-6, yr
    assert abs(yr.loc[2021, "net_change_ha"] - 4.0) < 1e-6, yr
    assert abs(yr.loc[2022, "area_ha"] - 34.0) < 1e-6, yr
    assert abs(yr.loc[2022, "loss_ha"] - 6.0) < 1e-6, yr
    assert abs(yr.loc[2022, "gain_ha"] - 0.0) < 1e-6, yr
    assert abs(yr.loc[2022, "net_change_ha"] - (-6.0)) < 1e-6, yr
    assert abs(res.summary["loss_ha"] - 8.0) < 1e-6, res.summary
    assert abs(res.summary["gain_ha"] - 6.0) < 1e-6, res.summary
    assert abs(res.summary["net_change_ha"] - (-2.0)) < 1e-6, res.summary

    tr_df = res.patch_trends.set_index("patch_id")
    assert len(tr_df) == 2, tr_df
    assert abs(tr_df.loc[1, "mean_ndvi_overall"] - 0.70) < 1e-4, tr_df
    assert abs(tr_df.loc[1, "ndvi_slope_yr"] - 0.0) < 1e-4, tr_df
    assert abs(tr_df.loc[2, "ndvi_slope_yr"] - (-0.15)) < 1e-4, tr_df

    print("Yearly summary:")
    print(res.yearly[["year", "area_ha", "loss_ha", "gain_ha", "net_change_ha", "mean_ndvi"]].to_string(index=False))
    print("\nOverall 2020->2022:", res.summary)
    print("\nPer-patch stats:")
    print(res.patches[["year", "patch_id", "area_ha", "mean_ndvi"]].to_string(index=False))
    print("\nPatch trends:")
    print(res.patch_trends[["patch_id", "area_start_ha", "area_end_ha", "net_area_change_ha", "mean_ndvi_overall", "ndvi_slope_yr"]].to_string(index=False))
    print("\nSELF-TEST PASSED")
