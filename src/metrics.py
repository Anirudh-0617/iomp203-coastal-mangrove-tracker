"""Validation metrics for segmentation masks and shoreline positions.

Includes:
  - confusion_matrix(y_true, y_pred, labels=None, valid=None)
  - classification_metrics(y_true, y_pred, labels=None, class_names=None, valid=None)
  - iou_per_class(...) / f1_per_class(...)
  - shoreline_error(pred, ref, sample_spacing=5.0, crs=None) -> distances in metres (projected CRS)
  - transect_shoreline_error(pred, ref, baseline, ...) -> DSAS-style transect error via shoreline.py
"""

import numpy as np
import pandas as pd
import pyproj
import shapely
from shapely.ops import unary_union

try:
    from src.shoreline import make_transects, transect_intersections
except ImportError:
    from shoreline import make_transects, transect_intersections


def _resolve_labels(yt, yp, labels):
    if labels is not None:
        return list(labels)
    if yt.dtype == bool and yp.dtype == bool:
        return [0, 1]
    return np.unique(np.concatenate([yt, yp])).tolist()


def _prepare_arrays(y_true, y_pred, valid=None):
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    if yt.shape != yp.shape:
        raise ValueError(f"y_true shape {yt.shape} != y_pred shape {yp.shape}")
    if valid is not None:
        v = np.asarray(valid, dtype=bool)
        if v.shape != yt.shape:
            raise ValueError(f"valid shape {v.shape} != y_true shape {yt.shape}")
        yt, yp = yt[v], yp[v]
    else:
        yt, yp = yt.ravel(), yp.ravel()
    return yt, yp


def confusion_matrix(y_true, y_pred, labels=None, valid=None):
    """Confusion matrix (rows = true, cols = pred) for integer or boolean arrays."""
    yt, yp = _prepare_arrays(y_true, y_pred, valid=valid)
    lbls = _resolve_labels(yt, yp, labels)
    k = len(lbls)
    if k == 0:
        return np.zeros((0, 0), dtype=np.int64)

    yt_i = yt.astype(np.int64, copy=False) if yt.dtype == bool else yt
    yp_i = yp.astype(np.int64, copy=False) if yp.dtype == bool else yp
    lbl_arr = np.asarray(lbls)
    order = np.argsort(lbl_arr)
    sorted_lbls = lbl_arr[order]

    ti_s = np.searchsorted(sorted_lbls, yt_i)
    pi_s = np.searchsorted(sorted_lbls, yp_i)
    ok = (
        (ti_s < k) & (pi_s < k)
        & (sorted_lbls[np.minimum(ti_s, k - 1)] == yt_i)
        & (sorted_lbls[np.minimum(pi_s, k - 1)] == yp_i)
    )
    ti = order[ti_s[ok]]
    pi = order[pi_s[ok]]
    return np.bincount(ti * k + pi, minlength=k * k).reshape(k, k).astype(np.int64)


def _metrics_from_cm(cm, labels, class_names=None):
    tp = np.diag(cm).astype(float)
    support = cm.sum(axis=1).astype(float)
    pred_sum = cm.sum(axis=0).astype(float)
    fp = pred_sum - tp
    fn = support - tp
    union = tp + fp + fn
    f1_den = 2.0 * tp + fp + fn

    iou = np.where(union > 0, tp / np.where(union > 0, union, 1.0), np.nan)
    precision = np.where(pred_sum > 0, tp / np.where(pred_sum > 0, pred_sum, 1.0), np.nan)
    recall = np.where(support > 0, tp / np.where(support > 0, support, 1.0), np.nan)
    f1 = np.where(f1_den > 0, 2.0 * tp / np.where(f1_den > 0, f1_den, 1.0), np.nan)

    if class_names is None:
        names = [str(l) for l in labels]
    elif isinstance(class_names, dict):
        names = [str(class_names.get(l, l)) for l in labels]
    elif len(class_names) == len(labels):
        names = [str(n) for n in class_names]
    else:
        raise ValueError(f"class_names length {len(class_names)} != labels length {len(labels)}")
    return pd.DataFrame({
        "class_id": labels,
        "class_name": names,
        "support": support.astype(np.int64),
        "tp": tp.astype(np.int64),
        "fp": fp.astype(np.int64),
        "fn": fn.astype(np.int64),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou,
    })


def _nanmean(vals):
    arr = np.asarray(vals, dtype=float)
    ok = np.isfinite(arr)
    return float(arr[ok].mean()) if np.any(ok) else np.nan


def classification_metrics(y_true, y_pred, labels=None, class_names=None, valid=None):
    """Compute per-class IoU, F1, precision, recall, confusion matrix, and aggregate scores."""
    yt, yp = _prepare_arrays(y_true, y_pred, valid=valid)
    lbls = _resolve_labels(yt, yp, labels)
    cm = confusion_matrix(yt, yp, labels=lbls)
    per_class = _metrics_from_cm(cm, lbls, class_names=class_names)
    total = int(cm.sum())
    acc = float(np.trace(cm) / total) if total > 0 else np.nan
    return {
        "per_class": per_class,
        "confusion_matrix": pd.DataFrame(
            cm,
            index=pd.Index(per_class["class_name"], name="true"),
            columns=pd.Index(per_class["class_name"], name="pred"),
        ),
        "confusion_array": cm,
        "mean_iou": _nanmean(per_class["iou"]),
        "macro_f1": _nanmean(per_class["f1"]),
        "overall_accuracy": acc,
    }


def iou_per_class(y_true, y_pred, labels=None, valid=None):
    """Dict {class_label: IoU}."""
    df = classification_metrics(y_true, y_pred, labels=labels, valid=valid)["per_class"]
    return {row.class_id: float(row.iou) for row in df.itertuples()}


def f1_per_class(y_true, y_pred, labels=None, valid=None):
    """Dict {class_label: F1}."""
    df = classification_metrics(y_true, y_pred, labels=labels, valid=valid)["per_class"]
    return {row.class_id: float(row.f1) for row in df.itertuples()}


def _extract_geom_and_crs(obj):
    obj_crs = getattr(obj, "crs", None)
    if hasattr(obj, "geometry"):
        geoms = [g for g in obj.geometry if g is not None and not g.is_empty]
        geom = unary_union(geoms) if geoms else shapely.MultiLineString()
    else:
        geom = obj
    return geom, obj_crs


def _projected_unit_m(crs):
    """Metres per CRS axis unit (e.g. 1.0 for UTM, 0.3048006 for US survey foot)."""
    crs_obj = pyproj.CRS.from_user_input(crs)
    if crs_obj.is_geographic:
        raise ValueError(f"Shoreline CRS must be projected in metres, got geographic CRS: {crs}")
    return float(crs_obj.axis_info[0].unit_conversion_factor)


def _resolve_crs(pred_crs, ref_crs, crs=None, base_crs=None):
    crss = [
        (name, pyproj.CRS.from_user_input(val))
        for name, val in (("pred", pred_crs), ("ref", ref_crs), ("baseline", base_crs), ("crs", crs))
        if val is not None
    ]
    for name, c in crss:
        if c.is_geographic:
            raise ValueError(f"Shoreline CRS ({name}) must be projected in metres, got geographic CRS: {c}")
    if len(crss) > 1:
        ref_name, first = crss[0]
        for name, c in crss[1:]:
            if c != first:
                raise ValueError(f"{name} CRS ({c}) does not match {ref_name} CRS ({first})")
    if not crss:
        # Spacing args are metres; without a CRS their meaning is unknown, so refuse to guess.
        raise ValueError("A projected CRS (in metres or with a known unit) is required; pass crs= or use CRS-tagged inputs")
    return _projected_unit_m(crss[0][1])


def _iter_lines(geom):
    if geom is None or geom.is_empty:
        return
    if geom.geom_type in ("LineString", "LinearRing"):
        if geom.length > 0:
            yield shapely.LineString(geom) if geom.geom_type == "LinearRing" else geom
    elif hasattr(geom, "geoms"):
        for g in geom.geoms:
            yield from _iter_lines(g)


def _line_geometry(geom, label="Shoreline"):
    lines = list(_iter_lines(geom))
    if not lines:
        raise ValueError(f"{label} geometry has no non-empty line segments")
    line_geom = lines[0] if len(lines) == 1 else shapely.MultiLineString(lines)
    return line_geom, lines


def _sample_line_points(lines, spacing):
    pts = []
    for line in lines:
        n = max(int(np.ceil(line.length / spacing)), 1)
        dists = np.linspace(0.0, line.length, n + 1)
        pts.append(shapely.line_interpolate_point(line, dists))
    return np.concatenate(pts)


def shoreline_error(pred, ref, sample_spacing=5.0, crs=None):
    """Distance error (m) between predicted and reference shoreline geometries in a projected CRS.

    `sample_spacing` is in metres; it is converted to CRS units using the CRS unit factor.
    Samples points every `sample_spacing` metres along both lines and measures nearest
    point-to-line distances in both directions plus Hausdorff distance.
    """
    if sample_spacing <= 0:
        raise ValueError("sample_spacing must be positive")
    pred_geom, pred_crs = _extract_geom_and_crs(pred)
    ref_geom, ref_crs = _extract_geom_and_crs(ref)
    unit_m = _resolve_crs(pred_crs, ref_crs, crs=crs)

    pred_line_geom, pred_lines = _line_geometry(pred_geom, "Predicted shoreline")
    ref_line_geom, ref_lines = _line_geometry(ref_geom, "Reference shoreline")
    spacing_crs = sample_spacing / unit_m
    pred_pts = _sample_line_points(pred_lines, spacing_crs)
    ref_pts = _sample_line_points(ref_lines, spacing_crs)
    d_pred = shapely.distance(pred_pts, ref_line_geom) * unit_m
    d_ref = shapely.distance(ref_pts, pred_line_geom) * unit_m
    d_all = np.concatenate([d_pred, d_ref])

    return {
        "mae_m": float(np.mean(d_all)),
        "rmse_m": float(np.sqrt(np.mean(d_all ** 2))),
        "median_m": float(np.median(d_all)),
        "p95_m": float(np.percentile(d_all, 95)),
        "max_m": float(np.max(d_all)),
        "hausdorff_m": float(pred_line_geom.hausdorff_distance(ref_line_geom) * unit_m),
        "pred_to_ref_mae_m": float(np.mean(d_pred)),
        "pred_to_ref_rmse_m": float(np.sqrt(np.mean(d_pred ** 2))),
        "ref_to_pred_mae_m": float(np.mean(d_ref)),
        "ref_to_pred_rmse_m": float(np.sqrt(np.mean(d_ref ** 2))),
        "n_pred_points": int(len(d_pred)),
        "n_ref_points": int(len(d_ref)),
    }


def transect_shoreline_error(pred, ref, baseline, spacing=50.0, half_length=500.0, crs=None):
    """Shoreline error (m) measured along perpendicular transects via src/shoreline.py."""
    if spacing <= 0:
        raise ValueError("spacing must be positive")
    if half_length <= 0:
        raise ValueError("half_length must be positive")
    pred_geom, pred_crs = _extract_geom_and_crs(pred)
    ref_geom, ref_crs = _extract_geom_and_crs(ref)
    base_geom, base_crs = _extract_geom_and_crs(baseline)
    unit_m = _resolve_crs(pred_crs, ref_crs, crs=crs, base_crs=base_crs)

    pred_line_geom, _ = _line_geometry(pred_geom, "Predicted shoreline")
    ref_line_geom, _ = _line_geometry(ref_geom, "Reference shoreline")
    base_line_geom, _ = _line_geometry(base_geom, "Baseline")

    transects = make_transects(base_line_geom, spacing=spacing / unit_m, half_length=half_length / unit_m)
    inter = transect_intersections(transects, {"pred": pred_line_geom, "ref": ref_line_geom})
    piv = inter.pivot(index="transect_id", columns="year", values="offset").dropna()
    if piv.empty:
        raise ValueError("No transects intersect both predicted and reference shorelines")
    diff = (piv["pred"] - piv["ref"]).to_numpy(float) * unit_m
    abs_d = np.abs(diff)
    return {
        "bias_m": float(np.mean(diff)),
        "mae_m": float(np.mean(abs_d)),
        "rmse_m": float(np.sqrt(np.mean(diff ** 2))),
        "max_m": float(np.max(abs_d)),
        "n_matched": int(len(diff)),
    }


if __name__ == "__main__":
    import geopandas as gpd
    from shapely.geometry import LineString, MultiLineString

    # 1. Exact 3-class segmentation check.
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2, 2])
    y_pred = np.array([0, 0, 1, 0, 1, 1, 2, 2, 2, 0])
    rep = classification_metrics(
        y_true, y_pred, labels=[0, 1, 2],
        class_names={0: "other", 1: "water", 2: "mangrove"},
    )
    expected_cm = np.array([[3, 1, 0], [0, 2, 1], [1, 0, 2]])
    assert np.array_equal(rep["confusion_array"], expected_cm), rep["confusion_array"]
    assert abs(rep["overall_accuracy"] - 0.7) < 1e-12
    assert abs(rep["mean_iou"] - (0.6 + 0.5 + 0.5) / 3.0) < 1e-12
    assert abs(rep["macro_f1"] - 25.0 / 36.0) < 1e-12

    ious = iou_per_class(y_true, y_pred, labels=[0, 1, 2])
    f1s = f1_per_class(y_true, y_pred, labels=[0, 1, 2])
    assert abs(ious[0] - 0.6) < 1e-12 and abs(ious[1] - 0.5) < 1e-12 and abs(ious[2] - 0.5) < 1e-12
    assert abs(f1s[0] - 0.75) < 1e-12 and abs(f1s[1] - 2.0 / 3.0) < 1e-12 and abs(f1s[2] - 2.0 / 3.0) < 1e-12

    # 2. Binary bool mask check with cloud-masked invalid pixels ignored.
    b_true = np.array([[1, 1, 1, 1], [1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 1, 1]], dtype=bool)
    b_pred = np.array([[1, 1, 1, 1], [0, 1, 1, 0], [0, 0, 0, 0], [0, 0, 0, 1]], dtype=bool)
    valid = np.ones((4, 4), dtype=bool)
    valid[3, 2:] = False  # drops 1 FN and 1 TP -> remaining tp=4, fp=2, fn=1, tn=7
    b_iou = iou_per_class(b_true, b_pred, valid=valid)
    b_f1 = f1_per_class(b_true, b_pred, valid=valid)
    assert abs(b_iou[1] - 4.0 / 7.0) < 1e-12, b_iou
    assert abs(b_f1[1] - 8.0 / 11.0) < 1e-12, b_f1

    # 3. Parallel shoreline shift by exactly 12.5 m in EPSG:32644.
    ref_line = LineString([(600000.0, 1860000.0), (600000.0, 1860200.0)])
    pred_shift = LineString([(600012.5, 1860000.0), (600012.5, 1860200.0)])
    err_shift = shoreline_error(pred_shift, ref_line, sample_spacing=5.0, crs="EPSG:32644")
    for k in ("mae_m", "rmse_m", "median_m", "p95_m", "max_m", "hausdorff_m",
              "pred_to_ref_mae_m", "ref_to_pred_mae_m"):
        assert abs(err_shift[k] - 12.5) < 1e-9, (k, err_shift[k])

    # 4. Step offset (2 m on south half, 6 m on north half) using GeoDataFrames + transect check.
    gdf_ref = gpd.GeoDataFrame(geometry=[ref_line], crs="EPSG:32644")
    gdf_pred = gpd.GeoDataFrame(geometry=[MultiLineString([
        [(600002.0, 1860000.0), (600002.0, 1860100.0)],
        [(600006.0, 1860100.0), (600006.0, 1860200.0)],
    ])], crs="EPSG:32644")
    err_step = shoreline_error(gdf_pred, gdf_ref, sample_spacing=5.0)
    assert abs(err_step["pred_to_ref_mae_m"] - 4.0) < 1e-9, err_step
    assert abs(err_step["pred_to_ref_rmse_m"] - np.sqrt(20.0)) < 1e-9, err_step
    assert abs(err_step["hausdorff_m"] - 6.0) < 1e-9, err_step

    baseline = LineString([(599950.0, 1860010.0), (599950.0, 1860190.0)])
    err_tr = transect_shoreline_error(gdf_pred, gdf_ref, baseline, spacing=20.0, half_length=100.0)
    assert err_tr["n_matched"] == 10, err_tr
    assert abs(err_tr["bias_m"] - 4.0) < 1e-9, err_tr
    assert abs(err_tr["mae_m"] - 4.0) < 1e-9, err_tr
    assert abs(err_tr["rmse_m"] - np.sqrt(20.0)) < 1e-9, err_tr

    # 5a. Missing CRS must be rejected (spacing would otherwise be read in unknown units).
    try:
        shoreline_error(pred_shift, ref_line, sample_spacing=5.0)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError when no CRS is available")

    # 5. Geographic CRS must be rejected.
    try:
        shoreline_error(pred_shift, ref_line, crs="EPSG:4326")
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for geographic CRS")

    print("Segmentation per-class metrics:")
    print(rep["per_class"][["class_id", "class_name", "support", "precision", "recall", "f1", "iou"]].to_string(index=False))
    print("\nConfusion matrix (rows=true, cols=pred):")
    print(rep["confusion_matrix"].to_string())
    print(f"\nmean_iou={rep['mean_iou']:.4f}, macro_f1={rep['macro_f1']:.4f}, accuracy={rep['overall_accuracy']:.4f}")
    print("\nParallel 12.5 m shoreline error:", {k: round(v, 4) for k, v in err_shift.items()})
    print("Step 2m/6m shoreline error:", {k: round(v, 4) for k, v in err_step.items()})
    print("Transect shoreline error:", {k: round(v, 4) for k, v in err_tr.items()})
    print("\nSELF-TEST PASSED")
