"""Data loading, validation, caching, filtering, and export helpers for the CEMT dashboard.

Loads real pipeline outputs from `data/` (or `$CEMT_DATA_DIR`) when present,
falls back to flagged seeded mock data for missing/corrupt core files
(`transects.geojson`, `mangrove.csv`), and returns `None` (never inventing fake
accuracy numbers) when optional files (`mangrove_patches.csv`,
`validation_metrics.csv`) are absent.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import streamlit as st

CENTER: tuple[float, float] = (16.8, 82.3)  # Coringa Islands, approx.
YEARS: list[int] = list(range(2018, 2026))
DEFAULT_DATA_DIR: Path = Path(__file__).resolve().parent.parent / "data"

_OPTIONAL_NUMERIC_MANGROVE_COLS = (
    "loss_ha",
    "gain_ha",
    "net_change_ha",
    "mean_ndvi",
    "water_threshold",
)
_OPTIONAL_NUMERIC_PATCH_COLS = (
    "pixel_count",
    "mean_ndvi",
    "centroid_x",
    "centroid_y",
    "area_start_ha",
    "area_end_ha",
    "net_area_change_ha",
    "mean_ndvi_overall",
    "ndvi_slope_yr",
)
_KNOWN_VALIDATION_FLOAT_COLS = frozenset({
    "iou",
    "f1",
    "precision",
    "recall",
    "mean_iou",
    "macro_f1",
    "overall_accuracy",
    "accuracy",
    "dice",
    "mae_m",
    "rmse_m",
    "median_m",
    "p95_m",
    "max_m",
    "hausdorff_m",
    "pred_to_ref_mae_m",
    "pred_to_ref_rmse_m",
    "ref_to_pred_mae_m",
    "ref_to_pred_rmse_m",
    "shoreline_mae_m",
    "shoreline_rmse_m",
    "value",
    "score",
    "baseline",
    "unet",
})
_KNOWN_VALIDATION_INT_COLS = frozenset({
    "support",
    "tp",
    "fp",
    "fn",
    "n_pred_points",
    "n_ref_points",
})
_TRANSECT_TABULAR_COLS = (
    "transect",
    "year",
    "segment",
    "rate_m_yr",
    "epr",
    "lrr",
    "n_years",
    "rate_outlier",
    "lat0",
    "lon0",
    "lat1",
    "lon1",
)


def get_data_dir() -> Path:
    """Return data directory (overridable via CEMT_DATA_DIR for tests)."""
    override = os.environ.get("CEMT_DATA_DIR")
    return Path(override) if override else DEFAULT_DATA_DIR


def _file_stamp(path: Path) -> int | None:
    return path.stat().st_mtime_ns if path.exists() else None


def _line_latlon_parts(geom: Any) -> list[list[tuple[float, float]]]:
    if geom is None or geom.is_empty:
        return []
    if geom.geom_type in ("LineString", "LinearRing"):
        pts = [
            (float(y), float(x))
            for x, y, *_ in geom.coords
            if np.isfinite(x) and np.isfinite(y)
        ]
        return [pts] if len(pts) >= 2 else []
    if hasattr(geom, "geoms"):
        parts: list[list[tuple[float, float]]] = []
        for g in geom.geoms:
            parts.extend(_line_latlon_parts(g))
        return parts
    return []


def _validate_wgs84_parts(parts: list[list[tuple[float, float]]], path_str: str) -> None:
    """Reject unprojected coordinates (e.g. UTM metres without CRS metadata)."""
    for part in parts:
        for lat, lon in part:
            if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
                raise ValueError(
                    f"{path_str} contains coordinates outside WGS84 lat/lon bounds "
                    f"(lat={lat}, lon={lon}; reproject to EPSG:4326 or supply CRS metadata)"
                )


def _parse_int_year(val: Any) -> int:
    if isinstance(val, (bool, np.bool_)) or pd.isna(val):
        raise ValueError(f"Invalid year: {val!r}")
    try:
        num = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid year: {val!r}") from exc
    if not np.isfinite(num) or not num.is_integer():
        raise ValueError(f"Invalid year: {val!r}")
    return int(num)


def to_bool(val: Any) -> bool:
    """Coerce a flag value to bool; strings like ``"false"`` stay False, missing is False."""
    if val is None:
        return False
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, str):
        text = val.strip().lower()
        if text in ("true", "1", "yes", "t", "y"):
            return True
        if text in ("false", "0", "no", "f", "n", "", "nan", "none", "null"):
            return False
        try:
            num = float(text)
            return bool(num) if np.isfinite(num) else False
        except ValueError:
            return False
    if isinstance(val, (int, float, np.integer, np.floating)):
        return bool(val) if np.isfinite(float(val)) else False
    try:
        if pd.isna(val):
            return False
    except (TypeError, ValueError):
        return False
    return bool(val)


def to_str(val: Any, default: str = "") -> str:
    """Coerce a label value to stripped str; missing/NaN becomes ``default``."""
    if val is None:
        return default
    try:
        if pd.isna(val):
            return default
    except (TypeError, ValueError):
        pass
    text = str(val).strip()
    return text if text else default


_to_bool = to_bool
_to_str = to_str


def _replace_non_finite_with_nan(series: pd.Series) -> pd.Series:
    arr = series.to_numpy(dtype=float, copy=True)
    arr[~np.isfinite(arr)] = np.nan
    return pd.Series(arr, index=series.index, dtype=float)


def _json_safe(val: Any) -> Any:
    if val is None or isinstance(val, (str, bool, int)):
        return val
    if isinstance(val, np.bool_):
        return bool(val)
    if isinstance(val, np.integer):
        return int(val)
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        return fval if np.isfinite(fval) else None
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    return str(val)


@st.cache_data
def mock_transects() -> pd.DataFrame:
    """MOCK: seeded random transects (erosion rate in m/yr)."""
    rng = np.random.default_rng(42)
    rows = []
    for t in range(40):
        lat0 = CENTER[0] + rng.uniform(-0.05, 0.05)
        lon0 = CENTER[1] + rng.uniform(-0.05, 0.05)
        ang = rng.uniform(0, np.pi)
        lat1 = lat0 + 0.004 * np.sin(ang)
        lon1 = lon0 + 0.004 * np.cos(ang)
        base = rng.normal(-0.5, 1.2)
        for y in YEARS:
            rows.append(dict(
                transect=t,
                year=y,
                segment="",
                lat0=lat0,
                lon0=lon0,
                lat1=lat1,
                lon1=lon1,
                parts=[[(lat0, lon0), (lat1, lon1)]],
                rate_m_yr=round(base + rng.normal(0, 0.5), 2),
                rate_outlier=False,
            ))
    return pd.DataFrame(rows)


@st.cache_data
def mock_mangroves() -> pd.DataFrame:
    """MOCK: seeded random yearly mangrove area (ha)."""
    rng = np.random.default_rng(43)
    area = 4000 + 60 * np.arange(len(YEARS)) + rng.normal(0, 80, len(YEARS))
    return pd.DataFrame({"year": YEARS, "area_ha": area.round(1)})


@st.cache_data
def _load_transects_geojson_cached(path_str: str, mtime: int | None) -> pd.DataFrame:
    del mtime  # used by @st.cache_data key for mtime cache-busting
    gdf = gpd.read_file(path_str)
    if gdf.empty:
        raise ValueError(f"{path_str} contains no transect features")
    if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs("EPSG:4326")

    rate_col = next((c for c in ("rate_m_yr", "lrr", "epr") if c in gdf.columns), None)
    if rate_col is None:
        raise ValueError(f"{path_str} must include one of rate_m_yr, lrr, epr")
    id_col = next((c for c in ("transect", "transect_id") if c in gdf.columns), None)

    rows = []
    for idx, row in gdf.iterrows():
        parts = _line_latlon_parts(row.geometry)
        if not parts:
            continue
        _validate_wgs84_parts(parts, path_str)
        raw_rate = row[rate_col]
        if pd.notna(raw_rate):
            rate_val = float(raw_rate)
            if not np.isfinite(rate_val):
                rate_val = np.nan
        else:
            rate_val = np.nan
        tid = row[id_col] if id_col is not None and pd.notna(row[id_col]) else idx
        yr = _parse_int_year(row["year"]) if "year" in gdf.columns and pd.notna(row["year"]) else pd.NA
        rec: dict[str, Any] = {
            "transect": tid,
            "year": yr,
            "lat0": parts[0][0][0],
            "lon0": parts[0][0][1],
            "lat1": parts[-1][-1][0],
            "lon1": parts[-1][-1][1],
            "parts": parts,
            "rate_m_yr": rate_val,
        }
        for extra in ("epr", "lrr", "n_years", "rate_outlier", "segment"):
            if extra in gdf.columns:
                rec[extra] = row[extra]
        rows.append(rec)

    if not rows:
        raise ValueError(f"{path_str} contains no LineString transect geometries")

    out = pd.DataFrame(rows)
    out["year"] = pd.Series(out["year"], dtype="Int64")
    for col in ("epr", "lrr"):
        if col in out.columns:
            out[col] = _replace_non_finite_with_nan(pd.to_numeric(out[col], errors="coerce"))
    if "rate_outlier" in out.columns:
        out["rate_outlier"] = out["rate_outlier"].map(to_bool).astype(bool)
    else:
        out["rate_outlier"] = False
    if "segment" in out.columns:
        out["segment"] = out["segment"].map(to_str)
    else:
        out["segment"] = ""
    if "n_years" in out.columns:
        ny = _replace_non_finite_with_nan(pd.to_numeric(out["n_years"], errors="coerce"))
        out["n_years"] = ny.where(ny % 1 == 0).astype("Int64")
    return out


def load_transects_geojson(path_str: str | Path, mtime: int | None = None) -> pd.DataFrame:
    """Load transects GeoJSON (reprojected to EPSG:4326) into a dashboard DataFrame."""
    path = Path(path_str)
    stamp = _file_stamp(path) if mtime is None else mtime
    return _load_transects_geojson_cached(str(path), stamp)


load_transects_geojson.clear = _load_transects_geojson_cached.clear  # type: ignore[attr-defined]


def _aggregate_duplicate_years(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse duplicate year rows so charts and summary metrics agree."""
    if not df["year"].duplicated().any():
        return df.sort_values("year").reset_index(drop=True)

    sum_cols = {"area_ha", "loss_ha", "gain_ha", "net_change_ha"}
    grouped_rows = []
    for yr, grp in df.groupby("year", sort=True):
        rec: dict[str, Any] = {"year": int(yr)}
        for col in df.columns:
            if col == "year":
                continue
            if col in sum_cols:
                vals = grp[col].where(np.isfinite(grp[col]))
                rec[col] = vals.sum(min_count=1)
            elif col == "mean_ndvi":
                ok = (
                    grp["mean_ndvi"].notna()
                    & np.isfinite(grp["mean_ndvi"])
                    & grp["area_ha"].notna()
                    & np.isfinite(grp["area_ha"])
                    & (grp["area_ha"] > 0)
                )
                if ok.any():
                    rec[col] = float(np.average(grp.loc[ok, "mean_ndvi"], weights=grp.loc[ok, "area_ha"]))
                else:
                    finite_ndvi = grp["mean_ndvi"][grp["mean_ndvi"].notna() & np.isfinite(grp["mean_ndvi"])]
                    rec[col] = float(finite_ndvi.mean()) if not finite_ndvi.empty else np.nan
            elif pd.api.types.is_numeric_dtype(grp[col]):
                vals = grp[col].where(np.isfinite(grp[col]))
                rec[col] = float(vals.mean()) if vals.notna().any() else np.nan
            else:
                rec[col] = grp[col].iloc[0]
        grouped_rows.append(rec)
    return pd.DataFrame(grouped_rows)


@st.cache_data
def _load_mangrove_csv_cached(path_str: str, mtime: int | None) -> pd.DataFrame:
    del mtime
    df = pd.read_csv(path_str)
    missing = [c for c in ("year", "area_ha") if c not in df.columns]
    if missing:
        raise ValueError(f"{path_str} missing required columns: {missing}")
    if df.empty:
        raise ValueError(f"{path_str} contains no rows")
    df = df.copy()
    if df["year"].isna().any():
        raise ValueError(f"{path_str} contains missing year values")
    df["year"] = [_parse_int_year(v) for v in df["year"]]
    df["area_ha"] = _replace_non_finite_with_nan(pd.to_numeric(df["area_ha"], errors="raise").astype(float))
    for col in _OPTIONAL_NUMERIC_MANGROVE_COLS:
        if col in df.columns:
            df[col] = _replace_non_finite_with_nan(pd.to_numeric(df[col], errors="coerce"))
    return _aggregate_duplicate_years(df)


def load_mangrove_csv(path_str: str | Path, mtime: int | None = None) -> pd.DataFrame:
    """Load yearly mangrove CSV requiring `year` and `area_ha` columns."""
    path = Path(path_str)
    stamp = _file_stamp(path) if mtime is None else mtime
    return _load_mangrove_csv_cached(str(path), stamp)


load_mangrove_csv.clear = _load_mangrove_csv_cached.clear  # type: ignore[attr-defined]


@st.cache_data
def _load_shorelines_geojson_cached(path_str: str, mtime: int | None) -> pd.DataFrame:
    del mtime
    gdf = gpd.read_file(path_str)
    if gdf.empty or "year" not in gdf.columns:
        return pd.DataFrame(columns=["year", "parts"])
    if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs("EPSG:4326")
    rows = []
    for _, row in gdf.iterrows():
        if pd.isna(row["year"]):
            continue
        parts = _line_latlon_parts(row.geometry)
        if parts:
            _validate_wgs84_parts(parts, path_str)
            rows.append({"year": _parse_int_year(row["year"]), "parts": parts})
    return pd.DataFrame(rows, columns=["year", "parts"])


def load_shorelines_geojson(path_str: str | Path, mtime: int | None = None) -> pd.DataFrame:
    """Load optional shorelines GeoJSON with a `year` property."""
    path = Path(path_str)
    stamp = _file_stamp(path) if mtime is None else mtime
    return _load_shorelines_geojson_cached(str(path), stamp)


load_shorelines_geojson.clear = _load_shorelines_geojson_cached.clear  # type: ignore[attr-defined]


@st.cache_data
def _load_mangrove_patches_csv_cached(path_str: str, mtime: int | None) -> pd.DataFrame:
    del mtime
    df = pd.read_csv(path_str)
    if df.empty:
        raise ValueError(f"{path_str} contains no rows")
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    if "patch_id" not in df.columns and "patch" in df.columns:
        df = df.rename(columns={"patch": "patch_id"})

    if "patch_id" not in df.columns:
        raise ValueError(f"{path_str} missing required column: ['patch_id']")
    if df["patch_id"].isna().any():
        raise ValueError(f"{path_str} contains missing patch_id values")

    has_year = "year" in df.columns
    if has_year:
        if not any(c in df.columns for c in ("area_ha", "mean_ndvi")):
            raise ValueError(f"{path_str} must include at least one of 'area_ha' or 'mean_ndvi'")
        if df["year"].isna().any():
            raise ValueError(f"{path_str} contains missing year values")
        df["year"] = [_parse_int_year(v) for v in df["year"]]
        if "area_ha" in df.columns:
            df["area_ha"] = _replace_non_finite_with_nan(pd.to_numeric(df["area_ha"], errors="raise").astype(float))
        required_metric_cols = ("area_ha", "mean_ndvi")
        sort_cols = ["year", "patch_id"]
    else:
        if not any(c in df.columns for c in ("ndvi_slope_yr", "mean_ndvi_overall")):
            raise ValueError(
                f"{path_str} must include 'year' with 'area_ha'/'mean_ndvi', "
                "or summary metrics 'ndvi_slope_yr'/'mean_ndvi_overall'"
            )
        required_metric_cols = ("ndvi_slope_yr", "mean_ndvi_overall")
        sort_cols = ["patch_id"]

    for col in _OPTIONAL_NUMERIC_PATCH_COLS:
        if col in df.columns:
            num = _replace_non_finite_with_nan(pd.to_numeric(df[col], errors="coerce"))
            if col == "pixel_count":
                df[col] = num.where(num % 1 == 0).astype("Int64")
            else:
                df[col] = num

    if not any(df[c].notna().any() for c in required_metric_cols if c in df.columns):
        raise ValueError(f"{path_str} contains no finite numeric patch metrics")

    return df.sort_values(sort_cols).reset_index(drop=True)


def load_mangrove_patches_csv(
    path_str: str | Path | None = None,
    mtime: int | None = None,
) -> pd.DataFrame | None:
    """Load optional per-patch mangrove stats (`data/mangrove_patches.csv`); returns None when absent."""
    path = Path(path_str) if path_str is not None else get_data_dir() / "mangrove_patches.csv"
    if not path.exists():
        return None
    stamp = _file_stamp(path) if mtime is None else mtime
    return _load_mangrove_patches_csv_cached(str(path), stamp)


load_mangrove_patches_csv.clear = _load_mangrove_patches_csv_cached.clear  # type: ignore[attr-defined]


@st.cache_data
def _load_validation_metrics_csv_cached(path_str: str, mtime: int | None) -> pd.DataFrame:
    del mtime
    df = pd.read_csv(path_str)
    if df.empty:
        raise ValueError(f"{path_str} contains no rows")
    if len(df.columns) < 2:
        raise ValueError(f"{path_str} must contain at least 2 columns")

    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    for col in df.columns:
        low = col.lower()
        if low in _KNOWN_VALIDATION_FLOAT_COLS:
            df[col] = _replace_non_finite_with_nan(pd.to_numeric(df[col], errors="coerce"))
        elif low in _KNOWN_VALIDATION_INT_COLS:
            num = _replace_non_finite_with_nan(pd.to_numeric(df[col], errors="coerce"))
            df[col] = num.where(num % 1 == 0).astype("Int64")

    for col in df.select_dtypes(include=[np.floating]).columns:
        df[col] = _replace_non_finite_with_nan(df[col])

    numeric_cols = list(df.select_dtypes(include=[np.number]).columns)
    has_finite_metric = any(df[c].notna().any() for c in numeric_cols)
    if not has_finite_metric:
        raise ValueError(f"{path_str} contains no finite numeric validation metrics")

    return df.reset_index(drop=True)


def load_validation_metrics_csv(
    path_str: str | Path | None = None,
    mtime: int | None = None,
) -> pd.DataFrame | None:
    """Load optional validation metrics (`data/validation_metrics.csv`); returns None when absent.

    Never invents or returns fake ML accuracy when the file is missing.
    """
    path = Path(path_str) if path_str is not None else get_data_dir() / "validation_metrics.csv"
    if not path.exists():
        return None
    stamp = _file_stamp(path) if mtime is None else mtime
    return _load_validation_metrics_csv_cached(str(path), stamp)


load_validation_metrics_csv.clear = _load_validation_metrics_csv_cached.clear  # type: ignore[attr-defined]


def _load_data_with_errors(
    data_dir: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, bool, bool, dict[str, str]]:
    """Load transects, mangrove stats, optional shorelines, mock flags, and load errors."""
    d = Path(data_dir) if data_dir is not None else get_data_dir()
    tr_path = d / "transects.geojson"
    mg_path = d / "mangrove.csv"
    sh_path = d / "shorelines.geojson"
    errors: dict[str, str] = {}

    if tr_path.exists():
        try:
            tr = load_transects_geojson(str(tr_path), _file_stamp(tr_path))
            tr_mock = False
        except Exception as exc:
            errors["transects"] = f"Failed to load `{tr_path.name}` ({exc}); using mock transects."
            tr = mock_transects()
            tr_mock = True
    else:
        tr = mock_transects()
        tr_mock = True

    if mg_path.exists():
        try:
            mg = load_mangrove_csv(str(mg_path), _file_stamp(mg_path))
            mg_mock = False
        except Exception as exc:
            errors["mangrove"] = f"Failed to load `{mg_path.name}` ({exc}); using mock mangrove stats."
            mg = mock_mangroves()
            mg_mock = True
    else:
        mg = mock_mangroves()
        mg_mock = True

    if sh_path.exists():
        try:
            sh = load_shorelines_geojson(str(sh_path), _file_stamp(sh_path))
        except Exception as exc:
            errors["shorelines"] = f"Failed to load `{sh_path.name}` ({exc}); shorelines overlay omitted."
            sh = pd.DataFrame(columns=["year", "parts"])
    else:
        sh = pd.DataFrame(columns=["year", "parts"])

    return tr, mg, sh, tr_mock, mg_mock, errors


def load_data(
    data_dir: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, bool, bool]:
    """Load transects, mangrove stats, optional shorelines, and per-source mock flags."""
    tr, mg, sh, tr_mock, mg_mock, _ = _load_data_with_errors(data_dir)
    return tr, mg, sh, tr_mock, mg_mock


def load_optional_data(
    data_dir: str | Path | None = None,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None, dict[str, str]]:
    """Load optional `mangrove_patches.csv` and `validation_metrics.csv` with error capture.

    Returns `(patches_df_or_none, validation_df_or_none, errors_dict)`.
    Never invents mock fallback data for missing or malformed optional files.
    """
    d = Path(data_dir) if data_dir is not None else get_data_dir()
    patches_path = d / "mangrove_patches.csv"
    val_path = d / "validation_metrics.csv"
    errors: dict[str, str] = {}

    patches_df: pd.DataFrame | None = None
    if patches_path.exists():
        try:
            patches_df = load_mangrove_patches_csv(str(patches_path), _file_stamp(patches_path))
        except Exception as exc:
            errors["mangrove_patches"] = (
                f"Failed to load `{patches_path.name}` ({exc}); patch health panel omitted."
            )

    val_df: pd.DataFrame | None = None
    if val_path.exists():
        try:
            val_df = load_validation_metrics_csv(str(val_path), _file_stamp(val_path))
        except Exception as exc:
            errors["validation_metrics"] = (
                f"Failed to load `{val_path.name}` ({exc}); validation panel omitted."
            )

    return patches_df, val_df, errors


def map_center(tr: pd.DataFrame | None) -> tuple[float, float]:
    """Return mean `(lat, lon)` center for `tr`, falling back to `CENTER` when unavailable."""
    if tr is None or tr.empty:
        return CENTER
    if not {"lat0", "lat1", "lon0", "lon1"}.issubset(tr.columns):
        return CENTER
    lats = pd.concat([tr["lat0"], tr["lat1"]]).dropna()
    lons = pd.concat([tr["lon0"], tr["lon1"]]).dropna()
    lats = lats[np.isfinite(lats)]
    lons = lons[np.isfinite(lons)]
    if lats.empty or lons.empty:
        return CENTER
    return (float(lats.mean()), float(lons.mean()))


_map_center = map_center


def available_transect_years(tr: pd.DataFrame | None) -> list[int]:
    """Sorted list of finite integer years present in `tr['year']`."""
    if tr is None or tr.empty or "year" not in tr.columns:
        return []
    nums = pd.to_numeric(tr["year"], errors="coerce").dropna()
    nums = nums[np.isfinite(nums)]
    return sorted({int(v) for v in nums if float(v).is_integer()})


def missing_transect_year_warning(tr: pd.DataFrame | None, year: int | None) -> str | None:
    """Return warning message if `tr` has per-year rows but none match `year`, else None."""
    if tr is None or tr.empty or year is None or "year" not in tr.columns:
        return None
    avail = available_transect_years(tr)
    if not avail:
        return None
    yr = _parse_int_year(year)
    if yr in avail:
        return None
    return (
        f"No per-year transects for {yr} "
        f"(available transect years: {', '.join(map(str, avail))})."
    )


def filter_transects_for_year(tr: pd.DataFrame | None, year: int | None) -> pd.DataFrame:
    """Return transects matching `year` plus undated (`NaN`/`pd.NA`) rows, or all rows if undated."""
    if tr is None:
        return pd.DataFrame()
    if tr.empty or year is None or "year" not in tr.columns or not tr["year"].notna().any():
        return tr.copy().reset_index(drop=True)

    yr = _parse_int_year(year)
    year_num = pd.to_numeric(tr["year"], errors="coerce")
    matched = tr[year_num.eq(yr).fillna(False)]
    undated = tr[tr["year"].isna()]
    return pd.concat([matched, undated], ignore_index=True)


def _outlier_mask(tr: pd.DataFrame | None) -> pd.Series:
    """Per-row `rate_outlier` flag; all False when the column is absent."""
    if tr is None:
        return pd.Series(dtype=bool)
    if "rate_outlier" not in tr.columns:
        return pd.Series(False, index=tr.index, dtype=bool)
    return tr["rate_outlier"].map(to_bool).astype(bool)


def hide_outlier_transects(tr: pd.DataFrame | None) -> pd.DataFrame:
    """Return transects with `rate_outlier` rows removed (unchanged if no flag column)."""
    if tr is None:
        return pd.DataFrame()
    return tr.loc[~_outlier_mask(tr)].reset_index(drop=True)


def outlier_stats(tr: pd.DataFrame | None) -> dict[str, Any]:
    """Count `rate_outlier` transects and the mean rate over finite, non-outlier rows."""
    if tr is None or tr.empty or "rate_m_yr" not in tr.columns:
        return {"n_outliers": 0, "mean_excl_outliers_m_yr": float("nan")}
    rates = _replace_non_finite_with_nan(pd.to_numeric(tr["rate_m_yr"], errors="coerce"))
    outlier = _outlier_mask(tr)
    keep = rates.notna() & ~outlier
    return {
        "n_outliers": int(outlier.sum()),
        "mean_excl_outliers_m_yr": float(rates[keep].mean()),
    }


def summarize_segments(tr: pd.DataFrame | None) -> pd.DataFrame:
    """Summarize robust and raw shoreline rates per non-empty ``segment`` label.

    Returns an empty DataFrame when ``segment`` is absent or all blank (e.g. mock/minimal data).
    """
    cols = [
        "segment",
        "n_valid",
        "n_outliers",
        "median_rate_m_yr",
        "mean_rate_m_yr",
        "mean_excl_outliers_m_yr",
        "pct_eroding",
    ]
    if tr is None or tr.empty or "segment" not in tr.columns or "rate_m_yr" not in tr.columns:
        return pd.DataFrame(columns=cols)

    segs = tr["segment"].map(to_str)
    non_empty = segs != ""
    if not non_empty.any():
        return pd.DataFrame(columns=cols)

    work = tr.loc[non_empty].copy()
    work["_segment"] = segs.loc[non_empty]
    work["_rate"] = _replace_non_finite_with_nan(pd.to_numeric(work["rate_m_yr"], errors="coerce"))
    work["_outlier"] = _outlier_mask(work)

    rows = []
    for seg_name, grp in work.groupby("_segment", sort=True):
        valid = grp["_rate"].dropna()
        n_valid = int(len(valid))
        non_out = grp.loc[grp["_rate"].notna() & ~grp["_outlier"], "_rate"]
        rows.append({
            "segment": seg_name,
            "n_valid": n_valid,
            "n_outliers": int(grp["_outlier"].sum()),
            "median_rate_m_yr": round(float(valid.median()), 2) if n_valid else float("nan"),
            "mean_rate_m_yr": round(float(valid.mean()), 2) if n_valid else float("nan"),
            "mean_excl_outliers_m_yr": round(float(non_out.mean()), 2) if not non_out.empty else float("nan"),
            "pct_eroding": round(100.0 * float((valid < 0).mean()), 1) if n_valid else float("nan"),
        })
    return pd.DataFrame(rows, columns=cols)


def summarize_hotspots(
    tr: pd.DataFrame | None,
    top_n: int = 5,
    erosion_threshold: float = -1.0,
) -> dict[str, Any]:
    """Summarize shoreline rate statistics and top eroding/accreting hotspot transects.

    All statistics guard against missing, non-finite (`NaN`/`inf`), or empty data.
    """
    if top_n < 0:
        raise ValueError(f"top_n must be >= 0, got {top_n!r}")

    empty_cols = list(_TRANSECT_TABULAR_COLS)
    if tr is None or tr.empty or "rate_m_yr" not in tr.columns:
        n_total = 0 if tr is None else int(len(tr))
        return {
            "n_total": n_total,
            "n_valid": 0,
            "n_missing": n_total,
            "n_eroding": 0,
            "n_accreting": 0,
            "n_stable": 0,
            "n_hotspots": 0,
            "erosion_threshold": float(erosion_threshold),
            "mean_rate_m_yr": float("nan"),
            "median_rate_m_yr": float("nan"),
            "min_rate_m_yr": float("nan"),
            "max_rate_m_yr": float("nan"),
            "top_erosion": pd.DataFrame(columns=empty_cols),
            "top_accretion": pd.DataFrame(columns=empty_cols),
            "hotspots": pd.DataFrame(columns=empty_cols),
        }

    rates = _replace_non_finite_with_nan(pd.to_numeric(tr["rate_m_yr"], errors="coerce"))
    valid_mask = rates.notna()
    n_total = int(len(tr))
    n_valid = int(valid_mask.sum())
    n_missing = n_total - n_valid

    display_cols = [c for c in _TRANSECT_TABULAR_COLS if c in tr.columns]
    if not display_cols:
        display_cols = [c for c in tr.columns if c not in ("parts", "coords", "geometry")]

    if n_valid == 0:
        return {
            "n_total": n_total,
            "n_valid": 0,
            "n_missing": n_missing,
            "n_eroding": 0,
            "n_accreting": 0,
            "n_stable": 0,
            "n_hotspots": 0,
            "erosion_threshold": float(erosion_threshold),
            "mean_rate_m_yr": float("nan"),
            "median_rate_m_yr": float("nan"),
            "min_rate_m_yr": float("nan"),
            "max_rate_m_yr": float("nan"),
            "top_erosion": pd.DataFrame(columns=display_cols),
            "top_accretion": pd.DataFrame(columns=display_cols),
            "hotspots": pd.DataFrame(columns=display_cols),
        }

    valid_df = tr.loc[valid_mask, display_cols].copy()
    valid_df["rate_m_yr"] = rates.loc[valid_mask]
    valid_rates = valid_df["rate_m_yr"]

    eroding = valid_df[valid_rates < 0].sort_values("rate_m_yr", ascending=True).reset_index(drop=True)
    accreting = valid_df[valid_rates > 0].sort_values("rate_m_yr", ascending=False).reset_index(drop=True)
    hotspots = valid_df[valid_rates <= erosion_threshold].sort_values("rate_m_yr", ascending=True).reset_index(drop=True)

    return {
        "n_total": n_total,
        "n_valid": n_valid,
        "n_missing": n_missing,
        "n_eroding": int((valid_rates < 0).sum()),
        "n_accreting": int((valid_rates > 0).sum()),
        "n_stable": int((valid_rates == 0).sum()),
        "n_hotspots": int(len(hotspots)),
        "erosion_threshold": float(erosion_threshold),
        "mean_rate_m_yr": float(valid_rates.mean()),
        "median_rate_m_yr": float(valid_rates.median()),
        "min_rate_m_yr": float(valid_rates.min()),
        "max_rate_m_yr": float(valid_rates.max()),
        "top_erosion": eroding.head(top_n).reset_index(drop=True),
        "top_accretion": accreting.head(top_n).reset_index(drop=True),
        "hotspots": hotspots,
    }


def _row_geojson_geometry(row: pd.Series) -> dict[str, Any] | None:
    parts = row.get("parts") if "parts" in row.index else None
    coord_parts: list[list[list[float]]] = []
    if isinstance(parts, (list, tuple)):
        for part in parts:
            if not isinstance(part, (list, tuple)):
                continue
            pts = [
                [float(pt[1]), float(pt[0])]
                for pt in part
                if isinstance(pt, (list, tuple))
                and len(pt) >= 2
                and np.isfinite(pt[0])
                and np.isfinite(pt[1])
            ]
            if len(pts) >= 2:
                coord_parts.append(pts)

    if not coord_parts and {"lat0", "lon0", "lat1", "lon1"}.issubset(row.index):
        coords = (row["lat0"], row["lon0"], row["lat1"], row["lon1"])
        if all(pd.notna(v) and np.isfinite(float(v)) for v in coords):
            lat0, lon0, lat1, lon1 = (float(v) for v in coords)
            coord_parts = [[[lon0, lat0], [lon1, lat1]]]

    if not coord_parts:
        return None
    if len(coord_parts) == 1:
        return {"type": "LineString", "coordinates": coord_parts[0]}
    return {"type": "MultiLineString", "coordinates": coord_parts}


def transects_to_geojson_bytes(tr: pd.DataFrame | None) -> bytes:
    """Serialize transect DataFrame (EPSG:4326) to UTF-8 GeoJSON FeatureCollection bytes."""
    features: list[dict[str, Any]] = []
    if tr is not None and not tr.empty:
        prop_cols = [c for c in tr.columns if c not in ("parts", "coords", "geometry")]
        for _, row in tr.iterrows():
            geom = _row_geojson_geometry(row)
            if geom is None:
                continue
            props = {col: _json_safe(row[col]) for col in prop_cols}
            features.append({
                "type": "Feature",
                "geometry": geom,
                "properties": props,
            })
    fc = {"type": "FeatureCollection", "features": features}
    return json.dumps(fc, allow_nan=False).encode("utf-8")


def dataframe_to_csv_bytes(df: pd.DataFrame | None) -> bytes:
    """Serialize DataFrame to UTF-8 CSV bytes, dropping internal list/geometry columns."""
    if df is None:
        return b""
    export_df = df.drop(columns=["coords", "parts"], errors="ignore")
    return export_df.to_csv(index=False).encode("utf-8")
