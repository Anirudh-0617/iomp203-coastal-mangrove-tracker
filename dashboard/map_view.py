"""Folium map builders for the CEMT Coringa coastal dashboard.

Provides:
  - build_erosion_map: Single interactive Folium map with Esri WorldImagery +
    OpenStreetMap fallback base layers, MiniMap, Fullscreen, erosion/accretion
    LinearColormap (with NaN gray handling), multi-part transects, and optional
    Shorelines overlay in LayerControl. Callers using ``streamlit_folium.st_folium``
    should pass ``returned_objects=[]`` so live browser pan/zoom does not reset.
  - build_comparison_map: Synchronized Before/After DualMap using
    ``folium.plugins.DualMap`` whose ``_repr_html_()`` renders cleanly via
    ``st.components.v1.html(...)``.
"""
from __future__ import annotations

from html import escape
from typing import Any

import branca.colormap as cm
import folium
import folium.plugins
import numpy as np
import pandas as pd
from branca.element import MacroElement, Template

DEFAULT_CENTER: tuple[float, float] = (16.8, 82.3)
DEFAULT_EROSION_VMIN: float = -3.0
DEFAULT_EROSION_VMAX: float = 3.0
EROSION_COLORS: tuple[str, ...] = ("#d73027", "#fee08b", "#1a9850")
BEFORE_SHORELINE_COLOR: str = "#ffa500"
AFTER_SHORELINE_COLOR: str = "#00e5ff"


class _MapPaneLabel(MacroElement):
    """Lightweight Leaflet corner badge identifying Before/After DualMap panes."""

    _template = Template("""
        {% macro script(this, kwargs) %}
        (function() {
            var ctrl = L.control({position: "bottomleft"});
            ctrl.onAdd = function(map) {
                var div = L.DomUtil.create("div", "cemt-pane-label");
                div.style.background = "rgba(15, 23, 42, 0.84)";
                div.style.color = "#f8fafc";
                div.style.padding = "5px 10px";
                div.style.borderRadius = "6px";
                div.style.fontSize = "12px";
                div.style.fontWeight = "600";
                div.style.fontFamily = "sans-serif";
                div.style.borderLeft = "4px solid {{ this.accent }}";
                div.style.boxShadow = "0 1px 4px rgba(0, 0, 0, 0.35)";
                div.innerHTML = "{{ this.label }}";
                return div;
            };
            ctrl.addTo({{ this._parent.get_name() }});
        })();
        {% endmacro %}
    """)

    def __init__(self, label: str, accent: str = "#0e7490") -> None:
        super().__init__()
        self._name = "MapPaneLabel"
        self.label = escape(label)
        self.accent = escape(accent)


def _is_finite_pair(pt: Any) -> bool:
    if not isinstance(pt, (tuple, list)) or len(pt) < 2:
        return False
    try:
        lat, lon = float(pt[0]), float(pt[1])
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(lat) and np.isfinite(lon))


def _resolve_center(
    tr_df: pd.DataFrame | None,
    center: tuple[float, float] | None = None,
) -> tuple[float, float]:
    if center is not None and _is_finite_pair(center):
        return (float(center[0]), float(center[1]))
    if tr_df is not None and not tr_df.empty:
        lat_cols = [c for c in ("lat0", "lat1") if c in tr_df.columns]
        lon_cols = [c for c in ("lon0", "lon1") if c in tr_df.columns]
        if lat_cols and lon_cols:
            lats = pd.to_numeric(pd.concat([tr_df[c] for c in lat_cols]), errors="coerce")
            lons = pd.to_numeric(pd.concat([tr_df[c] for c in lon_cols]), errors="coerce")
            lats = lats[np.isfinite(lats)]
            lons = lons[np.isfinite(lons)]
            if not lats.empty and not lons.empty:
                return (float(lats.mean()), float(lons.mean()))
    return DEFAULT_CENTER


def _make_erosion_scale(
    vmin: float = DEFAULT_EROSION_VMIN,
    vmax: float = DEFAULT_EROSION_VMAX,
    tr_mock: bool = False,
    width: int | None = None,
) -> cm.LinearColormap:
    tag = " (MOCK)" if tr_mock else ""
    scale = cm.LinearColormap(
        list(EROSION_COLORS),
        vmin=float(vmin),
        vmax=float(vmax),
        caption=f"Erosion rate (m/yr{tag}; gray = no data)",
    )
    if width is not None:
        scale.width = int(width)
    return scale


def _add_base_layers(target_map: folium.Map) -> None:
    """Attach Esri WorldImagery primary layer and OpenStreetMap fallback layer."""
    folium.TileLayer(
        tiles="Esri.WorldImagery",
        name="Satellite (Esri WorldImagery)",
        overlay=False,
        control=True,
        show=True,
    ).add_to(target_map)
    folium.TileLayer(
        tiles="OpenStreetMap",
        name="OpenStreetMap",
        overlay=False,
        control=True,
        show=False,
    ).add_to(target_map)


def _extract_parts(row: Any) -> list[list[tuple[float, float]]]:
    parts = getattr(row, "parts", None)
    clean_parts: list[list[tuple[float, float]]] = []
    if isinstance(parts, (list, tuple)):
        for part in parts:
            if not isinstance(part, (list, tuple)):
                continue
            pts = [(float(pt[0]), float(pt[1])) for pt in part if _is_finite_pair(pt)]
            if len(pts) >= 2:
                clean_parts.append(pts)
    if clean_parts:
        return clean_parts

    lat0 = getattr(row, "lat0", None)
    lon0 = getattr(row, "lon0", None)
    lat1 = getattr(row, "lat1", None)
    lon1 = getattr(row, "lon1", None)
    if _is_finite_pair((lat0, lon0)) and _is_finite_pair((lat1, lon1)):
        return [[(float(lat0), float(lon0)), (float(lat1), float(lon1))]]
    return []


def _row_rate(row: Any) -> float | None:
    for attr in ("rate_m_yr", "lrr", "epr"):
        val = getattr(row, attr, None)
        if val is None or pd.isna(val):
            continue
        try:
            fval = float(val)
        except (TypeError, ValueError):
            continue
        if np.isfinite(fval):
            return fval
    return None


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return None
    return fval if np.isfinite(fval) else None


def _is_outlier(row: Any) -> bool:
    val = getattr(row, "rate_outlier", False)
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


def _transect_tooltip(row: Any, rate: float | None) -> str:
    tid = escape(str(getattr(row, "transect", "?")))
    seg_val = getattr(row, "segment", None)
    seg = ""
    if seg_val is not None:
        try:
            if not pd.isna(seg_val):
                seg = str(seg_val).strip()
        except (TypeError, ValueError):
            seg = str(seg_val).strip()
    seg_tag = f" [{escape(seg)}]" if seg else ""
    if rate is None:
        return f"T{tid}{seg_tag}: no data" + (" [OUTLIER]" if _is_outlier(row) else "")
    parts = [f"T{tid}{seg_tag}: {rate:+.2f} m/yr"]
    if _is_outlier(row):
        parts.append("[OUTLIER]")
    epr = _safe_float(getattr(row, "epr", None))
    lrr = _safe_float(getattr(row, "lrr", None))
    n_years = _safe_float(getattr(row, "n_years", None))
    extras = []
    if epr is not None:
        extras.append(f"EPR {epr:+.2f}")
    if lrr is not None:
        extras.append(f"LRR {lrr:+.2f}")
    if n_years is not None and n_years.is_integer():
        extras.append(f"n={int(n_years)}y")
    if extras:
        parts.append(f"({', '.join(extras)})")
    return " ".join(parts)


def _add_transects_layer(
    target_map: folium.Map,
    tr_df: pd.DataFrame | None,
    scale: cm.LinearColormap,
    name: str = "Transects",
) -> folium.FeatureGroup:
    fg = folium.FeatureGroup(name=name, show=True)
    if tr_df is not None and not tr_df.empty:
        for row in tr_df.itertuples(index=False):
            parts = _extract_parts(row)
            if not parts:
                continue
            rate = _row_rate(row)
            color = "gray" if rate is None else scale.rgb_hex_str(rate)
            tip = _transect_tooltip(row, rate)
            for part in parts:
                folium.PolyLine(
                    part,
                    color=color,
                    weight=4,
                    opacity=0.9,
                    dash_array="6 4" if _is_outlier(row) else None,
                    tooltip=tip,
                ).add_to(fg)
    fg.add_to(target_map)
    return fg


def _resolve_shoreline_styles(
    sh_df: pd.DataFrame | None,
    before: int | None,
    after: int | None,
) -> list[tuple[int, str, str | None, str]]:
    if sh_df is None or sh_df.empty or "year" not in sh_df.columns:
        return []
    avail_years = sorted({int(y) for y in sh_df["year"].dropna()})
    if not avail_years:
        return []
    yr_before = avail_years[0] if before is None else int(before)
    yr_after = avail_years[-1] if after is None else int(after)
    if yr_before == yr_after:
        return [(yr_after, AFTER_SHORELINE_COLOR, None, f"Shoreline {yr_after}")]
    return [
        (yr_before, BEFORE_SHORELINE_COLOR, "6", f"Shoreline {yr_before} (Before)"),
        (yr_after, AFTER_SHORELINE_COLOR, None, f"Shoreline {yr_after} (After)"),
    ]


def _add_shoreline_overlay(
    target_map: folium.Map,
    sh_df: pd.DataFrame | None,
    year_styles: list[tuple[int, str, str | None, str]],
    group_name: str = "Shorelines",
) -> bool:
    if sh_df is None or sh_df.empty or not year_styles or "year" not in sh_df.columns:
        return False
    fg = folium.FeatureGroup(name=group_name, show=True)
    added = 0
    for yr, color, dash, tooltip in year_styles:
        subset = sh_df[sh_df["year"] == yr]
        for row in subset.itertuples(index=False):
            for part in _extract_parts(row):
                folium.PolyLine(
                    part,
                    color=color,
                    weight=3,
                    dash_array=dash,
                    opacity=0.95,
                    tooltip=tooltip,
                ).add_to(fg)
                added += 1
    if added == 0:
        return False
    fg.add_to(target_map)
    return True


def _slice_transects_for_pane(
    tr_view: pd.DataFrame | None,
    target_year: int,
    other_year: int,
) -> pd.DataFrame | None:
    """Slice per-year transects only when both comparison years exist in ``tr_view``."""
    if tr_view is None or tr_view.empty or "year" not in tr_view.columns or target_year == other_year:
        return tr_view
    years_present = {int(y) for y in tr_view["year"].dropna()}
    if int(target_year) in years_present and int(other_year) in years_present:
        matched = tr_view[tr_view["year"].eq(int(target_year)).fillna(False)]
        undated = tr_view[tr_view["year"].isna()]
        return pd.concat([matched, undated], ignore_index=True)
    return tr_view


def build_erosion_map(
    tr_view: pd.DataFrame | None,
    sh_df: pd.DataFrame | None = None,
    before: int | None = None,
    after: int | None = None,
    center: tuple[float, float] | None = None,
    tr_mock: bool = False,
    zoom_start: int = 12,
    vmin: float = DEFAULT_EROSION_VMIN,
    vmax: float = DEFAULT_EROSION_VMAX,
) -> folium.Map:
    """Build the main Folium erosion and shoreline map.

    Includes ``Esri.WorldImagery`` with an ``OpenStreetMap`` fallback base layer,
    ``MiniMap``, ``Fullscreen``, a ``LinearColormap`` for erosion/accretion rates
    (with ``NaN``/non-finite rates rendered in ``gray``), multi-part transect
    support, and an optional ``Shorelines`` overlay in ``LayerControl``.

    Callers rendering with ``streamlit_folium.st_folium`` should pass
    ``returned_objects=[]`` so browser pan/zoom does not trigger reruns.
    """
    loc = _resolve_center(tr_view, center)
    fmap = folium.Map(location=loc, zoom_start=zoom_start, tiles=None, control_scale=True)
    _add_base_layers(fmap)

    folium.plugins.MiniMap(
        tile_layer="OpenStreetMap",
        position="bottomright",
        toggle_display=True,
    ).add_to(fmap)
    folium.plugins.Fullscreen(position="topleft").add_to(fmap)

    scale = _make_erosion_scale(vmin=vmin, vmax=vmax, tr_mock=tr_mock)
    _add_transects_layer(fmap, tr_view, scale, name="Transects")

    styles = _resolve_shoreline_styles(sh_df, before, after)
    _add_shoreline_overlay(fmap, sh_df, styles, group_name="Shorelines")

    scale.add_to(fmap)
    folium.LayerControl(collapsed=True).add_to(fmap)
    return fmap


def build_comparison_map(
    sh_df: pd.DataFrame | None,
    tr_view: pd.DataFrame | None,
    before: int,
    after: int,
    center: tuple[float, float] | None = None,
    tr_mock: bool = False,
    zoom_start: int = 12,
    vmin: float = DEFAULT_EROSION_VMIN,
    vmax: float = DEFAULT_EROSION_VMAX,
) -> folium.plugins.DualMap:
    """Build a synchronized Before/After ``folium.plugins.DualMap`` comparison view.

    Left pane (``dm.m1``) highlights the ``before`` shoreline (amber dashed);
    right pane (``dm.m2``) highlights the ``after`` shoreline (cyan solid). Both
    panes include ``Esri.WorldImagery`` + ``OpenStreetMap`` base layers, erosion
    transects, and independent ``LayerControl`` widgets.

    Render in Streamlit via ``st.components.v1.html(dm._repr_html_(), height=...)``.
    """
    loc = _resolve_center(tr_view, center)
    dm = folium.plugins.DualMap(
        location=loc,
        layout="horizontal",
        zoom_start=zoom_start,
        tiles=None,
        control_scale=True,
    )
    scale = _make_erosion_scale(vmin=vmin, vmax=vmax, tr_mock=tr_mock, width=280)

    panes = (
        (dm.m1, int(before), int(after), BEFORE_SHORELINE_COLOR, "6", "Before"),
        (dm.m2, int(after), int(before), AFTER_SHORELINE_COLOR, None, "After"),
    )
    for pane_map, yr, other_yr, clr, dash, role in panes:
        _add_base_layers(pane_map)
        pane_tr = _slice_transects_for_pane(tr_view, yr, other_yr)
        _add_transects_layer(pane_map, pane_tr, scale, name="Transects")
        _add_shoreline_overlay(
            pane_map,
            sh_df,
            [(yr, clr, dash, f"Shoreline {yr} ({role})")],
            group_name=f"Shoreline {yr}",
        )
        _MapPaneLabel(f"{role}: {yr}", accent=clr).add_to(pane_map)
        folium.LayerControl(collapsed=True).add_to(pane_map)

    folium.plugins.Fullscreen(position="topleft").add_to(dm.m1)
    scale.add_to(dm.m2)
    return dm
