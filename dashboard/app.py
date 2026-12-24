"""CEMT Coringa dashboard (Streamlit + Folium + Plotly).

Loads real pipeline outputs from `data/` (or `$CEMT_DATA_DIR`) when present,
falls back to flagged seeded mock data for missing or malformed core files
(`transects.geojson`, `mangrove.csv`), and renders optional `shorelines.geojson`,
`mangrove_patches.csv`, and `validation_metrics.csv` without ever fabricating
mock accuracy numbers.

Run: streamlit run dashboard/app.py
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from streamlit_folium import st_folium

try:
    if __package__:
        from . import charts as _charts
        from . import data_loader as _dl
        from . import map_view as _mv
    else:
        import charts as _charts
        import data_loader as _dl
        import map_view as _mv
except ImportError:
    from dashboard import charts as _charts
    from dashboard import data_loader as _dl
    from dashboard import map_view as _mv

# Re-export loader, map, and chart symbols for callers and tests.
CENTER = _dl.CENTER
YEARS = _dl.YEARS
get_data_dir = _dl.get_data_dir
mock_transects = _dl.mock_transects
mock_mangroves = _dl.mock_mangroves
load_transects_geojson = _dl.load_transects_geojson
load_mangrove_csv = _dl.load_mangrove_csv
load_shorelines_geojson = _dl.load_shorelines_geojson
load_mangrove_patches_csv = _dl.load_mangrove_patches_csv
load_validation_metrics_csv = _dl.load_validation_metrics_csv
_load_data_with_errors = _dl._load_data_with_errors
load_data = _dl.load_data
load_optional_data = _dl.load_optional_data
map_center = _dl.map_center
_map_center = _dl.map_center
available_transect_years = _dl.available_transect_years
missing_transect_year_warning = _dl.missing_transect_year_warning
filter_transects_for_year = _dl.filter_transects_for_year
summarize_hotspots = _dl.summarize_hotspots
summarize_segments = _dl.summarize_segments
hide_outlier_transects = _dl.hide_outlier_transects
outlier_stats = _dl.outlier_stats
transects_to_geojson_bytes = _dl.transects_to_geojson_bytes
dataframe_to_csv_bytes = _dl.dataframe_to_csv_bytes

build_erosion_map = _mv.build_erosion_map
build_comparison_map = _mv.build_comparison_map

build_mangrove_area_chart = _charts.build_mangrove_area_chart
build_mangrove_change_chart = _charts.build_mangrove_change_chart
build_ndvi_chart = _charts.build_ndvi_chart
build_rate_histogram = _charts.build_rate_histogram
build_patch_health_chart = _charts.build_patch_health_chart


def _year_scalar(df: pd.DataFrame, year: int, col: str) -> float:
    """Return a finite scalar float for `(year, col)` from `df`, or `nan`."""
    if df.empty or col not in df.columns or "year" not in df.columns:
        return float("nan")
    vals = pd.to_numeric(df.loc[df["year"] == year, col], errors="coerce").dropna()
    vals = vals[np.isfinite(vals)]
    return float(vals.iloc[0]) if not vals.empty else float("nan")


def _fmt_metric(val: float, fmt: str, suffix: str = "") -> str:
    """Format finite float metrics and return `'N/A'` for missing/non-finite values."""
    if not np.isfinite(val):
        return "N/A"
    return f"{val:{fmt}}{suffix}"


def _data_mode_info(tr_mock: bool, mg_mock: bool) -> tuple[str, str]:
    """Return top-level data mode label and short source descriptor."""
    if not tr_mock and not mg_mock:
        return "Real", "Pipeline GeoJSON + CSV"
    if tr_mock and mg_mock:
        return "Mock", "Seeded fallback data"
    if tr_mock:
        return "Partial Mock", "Transects mock; mangrove real"
    return "Partial Mock", "Transects real; mangrove mock"


def _render_banners(
    tr_mock: bool,
    mg_mock: bool,
    load_errors: dict[str, str],
    opt_errors: dict[str, str],
) -> None:
    """Show load error banners and explicit mock/partial-mock warnings."""
    for msg in (*load_errors.values(), *opt_errors.values()):
        st.error(msg)

    tr_missing = tr_mock and "transects" not in load_errors
    mg_missing = mg_mock and "mangrove" not in load_errors
    if tr_missing and mg_missing:
        st.warning(
            "MOCK DATA: `data/transects.geojson` and `data/mangrove.csv` not found; "
            "showing seeded demo data."
        )
    elif tr_missing:
        st.warning(
            "PARTIAL MOCK DATA: `data/transects.geojson` not found "
            "(transects are MOCK; mangrove CSV is real)."
        )
    elif mg_missing:
        st.warning(
            "PARTIAL MOCK DATA: `data/mangrove.csv` not found "
            "(mangrove stats are MOCK; transects are real)."
        )


def _format_source_status(
    tr: pd.DataFrame,
    mg: pd.DataFrame,
    sh: pd.DataFrame,
    patches_df: pd.DataFrame | None,
    val_df: pd.DataFrame | None,
    tr_mock: bool,
    mg_mock: bool,
    load_errors: dict[str, str],
    opt_errors: dict[str, str],
) -> list[str]:
    """Build concise bullet lines summarizing active real/mock/optional inputs."""
    if "transects" in load_errors:
        tr_status = "MOCK (load error)"
    elif tr_mock:
        tr_status = "MOCK (file missing)"
    else:
        tr_status = f"Real ({len(tr)} rows)"

    if "mangrove" in load_errors:
        mg_status = "MOCK (load error)"
    elif mg_mock:
        mg_status = "MOCK (file missing)"
    else:
        mg_status = f"Real ({len(mg)} years)"

    if "shorelines" in load_errors:
        sh_status = "Error (omitted)"
    elif not sh.empty:
        sh_status = f"Real ({len(sh)} features)"
    else:
        sh_status = "Not provided"

    if "mangrove_patches" in opt_errors:
        patch_status = "Error (omitted)"
    elif patches_df is not None and not patches_df.empty:
        patch_status = f"Real ({len(patches_df)} rows)"
    else:
        patch_status = "Not provided"

    if "validation_metrics" in opt_errors:
        val_status = "Error (omitted)"
    elif val_df is not None and not val_df.empty:
        val_status = f"Real ({len(val_df)} rows)"
    else:
        val_status = "Pending (not provided)"

    return [
        f"- **Transects:** {tr_status}",
        f"- **Mangroves:** {mg_status}",
        f"- **Shorelines:** {sh_status}",
        f"- **Patch health:** {patch_status}",
        f"- **Validation:** {val_status}",
    ]


def _render_sidebar(
    mg: pd.DataFrame,
    tr: pd.DataFrame,
    sh: pd.DataFrame,
    patches_df: pd.DataFrame | None,
    val_df: pd.DataFrame | None,
    tr_mock: bool,
    mg_mock: bool,
    load_errors: dict[str, str],
    opt_errors: dict[str, str],
) -> tuple[int, int, int, float, bool, str]:
    """Render sidebar controls and data source summary; return selections."""
    years = sorted(int(y) for y in mg["year"].dropna().unique())
    if not years:
        years = list(YEARS)

    st.sidebar.header("Controls")
    if len(years) > 1:
        year = int(st.sidebar.select_slider("Year", options=years, value=years[-1]))
    else:
        year = years[0]
        st.sidebar.caption(f"Year: **{year}** (single-year dataset)")

    col_b, col_a = st.sidebar.columns(2)
    before = int(col_b.selectbox("Before", years, index=0))
    after = int(col_a.selectbox("After", years, index=len(years) - 1))

    erosion_threshold = float(
        st.sidebar.slider(
            "Erosion hotspot threshold (m/yr)",
            min_value=-5.0,
            max_value=0.0,
            value=-1.0,
            step=0.25,
            help="Transects with shoreline rate <= threshold are counted as hotspots.",
        )
    )

    total_outliers = int(_dl._outlier_mask(tr).sum())
    has_outliers = total_outliers > 0
    hide_outliers = st.sidebar.checkbox(
        "Hide rate outliers",
        value=False,
        disabled=not has_outliers,
        help=(
            f"Hide {total_outliers} transects flagged `rate_outlier` "
            "(|rate| > 100 m/yr or robust |z| > 3.5 within segment) from the map, "
            "histogram, and tables. Headline KPIs remain computed on all transects."
            if has_outliers
            else "No `rate_outlier` transects flagged in the active dataset."
        ),
    )

    segments = (
        sorted({s for s in tr["segment"].map(_dl._to_str).tolist() if s})
        if "segment" in tr.columns
        else []
    )
    if segments:
        selected_segment = str(
            st.sidebar.selectbox("Segment", ["All segments", *segments], index=0)
        )
    else:
        selected_segment = "All segments"

    st.sidebar.divider()
    st.sidebar.subheader("Data Sources")
    st.sidebar.caption(f"Directory: `{get_data_dir()}`")
    st.sidebar.markdown(
        "\n".join(
            _format_source_status(
                tr=tr,
                mg=mg,
                sh=sh,
                patches_df=patches_df,
                val_df=val_df,
                tr_mock=tr_mock,
                mg_mock=mg_mock,
                load_errors=load_errors,
                opt_errors=opt_errors,
            )
        )
    )
    return year, before, after, erosion_threshold, hide_outliers, selected_segment


def _render_kpis(
    data_mode: str,
    mode_detail: str,
    year: int,
    before: int,
    after: int,
    a_year: float,
    change_ba: float,
    kpi: dict[str, Any],
    outliers: dict[str, Any],
    erosion_threshold: float,
) -> None:
    """Render top-level KPI summary cards (headline stats ignore the outlier toggle)."""
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Active Data Mode", data_mode, delta=mode_detail, delta_color="off")
    k2.metric(f"Area ({year})", _fmt_metric(a_year, ",.1f", " ha"))
    k3.metric(f"Change ({before}→{after})", _fmt_metric(change_ba, "+,.1f", " ha"))
    k4.metric(
        "Median Rate",
        _fmt_metric(kpi["median_rate_m_yr"], "+.2f", " m/yr"),
        help="Median rate of all valid transects in the active selection (robust to outliers).",
    )
    mean_delta = (
        f"excl. {outliers['n_outliers']} outliers: "
        f"{_fmt_metric(outliers['mean_excl_outliers_m_yr'], '+.2f', ' m/yr')}"
        if outliers["n_outliers"] > 0
        else "0 flagged outliers"
    )
    k5.metric(
        "Mean Rate",
        _fmt_metric(kpi["mean_rate_m_yr"], "+.2f", " m/yr"),
        delta=mean_delta,
        delta_color="off",
        help=f"Raw mean is outlier-sensitive. {outliers['n_outliers']} transects carry the rate_outlier flag.",
    )
    k6.metric(
        "Hotspots",
        f"{kpi['n_hotspots']} / {kpi['n_valid']}",
        delta=f"≤ {erosion_threshold:.2f} m/yr",
        delta_color="off",
    )


def _render_erosion_tab(
    tr_view: pd.DataFrame,
    sh: pd.DataFrame,
    before: int,
    after: int,
    center: tuple[float, float],
    tr_mock: bool,
    yr_warn: str | None,
    summary: dict[str, Any],
    view_outliers: dict[str, Any],
    seg_summary: pd.DataFrame,
    n_outliers: int,
) -> None:
    """Render interactive erosion map, rate histogram, and hotspot tables."""
    if yr_warn:
        st.warning(yr_warn)

    fmap = build_erosion_map(
        tr_view,
        sh_df=sh,
        before=before,
        after=after,
        center=center,
        tr_mock=tr_mock,
    )
    st_folium(
        fmap,
        height=520,
        use_container_width=True,
        returned_objects=[],
        key="erosion_map",
    )

    st.plotly_chart(build_rate_histogram(tr_view, tr_mock=tr_mock), width="stretch")

    hidden_note = f" (hiding {n_outliers} outliers)" if n_outliers else ""
    outlier_parts = ""
    if not n_outliers and view_outliers["n_outliers"] > 0:
        outlier_parts = (
            f" | Outliers flagged: **{view_outliers['n_outliers']}**"
            f" | Mean (excl. outliers): **{_fmt_metric(view_outliers['mean_excl_outliers_m_yr'], '+.2f', ' m/yr')}**"
        )
    st.caption(
        f"Valid transects: **{summary['n_valid']}** / {summary['n_total']}{hidden_note} | "
        f"Eroding: **{summary['n_eroding']}** | "
        f"Accreting: **{summary['n_accreting']}** | "
        f"Missing rate: **{summary['n_missing']}** | "
        f"Min: **{_fmt_metric(summary['min_rate_m_yr'], '+.2f', ' m/yr')}** | "
        f"Median: **{_fmt_metric(summary['median_rate_m_yr'], '+.2f', ' m/yr')}** | "
        f"Max: **{_fmt_metric(summary['max_rate_m_yr'], '+.2f', ' m/yr')}**"
        f"{outlier_parts}"
    )

    c_ero, c_acc = st.columns(2)
    with c_ero:
        st.subheader("Top Eroding Transects")
        if summary["top_erosion"].empty:
            st.info("No eroding transects (`rate_m_yr < 0`) in the current selection.")
        else:
            st.dataframe(summary["top_erosion"], width="stretch", hide_index=True)

    with c_acc:
        st.subheader("Top Accreting Transects")
        if summary["top_accretion"].empty:
            st.info("No accreting transects (`rate_m_yr > 0`) in the current selection.")
        else:
            st.dataframe(summary["top_accretion"], width="stretch", hide_index=True)

    if not seg_summary.empty:
        st.subheader("Rate Summary by Segment")
        st.dataframe(seg_summary, width="stretch", hide_index=True)

    if not summary["hotspots"].empty:
        with st.expander(
            f"All erosion hotspots (rate ≤ {summary['erosion_threshold']:.2f} m/yr: "
            f"{summary['n_hotspots']})"
        ):
            st.dataframe(summary["hotspots"], width="stretch", hide_index=True)


def _render_comparison_tab(
    sh: pd.DataFrame,
    tr: pd.DataFrame,
    before: int,
    after: int,
    center: tuple[float, float],
    tr_mock: bool,
    a_before: float,
    a_after: float,
    change_ba: float,
    ndvi_before: float,
    ndvi_after: float,
) -> None:
    """Render synchronized DualMap Before/After view and comparison metric cards."""
    if sh.empty:
        st.info(
            "No `data/shorelines.geojson` overlay found; synchronized panes display "
            "imagery and transects without shoreline vectors."
        )

    dm = build_comparison_map(
        sh,
        tr,
        before=before,
        after=after,
        center=center,
        tr_mock=tr_mock,
    )
    comparison_html = dm.get_root().render()
    if hasattr(st, "iframe"):
        st.iframe(comparison_html, height=500)
    else:
        components.html(comparison_html, height=500)

    m1, m2, m3 = st.columns(3)
    m1.metric(f"Area {before}", _fmt_metric(a_before, ",.1f", " ha"))
    m2.metric(f"Area {after}", _fmt_metric(a_after, ",.1f", " ha"))
    m3.metric("Change", _fmt_metric(change_ba, "+,.1f", " ha"))

    if np.isfinite(ndvi_before) or np.isfinite(ndvi_after):
        ndvi_delta = (
            ndvi_after - ndvi_before
            if (np.isfinite(ndvi_before) and np.isfinite(ndvi_after))
            else float("nan")
        )
        n1, n2, n3 = st.columns(3)
        n1.metric(f"Mean NDVI {before}", _fmt_metric(ndvi_before, ".3f"))
        n2.metric(f"Mean NDVI {after}", _fmt_metric(ndvi_after, ".3f"))
        n3.metric("NDVI Change", _fmt_metric(ndvi_delta, "+.3f"))


def _render_mangrove_tab(
    mg: pd.DataFrame,
    patches_df: pd.DataFrame | None,
    mg_mock: bool,
) -> None:
    """Render mangrove extent, loss/gain/net change, NDVI, and patch health views."""
    st.plotly_chart(build_mangrove_area_chart(mg, mg_mock=mg_mock), width="stretch")

    change_fig = build_mangrove_change_chart(mg, mg_mock=mg_mock)
    if change_fig is not None:
        st.plotly_chart(change_fig, width="stretch")

    ndvi_fig = build_ndvi_chart(mg, mg_mock=mg_mock)
    if ndvi_fig is not None:
        st.plotly_chart(ndvi_fig, width="stretch")

    if patches_df is not None and not patches_df.empty:
        patch_fig = build_patch_health_chart(patches_df, mg_mock=False)
        if patch_fig is not None:
            st.plotly_chart(patch_fig, width="stretch")
        st.subheader("Mangrove Patch Health")
        st.dataframe(patches_df, width="stretch", hide_index=True)
    else:
        st.info(
            "Per-patch mangrove health data (`data/mangrove_patches.csv`) is not present. "
            "Export `MangroveAnalysis.patches` to inspect patch-level NDVI trends."
        )


def _render_validation_exports_tab(
    tr: pd.DataFrame,
    tr_view: pd.DataFrame,
    mg: pd.DataFrame,
    val_df: pd.DataFrame | None,
    year: int,
    tr_mock: bool,
    mg_mock: bool,
) -> None:
    """Render real validation metrics (when available), filtered transects, and downloads."""
    st.subheader("Validation Metrics")
    if val_df is not None and not val_df.empty:
        st.dataframe(val_df, width="stretch", hide_index=True)
    else:
        st.info(
            "Real validation metrics (`data/validation_metrics.csv`) are pending. "
            "Model accuracy metrics (IoU, F1, shoreline error) are never fabricated from mock data."
        )

    st.subheader(f"Filtered Transects Preview ({year})")
    preview_df = tr_view.drop(columns=["coords", "parts"], errors="ignore")
    if preview_df.empty:
        st.info(f"No transect records available for {year}.")
    else:
        st.dataframe(preview_df, width="stretch", hide_index=True)

    st.subheader("Exports")
    tr_tag = " (MOCK)" if tr_mock else ""
    mg_tag = " (MOCK)" if mg_mock else ""
    export_filtered = st.checkbox("Limit transect exports to selected year", value=False)
    export_tr = tr_view if export_filtered else tr

    c1, c2, c3 = st.columns(3)
    c1.download_button(
        f"Transects CSV{tr_tag}",
        dataframe_to_csv_bytes(export_tr),
        "cemt_coringa_mock.csv" if tr_mock else "cemt_coringa_transects.csv",
        "text/csv",
        key="dl_transects_csv",
    )
    c2.download_button(
        f"Transects GeoJSON{tr_tag}",
        transects_to_geojson_bytes(export_tr),
        "cemt_coringa_transects_mock.geojson" if tr_mock else "cemt_coringa_transects.geojson",
        "application/geo+json",
        key="dl_transects_geojson",
    )
    c3.download_button(
        f"Mangrove CSV{mg_tag}",
        dataframe_to_csv_bytes(mg),
        "cemt_coringa_mangrove_mock.csv" if mg_mock else "cemt_coringa_mangrove.csv",
        "text/csv",
        key="dl_mangrove_csv",
    )


def main() -> None:
    """Render the CEMT Coringa coastal erosion and mangrove health dashboard."""
    tr, mg, sh, tr_mock, mg_mock, load_errors = _load_data_with_errors()
    patches_df, val_df, opt_errors = load_optional_data()
    any_mock = tr_mock or mg_mock

    st.set_page_config(
        page_title="CEMT Coringa (MOCK)" if any_mock else "CEMT Coringa",
        layout="wide",
    )
    st.title("CEMT Coringa: erosion and mangroves")
    _render_banners(tr_mock, mg_mock, load_errors, opt_errors)

    year, before, after, erosion_threshold, hide_outliers, selected_segment = _render_sidebar(
        mg=mg,
        tr=tr,
        sh=sh,
        patches_df=patches_df,
        val_df=val_df,
        tr_mock=tr_mock,
        mg_mock=mg_mock,
        load_errors=load_errors,
        opt_errors=opt_errors,
    )

    tr_scoped = (
        tr[tr["segment"].map(_dl._to_str) == selected_segment].reset_index(drop=True)
        if selected_segment != "All segments" and "segment" in tr.columns
        else tr
    )
    tr_year = filter_transects_for_year(tr_scoped, year)
    tr_view = hide_outlier_transects(tr_year) if hide_outliers else tr_year
    tr_map = hide_outlier_transects(tr_scoped) if hide_outliers else tr_scoped
    yr_warn = missing_transect_year_warning(tr_scoped, year)
    summary = summarize_hotspots(tr_view, top_n=5, erosion_threshold=erosion_threshold)
    kpi = summarize_hotspots(tr_year, top_n=0, erosion_threshold=erosion_threshold)
    outliers = outlier_stats(tr_year)
    view_outliers = outlier_stats(tr_view)
    seg_summary = summarize_segments(tr_view)
    center = map_center(tr_scoped)

    a_year = _year_scalar(mg, year, "area_ha")
    a_before = _year_scalar(mg, before, "area_ha")
    a_after = _year_scalar(mg, after, "area_ha")
    change_ba = (
        a_after - a_before
        if (np.isfinite(a_before) and np.isfinite(a_after))
        else float("nan")
    )
    ndvi_before = _year_scalar(mg, before, "mean_ndvi")
    ndvi_after = _year_scalar(mg, after, "mean_ndvi")

    data_mode, mode_detail = _data_mode_info(tr_mock, mg_mock)
    _render_kpis(
        data_mode=data_mode,
        mode_detail=mode_detail,
        year=year,
        before=before,
        after=after,
        a_year=a_year,
        change_ba=change_ba,
        kpi=kpi,
        outliers=outliers,
        erosion_threshold=erosion_threshold,
    )

    tab_map, tab_cmp, tab_mg, tab_val = st.tabs([
        "Erosion & Shorelines",
        "Before / After Comparison",
        "Mangrove Health",
        "Validation & Exports",
    ])
    with tab_map:
        _render_erosion_tab(
            tr_view=tr_view,
            sh=sh,
            before=before,
            after=after,
            center=center,
            tr_mock=tr_mock,
            yr_warn=yr_warn,
            summary=summary,
            view_outliers=view_outliers,
            seg_summary=seg_summary,
            n_outliers=outliers["n_outliers"] if hide_outliers else 0,
        )
    with tab_cmp:
        _render_comparison_tab(
            sh=sh,
            tr=tr_map,
            before=before,
            after=after,
            center=center,
            tr_mock=tr_mock,
            a_before=a_before,
            a_after=a_after,
            change_ba=change_ba,
            ndvi_before=ndvi_before,
            ndvi_after=ndvi_after,
        )
    with tab_mg:
        _render_mangrove_tab(mg=mg, patches_df=patches_df, mg_mock=mg_mock)
    with tab_val:
        _render_validation_exports_tab(
            tr=tr_map,
            tr_view=tr_view,
            mg=mg,
            val_df=val_df,
            year=year,
            tr_mock=tr_mock,
            mg_mock=mg_mock,
        )


if __name__ == "__main__" or st.runtime.exists():
    main()
