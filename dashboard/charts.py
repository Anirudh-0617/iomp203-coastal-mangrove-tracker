"""Plotly figure builders for the CEMT Coringa coastal dashboard.

Provides:
  - build_mangrove_area_chart: Yearly mangrove extent (ha) bar chart.
  - build_mangrove_change_chart: Yearly loss, gain, and net change (ha) when present.
  - build_ndvi_chart: Yearly mean mangrove NDVI trend when present.
  - build_rate_histogram: Distribution of transect shoreline change rates (m/yr).
  - build_patch_health_chart: Per-patch NDVI / health trends when mangrove_patches.csv exists.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

PRIMARY_TEAL = "#0E7490"
MANGROVE_EMERALD = "#0D9488"
GAIN_GREEN = "#16A34A"
LOSS_RED = "#DC2626"
EROSION_RED = "#D73027"
ACCRETION_GREEN = "#1A9850"
SLATE_TEXT = "#0F172A"
MUTED_SLATE = "#64748B"
GRID_COLOR = "#E2E8F0"

_PATCH_PALETTE = (
    "#0E7490",
    "#059669",
    "#2563EB",
    "#D97706",
    "#DC2626",
    "#7C3AED",
    "#0891B2",
    "#65A30D",
    "#EA580C",
    "#4F46E5",
    "#BE185D",
    "#475569",
)


def _mock_tag(is_mock: bool) -> str:
    return " (MOCK)" if is_mock else ""


def _apply_coastal_layout(
    fig: go.Figure,
    title: str,
    xaxis_title: str | None = None,
    yaxis_title: str | None = None,
    height: int = 380,
) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=SLATE_TEXT)),
        template="plotly_white",
        height=height,
        margin=dict(l=52, r=24, t=56, b=46),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(color=SLATE_TEXT, size=12),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(255,255,255,0.7)",
        ),
    )
    fig.update_xaxes(
        title_text=xaxis_title,
        showgrid=False,
        linecolor="#CBD5E1",
        zeroline=False,
    )
    fig.update_yaxes(
        title_text=yaxis_title,
        gridcolor=GRID_COLOR,
        linecolor="#CBD5E1",
        zeroline=False,
    )
    return fig


def _empty_figure(title: str, message: str, height: int = 340) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=14, color=MUTED_SLATE),
    )
    _apply_coastal_layout(fig, title=title, height=height)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


def _clean_numeric_series(series: pd.Series) -> pd.Series:
    num = pd.to_numeric(series, errors="coerce").astype(float)
    return num.where(np.isfinite(num))


def _set_integer_year_axis(fig: go.Figure, years: pd.Series) -> None:
    uniq = sorted({int(y) for y in pd.to_numeric(years, errors="coerce").dropna()})
    if uniq:
        fig.update_xaxes(tickmode="array", tickvals=uniq, ticktext=[str(y) for y in uniq])


def build_mangrove_area_chart(
    mg_df: pd.DataFrame | None,
    mg_mock: bool = False,
) -> go.Figure:
    """Build bar chart of yearly mangrove extent (ha)."""
    title = f"Mangrove area per year (ha{_mock_tag(mg_mock)})"
    if mg_df is None or mg_df.empty or not {"year", "area_ha"}.issubset(mg_df.columns):
        return _empty_figure(title, "No mangrove area data available.")

    df = mg_df[["year", "area_ha"]].copy()
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df["area_ha"] = _clean_numeric_series(df["area_ha"])
    df = df.dropna(subset=["year", "area_ha"]).sort_values("year")
    if df.empty:
        return _empty_figure(title, "No valid mangrove area values available.")

    show_text = len(df) <= 12
    fig = go.Figure(
        go.Bar(
            x=df["year"].astype(int),
            y=df["area_ha"],
            name="Mangrove area (ha)",
            marker=dict(color=PRIMARY_TEAL, line=dict(color="#0C4A6E", width=0.6)),
            text=df["area_ha"].map(lambda v: f"{v:,.1f}") if show_text else None,
            textposition="outside" if show_text else None,
            hovertemplate="Year %{x}<br>Area: %{y:,.1f} ha<extra></extra>",
        )
    )
    _apply_coastal_layout(fig, title=title, xaxis_title="Year", yaxis_title="Area (ha)")
    _set_integer_year_axis(fig, df["year"])
    ymax = float(df["area_ha"].max())
    if ymax > 0:
        fig.update_yaxes(range=[0, ymax * 1.14])
    fig.update_layout(showlegend=False)
    return fig


def build_mangrove_change_chart(
    mg_df: pd.DataFrame | None,
    mg_mock: bool = False,
) -> go.Figure | None:
    """Build yearly mangrove loss, gain, and net change (ha) chart when columns exist.

    Returns ``None`` when none of ``loss_ha``, ``gain_ha``, or ``net_change_ha``
    are present with finite values.
    """
    if mg_df is None or mg_df.empty or "year" not in mg_df.columns:
        return None

    change_cols = ("loss_ha", "gain_ha", "net_change_ha")
    present = [c for c in change_cols if c in mg_df.columns]
    if not present:
        return None

    df = mg_df[["year", *present]].copy()
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    for col in present:
        df[col] = _clean_numeric_series(df[col])
    df = df.dropna(subset=["year"]).sort_values("year")
    if df.empty or not any(df[col].notna().any() for col in present):
        return None

    fig = go.Figure()
    if "gain_ha" in present and df["gain_ha"].notna().any():
        sub = df.dropna(subset=["gain_ha"])
        fig.add_trace(
            go.Bar(
                x=sub["year"].astype(int),
                y=sub["gain_ha"],
                name="Gain (ha)",
                marker_color=GAIN_GREEN,
                hovertemplate="Year %{x}<br>Gain: +%{y:,.2f} ha<extra></extra>",
            )
        )
    if "loss_ha" in present and df["loss_ha"].notna().any():
        sub = df.dropna(subset=["loss_ha"])
        fig.add_trace(
            go.Bar(
                x=sub["year"].astype(int),
                y=-sub["loss_ha"].abs(),
                customdata=sub["loss_ha"].abs(),
                name="Loss (ha)",
                marker_color=LOSS_RED,
                hovertemplate="Year %{x}<br>Loss: -%{customdata:,.2f} ha<extra></extra>",
            )
        )
    if "net_change_ha" in present and df["net_change_ha"].notna().any():
        sub = df.dropna(subset=["net_change_ha"])
        fig.add_trace(
            go.Scatter(
                x=sub["year"].astype(int),
                y=sub["net_change_ha"],
                name="Net change (ha)",
                mode="lines+markers",
                line=dict(color=SLATE_TEXT, width=2.5),
                marker=dict(size=7, color=SLATE_TEXT),
                hovertemplate="Year %{x}<br>Net change: %{y:+.2f} ha<extra></extra>",
            )
        )

    title = f"Annual mangrove loss, gain & net change (ha{_mock_tag(mg_mock)})"
    _apply_coastal_layout(fig, title=title, xaxis_title="Year", yaxis_title="Area change (ha)")
    fig.update_layout(barmode="relative", hovermode="x unified")
    fig.add_hline(y=0, line_dash="dash", line_color=MUTED_SLATE, line_width=1)
    _set_integer_year_axis(fig, df["year"])
    return fig


def build_ndvi_chart(
    mg_df: pd.DataFrame | None,
    mg_mock: bool = False,
) -> go.Figure | None:
    """Build yearly mean mangrove NDVI trend chart when ``mean_ndvi`` is present."""
    if mg_df is None or mg_df.empty or not {"year", "mean_ndvi"}.issubset(mg_df.columns):
        return None

    df = mg_df[["year", "mean_ndvi"]].copy()
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df["mean_ndvi"] = _clean_numeric_series(df["mean_ndvi"])
    df = df.dropna(subset=["year", "mean_ndvi"]).sort_values("year")
    if df.empty:
        return None

    yrs = df["year"].astype(int)
    vals = df["mean_ndvi"]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=yrs,
            y=vals,
            name="Mean NDVI",
            mode="lines+markers",
            line=dict(color=MANGROVE_EMERALD, width=3),
            marker=dict(size=8, color=PRIMARY_TEAL),
            hovertemplate="Year %{x}<br>Mean NDVI: %{y:.3f}<extra></extra>",
        )
    )

    if len(df) >= 3 and yrs.nunique() >= 2:
        slope, intercept = np.polyfit(yrs.to_numpy(float), vals.to_numpy(float), 1)
        fig.add_trace(
            go.Scatter(
                x=yrs,
                y=slope * yrs.to_numpy(float) + intercept,
                name=f"Trend ({slope:+.4f}/yr)",
                mode="lines",
                line=dict(color=MUTED_SLATE, width=1.8, dash="dash"),
                hovertemplate="Year %{x}<br>Trend: %{y:.3f}<extra></extra>",
            )
        )

    title = f"Mean mangrove NDVI per year{_mock_tag(mg_mock)}"
    _apply_coastal_layout(fig, title=title, xaxis_title="Year", yaxis_title="Mean NDVI")
    _set_integer_year_axis(fig, yrs)
    fig.update_layout(hovermode="x unified")
    return fig


def _extract_rate_values(tr_df: pd.DataFrame | None) -> np.ndarray:
    if tr_df is None or tr_df.empty:
        return np.array([], dtype=float)
    for col in ("rate_m_yr", "lrr", "epr"):
        if col in tr_df.columns:
            vals = _clean_numeric_series(tr_df[col]).dropna().to_numpy(float)
            if vals.size > 0:
                return vals
    return np.array([], dtype=float)


def build_rate_histogram(
    tr_df: pd.DataFrame | None,
    tr_mock: bool = False,
    nbins: int = 20,
) -> go.Figure:
    """Build histogram of transect shoreline change rates (m/yr)."""
    title = f"Shoreline change rate distribution (m/yr{_mock_tag(tr_mock)})"
    vals = _extract_rate_values(tr_df)
    if vals.size == 0:
        return _empty_figure(title, "No finite transect shoreline change rates available.")

    vmin, vmax = float(vals.min()), float(vals.max())
    if vmin == vmax:
        pad = max(0.25, abs(vmin) * 0.1)
        start, end = vmin - pad, vmax + pad
        size = (end - start) / 5.0
    else:
        span = vmax - vmin
        pad = span * 0.02
        start, end = vmin - pad, vmax + pad
        size = max((end - start) / max(int(nbins), 1), 1e-4)

    xbins = dict(start=start, end=end + 1e-9, size=size)
    erosion = vals[vals < 0]
    accretion = vals[vals >= 0]

    fig = go.Figure()
    if erosion.size > 0:
        fig.add_trace(
            go.Histogram(
                x=erosion,
                xbins=xbins,
                name="Erosion (< 0 m/yr)",
                marker_color=EROSION_RED,
                opacity=0.88,
                hovertemplate="Rate %{x:.2f} m/yr<br>Transects: %{y}<extra></extra>",
            )
        )
    if accretion.size > 0:
        fig.add_trace(
            go.Histogram(
                x=accretion,
                xbins=xbins,
                name="Accretion (>= 0 m/yr)",
                marker_color=ACCRETION_GREEN,
                opacity=0.88,
                hovertemplate="Rate %{x:.2f} m/yr<br>Transects: %{y}<extra></extra>",
            )
        )

    mean_rate = float(vals.mean())
    _apply_coastal_layout(
        fig,
        title=title,
        xaxis_title="Change rate (m/yr)  [− erosion | + accretion]",
        yaxis_title="Transects",
    )
    fig.update_layout(barmode="overlay", bargap=0.06)
    fig.add_vline(x=0.0, line_dash="dash", line_color=SLATE_TEXT, line_width=1.5)
    fig.add_vline(
        x=mean_rate,
        line_dash="dot",
        line_color=PRIMARY_TEAL,
        line_width=2,
        annotation_text=f"Mean: {mean_rate:+.2f} m/yr",
        annotation_position="top right",
    )
    return fig


def _select_top_patches(df: pd.DataFrame, max_patches: int) -> list[Any]:
    if "area_ha" in df.columns and df["area_ha"].notna().any():
        order = df.groupby("patch_id")["area_ha"].mean().sort_values(ascending=False)
        return order.index.tolist()[:max_patches]
    return sorted(df["patch_id"].dropna().unique().tolist())[:max_patches]


def build_patch_health_chart(
    patches_df: pd.DataFrame | None,
    mg_mock: bool = False,
    max_patches: int = 12,
) -> go.Figure | None:
    """Build per-patch mangrove NDVI / health chart when patch data exists.

    Supports both yearly per-patch tables (``year``, ``patch_id``, ``mean_ndvi`` /
    ``area_ha``) and summary patch-trend tables (``patch_id``, ``ndvi_slope_yr`` /
    ``mean_ndvi_overall``). Returns ``None`` when ``patches_df`` is ``None`` or empty.
    """
    if patches_df is None or patches_df.empty or "patch_id" not in patches_df.columns:
        return None

    df = patches_df.copy()
    has_year = "year" in df.columns and pd.to_numeric(df["year"], errors="coerce").notna().any()

    if has_year:
        df["year"] = pd.to_numeric(df["year"], errors="coerce")
        if "area_ha" in df.columns:
            df["area_ha"] = _clean_numeric_series(df["area_ha"])
        metric_col = None
        if "mean_ndvi" in df.columns:
            df["mean_ndvi"] = _clean_numeric_series(df["mean_ndvi"])
            if df["mean_ndvi"].notna().any():
                metric_col = "mean_ndvi"
        if metric_col is None and "area_ha" in df.columns and df["area_ha"].notna().any():
            metric_col = "area_ha"
        if metric_col is None:
            return None

        df = df.dropna(subset=["year", "patch_id", metric_col])
        if df.empty:
            return None

        keep_ids = _select_top_patches(df, max_patches=max_patches)
        total_patches = int(df["patch_id"].nunique())
        df = df[df["patch_id"].isin(keep_ids)].sort_values(["patch_id", "year"])

        fig = go.Figure()
        for idx, pid in enumerate(keep_ids):
            sub = df[df["patch_id"] == pid].sort_values("year")
            clr = _PATCH_PALETTE[idx % len(_PATCH_PALETTE)]
            if "area_ha" in sub.columns and metric_col == "mean_ndvi":
                custom = sub["area_ha"].fillna(np.nan)
                hover = (
                    f"Patch {pid}<br>Year %{{x}}<br>"
                    "NDVI: %{y:.3f}<br>Area: %{customdata:.2f} ha<extra></extra>"
                )
            else:
                custom = None
                label = "NDVI: %{y:.3f}" if metric_col == "mean_ndvi" else "Area: %{y:.2f} ha"
                hover = f"Patch {pid}<br>Year %{{x}}<br>{label}<extra></extra>"

            fig.add_trace(
                go.Scatter(
                    x=sub["year"].astype(int),
                    y=sub[metric_col],
                    customdata=custom,
                    name=f"Patch {pid}",
                    mode="lines+markers",
                    line=dict(color=clr, width=2.2),
                    marker=dict(size=6, color=clr),
                    hovertemplate=hover,
                )
            )

        suffix = f" (top {len(keep_ids)} of {total_patches} patches)" if total_patches > len(keep_ids) else ""
        metric_title = "NDVI health" if metric_col == "mean_ndvi" else "area"
        yaxis = "Mean NDVI" if metric_col == "mean_ndvi" else "Patch area (ha)"
        title = f"Per-patch mangrove {metric_title} over time{_mock_tag(mg_mock)}{suffix}"
        _apply_coastal_layout(fig, title=title, xaxis_title="Year", yaxis_title=yaxis)
        _set_integer_year_axis(fig, df["year"])
        fig.update_layout(hovermode="x unified")
        return fig

    # Summary table fallback (e.g. MangroveAnalysis.patch_trends)
    for col in ("ndvi_slope_yr", "mean_ndvi_overall", "net_area_change_ha"):
        if col in df.columns:
            df[col] = _clean_numeric_series(df[col])
    if "ndvi_slope_yr" in df.columns and df["ndvi_slope_yr"].notna().any():
        sub = df.dropna(subset=["ndvi_slope_yr"]).sort_values("ndvi_slope_yr").head(max_patches)
        colors = [LOSS_RED if v < 0 else GAIN_GREEN for v in sub["ndvi_slope_yr"]]
        fig = go.Figure(
            go.Bar(
                x=[f"Patch {pid}" for pid in sub["patch_id"]],
                y=sub["ndvi_slope_yr"],
                marker_color=colors,
                hovertemplate="%{x}<br>NDVI slope: %{y:+.4f}/yr<extra></extra>",
            )
        )
        title = f"Per-patch NDVI trend slope (per year{_mock_tag(mg_mock)})"
        _apply_coastal_layout(fig, title=title, xaxis_title="Patch", yaxis_title="NDVI slope (/yr)")
        fig.add_hline(y=0.0, line_dash="dash", line_color=MUTED_SLATE, line_width=1)
        fig.update_layout(showlegend=False)
        return fig

    if "mean_ndvi_overall" in df.columns and df["mean_ndvi_overall"].notna().any():
        sub = df.dropna(subset=["mean_ndvi_overall"]).head(max_patches)
        fig = go.Figure(
            go.Bar(
                x=[f"Patch {pid}" for pid in sub["patch_id"]],
                y=sub["mean_ndvi_overall"],
                marker_color=MANGROVE_EMERALD,
                hovertemplate="%{x}<br>Mean NDVI: %{y:.3f}<extra></extra>",
            )
        )
        title = f"Per-patch overall mean NDVI{_mock_tag(mg_mock)}"
        _apply_coastal_layout(fig, title=title, xaxis_title="Patch", yaxis_title="Mean NDVI")
        fig.update_layout(showlegend=False)
        return fig

    return None
