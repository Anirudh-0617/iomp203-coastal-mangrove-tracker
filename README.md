# Coastal Erosion & Mangroves Health Satellite Tracker

IOMP 203 (SDG 14, target 14.2). Measures shoreline change (m/yr) and mangrove area and health for the Coringa / Godavari delta (Andhra Pradesh), 2018 to 2025, using Sentinel-2 and Sentinel-1 in Google Earth Engine, and shows the results on a Streamlit + Folium dashboard.

## Goal

- Shoreline change rates from yearly water masks, checked against 3 to 5 hand-digitised shorelines.
- Mangrove area, net change and NDVI health per patch, with a no-ML baseline and a U-Net comparison.
- Interactive dashboard: year slider, erosion hotspot threshold filter, outlier filter & robust rate metrics (`Median Rate`, outlier-excluded mean) with per-segment breakdown, synchronized Before/After comparison map and area/NDVI metrics, erosion map and rate histogram, mangrove area/change/NDVI/patch charts, validation metrics table, and CSV/GeoJSON exports.

Working notes: `IOMP 203 Working Doc.md`.

## Setup

1. Google Earth Engine account approved (non-commercial), linked to a Google Cloud project.
2. Create and activate a Python 3.10–3.13 environment (verified on Python 3.13; Python 3.15 currently lacks a `scikit-image` wheel):
   ```
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Authenticate Earth Engine once (`earthengine authenticate`, which creates/refreshes OAuth credentials in `~/.config/earthengine/credentials`) and link a Google Cloud project (required for live `src/gee_composites.py` calls; optional if running offline on `data/coringa_sources/`):
   ```
   .venv/bin/earthengine authenticate
   .venv/bin/earthengine set_project <PROJECT_ID>
   ```
   *(Or pass `--project <PROJECT_ID>` / set `EE_PROJECT` at runtime.)*
4. Colab (optional, for U-Net training): use a GPU runtime (`notebooks/coringa_pipeline.ipynb`).

## Run

1. Run the unit tests and module self-tests:
   ```
   .venv/bin/python -m unittest discover -s tests -v
   .venv/bin/python src/gee_composites.py --self-check
   ```
2. Run the real-data Coringa pipeline (`2018–2025` archive in `data/coringa_sources/`):
   - Spectral baseline (water masks, shorelines, DSAS transects, mangrove area & patch NDVI, Sentinel-1 backscatter, Figures `f1, f3–f8`, Tables `t1–t4, s1`, `baseline_validation.json`):
     ```
     .venv/bin/python scripts/run_coringa_baseline.py --stage all
     ```
   - Transect orientation check & robust shoreline-rate summary (`rate_outlier` flag in `data/transects.geojson` and `report/tables/t3b_rate_robust.csv`):
     ```
     .venv/bin/python scripts/check_transect_orientation.py
     .venv/bin/python scripts/rate_summary.py
     ```
   - 7-band U-Net (`smp.Unet` ResNet-34, `2018–2024` train / `2025` holdout, `t5_baseline_vs_unet.csv`, `data/validation_metrics.csv`, Figures `f9–f10`; also supports `--prepare-only` and `--eval-only`):
     ```
     .venv/bin/python scripts/run_unet_coringa.py --train-eval
     ```
   - Spatial-holdout U-Net test (`2018–2024` outside held-out row block `[3608, 5052)` with `256` px buffer vs GMW 2024 persistence on valid `2025` pixels -> `data/unet_coringa_spatial.pt`, `report/tables/unet_spatial_holdout.json`; supports `--epochs` and `--eval-only`):
     ```
     .venv/bin/python scripts/run_unet_spatial.py
     ```
   - Visual GMW v4.1.12 sample audit (2025 Esri Wayback WMTS vs Sentinel-2 RGB across 4 Coringa diagnostic windows -> `report/figures/f12_gmw_visual_audit.png`, `report/tables/gmw_visual_audit.csv`):
     ```
     .venv/bin/python scripts/audit_gmw_sample.py
     ```
   - Interactive notebook walkthrough: open and run `notebooks/coringa_pipeline.ipynb` (20 cells mirroring the baseline + U-Net pipeline).
3. Optional live Google Earth Engine exports (`src/gee_composites.py`):
   ```
   .venv/bin/python src/gee_composites.py --years 2018 2025 --aoi expanded --include-scl2 --export
   ```
   Even when `~/.config/earthengine/credentials` refreshes OAuth tokens automatically, a linked Cloud project via `.venv/bin/earthengine set_project <PROJECT_ID>` or `--project <PROJECT_ID>` (or `EE_PROJECT`) is required for live Earth Engine calls. `--aoi expanded` targets `(82.15, 16.50, 82.40, 17.02)` instead of the legacy default `(82.2, 16.7, 82.4, 16.9)`, and `--include-scl2` retains `SCL=2` dark coastal water pixels in `PB 02.12` (`2018–2021`) scenes. Copy exported Drive GeoTIFFs into `data/`.
4. Evaluate hand-digitised QGIS reference shorelines (`data/reference_shorelines_utm44n.geojson`):
   Starter high-resolution Esri Wayback chips (`data/wayback_chips/`, fetched via `--fetch-chips`) support manual digitisation in QGIS. Once 3–5 multi-year reference shorelines are digitised in `EPSG:32644` with an integer `year` column and saved to `data/reference_shorelines_utm44n.geojson` (kept by `.gitignore` via `!data/reference*.geojson`), evaluate corridor and per-segment transect shoreline accuracy via `scripts/eval_reference_shorelines.py`:
   ```
   .venv/bin/python scripts/eval_reference_shorelines.py --self-check
   .venv/bin/python scripts/eval_reference_shorelines.py --fetch-chips
   .venv/bin/python scripts/eval_reference_shorelines.py --eval
   ```
   `--eval` writes `report/tables/reference_shoreline_corridor.csv` and `report/tables/reference_shoreline_transects.csv` (using `src/metrics.py` without inventing missing human shorelines).
5. Start the dashboard (optional: set `CEMT_DATA_DIR=/path/to/dir` to override `data/`):
   ```
   .venv/bin/streamlit run dashboard/app.py
   ```
6. Report drafts, slides outline, figures, tables, and literature notes live in `report/`.

## Folder map

| Folder | Contents |
|---|---|
| `data/` | Local inputs/exports: `coringa_sources/` archive, `wayback_chips/`, masks, shorelines, transects, mangrove CSVs, validation CSV, model weights. Large files are git-ignored; `*reference*.geojson` and `*baseline*.geojson` are tracked. |
| `scripts/` | Pipeline, audit, and validation scripts (`audit_gmw_sample.py`, `check_transect_orientation.py`, `eval_reference_shorelines.py`, `rate_summary.py`, `run_coringa_baseline.py`, `run_unet_coringa.py`, `run_unet_spatial.py`). |
| `notebooks/` | Interactive Jupyter/Colab notebook (`coringa_pipeline.ipynb`) reproducing the 2018–2025 Coringa baseline and U-Net pipeline. |
| `src/` | Reusable Python modules (`gee_composites.py`, `shoreline.py`, `mangrove.py`, `metrics.py`, `unet.py`). |
| `tests/` | Unit and regression tests (`unittest`). |
| `dashboard/` | Modular Streamlit + Folium app (`app.py` entry point & UI layout, `data_loader.py` caching/validation/exports, `map_view.py` Folium/DualMap builders, `charts.py` Plotly figures). |
| `.streamlit/` | Streamlit configuration (`config.toml` headless server and coastal theme). |
| `report/` | Figures, result tables, report and slides. |

## Dashboard architecture (`dashboard/` & `.streamlit/`)

- **`.streamlit/config.toml`** — Sets `[server] headless = true`, disables usage stats, and configures the light coastal theme.
- **`dashboard/data_loader.py`** — Loads and validates `data/` (or `$CEMT_DATA_DIR`) inputs with `mtime` cache-busting, handles `EPSG:32644` → `EPSG:4326` reprojection, `MultiLineString` geometries, `rate_outlier` (`bool`) and `segment` (`str`) preservation with safe defaults, duplicate-year aggregation, `NaN`/non-finite guards, hotspot/segment/outlier summaries (`summarize_hotspots`, `summarize_segments`, `outlier_stats`, `hide_outlier_transects`), flagged seeded mock fallbacks for missing/corrupt core files, and `None` return (never fake accuracy) for absent optional files, plus CSV/GeoJSON export serializers.
- **`dashboard/map_view.py`** — Builds the single-pane Folium erosion map (`build_erosion_map` with `Esri.WorldImagery` + `OpenStreetMap` fallback, `MiniMap`, `Fullscreen`, erosion/accretion `LinearColormap` with gray `NaN` handling, dashed `[OUTLIER]` transects + segment tooltips, and optional `Shorelines` `LayerControl`) and the synchronized `DualMap` comparison view (`build_comparison_map`).
- **`dashboard/charts.py`** — Builds Plotly figures for yearly mangrove area (`build_mangrove_area_chart`), loss/gain/net change (`build_mangrove_change_chart`), mean NDVI trend (`build_ndvi_chart`), shoreline rate distribution (`build_rate_histogram`), and per-patch mangrove health (`build_patch_health_chart`).
- **`dashboard/app.py`** — Wires the sidebar (`Year` slider, `Before`/`After` selectors, erosion hotspot threshold slider, `Hide rate outliers` toggle, `Segment` selector when named segments exist, data source status), top KPI row (`Median Rate`, `Mean Rate` with outlier-excluded delta), 4 tabs (`Erosion & Shorelines` including per-segment summary, `Before / After Comparison`, `Mangrove Health`, `Validation & Exports`), and CSV/GeoJSON download buttons.

## Dashboard data formats (`data/`)

`dashboard/data_loader.py` (used by `dashboard/app.py`) loads real files from `data/` (or `$CEMT_DATA_DIR`) when they exist, falls back to flagged seeded mock data for any missing core file (`transects.geojson`, `mangrove.csv`), and displays an `st.error` banner plus mock fallback if an existing file is malformed or empty:

- **`data/transects.geojson`** — GeoJSON `FeatureCollection` of transect `LineString` or `MultiLineString` features (`EPSG:4326`, or any CRS readable by GeoPandas which is reprojected on load). Produced by `src/shoreline.py` (`shoreline_change(...).to_crs("EPSG:4326").to_file("data/transects.geojson")`; requires a projected CRS on the baseline/masks, oriented so the **sea is to the right** of the baseline direction — negative rates indicate landward erosion and positive rates indicate seaward accretion).
  - Rate property (first present used): `rate_m_yr`, `lrr`, or `epr` (`float`, m/yr; negative = erosion, positive = accretion; `null`/`NaN` drawn in gray).
  - Optional properties: `transect` or `transect_id` (int/str), `year` (int; omit for multi-year overall rates; when present, the Year slider filters matching years while keeping undated/`null` rows visible), `segment` (str, coastal baseline segment label such as `gautami_outer`; defaults to `""` when absent), `rate_outlier` (bool, added by `scripts/rate_summary.py` for `|rate| > 100 m/yr` or robust `|z| > 3.5` within segment; defaults to `False` when absent; surfaced via dashed map markers, `Hide rate outliers`, and robust rate KPIs), `epr` (float), `lrr` (float), `n_years` (int).
- **`data/mangrove.csv`** — CSV with one row per year (matches `MangroveAnalysis.yearly.to_csv("data/mangrove.csv", index=False)` from `src/mangrove.py`; duplicate years are aggregated by summing areas/changes and computing an area-weighted mean NDVI).
  - Required columns: `year` (`int`), `area_ha` (`float`, hectares).
  - Optional columns: `mean_ndvi` (coerced to numeric; plots an additional yearly NDVI trend chart with linear trendline when ≥3 finite points exist); `loss_ha`, `gain_ha`, `net_change_ha` (plotted in the annual mangrove change chart when numeric non-`NaN` values are present); `water_threshold`.
- **`data/shorelines.geojson`** *(optional)* — GeoJSON `FeatureCollection` of `LineString` or `MultiLineString` shoreline features (`EPSG:4326` or projected CRS) with a `year` (`int`) property; `Before` and `After` shorelines are overlaid on the Folium maps when present.
- **`data/mangrove_patches.csv`** *(optional; never mocked when absent)* — Per-patch mangrove health CSV (matches `MangroveAnalysis.patches.to_csv("data/mangrove_patches.csv", index=False)` from `src/mangrove.py`, or summary `MangroveAnalysis.patch_trends`).
  - Required columns: `year` (`int`), `patch_id` (alias `patch` accepted), plus at least one of `area_ha` or `mean_ndvi`.
  - Optional columns: `pixel_count` (`Int64`), `centroid_x`, `centroid_y`, `mean_ndvi_overall`, `ndvi_slope_yr`.
- **`data/validation_metrics.csv`** *(optional; returns `None` when absent and never fabricated from mock data)* — Validation accuracy and error summary CSV (must contain ≥2 columns and ≥1 finite numeric metric). Supports per-class metrics from `src/metrics.py` (`classification_metrics(...)["per_class"]`: `class_id`, `class_name`, `support`, `tp`, `fp`, `fn`, `precision`, `recall`, `f1`, `iou`), shoreline error columns (`mae_m`, `rmse_m`, `median_m`, `p95_m`, `max_m`, `hausdorff_m`), or baseline vs U-Net comparison tables (`mean_iou`, `macro_f1`, `overall_accuracy`, `dice`, `baseline`, `unet`).

`requirements.txt` lists the Python libraries. `.gitignore` keeps data exports, model weights and environments out of git.
