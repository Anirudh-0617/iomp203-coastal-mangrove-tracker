# IOMP 203 working doc: Coastal erosion and mangrove tracker

2026-12-18

## Project snapshot

- **Title:** Coastal Erosion & Mangroves Health Satellite Tracker (sheet no. 203)
- **SDG:** 14 Life Below Water (target 14.2, protect coastal ecosystems). Secondary: SDG 13, SDG 15.
- **TRL:** 3 (proof of concept). **Score in sheet:** 86.
- **Method named in the sheet:** Sentinel-1/2 imagery in Google Earth Engine, NDVI/NDWI indices, U-Net segmentation, interactive analytics dashboard.
- **Goal in one line:** measure shoreline change (m/yr) and mangrove area and health for one coastal site over several years, and show it on a dashboard.

## Decisions to lock first

Fill the answer after each item.

- [x] **Study site** (about 20 x 20 km). Options: Coringa / Godavari delta (Andhra Pradesh), Sundarbans (West Bengal), Bhitarkanika (Odisha), Pichavaram (Tamil Nadu). Answer: Coringa / Godavari delta (Andhra Pradesh).
- [x] **Years covered.** Suggested 2018 to 2025. Answer: 2018 to 2025.
- [x] **Data.** Sentinel-2 + Sentinel-1 only, or add Landsat for older years? Answer: Sentinel-2 + Sentinel-1 only (no Landsat).
- [x] **Mangrove labels.** Global Mangrove Watch masks, cleaned by hand on a small area. Confirm licence and version. Answer: GMW v4.1.12 (2018–2025), CC BY 4.0, DOI 10.5281/zenodo.21346457 (cross-checked with ESA WorldCover v100/v200 CC BY 4.0 and 1,000 GMW v4.0 accuracy points; manual sample hand-cleaning still open).
- [x] **Dashboard tool.** Streamlit + Folium (suggested) or geemap. Answer: Streamlit + Folium.
- [x] **Shoreline validation.** Digitise 3 to 5 reference shorelines from high-resolution imagery. Answer: 3 to 5 hand-digitised shorelines.

## Setup checklist

- [ ] Google Earth Engine account approved (non-commercial use)
- [ ] Google Cloud project linked to Earth Engine
- [ ] Colab notebook working with GPU runtime
- [ ] GitHub repo created (README, folders: data, notebooks, src, dashboard, report)
- [x] Python libraries installed: earthengine-api, geemap, rasterio, geopandas, shapely, scikit-image, torch, segmentation-models-pytorch, streamlit, streamlit-folium, folium, plotly
- [ ] Google Drive folder for exports (GeoTIFF, GeoJSON)
- [ ] Bookmark: Sentinel-2 band list, Global Mangrove Watch, Global Forest Watch style viewers for sanity checks

## Work plan (8 weeks)

Add real dates next to each week once the college schedule is known.

### Week 1: site and first composites

- [x] Pick site and draw the area of interest polygon
- [ ] Cloud-masked yearly median composites in Earth Engine (use the SCL band)
- [x] Export one RGB preview per year and check it by eye

### Week 2: indices and water mask baseline

- [x] Compute NDVI, NDWI, MNDWI per year
- [x] Threshold water index (Otsu) to get a water mask per year
- [x] Check masks against RGB, note problem areas (mudflats, shadow)

### Week 3: shoreline and erosion rates

- [x] Extract shoreline line per year
- [x] Generate transects every 50 to 100 m
- [x] Compute end point rate and regression rate (m/yr), map hotspots

### Week 4: mangrove area and health

- [x] Mangrove mask per year (index threshold inside the coastal strip)
- [x] Area in hectares per year: loss, gain, net change
- [x] NDVI trend as a health score per patch
- [x] **Milestone:** working baseline demo with no ML

### Weeks 5 and 6: U-Net

- [x] Cut 256 x 256 patches (bands B2, B3, B4, B8, B11 plus NDVI, NDWI)
- [ ] Build labels (mangrove mask + water mask), clean a sample by hand
- [x] Train U-Net with Dice or focal loss, keep one year or one sub-area held out
- [x] Compare U-Net with the index baseline in one table

### Week 7: validation and dashboard

- [x] IoU, F1 per class, confusion matrix
- [ ] Shoreline error in metres against hand-digitised shorelines
- [x] Dashboard: year slider, `DualMap` side-by-side comparison (`streamlit-folium`), erosion map, outlier filter & segment/robust-rate KPIs, mangrove chart, export buttons

### Week 8: report and viva

- [ ] Report written, figures final
- [ ] Slides and 2-minute demo video
- [ ] Viva practice (see questions below)

## Deliverables checklist

- [x] Code repository with README and run instructions
- [x] Working dashboard (link or local demo)
- [ ] Project report (college template)
- [ ] Presentation slides
- [ ] Demo video as a backup if the live demo fails
- [x] Results tables and figures saved as files

## Report outline

Confirm the exact college template with your faculty, then map these sections to it.

1. Abstract
2. Introduction (coastal erosion, mangroves, why satellites)
3. Literature survey (shoreline extraction, water indices, mangrove mapping, U-Net for remote sensing)
4. Problem statement and objectives
5. Methodology (data, preprocessing, indices, shoreline and transects, U-Net)
6. Implementation (tools, pipeline, dashboard)
7. Results and discussion (tables, maps, baseline vs U-Net, errors)
8. Conclusion and future scope (more sites, field validation, automated updates)
9. References
10. Appendix (code snippets, band table, extra maps)

## Formula cheat sheet

- **NDVI** = (NIR - Red) / (NIR + Red). Sentinel-2: (B8 - B4) / (B8 + B4)
- **NDWI** = (Green - NIR) / (Green + NIR). Sentinel-2: (B3 - B8) / (B3 + B8)
- **MNDWI** = (Green - SWIR) / (Green + SWIR). Sentinel-2: (B3 - B11) / (B3 + B11)
- **End point rate** = shoreline distance moved / years between first and last shoreline
- **IoU** = overlap / union of predicted and true mask. **F1** = 2 x precision x recall / (precision + recall)

## Risks and fallbacks

- **Tide changes shoreline position.** Use similar tide or state the error. Changes smaller than the error are noise.
- **Monsoon clouds.** Use dry-season composites or add Sentinel-1 radar.
- **10 m pixels mix thin mangrove strips with water or mud.** Say so in limits.
- **Label noise in mangrove masks.** Hand-check a sample and report it.
- **Few mangrove pixels (class imbalance).** Dice or focal loss, sample patches around mangroves.
- **Earth Engine quotas.** Export by small tiles.
- **U-Net underperforms or runs late.** Submit the index baseline as the main result and show U-Net as a comparison.

## Questions for faculty

- [ ] Are Landsat data acceptable, or only Sentinel?
- [ ] Is one study site enough?
- [ ] Is a working demo plus report enough at TRL-3, or is a deployed dashboard expected?
- [ ] What is the report template and submission deadline?
- [ ] Is the title fixed, or can the scope be narrowed?

## Likely viva questions

- Why NDWI for water and NDVI for mangroves? Which Sentinel-2 bands?
- Why add Sentinel-1? What is SAR?
- How do you handle tides and clouds? How do you know your shoreline is correct?
- Why U-Net if thresholding works? Show the numbers.
- Which SDG and target does this serve?
- What would move this from TRL-3 to TRL-5?

## Work log

Add one line per session: date, what was done, what is next.

- 2026-12-18: topic #203 chosen, working doc created.
- 2026-12-20: created Python 3.13.5 .venv, installed requirements.txt (no version issues), passed shoreline and gee_composites self-tests plus dashboard AppTest, initialized git repo and made first commit. Next: unblock GEE auth/project and run Week 1 exports.
- 2026-12-20: wrote src/mangrove.py (coastal-strip index mask, ha/loss/gain/net, per-patch NDVI & trend) and fixed tied-max midpoint in gee_composites.otsu_threshold; synthetic self-tests pass in .venv. Next: unblock GEE auth/project and run Week 1 exports.
- 2026-12-20: wrote src/metrics.py (IoU, per-class F1, confusion matrix, projected-CRS shoreline error in metres + transect error via shoreline.py); self-test passes with known answers in .venv. Next: unblock GEE auth/project and run Week 1 exports.
- 2026-12-20: extended src/gee_composites.py with dry-season Sentinel-1 GRD VV/VH median composites (IW, 10 m, optional orbit/edge masking, --sensor CLI) verified against current Earth Engine docs/API; --self-check passes in .venv. Next: unblock GEE auth/project and run exports.
- 2026-12-20: wrote src/unet.py (smp.Unet on 7-band 256x256 patches B2/B3/B4/B8/B11/NDVI/NDWI, Dice/Focal loss, held-out year split); random-tensor smoke test passes on CPU in .venv. Next: unblock GEE auth/project and add B2 to gee_composites exports when training U-Net.
- 2026-12-21: updated dashboard/app.py to load data/transects.geojson, data/mangrove.csv, and optional data/shorelines.geojson with flagged mock fallback, documented formats in README.md, and verified mock/real/partial/single-year modes via AppTest in .venv. Next: unblock GEE auth/project and run Week 1 exports.
- 2026-12-21: drafted report/literature.md (Section 3, Table T6, 18 references / 19 DOIs verified via Crossref, DataCite, and doi.org handles) following report/outline.md. Next: unblock GEE auth/project, run exports, and confirm college report template/citation style with faculty.
- 2026-12-21: attempted src/gee_composites.py --years 2021 --water-threshold; blocked by missing Earth Engine credentials (`earthengine authenticate` + Cloud project needed). Also noted RAW_BANDS lacks B2 and no RGB preview helper exists yet. Next: authenticate EE + link project, add B2 + RGB preview, then run 2018-2025 exports.
- 2026-12-21: checked data/ for Task 9 (yearly water masks, shoreline transects in UTM 44N, GeoJSON/hotspot map); blocked because data/ has no Sentinel-2 exports yet (depends on GEE auth) and no Coringa coastal baseline geometry exists yet. Next: unblock GEE exports, supply/digitise baseline, mosaic tiles if tiled, then run shoreline pipeline.
- 2026-12-21: set up Context7 (`context7_context7`), Superpowers (`v7.0.2-agy.a9b6a98c`), and project-scoped Ponytail (`.agents/plugins/ponytail/`, 7 skills); added `B2` to `RAW_BANDS`, `.getInfo()` null/missing-key guard in `water_mask_otsu`, and `save_rgb_preview` (`--rgb-preview` / `--preview-dir`) in `src/gee_composites.py`, plus 4/5-band compatibility in `src/mangrove.py`. Verified all 5 `src/` self-tests, cross-module 8-band GeoTIFF check, and dashboard `AppTest` pass in `.venv`; GEE auth (`~/.config/earthengine` missing) and Chrome remote debugging (`DevToolsActivePort` missing for live dashboard inspection) remain blocked on user setup. Next: run `earthengine authenticate` + link Cloud project, inspect `dashboard/app.py` in a browser, and get faculty answers / GMW licence confirmation.
- 2026-12-21: ran /swarm full break-test & audit (`geo-tester`, `ml-metrics-tester`, `app-tester`, `repo-verifier`); fixed verified edge-case bugs across `gee_composites.py`, `shoreline.py`, `mangrove.py`, `metrics.py`, `unet.py` (binary `classes=1` `evaluate_segmentation` & described-band `load_unet_raster`), `dashboard/app.py` (`st_folium` `use_container_width=True`, `MultiLineString`, `select_slider`, malformed-file `st.error`, duplicate-year aggregation), `README.md`, and `.gitignore` (shapefile sidecars + `.safetensors`). All 5 self-tests, adversarial suites, `pip check`, and `AppTest` pass in `.venv`. Next: unblock GEE auth/project and Chrome browser inspection.
- 2026-12-21: ran /swarm UI & web architecture build (`arch-loader`, `ui-components`, `ui-assembler`, `ui-verifier`); modularized dashboard into `dashboard/data_loader.py`, `dashboard/map_view.py`, `dashboard/charts.py`, `dashboard/app.py`, and `.streamlit/config.toml` (4 tabs, KPI cards, `DualMap` via `st.iframe`, `returned_objects=[]`, optional `mangrove_patches` & `validation_metrics` loaders, CSV/GeoJSON exports, WGS84 bounds check); `tests/test_core.py` (10/10), all 5 `src/` self-tests, and `AppTest` pass with 0 deprecation warnings. Live Chrome browser subagent blocked on missing `DevToolsActivePort`. Next: enable Chrome remote debugging (`chrome://inspect/#remote-debugging`) for live UI check and unblock GEE auth/project.
- 2026-12-21: fixed real bugs from Claude review: `shoreline.py` nodata/NaN contour masking (MaskedArray + `NaN` for `find_contours`) and geographic-CRS rejection (`_check_projected_crs`); `mangrove.py` cloud-mask `compare_masks` invariant (`area_after - area_before == net_change`) and pooled multi-year `_shared_otsu_threshold`; `gee_composites.py` GeoTIFF `noData=-9999.0` unmask/`formatOptions` and `_require_nonempty_image`; `unet.py` 8-band no-desc support; `metrics.py` metre-scaled spacing; `dashboard/app.py` WGS84 bounds check; added `tests/test_core.py`, updated `requirements.txt` (`numpy/pandas/pyproj/scipy/branca` + `>=` pins), `.gitignore` (reference GeoJSON exceptions), `README.md`, and `handoff.md`. Next: unblock GEE auth/project and inspect `dashboard/app.py` in browser.
- 2026-12-22: verified `tests/test_core.py` (10/10), all 5 `src/` self-tests, and `dashboard/app.py` `AppTest` pass in `.venv`; prepared comprehensive `handoff.md` for Claude review covering all modules, side questions/fixes, verified outputs, blockers, and untested items. Next: run Claude review, then unblock GEE auth/project and browser inspection.
- 2026-12-22 (swarm real-data run & pause): `geo-runner` ran `scripts/run_coringa_baseline.py` on 2018–2025 `data/coringa_sources/` (`1,214` valid transects, `-13.10 m/yr` mean LRR, `29,155.78 ha` 2025 baseline mangrove, S1 VV/VH summary, `f1`/`f3–f8`, `t1–t4`); `unet-runner` built `scripts/run_unet_coringa.py` & `notebooks/coringa_pipeline.ipynb` and trained `resnet34` U-Net on `mps` holding out `2025` (`0.9483` mangrove IoU / `0.9735` F1 vs GMW; `0.9749` OA on 958 GMW v4.0 pts; `f9–f10`, `t5`); `app-tester` fixed `CEMT_DATA_DIR` isolation in `tests/test_core.py` and verified live-data `AppTest` (`0` errors/warnings), 5 `src/*.py` self-tests, and `unittest` (`10/10`); `report-writer` generated `report/figures/f2_workflow.png`, `report/report.md`, and `report/slides.md` before `gemini-4-hydrogen-xhigh` hit 0% quota (`RESOURCE_EXHAUSTED 429`). Updated `handoff.md` for resume; `repo-verifier` final audit, live Chrome dashboard check/`f11`, hand-digitised Wayback shorelines, GEE auth, and commit remain open.
- 2026-12-22 (Item 3 parity, tests & docs): Reconciled `src/gee_composites.py` with `data/coringa_sources/` (expanded Coringa AOI `(82.15, 16.50, 82.40, 17.02)` via `--aoi expanded` / `CORINGA_EXPANDED_AOI_BOUNDS`, `PB 02.12` `SCL=2` option via `--include-scl2` / `include_scl2=True`, `initialize_ee(project=...)` + `--project` / `earthengine set_project` error guidance, while keeping default `AOI_BOUNDS`, `SCL_KEEP`, callers, and `--self-check` backwards-compatible); added unit tests in `tests/test_core.py` and restored pre-existing `CEMT_DATA_DIR` in dashboard tests; updated `README.md` (`scripts/`, `notebooks/coringa_pipeline.ipynb`, `earthengine set_project`, `data/reference_shorelines_utm44n.geojson` evaluation) and `IOMP 203 Working Doc.md` (GMW v4.1.12 CC BY 4.0 DOI `10.5281/zenodo.21346457`, accurate checklists). Next: run `.venv/bin/earthengine set_project <PROJECT_ID>` for live GEE calls, digitise `data/reference_shorelines_utm44n.geojson` in QGIS, confirm faculty template/deadline, and record 2-min demo video.
- 2026-12-24 (Dashboard outlier/segment parity, tests & docs): Preserved `rate_outlier` (bool) and `segment` (str) with safe mock/minimal defaults in `dashboard/data_loader.py` (`summarize_segments`, `_to_bool`, `_to_str`), hardened `dashboard/map_view.py` tooltips/NA handling, and surfaced outlier counts, `Hide rate outliers`, `Segment` filtering, `Rate Summary by Segment`, `Median Rate`, and outlier-excluded mean KPIs in `dashboard/app.py`; added `tests/test_core.py` unit + `AppTest` coverage; synced `README.md` (`20`-cell notebook, all 7 `scripts/`, `eval_reference_shorelines.py --eval`, `run_unet_spatial.py`, `transects.geojson` properties, GEE credentials/project status) and `IOMP 203 Working Doc.md` (`streamlit-folium`, `DualMap`). Next: run live GEE exports if needed, hand-digitise `data/reference_shorelines_utm44n.geojson` in QGIS, confirm faculty template/deadline, and record demo video.
