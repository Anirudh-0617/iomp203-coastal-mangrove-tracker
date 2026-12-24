# IOMP 203 Handoff — Real-Data Coringa Pipeline, U-Net & Report Pause State

**Last updated:** `2026-12-22`  
**Workspace:** `/Users/anirudh/Documents/CEMT`  
**Python environment:** `/Users/anirudh/Documents/CEMT/.venv/bin/python` (Python 3.13)  
**Session status:** Paused at user request (`"update handoff.md and will continue later"`). Following the swarm run on real 2018–2025 `data/coringa_sources/` imagery, a `gemini-4-hydrogen-xhigh` 429 quota pause (`reset listed as 2026-12-22T09:04:38Z` / `14:34:38+05:30`) and a subsequent server restart stopped all swarm subagents (`[Notice] All your subagents and background tasks have been stopped due to server restart`).

---

## 1. Executive Summary & Current Swarm State

During the `/swarm` run (`"IOMP 203 real-data pipeline, U-Net & report"`, board head `#42`), three execution agents finished their runs and `report-writer` wrote the first full report/slides drafts on disk before parking without posting `[done]` (flagged by `monitor` in `#42`); all subagents are currently `stopped` after the server restart:

| Agent | State | Completed Work |
| :--- | :--- | :--- |
| `geo-runner` | `stopped` (restart) | Built & ran `scripts/run_coringa_baseline.py` on real 2018–2025 S2/S1/GMW/WorldCover/OSM archive; exported RGBs, water masks, shoreline/transect GeoJSONs, mangrove CSVs, S1 summaries, Figures `f1`, `f3–f8`, and Tables `t1–t4`, `s1`, `baseline_validation.json`. |
| `unet-runner` | `stopped` (restart) | Built & ran `scripts/run_unet_coringa.py` and `notebooks/coringa_pipeline.ipynb` (`19` cells); reprojected GMW v4.1.12 labels (`2018–2025`), trained 7-channel `smp.Unet` (`resnet34`, `imagenet`, `mps`, 16 epochs, `2025` held out), exported weights, `t5`, `unet_training_history`, `unet_eval_summary.json`, `f9–f10`. |
| `app-tester` | `stopped` (restart) | Updated `tests/test_core.py` (`L225–233`) so mock-mode isolates `CEMT_DATA_DIR` to an empty temp dir; verified `unittest` (`10/10`), all 5 `src/*.py` self-tests, and `streamlit.testing.v1.AppTest` against live `data/`. |
| `report-writer` | `stopped` (429 / restart) | Generated `report/figures/f2_workflow.png`, `report/report.md` (`650` lines, Sections 1–10), and `report/slides.md` (`123` lines); read `#39–#40` and parked without posting `[done]`. |
| `monitor` | `stopped` (restart) | Posted `#42` (`@coordinator [stall]`, `2026-12-22 19:25:58`) noting `#39` and `#41` were awaiting coordinator response while everyone waited and `report-writer` had not posted `[done]`. |
| `repo-verifier` | `stopped` (restart, `#20`) | **Pre-pipeline checks only.** Has NOT yet audited `scripts/`, `notebooks/`, `tests/test_core.py` changes, `report/report.md`, `report/slides.md`, new references, or `report/figures/`/`report/tables/`. |

---

## 2. Project Rules & Locked Decisions (from `IOMP 203 Working Doc.md` & initial instructions)

- Use Python 3.13 (`/Users/anirudh/Documents/CEMT/.venv/bin/python`).
- Make the smallest change that completes the task; reuse existing `src/` functions.
- Never invent data, results, or references; report clearly what was not tested or verified.
- Add a dated line to `## Work log` in `IOMP 203 Working Doc.md` and update `handoff.md` when finishing work blocks.
- Keep `.gitignore` excluding `.venv/`, large rasters/exports, and model weights (tracking source code, small CSV/GeoJSON summaries where appropriate, and reports).

---

## 3. Core Codebase & Earlier Verified Fixes (`2026-12-21` – `2026-12-22`)

Before the real-data swarm run, all 5 core modules and the modular Streamlit dashboard were built and fixed following a Claude code review (recorded in `IOMP 203 Working Doc.md`):

- `src/shoreline.py`: MNDWI Otsu shoreline extraction and DSAS-style transects (`LRR`, `EPR`, seaward-right baseline ordering). Fixed `np.ma.MaskedArray` + `NaN` contour masking for `skimage.measure.find_contours` and added `_check_projected_crs` to reject geographic CRSs.
- `src/mangrove.py`: Yearly mangrove masks via spectral index threshold inside a coastal strip (`compute_hectares`, `compare_masks`, patch-level mean NDVI). Fixed cloud-masked `compare_masks` invariant (`area_after - area_before == net_change`) and added pooled multi-year `_shared_otsu_threshold`.
- `src/gee_composites.py`: Dry-season Sentinel-2 L2A & Sentinel-1 VV/VH median composite builder for Earth Engine (`AOI_BOUNDS = (82.2, 16.7, 82.4, 16.9)`, `SCL_KEEP = (4, 5, 6, 7)`). Fixed GeoTIFF `noData=-9999.0` unmask/`formatOptions` and `_require_nonempty_image`. **Note:** Live Earth Engine calls remain blocked (no `~/.config/earthengine` auth); real-data pipeline runs instead used local `data/coringa_sources/` Planetary Computer cutouts.
- `src/metrics.py`: Pixelwise `IoU`, per-class `F1`, confusion matrix, and projected-CRS shoreline distance error (fixed metre-scaled transect/corridor spacing).
- `src/unet.py`: 7-channel (`B2, B3, B4, B8, B11, NDVI, NDWI`) `256x256` `segmentation-models-pytorch` U-Net with Dice/focal loss and leave-one-year-out split support (fixed 8-band no-desc GeoTIFF handling).
- `dashboard/` (`app.py`, `data_loader.py`, `map_view.py`, `charts.py`) + `.streamlit/config.toml`: Loads real GeoJSON/CSV from `data/` (overridable via `CEMT_DATA_DIR`) and falls back to flagged mock data otherwise. Fixed WGS84 bounds validation in `dashboard/app.py`.

---

## 4. Local Real-Data Source Archive (`data/coringa_sources/`)

68 files (`1.615 GiB`) documented across `data/coringa_sources/README.md` and subdirectory `NOTES.md` files:

- **Imagery (`imagery/`):** Single cleanest Jan–Apr Sentinel-2 L2A `44QPD` scene per year (`2018–2025`, `5774x2704`, `EPSG:32644`, `uint16 / 10000`, `PB>=04.00` offset already subtracted; caveat: `SCL=2` false dark-feature misclassifications in `2018–2021`) + Sentinel-1 orbit 19 `linear_gamma0` (`nodata=-32768.0`). Covers `coringa_expanded_aoi` `(82.15, 16.50, 82.40, 17.02)` (note `README.md` also documents `current_aoi_bounds` and `full_godavari_delta_aoi`).
- **Labels (`labels/`):**
  - Global Mangrove Watch (GMW) v4.1.12 (`2018–2025`, CC BY 4.0, DOI `10.5281/zenodo.21346457`, `nodata=0.0`, mangrove `arr==1`).
  - ESA WorldCover v100 (`2020`) & v200 (`2021`).
  - `gmw_v40_acc_pts_godavari.geojson`: 1,000 independent GMW v4.0 accuracy points (`958/1,000` fall inside the `44QPD` cutout grid).
- **Shorelines & Tides (`shorelines_and_tides/`):**
  - OSM coastlines (`ODbL 1.0`, `42` ways, `134,785.59 m`, with Hope Island `PGS` loop topology caveat).
  - Esri Wayback metadata (`60` releases indexed; no scraped image tiles included).
  - INCOIS Kakinada 30-day tide range (`1.85 m`, implying `~77 m` horizontal tidal shift on `<= 1 deg` tidal-flat slopes).

---

## 5. Observed Real-Data Pipeline & U-Net Results

*(Values below come directly from `geo-runner` `#35`, `unet-runner` `#39`, and `app-tester` `#41` swarm reports. Independent audit by `repo-verifier` has NOT run yet.)*

### 5.1 Spectral Baseline Pipeline (`scripts/run_coringa_baseline.py`)
- **Generated files:**
  - Previews & rasters: `data/rgb_{2018..2025}.png` (8 PNGs, ~3.9–5.1 MB each), `data/water_masks/water_{2018..2025}.tif` (`uint8`, `nodata=255`, `EPSG:32644`, `5774x2704`), `data/water_masks/coastal_strip.tif` (`6,000 m` OSM shoreline buffer).
  - Dashboard/pipeline vectors & CSVs: `data/baseline_coringa.geojson` (`EPSG:32644`, 4 seaward-right segments, `123.40 km`), `data/shorelines.geojson` (`EPSG:4326`, 2018–2025), `data/transects.geojson` (`EPSG:4326`, `1,236` transects @ `100 m`, `1,214` valid rates, `852` full 8-year), `data/mangrove.csv`, `data/mangrove_patches.csv` (`1,016` rows, `127` patches `>= 100 px`).
  - Report outputs: `report/figures/{f1_study_area,f3_rgb_grid,f4_water_masks,f5_shorelines_overlay,f6_erosion_hotspots,f7_mangrove_area,f8_ndvi_patch_health}.png` and `report/tables/{t1_study_area,t2_indices_bands,t3_shoreline_rates,t4_mangrove_yearly,s1_backscatter_summary}.csv`, `report/tables/baseline_validation.json`.
- **Water & Shoreline metrics:**
  - Pooled Otsu MNDWI threshold: `0.081790` (`SCL in {2,4,5,6,7}`, valid coverage `99.43%–99.99%`).
  - Overall shoreline change: `LRR mean = -13.097 m/yr`, `median = -9.030 m/yr`; `EPR mean = -13.243 m/yr`, `median = -7.498 m/yr`; `75.62%` of valid transects eroding (`70.76% <= -2 m/yr`).
  - Segment median LRR: `gautami_outer = -14.094 m/yr`, `coringa_kakinada_bay = -6.165 m/yr`, `hope_island_outer = -36.395 m/yr`, `hope_island_bay = +12.114 m/yr` (spit rollover).
  - Pooled transect error vs static OSM reference: `121.41 m MAE / 204.97 m RMSE` (`2018`), `194.14 m MAE / 293.48 m RMSE` (`2025`).
- **Mangrove & Sentinel-1 metrics:**
  - Spectral baseline mangrove area: `2018 = 28,404.73 ha` (`mean NDVI = 0.753`), `2025 = 29,155.78 ha` (`mean NDVI = 0.680`), net `+751.05 ha`.
  - `2018–2025` Sentinel-1 `VV / VH` mean dB: `water = -19.39 / -24.69`, `other_land = -10.44 / -16.91`, `mangrove_baseline = -8.18 / -13.99`, `mangrove_gmw = -7.55 / -13.27`.
- **Baseline validation (`report/tables/baseline_validation.json`):**
  - vs GMW v4.1.12 `2025` (`19,905.82 ha`): `IoU = 0.5677`, `F1 = 0.7242`.
  - vs WorldCover `2020` (`20,869.86 ha`): mangrove `IoU = 0.5996`, `F1 = 0.7497`; water pooled `IoU = 0.7688, F1 = 0.8693` vs per-year `IoU = 0.8770, F1 = 0.9345` (late-March 2020 sun glint); `2021` water pooled `IoU = 0.8972, F1 = 0.9458`.
  - vs GMW v4.0 accuracy points (`958/1,000` in grid): `2020 OA = 0.8757, F1 = 0.8646, IoU = 0.7615`; `2025 OA = 0.8674, F1 = 0.8558, IoU = 0.7480`.

### 5.2 U-Net Training & Held-Out `2025` Evaluation (`scripts/run_unet_coringa.py`)
- **Generated files:** `scripts/run_unet_coringa.py`, `notebooks/coringa_pipeline.ipynb` (`19` cells), `data/gmw_masks/gmw_{2018..2025}.tif`, `data/unet_coringa_best.pt` (`97,971,179` B), `data/validation_metrics.csv` (`1,945` B), `report/tables/{t5_baseline_vs_unet,unet_training_history}.csv`, `report/tables/unet_eval_summary.json`, `report/figures/{f9_unet_vs_label,f10_confusion_matrix}.png`.
- **Setup & training:** `smp.Unet(encoder_name="resnet34", encoder_weights="imagenet", in_channels=7, classes=3)` on `mps`, trained on `2018–2024` (`1,254` patches) with `2025` held out (`250` patches), `16` epochs (`DiceLoss`, `AdamW(lr=5e-4)`, `CosineAnnealingLR`, `batch_size=16`). Best checkpoint at Epoch 9 (`tr=0.0499 / va=0.0677`, `val_mIoU=0.9601`, `val_mng_IoU=0.9477`); Epoch 16 (`tr=0.0384 / va=0.0762`, `val_mng_IoU=0.9320`).
- **Held-out `2025` full scene (`15,605,772` valid pixels):**
  - Mangrove (`1,990,582` px / `19,905.82 ha` GMW): Baseline `IoU=0.5677, F1=0.7242, Prec=0.6094, Rec=0.8925` (`29,155.78 ha`) vs **U-Net `IoU=0.9483, F1=0.9735, Prec=0.9628, Rec=0.9843` (`20,351.25 ha`, `+0.3806 IoU` / `+0.2492 F1`)**.
  - Other: Baseline `IoU=0.7857, F1=0.8800` vs **U-Net `IoU=0.9584, F1=0.9787`**.
  - Water (Otsu pseudo-label): Baseline `IoU=0.9926, F1=0.9963` vs **U-Net `IoU=0.9742, F1=0.9869`**.
  - Aggregate: Baseline `mIoU=0.7820, macro_F1=0.8668, OA=0.9133` vs **U-Net `mIoU=0.9603, macro_F1=0.9797, OA=0.9821`**.
- **Independent GMW v4.0 accuracy points (`958/1,000`):**
  - Baseline: `OA=0.8674, mIoU=0.7647, macro_F1=0.8666`, Mangrove `IoU=0.7480, F1=0.8558` (`CM=[[454,50],[77,377]]`).
  - **U-Net:** `OA=0.9749, mIoU=0.9510, macro_F1=0.9749`, Mangrove `IoU=0.9483, F1=0.9735, Prec=0.9778, Rec=0.9692` (`CM=[[494,10],[14,440]]`).
- **2025 shoreline error (`src/metrics.py`):**
  - 1 km corridor vs OSM: Baseline `MAE=269.78 m, RMSE=390.35 m` vs U-Net `MAE=237.67 m, RMSE=353.01 m`.
  - Transects vs OSM: Baseline `MAE=194.14 m, RMSE=293.48 m, Bias=-99.07 m` vs U-Net `MAE=193.52 m, RMSE=288.11 m, Bias=-100.52 m`.
  - Direct U-Net vs Otsu 2025: corridor `MAE=35.99 m, Med=5.01 m`; transects (`n=1,106`) `MAE=16.02 m, Bias=-3.14 m`.

### 5.3 Dashboard & Unit Test Status
- `tests/test_core.py` (`L225–233` edited by `app-tester` for mock isolation via `CEMT_DATA_DIR`): **13/13 tests passing** (re-verified 2026-12-22 with `python -m unittest tests.test_core`; earlier `Ran 10 tests in 2.174s` verified directly in `.venv` after handoff update; `app-tester` `#41` also reported `10/10` in `1.865s`).
- All 5 `src/*.py` self-tests verified passing by `app-tester` (`#41`).
- Headless `streamlit.testing.v1.AppTest` against live `data/` (`CEMT_DATA_DIR` unset, `0` exceptions/errors/warnings, verified by `app-tester` `#41`):
  - `Active Data Mode = 'Real' ('Pipeline GeoJSON + CSV')`, `Area (2025) = '29,155.8 ha'`, `Area 2018 = '28,404.7 ha'`, `Change (2018→2025) = '+751.0 ha'`, `Mean Rate = '-13.10 m/yr'`, `Hotspots = '882 / 1214'` (`<= -1.00 m/yr`), `Mean NDVI 2018 = '0.753'`, `Mean NDVI 2025 = '0.680'`, `NDVI Change = '-0.073'`, 6 dataframes, 5 Plotly charts, 1 `st_folium` map, 1 `DualMap` iframe, and CSV/GeoJSON download button clicks verified.

---

## 6. Report & Slides Status (`report/`)

- Generated on disk by `report-writer` before 429 quota stop:
  - `report/figures/f2_workflow.png` (`870,846` B)
  - `report/report.md` (`650` lines, `93,810` B, Sections 1–10 `Abstract` through `Appendix C`)
  - `report/slides.md` (`123` lines, `10,299` B)
- **Important:** Only section headings and absence of `PENDING` markers in the first 60 grep matches of `report/report.md` were checked after quota stop; full prose, numeric consistency, figure captions, `report/slides.md`, and any extra citations have **NOT** been verified yet.

---

## 7. What Is Still Untested / Blocked / Remaining Next Steps

1. **Final post-pipeline verification (`repo-verifier` paused at `#20`):**
   - Audit `scripts/run_coringa_baseline.py` and `scripts/run_unet_coringa.py` for cleanliness, reproducibility, and alignment with `src/`.
   - Execute or inspect `notebooks/coringa_pipeline.ipynb` cleanly.
   - Audit `tests/test_core.py` edit (`L225–233`).
   - Full read & numeric cross-check of `report/report.md` and `report/slides.md` against `report/tables/*.csv`, `report/tables/*.json`, `data/mangrove.csv`, and `data/transects.geojson`; verify every added citation/DOI/URL online.
   - Visually inspect all generated figures (`report/figures/f1..f10*.png`) using `read_file` image viewer.
2. **Live browser UI check & `f11` screenshot:**
   - Start `streamlit run dashboard/app.py` on `http://localhost:8501`, inspect interactive Folium map, `DualMap` split view, sliders, and download behavior in Chrome (via `browser` subagent), and capture `report/figures/f11*.png` for the report/slides.
3. **Resuming / cleaning up swarm workers:**
   - All swarm workers are currently `stopped` after the server restart (`head: #42`). When continuing later, `@mention` `repo-verifier` (and `report-writer` if edits are needed after checking `report.md`/`slides.md` and `f11`) on the board to revive only the workers you need.
4. **Scientific / project deliverables still open:**
   - Hand-digitise `3–5` reference shorelines from Esri Wayback imagery (QGIS) so `src/metrics.py` shoreline accuracy is evaluated against multi-year ground-truth lines rather than static OSM coastlines alone.
   - Unblock Google Earth Engine auth (`~/.config/earthengine`) and reconcile `src/gee_composites.py` (`AOI_BOUNDS`, `SCL_KEEP`) with the expanded Coringa AOI if live GEE export parity is required alongside the Planetary Computer archive.
   - Confirm faculty/department report template & submission deadline, polish final `report/report.md` and `report/slides.md`, verify `.gitignore` exclusions for generated `data/water_masks/`, `data/gmw_masks/`, `data/unet_coringa_best.pt`, and `data/rgb_*.png`, then make a clean git commit.

---

## 8. Verification Pass (Claude, 2026-12-22)
- Re-ran: 5 `src/*.py` self-tests, `unittest tests.test_core` (13/13), dashboard AppTest (0 exceptions/errors, 4 tabs, 11 metrics). All pass.
- Spot-check: `unet_eval_summary.json` mangrove IoU 0.9483 (full scene, tp=1,959,427) and 0.9483 (958 points, 440/464) are both genuine and coincide.
- `.gitignore` fixed: `shorelines/transects.geojson` and `data/*.csv` now trackable; `.agents/` ignored; rasters, `*.pt`, `rgb_*.png`, `coringa_sources/` still ignored.
- Caveats added to `report/report.md` (abstract, 7.2, 7.3, 7.4, 8.1) and `report/slides.md`: U-Net = label reproduction (same footprint, GMW-family points); baseline +751 ha = mask artefact; shoreline rates indicative.
- NOT done: notebook execution, live browser check, citation/DOI check online, full prose cross-check of report vs tables, figure visual check, spatially separate U-Net test region.

- Advisor pass (2026-12-22): 'independent' reworded to semi-independent; tidal/OSM wording reconciled; 9,250 ha FP arithmetic corrected (~11,390 ha FP, net ~9,250 ha). Persistence baseline (GMW 2024 as 2025 prediction) IoU = 0.9940 > U-Net 0.9483, so U-Net shows no skill over persistence; stated in report 7.4 and slides. Table values -13.097, -9.03, 75.62, 28404.73, 29155.78, 751.05 checked vs CSVs (t3 overall row, t4).
- Deep check (2026-12-22): validation_metrics.csv IoU/F1 recomputed from tp/fp/fn: 0 mismatches. All figure/table refs in report exist. Open risks: (1) 23 of 24 |rate|>100 m/yr outliers are in gautami_outer (min -351, max +239 m/yr); no outlier trimming in report. (2) per-segment mean rates: hope_island_outer -30.5, gautami_outer -19.9, kakinada_bay -7.7, hope_island_bay +14.6; sign relies on each baseline being drawn with sea on its right, not checked programmatically. (3) overall mean -13 m/yr / median -9 is large for a deltaic coast and is from single-scene-per-year shorelines with tide shift; keep 'indicative'.
- Done: scripts/check_transect_orientation.py (no segment flipped; Hope Island spits mixed 65-71%), scripts/rate_summary.py (adds rate_outlier to transects.geojson, writes report/tables/t3b_rate_robust.csv: 63 outliers, mean excl. -9.96, median -9.03), report 7.2 updated. Risks 1-2 above addressed.

## §9 Remaining Work (2026-12-22, after commit a2daec0, pushed to private repo Anirudh-0617/iomp203-coastal-mangrove-tracker)

### Done 2026-12-24 (uncommitted work folded into the next commit)
- Earth Engine authenticated (project `cemt-iomp-203`); `src/gee_composites.py` export path still never run.
- Spatial holdout done: U-Net 0.907 vs persistence 0.993 (no skill); in report and slides.
- Outliers inspected by heuristic (`scripts/inspect_outliers.py`, `t3c_*.csv`, `f_outlier_*.png`): 34 mask noise, 11 spit, 11 unknown, 6 inlet, 1 real, 0 cloud. Not eyeballed on the map.
- `metrics.py` now requires a CRS; `mangrove.py` adds common-mask net change (+789.98 vs +757.85 ha); per-year Otsu sensitivity in `t_otsu_sensitivity.csv` (pooled 0.0818 kept).
- Dashboard: outlier flag, hide toggle, median headline KPI, new screenshots.
- User kits: `docs/digitising_guide.md`, `docs/tide_data_guide.md`, `data/digitising_kit/` (gitignored), `src/tide.py` (not wired into the pipeline), `t_acquisition_times.csv`.
- Tests: 25 pass (`tests.test_core`, `tests.test_tide`).

### Blocked on user
- Hand-digitise 8 shorelines in QGIS (`docs/digitising_guide.md`), then score with `scripts/eval_reference_shorelines.py`.
- Tide heights for the 8 scene times (`docs/tide_data_guide.md`), then wire `src/tide.py` into the rates.
- Faculty answers: report template, deadline, Landsat requirement, TRL-3 demo vs deployed dashboard, final title.
- GMW licence and version confirmation.

### Still open
- Mangrove baseline tuning done: `report/tables/t_baseline_tuned.csv`; pick NDVI>=0.50, NDMI>=0.20, water<=2000 m, 1 opening, min patch 100 px; 2025 IoU 0.7738 (default 0.5665). In report and slides. Defaults unchanged; `data/mangrove.csv` not regenerated with tuned mask.
- `data/mangrove.csv` not regenerated, so the common-mask columns are not in tracked data.
- Not verified: notebook never run; dashboard console warnings and tooltip visuals not inspected; DOIs not checked online; full prose cross-check of report vs tables; figures not eyeballed.

### Deliverables still to produce
- Final report in faculty template, slide deck polish, demo video/screenshots, TRL-3 evidence.
