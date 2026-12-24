# Presentation Outline: Coastal Erosion & Mangroves Health Satellite Tracker (IOMP 203)

**Target Format:** ~12–14 concise slides + 2-minute live dashboard walkthrough  
**Project Metadata:** IOMP 203 | TRL-3 Proof of Concept | SDG 14 (Target 14.2), SDG 13, SDG 15  
**Study Site:** Coringa Wildlife Sanctuary & Godavari Delta, Andhra Pradesh (`2018–2025`)

---

## Slide 1: Title & Project Snapshot
- **Title:** Coastal Erosion & Mangroves Health Satellite Tracker (IOMP 203)
- **Subtitle:** Multi-year `10 m` Sentinel-2/1 Monitoring, DSAS Transect Rates, U-Net Segmentation & Interactive Dashboard for the Coringa / Godavari Delta (`2018–2025`)
- **Badges:** SDG 14.2 (*Life Below Water*) | TRL-3 Proof of Concept | Open-Source Python + GEE + Streamlit
- **Speaker note:** Introduce problem domain, study site (`82.15°E–82.40°E, 16.50°N–17.02°N`), and dual baseline + deep-learning objective.

---

## Slide 2: Motivation — Why Coringa / Godavari Delta?
- **Coastal Erosion Hotspot:** NCCR (`1990–2022`) flags `31.95%` of Andhra Pradesh coast eroding; **Kakinada district hits `52.99%`** (`119.26 km`, highest in state) along Hope Island, eastern Coringa, and Yanam spit.
- **Ecological Value:** Coringa Wildlife Sanctuary (`23,570 ha`) + `177.30 km²` ESZ anchors India's second-largest mangrove complex (`33,263 ha` total; 15 true mangrove species).
- **Converging Pressures:**
  - Upstream Godavari suspended sediment dropped `~3×` (`150.2 → 57.2 Mt yr⁻¹`).
  - Estuary aquaculture nearly doubled (`6,389 → 11,925 ha`, `2000–2019`), `~40%` on former mangrove land.
  - Severe Bay of Bengal cyclones (`1996 07B`, `Phailin`, `Hudhud`, `Phethai 2018`).

---

## Slide 3: Research Gap & Project Objectives
- **Literature Gap (from Table T6):** Existing workflows separate shoreline rate tracking (*CoastSat*, *DSAS*), coarse global mangrove maps (*GMW*), and standalone U-Net models — lacking a unified, transparent, annual `10 m` baseline-vs-ML pipeline with an interactive dashboard.
- **Six Measurable Objectives:**
  1. Cloud-screened `Jan–Apr` Sentinel-2 L2A & Sentinel-1 RTC datasets (`2018–2025`, `EPSG:32644`).
  2. Pooled Otsu `MNDWI` water masks & annual shorelines.
  3. Shore-normal transects (`50–100 m`) with `EPR` and `LRR` (`m yr⁻¹`).
  4. Coastal-strip mangrove area (`ha`), loss/gain/net change, and per-patch `NDVI` health.
  5. 7-band `smp.Unet` (`ResNet-34`) benchmarked against the index baseline on held-out `2025`.
  6. Interactive 4-tab Streamlit + Folium + Plotly dashboard with CSV/GeoJSON export.

---

## Slide 4: Study Area & Multi-Source Dataset Inventory
- **Visual:** `report/figures/f1_study_area.png` *(generated & verified)*
- **AOI Refinement:** Expanded from initial `(82.20–82.40°E, 16.70–16.90°N)` (`471.7 km²`, missing `~35–37%` of mangroves & northern Hope Island) to `(82.15–82.40°E, 16.50–17.02°N)` (`1,533.4 km²`, `5,774 × 2,704` px in MGRS `44QPD`).
- **Key Datasets (`data/coringa_sources/`):**
  - `Sentinel-2 L2A` (`2018–2025`, `B2,B3,B4,B8,B11,SCL`, `99.43–99.99%` valid) & `Sentinel-1 RTC` (`Orbit 19`, `VV/VH` linear $\gamma^0 \to \text{dB}$, `99.999–100%` valid).
  - `GMW v4.1.12` (`2018–2025`), `ESA WorldCover 2020/2021`, `GMW v4.0` (`1,000` validation pts, `958` in grid).
  - `OSM` coastlines (`42` ways, `134.8 km`), `INCOIS Kakinada` tide (`1.85 m` 30-day span), `FSI ISFR` / `NCCR` benchmarks.

---

## Slide 5: End-to-End Methodology & Architecture
- **Visual:** `report/figures/f2_workflow.png` *(generated & verified)*
- **Harmonization Guardrails:**
  - `2022–2025` `PB >= 04.00` `+1000` BOA offset already subtracted; retain `SCL in {2,4,5,6,7}` in `PB 02.12` (`2018–2021`) so dark turbid water is preserved.
  - **Pooled Otsu `MNDWI` (`t* = 0.081790`)** across all 8 years eliminates inter-annual mudflat threshold drift.
  - **Baseline-anchored `6,000 m` OSM coastal strip** encloses full Coringa / Gautami reserve forests while blocking inland agricultural creep.
  - **Mutually valid intersection (`compare_masks`)** ensures $\text{Area}_{\text{after}} - \text{Area}_{\text{before}} \equiv \text{Gain} - \text{Loss}$.

---

## Slide 6: Deep Learning Branch — 7-Band U-Net vs. Index Baseline
- **Architecture:** `smp.Unet` (`ResNet-34` encoder, offline-cached `imagenet` weights verified via `HF_HUB_OFFLINE=1`), `256 × 256` patches (`scripts/run_unet_coringa.py`, `notebooks/coringa_pipeline.ipynb`).
- **Inputs (`7` channels):** `B2, B3, B4, B8, B11, NDVI, NDWI`.
- **Unified Labels (`3` classes + ignore):** `0 = Other`, `1 = Water` (shared pooled Otsu `water_*.tif`), `2 = Mangrove` (`GMW v4.1.12` nearest-resampled), `255 = Ignore`.
- **Training & Split:** Train `2018–2024` (`1,254` patches: foreground sampling + `stride=128` mangrove oversampling + inland hard negatives + `D4` aug.), held-out **`2025`** (`250` val patches + full scene). `DiceLoss`, `AdamW(lr=5e-4)`, `CosineAnnealingLR`, `batch_size=16`, `16` epochs on Apple `mps` (best Epoch `9`, `val_loss=0.0677`, `val_mIoU=0.9601`).

---

## Slide 7: Composites & Water Mask Verification (`2018–2025`)
- **Visuals:** `report/figures/f3_rgb_grid.png` and `report/figures/f4_water_masks.png` *(generated & verified)*
- **Key Takeaways:**
  - Pooled Otsu `MNDWI` threshold **`0.081790`**; `SCL {2,4,5,6,7}` valid coverage `99.43%–99.99%` (`< 0.58%` cloud).
  - Water extent ranges `61,028 ha` (`2020`) to `84,301 ha` (`2022` flooded winter ponds); `WorldCover 2021` water agreement hits **`IoU = 0.8972, F1 = 0.9458`**.
  - Late-March sun-glint (`2020`, `2024`) lowers `MNDWI` offshore, motivating ocean connected-component cleanup before shoreline extraction.

---

## Slide 8: Shoreline Change & Erosion Hotspots (`2018–2025`)
- **Visuals:** `report/figures/f5_shorelines_overlay.png` & `report/figures/f6_erosion_hotspots.png` *(generated & verified)*
- **Metrics Summary (`T3`, `1,236` transects @ `100 m`, `1,214` valid):**
  - *Indicative only: single-scene shorelines, ~77 m tidal shift, ~190–290 m OSM error.*
  - Overall median `LRR`: **`-9.03 m yr⁻¹`** (`mean -13.10`, `-9.96 m yr⁻¹` excluding `63` flagged outlier transects; `EPR med -7.50 m yr⁻¹`); heuristic screen (`t3c`): `34` mask noise (`>= 50 m` jump), `11` spits, `11` unknown, `6` inlets, `1` real; removing all moves median only to `-8.41`; per-year Otsu shifts `916 / 1,213` valid transects `> 0.5 m yr⁻¹` (`1.31` median, `120.5` max), so pooled `0.0818` is kept (`-8.85` per-year median); **`75.62%` eroding** (`70.76% <= -2 m yr⁻¹`).
  - **Hope Island spit rollover:** `hope_island_outer` median **`-36.40 m yr⁻¹`** vs. `hope_island_bay` **`+12.11 m yr⁻¹`**.
  - `gautami_outer` median **`-14.09 m yr⁻¹`** (`80.48%` eroding); `coringa_kakinada_bay` **`-6.17 m yr⁻¹`**.
- **Error Context:** Acquisitions span `10:26–10:30 IST` (`t_acquisition_times.csv`, `tide_m` awaiting INCOIS); Kakinada `~1.34 m` spring tide (`1.85 m` 30-day span) yields a `~15–20 m` (`< 2–3 m yr⁻¹`) noise floor; segment medians (`-6` to `-36 m yr⁻¹`) exceed it, but the static `OSM` line cannot confirm retreat (its `MAE` grows `121.4 m → 194.1 m`), so rates stay indicative.

---

## Slide 9: Mangrove Extent, Change, GMW Audit & NDVI Health (`2018–2025`)
- **Visuals:** `report/figures/f7_mangrove_area.png`, `report/figures/f8_ndvi_patch_health.png` & `report/figures/f12_gmw_visual_audit.png` *(generated & verified)*
- **Metrics Summary (`T4` & `S1` dB):**
  - `6 km` index baseline: **`28,404.7 ha` (`2018`) → `29,155.8 ha` (`2025`, `+751.05 ha`; `+751.0 ha` in 1-dp KPI; baseline over-predicts vs GMW by ~9,250 ha, so treat as mask artefact)** vs. `GMW v4.1.12` **`18,902.2 → 19,905.8 ha`** (`+1,003.6 ha`) and `WorldCover` `20,870–20,968 ha`.
  - Baseline recall `0.8925`, precision `0.6094` vs. `GMW 2025` (`IoU = 0.5677, F1 = 0.7242`); `OA = 0.8674, F1 = 0.8558` on `958` `GMW v4.0` validation pts.
  - **`GMW v4.1.12` Visual Audit (`F12`, `W1–W4`, `agent/VLM visual inspection of Esri Wayback WMTS + S2 RGB`):** `0.05–5.68%` GMW–Otsu water overlap (`W1` `2.77%`, `W2` `1.05%` unmasked E–SE creek, `W3` `21.67%` inside / `78.33%` inland outside `6 km` strip, `W4` `5.68%` E-central patch, cause unconfirmed, & creeks).
  - `127` patches `>= 1.0 ha` show stable canopy health (`median NDVI slope +0.0015 yr⁻¹`); **Sentinel-1 `VV`/`VH`**: `water -19.39/-24.69 dB`, `other -10.44/-16.91 dB`, `mangrove GMW -7.55/-13.27 dB`.

---

## Slide 10: Model Evaluation — Baseline vs. U-Net
- **Visuals:** `report/figures/f9_unet_vs_label.png` & `report/figures/f10_confusion_matrix.png` *(generated & verified)*
- **Held-Out `2025` Full Scene (`T5`, `15.61M` px):**
  - **Mangrove (`19,905.8 ha` GMW):** Baseline `IoU = 0.5677, F1 = 0.7242` (`29,155.8 ha`) → **U-Net `IoU = 0.9483, F1 = 0.9735` (`20,351.3 ha`, `+0.3806 IoU`)** — *label reproduction on held-out 2025 (trained on GMW 2018–24, same footprint), not independent accuracy.*
  - **Overall 3-Class:** Baseline `mIoU = 0.7820, OA = 0.9133` → **U-Net `mIoU = 0.9603, OA = 0.9821`** (note: water reference is pooled Otsu pseudo-label).
- **Semi-independent `GMW v4.0` Points (`958` in-grid):** Baseline `OA = 0.8674, F1 = 0.8558` (`127` errors) → **U-Net `OA = 0.9749, F1 = 0.9735` (`24` errors)** — points are GMW-family, so semi-independent only.
- **2025 Shoreline Error (`src/metrics.py`):** `1 km` OSM corridor MAE `269.78 m → 237.67 m`; direct U-Net vs. Otsu transect `MAE = 16.02 m` (`n = 1,106`).
- **Takeaway & `6 km` Strip Cutoff (`F9`):** Spatial context eliminates `93%` of baseline cropland/bund false positives and recovers inland mangroves clipped by the `6 km` strip (in Crop C `63,180` of `63,585` `FN` (`99.4%`) lie outside the strip, `57.8%` of its `109,276` GMW px; `157,193` / `213,970` scene-wide `FN` = `73.5%` = `1,571.93 ha`), while `10 m` index thresholding retains narrow interior creeks smoothed in `~30 m` GMW.

---

## Slide 11: Interactive Dashboard Walkthrough (2-Minute Live Demo)
- **Visual:** `report/figures/f11_dashboard.png` *(refreshed via headless Playwright & verified)*
- **Architecture:** `dashboard/` (`app.py`, `data_loader.py`, `map_view.py`, `charts.py`) + `.streamlit/config.toml`.
- **Demo Script (`2:00` min):**
  - `0:00–0:25` **Sidebar & 6 KPIs:** Verify `Real` data mode (`29,155.8 ha`, `+751.0 ha`, `Median Rate = -9.03 m/yr`, `Mean Rate = -13.10 m/yr` w/ `excl. 63 outliers: -9.96 m/yr`, `882 / 1214` hotspots), adjust `Year`, `Erosion hotspot threshold`, `Hide rate outliers`, and `Segment` selector.
  - `0:25–0:55` **Tab 1 (`Erosion & Shorelines`):** Pan Folium `Esri.WorldImagery` map, inspect transect tooltips (`[OUTLIER]` badge & `EPR`/`LRR`), view rate histogram & top eroding transects.
  - `0:55–1:25` **Tab 2 (`Before / After Comparison`):** Toggle `2018` vs `2025` on synchronized `DualMap` panes and read area + NDVI deltas.
  - `1:25–2:00` **Tabs 3–4 (`Mangrove Health` & `Validation & Exports`):** Show yearly area, loss/gain/net chart, patch NDVI trends, real validation table, and filter-synchronized CSV/GeoJSON downloads.

---

## Slide 12: Conclusion, Limitations & TRL-3 → TRL-5 Roadmap
- **Caveats:** copying the 2024 GMW mask as the 2025 prediction scores IoU 0.994, above the U-Net's 0.948 (no skill shown); spatial-holdout block: U-Net 0.907 vs persistence 0.993 (U-Net transfers, no skill over persistence); U-Net scores = GMW-label reproduction; baseline mangrove gain = mask artefact (`+751` pairwise / `+790 ha` common-mask); tuned baseline (NDVI>=0.50, NDMI>=0.20, water<=2 km; chosen on 2018-24) gives 2025 IoU 0.774 / 20,295 ha (+2% vs GMW) vs default 0.567 / 29,007 ha (+46%), optimistic after 384-config search; shoreline rates indicative pending hand-digitised references.
- **Conclusion:** Coupled `10 m` Sentinel-2/1 pipeline quantified `75.62%` coast erosion (median `LRR = -9.03 m yr⁻¹`, Hope Island outer `-36.40 m yr⁻¹`), core mangrove resilience (`18,902 → 19,906 ha` GMW, `127` patches), and a U-Net that beats the spectral baseline (`0.9483` mangrove `IoU`, `0.9749` `GMW v4.0` accuracy vs. `0.5677` / `0.8674` baseline; label reproduction, not above the `0.994` persistence score).
- **Key Limitations:** `10 m` mixed pixels along narrow creeks, absence of hourly `2018–2025` tidal correction (`~15–20 m` floor), and `~30 m` vs `10 m` GMW label granularity.
- **Future Work (TRL-3 → TRL-5):**
  1. Delayed-mode INCOIS tide correction & foreshore slope calibration.
  2. Multi-site validation on **Bhitarkanika**, **Sundarbans**, and **Pichavaram**.
  3. Sentinel-1 `VV`/`VH` + Sentinel-2 multi-modal fusion for monsoon coverage.
  4. Automated yearly STAC/GEE refresh, QGIS high-res reference digitisation (Esri Wayback), and field verification.
