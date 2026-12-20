# Report outline: Coastal Erosion & Mangroves Health Satellite Tracker (IOMP 203)

Source: "IOMP 203 Working Doc.md", section "Report outline". Ten sections, expanded below.
Template mapping: TODO, pending faculty (college report template and section names not yet confirmed).

Working assumptions to state in the report until the "Decisions to lock first" items are answered: study site, years (suggested 2018 to 2025), Sentinel-only vs Landsat, GMW version and licence, dashboard tool (Streamlit + Folium suggested).

---

## 1. Abstract
- One paragraph, about 200 words.
- Problem: shoreline retreat and mangrove loss on one delta or coast.
- Method: Sentinel-2 composites in Google Earth Engine, NDVI/NDWI/MNDWI, Otsu water mask, DSAS-style transects, U-Net for mangrove mask.
- Key numbers: erosion rate (m/yr) range, net mangrove change (ha), U-Net vs index baseline (IoU/F1).
- Limit: 10 m pixels, tide and cloud effects.

## 2. Introduction
- Coastal erosion: causes, who is affected, link to SDG 14 (target 14.2).
- Mangroves: coastal buffer, carbon, nursery habitat, and why they are lost.
- Why satellites: free, repeat coverage, long archive (Sentinel-2 from 2015), no field access needed.
- Why this project: low-cost, repeatable workflow for one site; TRL-3 proof of concept.
- Scope statement: one site, 2018 to 2025, shoreline and mangrove area/health.

## 3. Literature survey
- Shoreline extraction from optical imagery: water-index thresholding, Otsu-based masks.
- Water indices: NDWI (McFeeters 1996) vs MNDWI (Xu 2006) and why SWIR helps with built-up and turbid water.
- Mangrove mapping: Global Mangrove Watch baseline (Bunting et al. 2018), index-based approaches.
- Shoreline change rates: DSAS method (Himmelstoss et al.), end point rate vs regression rate.
- U-Net for remote sensing: encoder-decoder segmentation (Ronneberger et al. 2015), small-patch training, class imbalance and loss choice (Dice, focal).
- Gap this work addresses: open workflow combining index baseline and U-Net on one site, with a dashboard.
- Table: one row per prior approach (source, data, method, limit).

## 4. Problem statement and objectives
- Problem statement: two sentences, one measurable question (how much did the shoreline move and how much mangrove area changed, per year).
- Objectives (numbered, each testable):
  1. Build cloud-free yearly composites for the study area.
  2. Produce a water mask and shoreline per year.
  3. Compute shoreline change rates (m/yr) along transects.
  4. Map mangrove area and NDVI-based health per year.
  5. Train a U-Net and compare with the index baseline.
  6. Deliver an interactive dashboard with export.

## 5. Methodology
- 5.1 Study area: map, coordinates, why this site, extent (about 20 x 20 km).
- 5.2 Data: Sentinel-2 L2A (bands B2, B3, B4, B8, B11, SCL); Sentinel-1 (if added, say why); GMW mask version and licence; reference shorelines from high-resolution imagery.
- 5.3 Preprocessing: SCL-based cloud mask, yearly median composite, dry-season choice, export by tile.
- 5.4 Indices: NDVI, NDWI, MNDWI formulas (see working doc cheat sheet); band mapping for Sentinel-2.
- 5.5 Water mask: Otsu threshold per year; check against RGB; note mudflat and shadow errors.
- 5.6 Shoreline and erosion: shoreline extraction, transects every 50 to 100 m, end point rate and regression rate formulas, tide handling statement.
- 5.7 Mangrove mapping: index threshold inside coastal strip, area per year, loss/gain/net change; NDVI health score per patch.
- 5.8 U-Net: 256 x 256 patches, input bands (B2, B3, B4, B8, B11, NDVI, NDWI), labels (mangrove + water masks), hand-cleaned sample, loss function, held-out year or sub-area, training settings.
- Figure: workflow diagram (GEE export -> Colab -> analysis -> dashboard).

## 6. Implementation
- Tools: Earth Engine, Colab (GPU), Python stack (geemap, rasterio, geopandas, shapely, scikit-image, torch, segmentation-models-pytorch), Streamlit + Folium (or geemap), plotly.
- Pipeline: step-by-step, one paragraph per stage, mapped to repo folders (data, notebooks, src, dashboard, report).
- Dashboard: year slider, before/after swipe, erosion map, mangrove chart, export buttons. Describe each control in one line.
- How to run: short pointer to README (commands only, no duplicated text).
- Figure: dashboard screenshot.
- Table: software versions.

## 7. Results and discussion
- 7.1 Composites and water masks: RGB checks, mask quality per year, problem areas.
- 7.2 Shoreline change: map of erosion rates, hotspots, table of rates per segment, comparison of end point vs regression rate.
- 7.3 Mangrove area and health: yearly area table (ha), loss/gain/net, NDVI trend.
- 7.4 Baseline vs U-Net: one table with IoU, F1 per class, and confusion matrix. State honestly if U-Net does not beat baseline.
- 7.5 Errors: shoreline error (m) vs hand-digitised reference; tide and cloud effects; changes smaller than error are noise.
- 7.6 Discussion: what the numbers mean for the site, limits of 10 m pixels, label noise.

## 8. Conclusion and future scope
- Conclusion: three to five sentences, answer the objectives, no new claims.
- Future scope: more sites (including Sundarbans or Bhitarkanika as candidates), field validation, Sentinel-1 for cloudy years, automated yearly updates, higher-resolution labels, TRL-3 to TRL-5 steps.

## 9. References
- Starter list below. Verify each entry against the source before submission; use the citation style the faculty specify.

## 10. Appendix
- A. Code snippets: index formulas, Otsu call, transect code, U-Net training loop (trimmed).
- B. Band table: Sentinel-2 band, wavelength, resolution, use in this project.
- C. Extra maps: all yearly water masks, per-patch health table.
- D. Hand-check log: sample size, error rate for GMW labels.

---

## Planned figures and tables

| # | Type | Content | Section |
|---|------|---------|---------|
| F1 | Map | Study site location (country, state, AOI polygon) | 5.1 |
| F2 | Diagram | Workflow (GEE -> Colab -> analysis -> dashboard) | 5 |
| F3 | Image grid | Yearly RGB composites, one per year | 5.3 / 7.1 |
| F4 | Image grid | Water masks per year with Otsu threshold | 7.1 |
| F5 | Map | Shoreline lines per year overlaid on RGB | 7.2 |
| F6 | Map | Erosion rate per transect (m/yr), hotspots | 7.2 |
| F7 | Bar/line chart | Mangrove area per year (ha), loss/gain | 7.3 |
| F8 | Map | NDVI health per patch, trend | 7.3 |
| F9 | Image | U-Net prediction vs label on held-out patches | 7.4 |
| F10 | Confusion matrix | U-Net and baseline | 7.4 |
| F11 | Screenshot | Dashboard (slider, swipe, erosion map) | 6 |
| T1 | Table | Study area, data sources, years | 5 |
| T2 | Table | Index formulas and Sentinel-2 bands | 5.4 / App B |
| T3 | Table | Shoreline rates per segment (EPR, LRR, error) | 7.2 |
| T4 | Table | Mangrove area per year (ha), net change | 7.3 |
| T5 | Table | Baseline vs U-Net: IoU, F1 per class | 7.4 |
| T6 | Table | Literature comparison | 3 |

## Starter reference list (verify before use)

1. Drusch, M., Del Bello, U., Carlier, S., et al. (2012). Sentinel-2: ESA's optical high-resolution mission for GMES operational services. *Remote Sensing of Environment*, 120, 25-36.
2. Torres, R., Snoeij, P., Geudtner, D., et al. (2012). GMES Sentinel-1 mission. *Remote Sensing of Environment*, 120, 9-24.
3. Ronneberger, O., Fischer, P., Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. *MICCAI 2015*, LNCS 9351, 234-241.
4. Otsu, N. (1979). A threshold selection method from gray-level histograms. *IEEE Transactions on Systems, Man, and Cybernetics*, 9(1), 62-66.
5. McFeeters, S. K. (1996). The use of the Normalized Difference Water Index (NDWI) in the delineation of open water features. *International Journal of Remote Sensing*, 17(7), 1425-1432.
6. Xu, H. (2006). Modification of normalised difference water index (NDWI) to enhance open water features in remotely sensed imagery. *International Journal of Remote Sensing*, 27(14), 3025-3033.
7. Bunting, P., Rosenqvist, A., Lucas, R., et al. (2018). The Global Mangrove Watch: A new 2010 global baseline of mangrove extent. *Remote Sensing*, 10(10), 1669.
8. Himmelstoss, E. A., Henderson, R. E., Kratzmann, M. G., Farris, A. S. (2018). Digital Shoreline Analysis System (DSAS) version 5.0 user guide. *USGS Open-File Report 2018-1179*.
9. Gorelick, N., Hancher, M., Dixon, M., Ilyushchenko, S., Thau, D., Moore, R. (2017). Google Earth Engine: Planetary-scale geospatial analysis for everyone. *Remote Sensing of Environment*, 202, 18-27.
10. Lin, T.-Y., Goyal, P., Girshick, R., He, K., Dollar, P. (2017). Focal loss for dense object detection. *ICCV 2017*.

## Open items
- Template mapping: TODO, pending faculty.
- Confirm study site, years, and data choices (see working doc).
- Confirm GMW licence and version before citing.
- Dates per section: fill once the college schedule is known.
