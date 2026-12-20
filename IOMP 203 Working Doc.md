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
- [x] **Mangrove labels.** Global Mangrove Watch masks, cleaned by hand on a small area. Confirm licence and version. Answer: Global Mangrove Watch masks, hand-cleaned on a small area. Licence and version still to confirm.
- [x] **Dashboard tool.** Streamlit + Folium (suggested) or geemap. Answer: Streamlit + Folium.
- [x] **Shoreline validation.** Digitise 3 to 5 reference shorelines from high-resolution imagery. Answer: 3 to 5 hand-digitised shorelines.

## Setup checklist

- [ ] Google Earth Engine account approved (non-commercial use)
- [ ] Google Cloud project linked to Earth Engine
- [ ] Colab notebook working with GPU runtime
- [ ] GitHub repo created (README, folders: data, notebooks, src, dashboard, report)
- [x] Python libraries installed: earthengine-api, geemap, rasterio, geopandas, shapely, scikit-image, torch, segmentation-models-pytorch, streamlit, folium, plotly
- [ ] Google Drive folder for exports (GeoTIFF, GeoJSON)
- [ ] Bookmark: Sentinel-2 band list, Global Mangrove Watch, Global Forest Watch style viewers for sanity checks

## Work plan (8 weeks)

Add real dates next to each week once the college schedule is known.

### Week 1: site and first composites

- [ ] Pick site and draw the area of interest polygon
- [ ] Cloud-masked yearly median composites in Earth Engine (use the SCL band)
- [ ] Export one RGB preview per year and check it by eye

### Week 2: indices and water mask baseline

- [ ] Compute NDVI, NDWI, MNDWI per year
- [ ] Threshold water index (Otsu) to get a water mask per year
- [ ] Check masks against RGB, note problem areas (mudflats, shadow)

### Week 3: shoreline and erosion rates

- [ ] Extract shoreline line per year
- [ ] Generate transects every 50 to 100 m
- [ ] Compute end point rate and regression rate (m/yr), map hotspots

### Week 4: mangrove area and health

- [ ] Mangrove mask per year (index threshold inside the coastal strip)
- [ ] Area in hectares per year: loss, gain, net change
- [ ] NDVI trend as a health score per patch
- [ ] **Milestone:** working baseline demo with no ML

### Weeks 5 and 6: U-Net

- [ ] Cut 256 x 256 patches (bands B2, B3, B4, B8, B11 plus NDVI, NDWI)
- [ ] Build labels (mangrove mask + water mask), clean a sample by hand
- [ ] Train U-Net with Dice or focal loss, keep one year or one sub-area held out
- [ ] Compare U-Net with the index baseline in one table

### Week 7: validation and dashboard

- [ ] IoU, F1 per class, confusion matrix
- [ ] Shoreline error in metres against hand-digitised shorelines
- [ ] Dashboard: year slider, before/after swipe, erosion map, mangrove chart, export buttons

### Week 8: report and viva

- [ ] Report written, figures final
- [ ] Slides and 2-minute demo video
- [ ] Viva practice (see questions below)

## Deliverables checklist

- [ ] Code repository with README and run instructions
- [ ] Working dashboard (link or local demo)
- [ ] Project report (college template)
- [ ] Presentation slides
- [ ] Demo video as a backup if the live demo fails
- [ ] Results tables and figures saved as files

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
